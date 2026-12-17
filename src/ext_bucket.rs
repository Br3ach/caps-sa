//! Disk-spilling bucket for the external-memory SA construction path.
//!
//! Port of `Ext_Mem_Bucket.hpp` from upstream CaPS-SA. A bucket holds a
//! `Vec`-like ordered sequence of fixed-size records, transparently spilling
//! to a backing file once the in-memory buffer fills. Records are written
//! and read back in insertion order.
//!
//! The bucket additionally tracks **sub-subarray boundaries** so that the
//! caller can append several runs (each one a sorted sub-subarray from a
//! different worker) and later recover their boundaries for a multi-way
//! merge.
//!
//! Generic over the record type via [`BucketRecord`], which provides
//! fixed-size little-endian serialization.

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use tempfile::NamedTempFile;

use crate::Index;

/// A fixed-size, byte-serializable record type stored in [`ExtMemBucket`].
///
/// Implementations of this trait must encode a value to a fixed-size,
/// architecture-independent byte representation (little-endian).
pub trait BucketRecord: Copy + Send + Sync {
    /// Number of bytes per record on disk.
    const SIZE: usize;
    /// Serialize one record into a byte slice of length [`Self::SIZE`].
    fn write_to(&self, out: &mut [u8]);
    /// Deserialize one record from a byte slice of length [`Self::SIZE`].
    fn read_from(bytes: &[u8]) -> Self;
}

/// Raw `u64` record — used by the heap-merge external-memory path where
/// no LCP information is carried alongside positions.
impl BucketRecord for u64 {
    const SIZE: usize = 8;

    #[inline]
    fn write_to(&self, out: &mut [u8]) {
        debug_assert_eq!(out.len(), 8);
        out.copy_from_slice(&self.to_le_bytes());
    }

    #[inline]
    fn read_from(bytes: &[u8]) -> Self {
        debug_assert_eq!(bytes.len(), 8);
        u64::from_le_bytes(bytes.try_into().unwrap())
    }
}

/// A `(position, lcp)` pair — the workhorse record for the Phase 2b
/// sample-sort partitioned merge, where each disk-spilled run carries
/// an LCP value alongside each position. Generic over the index width
/// so genome-scale inputs that fit in `u32` (anything below ~4 GB) can
/// use the 8-byte record, halving phase-1 spill / phase-4 partition
/// bytes.
#[allow(dead_code)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SaLcp<I> {
    pub pos: I,
    pub lcp: I,
}

impl BucketRecord for SaLcp<u32> {
    const SIZE: usize = 8;

    #[inline]
    fn write_to(&self, out: &mut [u8]) {
        debug_assert_eq!(out.len(), 8);
        out[0..4].copy_from_slice(&self.pos.to_le_bytes());
        out[4..8].copy_from_slice(&self.lcp.to_le_bytes());
    }

    #[inline]
    fn read_from(bytes: &[u8]) -> Self {
        debug_assert_eq!(bytes.len(), 8);
        let pos = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
        let lcp = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        SaLcp { pos, lcp }
    }
}

impl BucketRecord for SaLcp<u64> {
    const SIZE: usize = 16;

    #[inline]
    fn write_to(&self, out: &mut [u8]) {
        debug_assert_eq!(out.len(), 16);
        out[0..8].copy_from_slice(&self.pos.to_le_bytes());
        out[8..16].copy_from_slice(&self.lcp.to_le_bytes());
    }

    #[inline]
    fn read_from(bytes: &[u8]) -> Self {
        debug_assert_eq!(bytes.len(), 16);
        let pos = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
        let lcp = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        SaLcp { pos, lcp }
    }
}

/// In-memory buffer capacity (in records). Upstream CaPS-SA uses 32 KB
/// per bucket; for 16-byte records that's 2048 entries. We use the same.
const DEFAULT_BUFFER_RECORDS: usize = 2048;

/// Common interface for the disk-backed [`ExtMemBucket`] and the
/// pure-RAM [`InMemBucket`]. Lets the ext-mem sample-sort algorithm
/// run with either storage strategy without source duplication.
pub trait BucketStore<T>: Send {
    #[allow(dead_code)]
    fn add_slice(&mut self, rs: &[T]) -> io::Result<()>;
    fn mark_boundary(&mut self);
    fn total_records(&self) -> usize;
    fn boundaries(&self) -> &[usize];
    fn load_all(&mut self) -> io::Result<Vec<T>>;
}

/// Extra operations for buckets storing [`SaLcp`] records.
///
/// The external-memory algorithm naturally produces position and LCP
/// arrays separately in phase 1, and phase 3 often needs to append an
/// existing record slice with only the first LCP reset to zero. Keeping
/// those as bucket operations avoids allocating transient `Vec<SaLcp<_>>`
/// buffers just to match the generic [`BucketStore::add_slice`] shape.
pub trait SaLcpBucketStore<I: Index>: BucketStore<SaLcp<I>> {
    fn add_soa(&mut self, positions: &[I], lcps: &[I]) -> io::Result<()>;
    fn add_soa_reset_first_lcp(&mut self, positions: &[I], lcps: &[I]) -> io::Result<()>;
    fn add_slice_reset_first_lcp(&mut self, rs: &[SaLcp<I>]) -> io::Result<()>;
    fn load_all_soa(&mut self) -> io::Result<(Vec<I>, Vec<I>)>;
}

/// Pure-RAM analogue of [`ExtMemBucket`] for the in-memory sample-sort
/// path. Records accumulate in a `Vec<T>`; `load_all` takes the vector
/// (leaving the bucket empty) — same API shape as the disk-backed
/// bucket so the sample-sort phases work against either via the
/// [`BucketStore`] trait.
pub struct InMemBucket<T> {
    records: Vec<T>,
    boundaries: Vec<usize>,
}

impl<T: Copy> InMemBucket<T> {
    pub fn new() -> Self {
        Self {
            records: Vec::new(),
            boundaries: vec![0],
        }
    }
}

impl<T: Copy> Default for InMemBucket<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Copy + Send + Sync> BucketStore<T> for InMemBucket<T> {
    fn add_slice(&mut self, rs: &[T]) -> io::Result<()> {
        self.records.extend_from_slice(rs);
        Ok(())
    }

    fn mark_boundary(&mut self) {
        let last = *self.boundaries.last().unwrap();
        let now = self.records.len();
        if now != last {
            self.boundaries.push(now);
        }
    }

    fn total_records(&self) -> usize {
        self.records.len()
    }

    fn boundaries(&self) -> &[usize] {
        &self.boundaries
    }

    fn load_all(&mut self) -> io::Result<Vec<T>> {
        Ok(std::mem::take(&mut self.records))
    }
}

impl<I: Index> SaLcpBucketStore<I> for InMemBucket<SaLcp<I>> {
    fn add_soa(&mut self, positions: &[I], lcps: &[I]) -> io::Result<()> {
        debug_assert_eq!(positions.len(), lcps.len());
        self.records.reserve(positions.len());
        self.records.extend(
            positions
                .iter()
                .zip(lcps.iter())
                .map(|(&pos, &lcp)| SaLcp { pos, lcp }),
        );
        Ok(())
    }

    fn add_soa_reset_first_lcp(&mut self, positions: &[I], lcps: &[I]) -> io::Result<()> {
        debug_assert_eq!(positions.len(), lcps.len());
        self.records.reserve(positions.len());
        self.records
            .extend(
                positions
                    .iter()
                    .zip(lcps.iter())
                    .enumerate()
                    .map(|(i, (&pos, &lcp))| SaLcp {
                        pos,
                        lcp: if i == 0 { I::zero() } else { lcp },
                    }),
            );
        Ok(())
    }

    fn add_slice_reset_first_lcp(&mut self, rs: &[SaLcp<I>]) -> io::Result<()> {
        if rs.is_empty() {
            return Ok(());
        }
        let start = self.records.len();
        self.records.extend_from_slice(rs);
        self.records[start].lcp = I::zero();
        Ok(())
    }

    fn load_all_soa(&mut self) -> io::Result<(Vec<I>, Vec<I>)> {
        let records = std::mem::take(&mut self.records);
        let mut positions = Vec::with_capacity(records.len());
        let mut lcps = Vec::with_capacity(records.len());
        for record in records {
            positions.push(record.pos);
            lcps.push(record.lcp);
        }
        Ok((positions, lcps))
    }
}

impl<T: BucketRecord> BucketStore<T> for ExtMemBucket<T> {
    fn add_slice(&mut self, rs: &[T]) -> io::Result<()> {
        ExtMemBucket::add_slice(self, rs)
    }

    fn mark_boundary(&mut self) {
        ExtMemBucket::mark_boundary(self)
    }

    fn total_records(&self) -> usize {
        ExtMemBucket::total_records(self)
    }

    fn boundaries(&self) -> &[usize] {
        ExtMemBucket::boundaries(self)
    }

    fn load_all(&mut self) -> io::Result<Vec<T>> {
        ExtMemBucket::load_all(self)
    }
}

impl<I: Index> SaLcpBucketStore<I> for ExtMemBucket<SaLcp<I>>
where
    SaLcp<I>: BucketRecord,
{
    fn add_soa(&mut self, positions: &[I], lcps: &[I]) -> io::Result<()> {
        debug_assert_eq!(positions.len(), lcps.len());
        if positions.is_empty() {
            return Ok(());
        }
        self.flush()?;
        self.ensure_file()?;
        let writer = self.writer.as_mut().unwrap();
        write_sa_lcp_records(writer, positions, lcps)?;
        self.on_disk += positions.len();
        Ok(())
    }

    fn add_soa_reset_first_lcp(&mut self, positions: &[I], lcps: &[I]) -> io::Result<()> {
        debug_assert_eq!(positions.len(), lcps.len());
        if positions.is_empty() {
            return Ok(());
        }
        if self.buf.len() + positions.len() <= self.buffer_records {
            self.buf
                .extend(
                    positions
                        .iter()
                        .zip(lcps.iter())
                        .enumerate()
                        .map(|(i, (&pos, &lcp))| SaLcp {
                            pos,
                            lcp: if i == 0 { I::zero() } else { lcp },
                        }),
                );
            return Ok(());
        }
        self.flush()?;
        self.ensure_file()?;
        let writer = self.writer.as_mut().unwrap();
        write_sa_lcp_records_reset_first(writer, positions, lcps)?;
        self.on_disk += positions.len();
        Ok(())
    }

    fn add_slice_reset_first_lcp(&mut self, rs: &[SaLcp<I>]) -> io::Result<()> {
        if rs.is_empty() {
            return Ok(());
        }
        if self.buf.len() + rs.len() <= self.buffer_records {
            let start = self.buf.len();
            self.buf.extend_from_slice(rs);
            self.buf[start].lcp = I::zero();
            return Ok(());
        }
        self.flush()?;
        self.ensure_file()?;
        let writer = self.writer.as_mut().unwrap();
        write_records_reset_first_lcp(writer, rs)?;
        self.on_disk += rs.len();
        Ok(())
    }

    fn load_all_soa(&mut self) -> io::Result<(Vec<I>, Vec<I>)> {
        self.flush()?;
        if let Some(writer) = self.writer.as_mut() {
            writer.flush()?;
        }
        let total = self.total_records();
        let mut positions = Vec::with_capacity(total);
        let mut lcps = Vec::with_capacity(total);
        if let Some(file) = self.file.as_ref() {
            let mut reader = BufReader::new(file.reopen()?);
            reader.seek(SeekFrom::Start(0))?;
            read_sa_lcp_soa(&mut reader, total, &mut positions, &mut lcps)?;
        }
        Ok((positions, lcps))
    }
}

/// Disk-spilling sequence of `T` records.
///
/// Newly added records first go to an in-memory buffer; when the buffer
/// reaches `buffer_records` records, it is flushed to a temporary file.
/// `total_records()` reports the full logical length (in-memory + on-disk).
/// Sub-subarray boundaries can be marked by calling [`Self::mark_boundary`].
pub struct ExtMemBucket<T: BucketRecord> {
    buf: Vec<T>,
    buffer_records: usize,
    /// Lazily-created backing file. Some only after the first flush.
    file: Option<NamedTempFile>,
    /// Buffered writer over `file`. Always paired with `file`.
    writer: Option<BufWriter<File>>,
    /// Number of records already flushed to disk.
    on_disk: usize,
    /// Cumulative record count at each "boundary" — `boundaries[i]` is the
    /// total record count after the i-th sub-subarray was appended.
    /// `boundaries[0]` is always 0; the final boundary equals
    /// `total_records()`.
    boundaries: Vec<usize>,
    /// Working directory for the temp file.
    work_dir: std::path::PathBuf,
    /// Stable name prefix for debugging.
    prefix: String,
}

impl<T: BucketRecord> ExtMemBucket<T> {
    /// Create a new bucket; the backing file is created lazily on first
    /// flush. `work_dir` is the directory used for the temp file.
    ///
    /// Tests use this constructor. The external builder uses one
    /// [`PooledExtMemBucket`] per partition.
    #[allow(dead_code)]
    pub fn new(work_dir: impl AsRef<Path>, prefix: impl Into<String>) -> Self {
        Self::with_buffer_records(work_dir, prefix, DEFAULT_BUFFER_RECORDS)
    }

    /// Like [`Self::new`] but allows a custom in-memory buffer capacity.
    #[allow(dead_code)]
    pub fn with_buffer_records(
        work_dir: impl AsRef<Path>,
        prefix: impl Into<String>,
        buffer_records: usize,
    ) -> Self {
        Self {
            buf: Vec::with_capacity(buffer_records),
            buffer_records,
            file: None,
            writer: None,
            on_disk: 0,
            boundaries: vec![0],
            work_dir: work_dir.as_ref().to_path_buf(),
            prefix: prefix.into(),
        }
    }

    /// Append a single record. Triggers a flush when the in-memory buffer
    /// reaches capacity.
    ///
    /// Currently used only by tests; the Phase 2 v1 sort+spill path uses
    /// [`Self::add_slice`] to emit an entire sorted subarray at once.
    #[allow(dead_code)]
    pub fn add(&mut self, r: T) -> io::Result<()> {
        self.buf.push(r);
        if self.buf.len() >= self.buffer_records {
            self.flush()?;
        }
        Ok(())
    }

    /// Bulk append from a slice. More efficient than repeated single
    /// [`Self::add`] when the source is already in a contiguous buffer.
    #[allow(dead_code)]
    pub fn add_slice(&mut self, rs: &[T]) -> io::Result<()> {
        if self.buf.len() + rs.len() <= self.buffer_records {
            self.buf.extend_from_slice(rs);
            return Ok(());
        }
        // Spill the existing buffer first so we don't unbalance the
        // in-memory residue; then write the bulk slice directly to disk
        // and leave the buffer empty.
        self.flush()?;
        self.ensure_file()?;
        let writer = self.writer.as_mut().unwrap();
        write_records(writer, rs)?;
        self.on_disk += rs.len();
        Ok(())
    }

    /// Mark the boundary between two sub-subarrays. Called after appending
    /// one sub-subarray's worth of records; the next records start a new
    /// sub-subarray.
    ///
    /// Currently used only by tests; the Phase 2b sample-sort partitioning
    /// will mark a boundary after each subarray's contribution to a
    /// partition.
    #[allow(dead_code)]
    pub fn mark_boundary(&mut self) {
        let last = *self.boundaries.last().unwrap();
        let now = self.total_records();
        if now != last {
            self.boundaries.push(now);
        }
        // Empty contributions don't get their own boundary entry — they
        // simply don't advance `boundaries`. Callers can detect a no-op
        // by comparing two consecutive boundary entries.
    }

    /// Total number of records ever added (in-memory + on-disk).
    pub fn total_records(&self) -> usize {
        self.on_disk + self.buf.len()
    }

    /// Sub-subarray boundary cumulative counts. The i-th sub-subarray
    /// occupies records `[boundaries[i], boundaries[i+1])`. Always at
    /// least one entry (the initial 0); after `k` non-empty
    /// [`Self::mark_boundary`] calls there are `k+1` entries.
    ///
    /// Currently unused by the Phase 2 v1 streaming p-way merge; reserved
    /// for the Phase 2b sample-sort partitioned merge.
    #[allow(dead_code)]
    pub fn boundaries(&self) -> &[usize] {
        &self.boundaries
    }

    /// Flush the in-memory buffer to disk. No-op if the buffer is empty.
    pub fn flush(&mut self) -> io::Result<()> {
        if self.buf.is_empty() {
            return Ok(());
        }
        self.ensure_file()?;
        let writer = self.writer.as_mut().unwrap();
        let recs = std::mem::take(&mut self.buf);
        write_records(writer, &recs)?;
        self.on_disk += recs.len();
        self.buf = Vec::with_capacity(self.buffer_records);
        Ok(())
    }

    /// Load the entire bucket contents into a freshly allocated `Vec`.
    /// After this call the in-memory buffer is empty; the on-disk file
    /// is unchanged.
    ///
    /// Currently used only by tests; the Phase 2b sample-sort partitioned
    /// merge will load each partition's bucket fully into RAM via this
    /// method.
    #[allow(dead_code)]
    pub fn load_all(&mut self) -> io::Result<Vec<T>> {
        self.flush()?;
        // The BufWriter holds bytes in user-space until flushed; the
        // reader opens a fresh OS handle and would otherwise see an
        // empty file.
        if let Some(w) = self.writer.as_mut() {
            w.flush()?;
        }
        let total = self.total_records();
        let mut out = Vec::with_capacity(total);
        if let Some(file) = self.file.as_ref() {
            let mut reader = BufReader::new(file.reopen()?);
            reader.seek(SeekFrom::Start(0))?;
            read_records(&mut reader, total, &mut out)?;
        }
        Ok(out)
    }

    /// Return a fresh `BufReader` over the bucket's contents, positioned at
    /// the start. Flushes any in-memory residue to disk first.
    ///
    /// Panics if the bucket is empty (no records were ever added) — callers
    /// should check `total_records() > 0` first.
    ///
    /// Currently unused by the Phase 2b sample-sort path (which loads each
    /// partition fully into RAM via [`Self::load_all`]); retained for the
    /// streaming p-way merge that may return as a future fast-path
    /// fallback for non-repetitive inputs.
    #[allow(dead_code)]
    pub fn open_reader(&mut self) -> io::Result<BufReader<File>> {
        self.flush()?;
        if let Some(w) = self.writer.as_mut() {
            w.flush()?;
        }
        let file = self
            .file
            .as_ref()
            .expect("open_reader on empty bucket — guard with total_records() > 0");
        let mut reader = BufReader::new(file.reopen()?);
        reader.seek(SeekFrom::Start(0))?;
        Ok(reader)
    }

    fn ensure_file(&mut self) -> io::Result<()> {
        if self.file.is_some() {
            return Ok(());
        }
        let f = tempfile::Builder::new()
            .prefix(&format!("caps-sa-{}-", self.prefix))
            .suffix(".bin")
            .tempfile_in(&self.work_dir)?;
        let writer = BufWriter::new(f.reopen()?);
        self.file = Some(f);
        self.writer = Some(writer);
        Ok(())
    }
}

/// One physical backing file shared across many [`PooledExtMemBucket`]s.
///
/// Each pooled bucket holds an `Arc<PhysicalFile>` and appends its
/// flushes at offsets reserved by the atomic cursor. `pwrite` is
/// thread-safe at the kernel level — multiple threads can be inside
/// `write_at()` on the same fd simultaneously, since the kernel
/// serialises only by `(fd, offset_range)` and the cursor allocates
/// disjoint ranges.
struct PhysicalFile {
    file: File,
    cursor: AtomicU64,
}

/// Pool of `n_physical` anonymous-tempfile backing files.
///
/// With `p` subarray / partition buckets typically in the thousands
/// (8192 on the human genome) but only one bucket actively writing
/// per worker thread at a time, mapping `p` buckets onto
/// `num_threads` physical files cuts the openat/close/unlink syscall
/// budget from ~3·p to N. Per-bucket in-memory buffers and write
/// volumes are unchanged, so wall time is at worst neutral and on
/// networked filesystems strictly improves (NFS open is ~10 ms;
/// local open is ~50 µs).
///
/// The pool's `n_physical` argument is the *only* knob — bucket-to-
/// file assignment is the trivial `bucket_id % n_physical`. With
/// `n_physical = num_threads`, each rayon worker can flush to a
/// distinct file when bucket ids are well-distributed; the atomic
/// cursor takes care of accidental same-file collisions without a
/// lock.
pub struct BucketPool {
    files: Vec<Arc<PhysicalFile>>,
}

impl BucketPool {
    /// Open `n_physical` anonymous tempfiles in `work_dir`. They are
    /// already unlinked on creation, so no cleanup syscalls are needed
    /// on drop — the kernel reclaims them when the last fd closes.
    pub fn new(n_physical: usize, work_dir: impl AsRef<Path>) -> io::Result<Self> {
        let work_dir = work_dir.as_ref();
        let n = n_physical.max(1);
        let mut files = Vec::with_capacity(n);
        for _ in 0..n {
            let file = tempfile::tempfile_in(work_dir)?;
            files.push(Arc::new(PhysicalFile {
                file,
                cursor: AtomicU64::new(0),
            }));
        }
        Ok(Self { files })
    }

    /// Create a bucket backed by physical file `bucket_id % n_physical`.
    /// The returned bucket holds its own `Arc<PhysicalFile>`, so the
    /// file stays alive even if the pool itself drops.
    pub fn new_bucket<T: BucketRecord>(&self, bucket_id: usize) -> PooledExtMemBucket<T> {
        let phys = Arc::clone(&self.files[bucket_id % self.files.len()]);
        PooledExtMemBucket::new(phys)
    }

    /// Number of physical files in the pool.
    #[allow(dead_code)]
    pub fn n_physical(&self) -> usize {
        self.files.len()
    }
}

#[derive(Debug)]
struct PooledExtent {
    offset: u64,
    byte_len: usize,
}

impl PooledExtent {
    fn reserve(cursor: &AtomicU64, byte_len: usize) -> io::Result<Self> {
        let advance = u64::try_from(byte_len).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "pooled extent length exceeds u64",
            )
        })?;
        let mut offset = cursor.load(Ordering::Relaxed);
        loop {
            let end = offset.checked_add(advance).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "pooled file offset overflow")
            })?;
            match cursor.compare_exchange_weak(offset, end, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return Ok(Self { offset, byte_len }),
                Err(current) => offset = current,
            }
        }
    }
}

fn extent_byte_len<T: BucketRecord>(records: usize) -> io::Result<usize> {
    records
        .checked_mul(T::SIZE)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "pooled extent length overflow"))
}

/// Disk-spilling bucket whose backing storage is a *region* of a
/// shared [`PhysicalFile`] rather than its own dedicated file. Bytes
/// from each flush are appended at an atomically-allocated offset and
/// recorded as a `(offset, byte_len)` extent; `load_all` reads the
/// extents back in append order to reconstruct the bucket's records.
///
/// `BucketStore<T>` impl below makes this drop-in compatible with
/// [`ExtMemBucket`] for the sample-sort phase functions.
pub struct PooledExtMemBucket<T: BucketRecord> {
    phys: Arc<PhysicalFile>,
    buf: Vec<T>,
    buffer_records: usize,
    /// In-memory descriptors for each on-disk extent, in append order.
    extents: Vec<PooledExtent>,
    /// Cumulative record counts at each sub-subarray boundary; same
    /// semantics as [`ExtMemBucket::boundaries`].
    boundaries: Vec<usize>,
    on_disk: usize,
}

impl<T: BucketRecord> PooledExtMemBucket<T> {
    fn partition_capacity(n: usize, p: usize) -> usize {
        // Each of p chunks can add one boundary per partition. Growing this
        // vector under the bucket lock stalled other workers in ruSTAR.
        // Cap the initial reservation across all p buckets to avoid quadratic
        // allocation on large builds. Normal growth still works on failure.
        const BUDGET: usize = 256 * 1024 * 1024;
        let slots = BUDGET / size_of::<usize>() / p.max(1);
        // Each run needs at least one record. Use average occupancy as a
        // hint for sparse inputs. A skewed bucket can still grow past it.
        let runs = p.min(n.div_ceil(p.max(1)));
        if slots > runs {
            runs + 1 // Includes the initial zero.
        } else {
            // Keep the usual doubling sequence if further growth is needed.
            slots.checked_ilog2().map_or(0, |log| 1 << log)
        }
    }

    pub(crate) fn reserve_partition_boundaries(&mut self, n: usize, p: usize) {
        let capacity = Self::partition_capacity(n, p);
        let additional = capacity.saturating_sub(self.boundaries.len());
        // The budget covers the hint only. A failed reservation leaves the
        // initial zero intact and mark_boundary can still grow the vector.
        let _ = self.boundaries.try_reserve_exact(additional);
    }

    fn new(phys: Arc<PhysicalFile>) -> Self {
        Self::with_buffer_records(phys, DEFAULT_BUFFER_RECORDS)
    }

    fn with_buffer_records(phys: Arc<PhysicalFile>, buffer_records: usize) -> Self {
        Self {
            phys,
            buf: Vec::with_capacity(buffer_records),
            buffer_records,
            extents: Vec::new(),
            boundaries: vec![0],
            on_disk: 0,
        }
    }

    /// Serialise `rs` into a per-call byte buffer, allocate a disjoint
    /// region of the shared file via the atomic cursor, and `pwrite`
    /// the bytes. Records the extent so `load_all` can recover them.
    ///
    /// Allocate scratch per write so that each partition bucket does
    /// not retain a buffer sized to its largest write.
    fn write_extent(&mut self, rs: &[T]) -> io::Result<()> {
        let n_records = rs.len();
        if n_records == 0 {
            return Ok(());
        }
        let n_bytes = extent_byte_len::<T>(n_records)?;
        let mut scratch = vec![0u8; n_bytes];
        for (i, r) in rs.iter().enumerate() {
            r.write_to(&mut scratch[i * T::SIZE..(i + 1) * T::SIZE]);
        }
        self.write_extent_bytes(&scratch, n_records)
    }

    fn write_extent_bytes(&mut self, bytes: &[u8], n_records: usize) -> io::Result<()> {
        let on_disk = self.on_disk.checked_add(n_records).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "pooled bucket record count overflow",
            )
        })?;
        let extent = PooledExtent::reserve(&self.phys.cursor, bytes.len())?;
        pwrite_all(&self.phys.file, bytes, extent.offset)?;
        self.extents.push(extent);
        self.on_disk = on_disk;
        Ok(())
    }

    fn flush(&mut self) -> io::Result<()> {
        if self.buf.is_empty() {
            return Ok(());
        }
        // Take the records out so write_extent doesn't need to borrow
        // `self.buf` and `self.phys` simultaneously.
        let buf = std::mem::take(&mut self.buf);
        self.write_extent(&buf)?;
        // Reuse the same `Vec<T>` — its capacity is intact, only the
        // record contents drop with the local `buf` going out of scope.
        self.buf = buf;
        self.buf.clear();
        Ok(())
    }

    /// Total number of records ever added (in-memory + on-disk).
    pub fn total_records(&self) -> usize {
        self.on_disk + self.buf.len()
    }
}

impl<I: Index> PooledExtMemBucket<SaLcp<I>>
where
    SaLcp<I>: BucketRecord,
{
    fn write_extent_soa(&mut self, positions: &[I], lcps: &[I]) -> io::Result<()> {
        debug_assert_eq!(positions.len(), lcps.len());
        let n_records = positions.len();
        if n_records == 0 {
            return Ok(());
        }
        let n_bytes = extent_byte_len::<SaLcp<I>>(n_records)?;
        let mut scratch = vec![0u8; n_bytes];
        write_sa_lcp_records_to_slice(&mut scratch, positions, lcps);
        self.write_extent_bytes(&scratch, n_records)
    }

    fn write_extent_soa_reset_first(&mut self, positions: &[I], lcps: &[I]) -> io::Result<()> {
        debug_assert_eq!(positions.len(), lcps.len());
        let n_records = positions.len();
        if n_records == 0 {
            return Ok(());
        }
        let n_bytes = extent_byte_len::<SaLcp<I>>(n_records)?;
        let mut scratch = vec![0u8; n_bytes];
        write_sa_lcp_records_reset_first_to_slice(&mut scratch, positions, lcps);
        self.write_extent_bytes(&scratch, n_records)
    }

    fn write_extent_reset_first_lcp(&mut self, rs: &[SaLcp<I>]) -> io::Result<()> {
        let n_records = rs.len();
        if n_records == 0 {
            return Ok(());
        }
        let n_bytes = extent_byte_len::<SaLcp<I>>(n_records)?;
        let mut scratch = vec![0u8; n_bytes];
        write_records_reset_first_lcp_to_slice(&mut scratch, rs);
        self.write_extent_bytes(&scratch, n_records)
    }
}

impl<T: BucketRecord> BucketStore<T> for PooledExtMemBucket<T> {
    fn add_slice(&mut self, rs: &[T]) -> io::Result<()> {
        // Pure-buffer fast path mirrors ExtMemBucket: if the new slice
        // fits in the in-memory buffer, just append.
        if self.buf.len() + rs.len() <= self.buffer_records {
            self.buf.extend_from_slice(rs);
            return Ok(());
        }
        // Otherwise flush the residue and write `rs` directly to disk.
        // We don't combine with the buffer — the two writes go into
        // separate extents but at adjacent cursor offsets, so the
        // total disk layout matches the combined-buffer variant
        // bit-for-bit and adding one more entry to `extents` is cheap.
        self.flush()?;
        self.write_extent(rs)
    }

    fn mark_boundary(&mut self) {
        let last = *self.boundaries.last().unwrap();
        let now = self.total_records();
        if now != last {
            self.boundaries.push(now);
        }
    }

    fn total_records(&self) -> usize {
        PooledExtMemBucket::total_records(self)
    }

    fn boundaries(&self) -> &[usize] {
        &self.boundaries
    }

    fn load_all(&mut self) -> io::Result<Vec<T>> {
        self.flush()?;
        let total = self.total_records();
        let mut out = Vec::with_capacity(total);
        // Scratch is per-call, reused across extents within this
        // `load_all` to amortise allocation. The buffer drops here
        // when `out` is returned, so it doesn't pin RAM across the
        // many partitions phase 4 processes in parallel.
        let mut scratch: Vec<u8> = Vec::new();
        for &PooledExtent { offset, byte_len } in &self.extents {
            let n_records = byte_len / T::SIZE;
            if scratch.len() < byte_len {
                scratch.resize(byte_len, 0);
            }
            pread_all(&self.phys.file, &mut scratch[..byte_len], offset)?;
            for i in 0..n_records {
                out.push(T::read_from(&scratch[i * T::SIZE..(i + 1) * T::SIZE]));
            }
        }
        Ok(out)
    }
}

impl<I: Index> SaLcpBucketStore<I> for PooledExtMemBucket<SaLcp<I>>
where
    SaLcp<I>: BucketRecord,
{
    fn add_soa(&mut self, positions: &[I], lcps: &[I]) -> io::Result<()> {
        debug_assert_eq!(positions.len(), lcps.len());
        if positions.is_empty() {
            return Ok(());
        }
        self.flush()?;
        self.write_extent_soa(positions, lcps)
    }

    fn add_soa_reset_first_lcp(&mut self, positions: &[I], lcps: &[I]) -> io::Result<()> {
        debug_assert_eq!(positions.len(), lcps.len());
        if positions.is_empty() {
            return Ok(());
        }
        if self.buf.len() + positions.len() <= self.buffer_records {
            self.buf
                .extend(
                    positions
                        .iter()
                        .zip(lcps.iter())
                        .enumerate()
                        .map(|(i, (&pos, &lcp))| SaLcp {
                            pos,
                            lcp: if i == 0 { I::zero() } else { lcp },
                        }),
                );
            return Ok(());
        }
        self.flush()?;
        self.write_extent_soa_reset_first(positions, lcps)
    }

    fn add_slice_reset_first_lcp(&mut self, rs: &[SaLcp<I>]) -> io::Result<()> {
        if rs.is_empty() {
            return Ok(());
        }
        if self.buf.len() + rs.len() <= self.buffer_records {
            let start = self.buf.len();
            self.buf.extend_from_slice(rs);
            self.buf[start].lcp = I::zero();
            return Ok(());
        }
        self.flush()?;
        self.write_extent_reset_first_lcp(rs)
    }

    fn load_all_soa(&mut self) -> io::Result<(Vec<I>, Vec<I>)> {
        self.flush()?;
        let total = self.total_records();
        let mut positions = Vec::with_capacity(total);
        let mut lcps = Vec::with_capacity(total);
        let mut scratch = Vec::new();
        for &PooledExtent { offset, byte_len } in &self.extents {
            if scratch.len() < byte_len {
                scratch.resize(byte_len, 0);
            }
            pread_all(&self.phys.file, &mut scratch[..byte_len], offset)?;
            read_sa_lcp_soa_from_slice(&scratch[..byte_len], &mut positions, &mut lcps);
        }
        Ok((positions, lcps))
    }
}

// Positioned single-shot I/O primitives. Every call carries its offset
// explicitly and never consults the file's implicit cursor, so concurrent
// calls from multiple threads to disjoint offsets on one shared handle are
// safe — which is exactly what the pooled bucket path relies on. Unix uses
// `pread`/`pwrite` ([`FileExt::read_at`]/[`write_at`]); Windows uses the
// equivalent overlapped `ReadFile`/`WriteFile`
// ([`FileExt::seek_read`]/[`seek_write`]), each a single syscall taking the
// offset from a per-call `OVERLAPPED`.
#[cfg(unix)]
#[inline]
fn pwrite_one(file: &File, buf: &[u8], offset: u64) -> io::Result<usize> {
    use std::os::unix::fs::FileExt;
    file.write_at(buf, offset)
}

#[cfg(windows)]
#[inline]
fn pwrite_one(file: &File, buf: &[u8], offset: u64) -> io::Result<usize> {
    use std::os::windows::fs::FileExt;
    file.seek_write(buf, offset)
}

#[cfg(unix)]
#[inline]
fn pread_one(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    use std::os::unix::fs::FileExt;
    file.read_at(buf, offset)
}

#[cfg(windows)]
#[inline]
fn pread_one(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    use std::os::windows::fs::FileExt;
    file.seek_read(buf, offset)
}

/// `pwrite` until all of `buf` is written. Retries on `Interrupted`.
fn pwrite_all(file: &File, mut buf: &[u8], mut offset: u64) -> io::Result<()> {
    while !buf.is_empty() {
        match pwrite_one(file, buf, offset) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "pwrite returned 0",
                ));
            }
            Ok(n) => {
                buf = &buf[n..];
                offset += n as u64;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// `pread` until all of `buf` is filled. Errors on EOF before the
/// requested length.
fn pread_all(file: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    while !buf.is_empty() {
        match pread_one(file, buf, offset) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "pread hit EOF before requested length",
                ));
            }
            Ok(n) => {
                buf = &mut buf[n..];
                offset += n as u64;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn write_records<T: BucketRecord, W: Write>(w: &mut W, rs: &[T]) -> io::Result<()> {
    // Buffer one chunk at a time to amortize allocation while keeping
    // memory bounded regardless of `rs.len()`.
    const CHUNK_RECORDS: usize = 1024;
    let mut scratch = vec![0u8; CHUNK_RECORDS * T::SIZE];
    for chunk in rs.chunks(CHUNK_RECORDS) {
        let bytes = chunk.len() * T::SIZE;
        for (i, r) in chunk.iter().enumerate() {
            r.write_to(&mut scratch[i * T::SIZE..(i + 1) * T::SIZE]);
        }
        w.write_all(&scratch[..bytes])?;
    }
    Ok(())
}

fn write_sa_lcp_records<I, W>(w: &mut W, positions: &[I], lcps: &[I]) -> io::Result<()>
where
    I: Index,
    SaLcp<I>: BucketRecord,
    W: Write,
{
    const CHUNK_RECORDS: usize = 1024;
    debug_assert_eq!(positions.len(), lcps.len());
    let mut scratch = vec![0u8; CHUNK_RECORDS * SaLcp::<I>::SIZE];
    for (pos_chunk, lcp_chunk) in positions
        .chunks(CHUNK_RECORDS)
        .zip(lcps.chunks(CHUNK_RECORDS))
    {
        let bytes = pos_chunk.len() * SaLcp::<I>::SIZE;
        write_sa_lcp_records_to_slice(&mut scratch[..bytes], pos_chunk, lcp_chunk);
        w.write_all(&scratch[..bytes])?;
    }
    Ok(())
}

fn write_sa_lcp_records_reset_first<I, W>(w: &mut W, positions: &[I], lcps: &[I]) -> io::Result<()>
where
    I: Index,
    SaLcp<I>: BucketRecord,
    W: Write,
{
    const CHUNK_RECORDS: usize = 1024;
    debug_assert_eq!(positions.len(), lcps.len());
    let mut scratch = vec![0u8; CHUNK_RECORDS * SaLcp::<I>::SIZE];
    for (chunk_index, (pos_chunk, lcp_chunk)) in positions
        .chunks(CHUNK_RECORDS)
        .zip(lcps.chunks(CHUNK_RECORDS))
        .enumerate()
    {
        let bytes = pos_chunk.len() * SaLcp::<I>::SIZE;
        write_sa_lcp_records_to_slice(&mut scratch[..bytes], pos_chunk, lcp_chunk);
        if chunk_index == 0 {
            SaLcp {
                pos: pos_chunk[0],
                lcp: I::zero(),
            }
            .write_to(&mut scratch[..SaLcp::<I>::SIZE]);
        }
        w.write_all(&scratch[..bytes])?;
    }
    Ok(())
}

fn write_sa_lcp_records_to_slice<I>(out: &mut [u8], positions: &[I], lcps: &[I])
where
    I: Index,
    SaLcp<I>: BucketRecord,
{
    debug_assert_eq!(positions.len(), lcps.len());
    debug_assert_eq!(out.len(), positions.len() * SaLcp::<I>::SIZE);
    for (i, (&pos, &lcp)) in positions.iter().zip(lcps.iter()).enumerate() {
        SaLcp { pos, lcp }.write_to(&mut out[i * SaLcp::<I>::SIZE..(i + 1) * SaLcp::<I>::SIZE]);
    }
}

fn write_sa_lcp_records_reset_first_to_slice<I>(out: &mut [u8], positions: &[I], lcps: &[I])
where
    I: Index,
    SaLcp<I>: BucketRecord,
{
    write_sa_lcp_records_to_slice(out, positions, lcps);
    if let Some(&pos) = positions.first() {
        SaLcp {
            pos,
            lcp: I::zero(),
        }
        .write_to(&mut out[..SaLcp::<I>::SIZE]);
    }
}

fn write_records_reset_first_lcp<I, W>(w: &mut W, rs: &[SaLcp<I>]) -> io::Result<()>
where
    I: Index,
    SaLcp<I>: BucketRecord,
    W: Write,
{
    const CHUNK_RECORDS: usize = 1024;
    let mut scratch = vec![0u8; CHUNK_RECORDS * SaLcp::<I>::SIZE];
    for (chunk_idx, chunk) in rs.chunks(CHUNK_RECORDS).enumerate() {
        let bytes = chunk.len() * SaLcp::<I>::SIZE;
        if chunk_idx == 0 {
            write_records_reset_first_lcp_to_slice(&mut scratch[..bytes], chunk);
        } else {
            for (i, r) in chunk.iter().enumerate() {
                r.write_to(&mut scratch[i * SaLcp::<I>::SIZE..(i + 1) * SaLcp::<I>::SIZE]);
            }
        }
        w.write_all(&scratch[..bytes])?;
    }
    Ok(())
}

fn write_records_reset_first_lcp_to_slice<I>(out: &mut [u8], rs: &[SaLcp<I>])
where
    I: Index,
    SaLcp<I>: BucketRecord,
{
    debug_assert_eq!(out.len(), rs.len() * SaLcp::<I>::SIZE);
    for (i, r) in rs.iter().enumerate() {
        let mut record = *r;
        if i == 0 {
            record.lcp = I::zero();
        }
        record.write_to(&mut out[i * SaLcp::<I>::SIZE..(i + 1) * SaLcp::<I>::SIZE]);
    }
}

#[allow(dead_code)]
fn read_records<T: BucketRecord, R: Read>(
    r: &mut R,
    count: usize,
    out: &mut Vec<T>,
) -> io::Result<()> {
    const CHUNK_RECORDS: usize = 1024;
    let mut scratch = vec![0u8; CHUNK_RECORDS * T::SIZE];
    let mut remaining = count;
    while remaining > 0 {
        let take = remaining.min(CHUNK_RECORDS);
        let bytes = take * T::SIZE;
        r.read_exact(&mut scratch[..bytes])?;
        for i in 0..take {
            out.push(T::read_from(&scratch[i * T::SIZE..(i + 1) * T::SIZE]));
        }
        remaining -= take;
    }
    Ok(())
}

fn read_sa_lcp_soa<I, R>(
    reader: &mut R,
    count: usize,
    positions: &mut Vec<I>,
    lcps: &mut Vec<I>,
) -> io::Result<()>
where
    I: Index,
    SaLcp<I>: BucketRecord,
    R: Read,
{
    const CHUNK_RECORDS: usize = 1024;
    let mut scratch = vec![0u8; CHUNK_RECORDS * SaLcp::<I>::SIZE];
    let mut remaining = count;
    while remaining > 0 {
        let take = remaining.min(CHUNK_RECORDS);
        let bytes = take * SaLcp::<I>::SIZE;
        reader.read_exact(&mut scratch[..bytes])?;
        read_sa_lcp_soa_from_slice(&scratch[..bytes], positions, lcps);
        remaining -= take;
    }
    Ok(())
}

fn read_sa_lcp_soa_from_slice<I>(bytes: &[u8], positions: &mut Vec<I>, lcps: &mut Vec<I>)
where
    I: Index,
    SaLcp<I>: BucketRecord,
{
    debug_assert_eq!(bytes.len() % SaLcp::<I>::SIZE, 0);
    for record_bytes in bytes.chunks_exact(SaLcp::<I>::SIZE) {
        let record = SaLcp::<I>::read_from(record_bytes);
        positions.push(record.pos);
        lcps.push(record.lcp);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn assert_soa_round_trip<B: SaLcpBucketStore<u64>>(mut bucket: B) {
        let positions: Vec<u64> = (0..5_000).collect();
        let lcps: Vec<u64> = (0..5_000).map(|i| i + 10).collect();
        bucket
            .add_soa_reset_first_lcp(&positions[..3], &lcps[..3])
            .unwrap();
        bucket.mark_boundary();
        bucket
            .add_soa_reset_first_lcp(&positions[3..], &lcps[3..])
            .unwrap();
        bucket.mark_boundary();

        assert_eq!(bucket.boundaries(), &[0, 3, 5_000]);
        let (loaded_positions, mut loaded_lcps) = bucket.load_all_soa().unwrap();
        assert_eq!(loaded_positions, positions);
        loaded_lcps[0] = lcps[0];
        loaded_lcps[3] = lcps[3];
        assert_eq!(loaded_lcps, lcps);
    }

    #[test]
    fn soa_round_trip_in_memory() {
        assert_soa_round_trip(InMemBucket::<SaLcp<u64>>::new());
    }

    #[test]
    fn soa_round_trip_external() {
        let dir = tempdir().unwrap();
        assert_soa_round_trip(ExtMemBucket::<SaLcp<u64>>::new(dir.path(), "soa"));
    }

    #[test]
    fn soa_round_trip_pooled() {
        let dir = tempdir().unwrap();
        let pool = BucketPool::new(1, dir.path()).unwrap();
        assert_soa_round_trip(pool.new_bucket::<SaLcp<u64>>(0));
    }

    #[test]
    fn round_trip_below_buffer() {
        let dir = tempdir().unwrap();
        let mut b: ExtMemBucket<SaLcp<u64>> = ExtMemBucket::new(dir.path(), "test");
        for i in 0..10 {
            b.add(SaLcp { pos: i, lcp: i * 2 }).unwrap();
        }
        assert_eq!(b.total_records(), 10);
        let loaded = b.load_all().unwrap();
        assert_eq!(loaded.len(), 10);
        for (i, r) in loaded.iter().enumerate() {
            assert_eq!(
                *r,
                SaLcp {
                    pos: i as u64,
                    lcp: (i * 2) as u64
                }
            );
        }
    }

    #[test]
    fn round_trip_with_spill() {
        let dir = tempdir().unwrap();
        // Buffer capacity 3 → spill happens on the 4th, 7th, 10th add.
        let mut b: ExtMemBucket<SaLcp<u64>> =
            ExtMemBucket::with_buffer_records(dir.path(), "spill", 3);
        for i in 0..10 {
            b.add(SaLcp { pos: i, lcp: 0 }).unwrap();
        }
        assert_eq!(b.total_records(), 10);
        let loaded = b.load_all().unwrap();
        assert_eq!(
            loaded.iter().map(|r| r.pos).collect::<Vec<_>>(),
            (0..10u64).collect::<Vec<_>>()
        );
    }

    #[test]
    fn add_slice_bulk_path() {
        let dir = tempdir().unwrap();
        let mut b: ExtMemBucket<SaLcp<u64>> =
            ExtMemBucket::with_buffer_records(dir.path(), "bulk", 4);
        // Bulk insert larger than buffer → should hit the disk fast path.
        let mut input: Vec<SaLcp<u64>> = (0..100).map(|i| SaLcp { pos: i, lcp: 0 }).collect();
        b.add_slice(&input).unwrap();
        assert_eq!(b.total_records(), 100);
        // Add a few singles to populate the buffer afterwards.
        for i in 100..103 {
            b.add(SaLcp { pos: i, lcp: 0 }).unwrap();
        }
        input.extend((100..103).map(|i| SaLcp { pos: i, lcp: 0 }));
        let loaded = b.load_all().unwrap();
        assert_eq!(loaded, input);
    }

    #[test]
    fn boundaries_track_sub_subarrays() {
        let dir = tempdir().unwrap();
        let mut b: ExtMemBucket<SaLcp<u64>> = ExtMemBucket::new(dir.path(), "bounds");
        for i in 0..3 {
            b.add(SaLcp { pos: i, lcp: 0 }).unwrap();
        }
        b.mark_boundary();
        for i in 3..7 {
            b.add(SaLcp { pos: i, lcp: 0 }).unwrap();
        }
        b.mark_boundary();
        // Empty contribution — no new boundary entry.
        b.mark_boundary();
        for i in 7..10 {
            b.add(SaLcp { pos: i, lcp: 0 }).unwrap();
        }
        b.mark_boundary();

        assert_eq!(b.boundaries(), &[0, 3, 7, 10]);
        let loaded = b.load_all().unwrap();
        assert_eq!(loaded.len(), 10);
    }

    #[test]
    fn empty_bucket() {
        let dir = tempdir().unwrap();
        let mut b: ExtMemBucket<SaLcp<u64>> = ExtMemBucket::new(dir.path(), "empty");
        assert_eq!(b.total_records(), 0);
        let loaded = b.load_all().unwrap();
        assert!(loaded.is_empty());
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn pooled_extent_preserves_byte_length_around_four_gib() {
        fn check_width<T: BucketRecord>() {
            let boundary = 1usize << 32;
            let cursor = AtomicU64::new(0);
            let mut next_offset = 0;
            for expected in [boundary - T::SIZE, boundary, boundary + T::SIZE] {
                let byte_len = extent_byte_len::<T>(expected / T::SIZE).unwrap();
                let extent = PooledExtent::reserve(&cursor, byte_len).unwrap();
                assert_eq!(extent.byte_len, expected);
                assert_eq!(extent.offset, next_offset);
                next_offset += expected as u64;
                assert_eq!(cursor.load(Ordering::Relaxed), next_offset);
            }
        }

        check_width::<SaLcp<u32>>();
        check_width::<SaLcp<u64>>();
    }

    #[test]
    fn pooled_extent_rejects_byte_count_overflow() {
        let records = usize::MAX / SaLcp::<u64>::SIZE + 1;
        let err = extent_byte_len::<SaLcp<u64>>(records).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn pooled_extent_rejects_cursor_overflow_without_advancing() {
        let cursor = AtomicU64::new(u64::MAX - 16);
        let err = PooledExtent::reserve(&cursor, 32).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(cursor.load(Ordering::Relaxed), u64::MAX - 16);
    }

    #[test]
    fn pooled_extent_reservations_remain_disjoint_under_contention() {
        use std::{sync::Barrier, sync::mpsc, thread, time::Duration};

        const THREADS: usize = 8;
        const ATTEMPTS_PER_THREAD: usize = 256;
        const EXTENT_BYTES: usize = 16;
        const SUCCESSFUL_RESERVATIONS: usize = THREADS * (ATTEMPTS_PER_THREAD - 1);

        // Leave room for all but one attempt per thread in aggregate.
        let end = u64::MAX - (EXTENT_BYTES as u64 - 1);
        let start = end - (SUCCESSFUL_RESERVATIONS * EXTENT_BYTES) as u64;
        let cursor = Arc::new(AtomicU64::new(start));
        let barrier = Arc::new(Barrier::new(THREADS));
        let (sender, receiver) = mpsc::channel();

        let workers: Vec<_> = (0..THREADS)
            .map(|_| {
                let cursor = Arc::clone(&cursor);
                let barrier = Arc::clone(&barrier);
                let sender = sender.clone();
                thread::spawn(move || {
                    barrier.wait();
                    let results: Vec<_> = (0..ATTEMPTS_PER_THREAD)
                        .map(|_| PooledExtent::reserve(&cursor, EXTENT_BYTES))
                        .collect();
                    sender.send(results).unwrap();
                })
            })
            .collect();
        drop(sender);

        let mut offsets = Vec::new();
        let mut overflows = 0;
        for _ in 0..THREADS {
            // A stuck retry must fail the test before it can block a join.
            let results = receiver
                .recv_timeout(Duration::from_secs(30))
                .expect("reservation worker did not finish");
            for result in results {
                match result {
                    Ok(extent) => {
                        assert_eq!(extent.byte_len, EXTENT_BYTES);
                        offsets.push(extent.offset);
                    }
                    Err(err) => {
                        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
                        overflows += 1;
                    }
                }
            }
        }
        for worker in workers {
            worker.join().unwrap();
        }

        assert_eq!(overflows, THREADS);
        offsets.sort_unstable();
        let expected: Vec<_> = (start..end).step_by(EXTENT_BYTES).collect();
        assert_eq!(offsets, expected);
        assert_eq!(cursor.load(Ordering::Relaxed), end);
    }

    #[test]
    fn pooled_writers_round_trip_at_both_record_widths() {
        fn check_width<I: Index>()
        where
            SaLcp<I>: BucketRecord,
        {
            let dir = tempdir().unwrap();
            let pool = BucketPool::new(1, dir.path()).unwrap();
            let mut bucket =
                PooledExtMemBucket::<SaLcp<I>>::with_buffer_records(Arc::clone(&pool.files[0]), 1);
            let record = |pos, lcp| SaLcp {
                pos: I::from_usize(pos),
                lcp: I::from_usize(lcp),
            };
            let pos = |values: [usize; 2]| values.map(I::from_usize);
            bucket.add_slice(&[record(1, 11)]).unwrap();
            bucket.add_slice(&[record(2, 21), record(3, 22)]).unwrap();
            bucket.add_soa(&pos([4, 5]), &pos([31, 32])).unwrap();
            bucket
                .add_soa_reset_first_lcp(&pos([6, 7]), &pos([41, 42]))
                .unwrap();
            bucket
                .add_slice_reset_first_lcp(&[record(8, 51), record(9, 52)])
                .unwrap();
            bucket.add_slice(&[record(10, 61)]).unwrap();

            let expected = [
                record(1, 11),
                record(2, 21),
                record(3, 22),
                record(4, 31),
                record(5, 32),
                record(6, 0),
                record(7, 42),
                record(8, 0),
                record(9, 52),
                record(10, 61),
            ];
            assert_eq!(bucket.total_records(), expected.len());
            assert_eq!(bucket.load_all().unwrap(), expected);
            let (positions, lcps) = bucket.load_all_soa().unwrap();
            assert_eq!(positions, expected.map(|record| record.pos));
            assert_eq!(lcps, expected.map(|record| record.lcp));
            assert_eq!(bucket.extents.len(), 6);
            let mut next_offset = 0;
            for extent in &bucket.extents {
                assert_eq!(extent.offset, next_offset);
                next_offset += extent.byte_len as u64;
            }
            assert_eq!(next_offset, (expected.len() * SaLcp::<I>::SIZE) as u64);
        }

        check_width::<u32>();
        check_width::<u64>();
    }

    /// Mirror of `round_trip_with_spill` against the pooled bucket: the
    /// in-RAM buffer fills, several extents land in the shared physical
    /// file, and `load_all` reconstructs the records in insertion order.
    #[test]
    fn pooled_round_trip_below_and_above_buffer() {
        let dir = tempdir().unwrap();
        let pool = BucketPool::new(1, dir.path()).unwrap();
        // Buffer capacity 3 → extents created on the 4th, 7th, 10th add.
        let mut b: PooledExtMemBucket<SaLcp<u64>> =
            PooledExtMemBucket::with_buffer_records(Arc::clone(&pool.files[0]), 3);
        for i in 0..10 {
            // Drive the slow path through `add_slice` so we exercise
            // both the buffer fast-path and the overflow extent path.
            b.add_slice(&[SaLcp { pos: i, lcp: 0 }]).unwrap();
        }
        assert_eq!(b.total_records(), 10);
        let loaded = b.load_all().unwrap();
        assert_eq!(
            loaded.iter().map(|r| r.pos).collect::<Vec<_>>(),
            (0..10u64).collect::<Vec<_>>()
        );
    }

    /// Two buckets sharing one physical file must not overwrite each
    /// other's bytes — the atomic cursor allocates disjoint regions.
    #[test]
    fn pooled_two_buckets_share_one_file() {
        let dir = tempdir().unwrap();
        let pool = BucketPool::new(1, dir.path()).unwrap();
        // Bucket A: pos = 0, 1, 2, …, 9.
        let mut a: PooledExtMemBucket<SaLcp<u64>> = pool.new_bucket(0);
        // Bucket B: pos = 100, 101, …, 109. `bucket_id = 1` mod 1 == 0,
        // so B lands on the same physical file as A — exactly the case
        // we need to verify.
        let mut b: PooledExtMemBucket<SaLcp<u64>> = pool.new_bucket(1);
        for i in 0..10u64 {
            a.add_slice(&[SaLcp { pos: i, lcp: 0 }]).unwrap();
            b.add_slice(&[SaLcp {
                pos: 100 + i,
                lcp: 0,
            }])
            .unwrap();
        }
        let loaded_a = a.load_all().unwrap();
        let loaded_b = b.load_all().unwrap();
        assert_eq!(
            loaded_a.iter().map(|r| r.pos).collect::<Vec<_>>(),
            (0..10u64).collect::<Vec<_>>()
        );
        assert_eq!(
            loaded_b.iter().map(|r| r.pos).collect::<Vec<_>>(),
            (100..110u64).collect::<Vec<_>>()
        );
    }

    /// Sub-subarray boundary tracking must work for the pooled bucket
    /// just as it does for the per-file [`ExtMemBucket`].
    #[test]
    fn pooled_boundaries_track_sub_subarrays() {
        let dir = tempdir().unwrap();
        let pool = BucketPool::new(2, dir.path()).unwrap();
        let mut b: PooledExtMemBucket<SaLcp<u64>> = pool.new_bucket(0);
        for chunk in &[0..3, 3..7, 7..10] {
            let records: Vec<_> = chunk
                .clone()
                .map(|i| SaLcp {
                    pos: i as u64,
                    lcp: 0,
                })
                .collect();
            b.add_slice(&records).unwrap();
            b.mark_boundary();
        }
        assert_eq!(b.boundaries(), &[0, 3, 7, 10]);
        let loaded = b.load_all().unwrap();
        assert_eq!(loaded.len(), 10);
    }

    #[test]
    fn pooled_partition_reservation_is_bounded() {
        let dir = tempdir().unwrap();
        let pool = BucketPool::new(1, dir.path()).unwrap();
        let mut b = pool.new_bucket::<SaLcp<u64>>(0);
        b.reserve_partition_boundaries(359_616_038, 5488);
        assert!(b.boundaries.capacity() >= 5489);
        assert_eq!(b.boundaries(), &[0]);

        type Bucket = PooledExtMemBucket<SaLcp<u64>>;
        assert_eq!(Bucket::partition_capacity(5488, 5488), 2);
        assert_eq!(Bucket::partition_capacity(usize::MAX, usize::MAX), 0);
        assert!(Bucket::partition_capacity(usize::MAX, 1 << 16) * size_of::<usize>() <= 4096);
        let mut large = pool.new_bucket::<SaLcp<u64>>(0);
        large.reserve_partition_boundaries(5488, 5488);
        let n = large.boundaries.capacity() + 1;
        for _ in 0..n {
            large.add_slice(&[SaLcp { pos: 1, lcp: 0 }]).unwrap();
            large.mark_boundary();
        }
        assert_eq!(large.boundaries(), (0..=n).collect::<Vec<_>>());
    }

    #[test]
    fn pooled_empty_bucket() {
        let dir = tempdir().unwrap();
        let pool = BucketPool::new(2, dir.path()).unwrap();
        let mut b: PooledExtMemBucket<SaLcp<u64>> = pool.new_bucket(0);
        assert_eq!(b.total_records(), 0);
        let loaded = b.load_all().unwrap();
        assert!(loaded.is_empty());
    }
}

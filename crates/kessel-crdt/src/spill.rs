//! A load reads a text root's collapsed runs in list order, and the ID index wants them by first
//! ID. A bulk build would sort every piece at once (a scratch list of them all, O(runs)). Here:
//!
//! - **Spill.** Pieces are pushed in list order into a scratch of at most [`BATCH`] (shipped)
//!   pieces (one part's); when it fills it is sorted and written out as a **batch**: compact
//!   varint entries in chunks of at most [`CHUNK`] pieces, one allocation each.
//! - **Merge.** [`Spill::merge`] reads every batch from its front at once, smallest first ID next
//!   (a heap of one head per batch), and frees each chunk as it empties.
//!
//! The spilled entries stand in for the index not built yet: the index is built from the merge as
//! the chunks are freed. So above the steady state a load holds `max(0, spill − index)` and,
//! during the merge, each batch's partly read chunk: [`SpillStats`] reports both, and the sort
//! scratch (one part).
//!
//! An entry, after the one before it in its batch: `gap << 5 | flags` (`u128` varint; the gap from
//! the previous piece's end within one agent, else the seq; the flags: the three collapsed bits,
//! the agent changed, a provenance root), the agent when changed, the length, the leaf number, and
//! the provenance root's agent and seq when flagged. Batches are ours: decoding trusts them.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::graph::RawId;
use crate::refusal::Refusal;

/// One collapsed piece for the ID index: first ID, length, leaf number, collapsed flags,
/// provenance root.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct IdPiece {
    pub(crate) id: RawId,
    pub(crate) len: u64,
    pub(crate) leaf: u64,
    pub(crate) col: u8,
    pub(crate) prov: Option<RawId>,
}

/// Pieces a batch sorts at once in shipped builds: one part's runs
/// (`ckpt_stream::PART_RUNS`).
pub(crate) const BATCH: usize = crate::codec::engine_internal::ckpt_stream::PART_RUNS;
/// Pieces per spilled chunk (one allocation each) in shipped builds.
pub(crate) const CHUNK: usize = 256;

const F_AGENT: u128 = 1 << 3;
const F_PROV: u128 = 1 << 4;
const F_BITS: u32 = 5;

/// What one spill held (the open-peak row's itemised terms; read by the rows and the bench).
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SpillStats {
    /// Pieces spilled.
    pub(crate) pieces: u64,
    /// Batches.
    pub(crate) batches: u64,
    /// Chunks allocated.
    pub(crate) chunks: u64,
    /// The spilled bytes at the merge's start (the chunks' capacities and their lists').
    pub(crate) spill_bytes: u64,
    /// The most bytes of chunks a batch had partly read at once, summed over the batches: at
    /// most one chunk each.
    pub(crate) partly_read_bytes: u64,
    /// The sort scratch's bytes (one part).
    pub(crate) scratch_bytes: u64,
}

impl SpillStats {
    /// Summed with another root's (the scratch: the larger).
    pub(crate) fn plus(self, o: SpillStats) -> SpillStats {
        SpillStats {
            pieces: self.pieces + o.pieces,
            batches: self.batches + o.batches,
            chunks: self.chunks + o.chunks,
            spill_bytes: self.spill_bytes + o.spill_bytes,
            partly_read_bytes: self.partly_read_bytes + o.partly_read_bytes,
            scratch_bytes: self.scratch_bytes.max(o.scratch_bytes),
        }
    }
}

/// One spilled batch: its chunks, last first (popped from the back as they're read).
#[derive(Debug, Default)]
struct Batch {
    chunks: Vec<Vec<u8>>,
}

/// The spill (module docs).
#[derive(Debug)]
pub(crate) struct Spill {
    batch: usize,
    chunk: usize,
    scratch: Vec<IdPiece>,
    batches: Vec<Batch>,
    stats: SpillStats,
}

impl Default for Spill {
    fn default() -> Self {
        Spill::new(BATCH, CHUNK)
    }
}

fn put_varint(out: &mut Vec<u8>, mut v: u128) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

fn get_varint(b: &[u8], at: &mut usize) -> u128 {
    let mut v = 0u128;
    let mut shift = 0u32;
    while let Some(x) = b.get(*at) {
        *at += 1;
        if shift < 128 {
            v |= u128::from(x & 0x7f) << shift;
        }
        if x & 0x80 == 0 {
            break;
        }
        shift += 7;
    }
    v
}

impl Spill {
    /// A spill sorting `batch` pieces at once and writing chunks of `chunk` pieces (both ≥ 1).
    pub(crate) fn new(batch: usize, chunk: usize) -> Spill {
        Spill {
            batch: batch.max(1),
            chunk: chunk.max(1),
            scratch: Vec::new(),
            batches: Vec::new(),
            stats: SpillStats::default(),
        }
    }

    /// The next piece, in any order.
    pub(crate) fn push(&mut self, p: IdPiece) {
        if self.scratch.capacity() == 0 {
            self.scratch.reserve_exact(self.batch);
            self.stats.scratch_bytes =
                (self.scratch.capacity() * std::mem::size_of::<IdPiece>()) as u64;
        }
        self.scratch.push(p);
        self.stats.pieces += 1;
        if self.scratch.len() >= self.batch {
            self.flush();
        }
    }

    /// The scratch sorted and written out as a batch.
    fn flush(&mut self) {
        if self.scratch.is_empty() {
            return;
        }
        let planted = false;
        if !planted {
            self.scratch.sort_unstable_by_key(|p| p.id);
        }
        let mut chunks: Vec<Vec<u8>> = Vec::with_capacity(self.scratch.len().div_ceil(self.chunk));
        let mut prev: Option<(u64, u64)> = None;
        // each chunk encoded into one buffer kept across chunks, then copied out at its exact size
        // (one allocation a chunk, freed once by the merge)
        let mut out: Vec<u8> = Vec::new();
        for group in self.scratch.chunks(self.chunk) {
            out.clear();
            for p in group {
                let same = prev.is_some_and(|(a, _)| a == p.id.agent);
                let gap = match prev {
                    Some((a, end)) if a == p.id.agent => p.id.seq.wrapping_sub(end),
                    _ => p.id.seq,
                };
                let mut f = u128::from(p.col & 7);
                if !same {
                    f |= F_AGENT;
                }
                if p.prov.is_some() {
                    f |= F_PROV;
                }
                put_varint(&mut out, (u128::from(gap) << F_BITS) | f);
                if !same {
                    put_varint(&mut out, u128::from(p.id.agent));
                }
                put_varint(&mut out, u128::from(p.len));
                put_varint(&mut out, u128::from(p.leaf));
                if let Some(r) = p.prov {
                    put_varint(&mut out, u128::from(r.agent));
                    put_varint(&mut out, u128::from(r.seq));
                }
                prev = Some((p.id.agent, p.id.seq.wrapping_add(p.len)));
            }
            chunks.push(out.as_slice().to_vec());
        }
        self.stats.chunks += chunks.len() as u64;
        self.stats.batches += 1;
        chunks.reverse();
        self.batches.push(Batch { chunks });
        self.scratch.clear();
    }

    /// Every piece pushed, ascending by first ID (equal IDs in any order), each chunk freed once
    /// read; then the spill's stats.
    pub(crate) fn merge(
        mut self,
        mut each: impl FnMut(IdPiece) -> Result<(), Refusal>,
    ) -> Result<SpillStats, Refusal> {
        self.flush();
        self.scratch = Vec::new();
        self.stats.spill_bytes = self
            .batches
            .iter()
            .map(|b| {
                (b.chunks.capacity() * std::mem::size_of::<Vec<u8>>()
                    + b.chunks.iter().map(Vec::capacity).sum::<usize>()) as u64
            })
            .sum::<u64>()
            + (self.batches.capacity() * std::mem::size_of::<Batch>()) as u64;
        let mut readers: Vec<Reader> = self.batches.drain(..).map(Reader::new).collect();
        self.batches = Vec::new();
        let mut heads: BinaryHeap<Reverse<(RawId, usize)>> =
            BinaryHeap::with_capacity(readers.len());
        let mut cur: Vec<Option<IdPiece>> = Vec::with_capacity(readers.len());
        for (i, r) in readers.iter_mut().enumerate() {
            let p = r.next();
            if let Some(p) = p {
                heads.push(Reverse((p.id, i)));
            }
            cur.push(p);
        }
        // the chunks partly read, summed over the batches: kept up to date per step, O(1)
        let mut held = readers.iter().map(Reader::partly_read).sum::<u64>();
        let mut partly = held;
        while let Some(Reverse((_, i))) = heads.pop() {
            let Some(p) = cur.get_mut(i).and_then(Option::take) else {
                continue;
            };
            if let Some(r) = readers.get_mut(i) {
                let before = r.partly_read();
                let next = r.next();
                held = held.saturating_sub(before).saturating_add(r.partly_read());
                partly = partly.max(held);
                if let Some(n) = next {
                    heads.push(Reverse((n.id, i)));
                }
                if let Some(c) = cur.get_mut(i) {
                    *c = next;
                }
            }
            each(p)?;
        }
        self.stats.partly_read_bytes = partly;
        Ok(self.stats)
    }
}

/// A batch read from its front.
#[derive(Debug)]
struct Reader {
    batch: Batch,
    chunk: Vec<u8>,
    at: usize,
    prev: Option<(u64, u64)>,
}

impl Reader {
    fn new(batch: Batch) -> Reader {
        Reader {
            batch,
            chunk: Vec::new(),
            at: 0,
            prev: None,
        }
    }

    /// The bytes of its chunk being read, if begun and not done.
    fn partly_read(&self) -> u64 {
        if self.at > 0 && self.at < self.chunk.len() {
            self.chunk.capacity() as u64
        } else {
            0
        }
    }

    fn next(&mut self) -> Option<IdPiece> {
        if self.at >= self.chunk.len() {
            // the chunk read is freed before the next is taken
            self.at = 0;
            match self.batch.chunks.pop() {
                Some(c) => self.chunk = c,
                None => {
                    self.chunk = Vec::new();
                    return None;
                }
            }
        }
        let b = &self.chunk;
        let at = &mut self.at;
        let head = get_varint(b, at);
        let f = head & ((1 << F_BITS) - 1);
        let gap = (head >> F_BITS) as u64;
        let agent = if f & F_AGENT != 0 {
            get_varint(b, at) as u64
        } else {
            self.prev.map_or(0, |p| p.0)
        };
        let seq = match self.prev {
            Some((a, end)) if f & F_AGENT == 0 && a == agent => end.wrapping_add(gap),
            _ => gap,
        };
        let len = get_varint(b, at) as u64;
        let leaf = get_varint(b, at) as u64;
        let prov = if f & F_PROV != 0 {
            let a = get_varint(b, at) as u64;
            let s = get_varint(b, at) as u64;
            Some(RawId::new(a, s))
        } else {
            None
        };
        self.prev = Some((agent, seq.wrapping_add(len)));
        Some(IdPiece {
            id: RawId::new(agent, seq),
            len,
            leaf,
            col: (f & 7) as u8,
            prov,
        })
    }
}

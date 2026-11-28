//! One entry per run of the list: its first ID, its length, r2.2's collapsed flags and the leaf
//! holding it. The leaf is named by a **dense leaf number**, stable across relabelling (the
//! rope maps numbers to order labels), so a relabel never touches this index.
//!
//! **Blocks.** Entries are kept in blocks of at most [`BLOCK`], each holding one agent's
//! entries in ascending seq order, keyed in a persistent B+tree ([`ChunkMap`]) by its first
//! entry's ID. A block is one `Arc<[u8]>`: the entry count, the field widths, then the entries
//! at a **fixed width per block**: the seq offset from the block's first seq, the length with
//! the flags (`len << 5 | flags`) and the leaf number, each in 1, 2, 4 or 8 little-endian
//! bytes as the block's largest value needs. So a lookup is one descent of the tree and a
//! binary search in one block, with nothing decoded but the entries it reads; a write changes
//! the entry in place (copy-on-write per block) when it still fits, and inserts or removes
//! move at most the block's bytes. A block that would pass [`BLOCK`] splits (an insert at its
//! end keeps it full: an agent typing on fills its blocks); one that falls to a quarter merges
//! with a neighbour of the same agent when the two fit in one.
//!
//! **Side maps**: provenance roots (`prov`, sparse), and resident runs' explicit placement
//! and right origin (`res`; none for a collapsed run). **A run continuing its predecessor holds no
//! `res` entry**: with no entry of its own, a resident run has no placement and **inherits** the
//! right origin of the agent's nearest entry before it. An implicit run has its parent's right
//! origin by construction, so splitting or joining one touches no side map, and only an explicit
//! run costs an entry. A write that would change what a later run inherits gives that run an entry
//! first ([`IdIndex::pin_next`]), so this is exactly a map from runs to their values, whatever is
//! written (the self-check holds it to a reference map). A flag bit per entry says whether each is
//! there, so a lookup that needs neither reads only the block.
//!
//! **Heap.** Exact by structure size, as `cmap`'s: the tree's nodes, each block's allocation
//! (the `Arc`'s two counts and its bytes, a multiple of 8), and the side maps' nodes. A clone
//! is O(1); a block shared with a clone is copied by the first write to it.

use std::sync::Arc;

use crate::cmap::{ChunkMap, SortedBuilder};
use crate::graph::RawId;
use crate::rope::{Ent, Place, Side, COL};

/// Most entries per block.
pub(crate) const BLOCK: usize = 64;
/// A block at or below this many entries after a removal merges with a neighbour when they fit.
const LOW: usize = BLOCK / 4;
/// Spare entries a block re-encoded for an insert keeps (its allocation is padded to 8 bytes
/// besides): an insert allocates about once per this many.
const SPARE: usize = 4;
/// Header bytes: the entry count and the field widths.
const HDR: usize = 2;
/// A block laid out on the stack up to this many bytes (full, in fields up to 2 + 2 + 2 B + room).
const STACK_BLOCK: usize = 512;
/// The flags kept below the length: r2.2's collapsed bits (`rope::COL`, `COL_LEFT`,
/// `COL_RIGHT`), and whether the run has a placement or right origin (`F_RES`) and a
/// provenance root (`F_PROV`) in the side maps.
const F_COLS: u64 = 0x07;
const F_RES: u64 = 0x08;
const F_PROV: u64 = 0x10;
/// `len << FLAG_BITS | flags`.
const FLAG_SCALE: u64 = 32;

/// A run's entry without its side maps: what most lookups need.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Slim {
    /// Elements in the run.
    pub(crate) len: u64,
    /// The leaf's number.
    pub(crate) leaf: u64,
    /// r2.2's collapsed flags ([`Ent::col`]).
    pub(crate) col: u8,
    /// Whether it has its own entry in the placement map (no: it inherits, or is collapsed).
    pub(crate) res: bool,
    /// Whether it has a provenance root.
    pub(crate) prov: bool,
}

/// One entry as stored: its seq offset in the block, `len << 5 | flags`, its leaf number.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Raw {
    off: u64,
    lf: u64,
    leaf: u64,
}

fn slim(r: &Raw) -> Slim {
    Slim {
        len: r.lf / FLAG_SCALE,
        leaf: r.leaf,
        col: (r.lf & F_COLS) as u8,
        res: r.lf & F_RES != 0,
        prov: r.lf & F_PROV != 0,
    }
}

/// The bytes a value needs: 1, 2, 4 or 8.
pub(crate) fn need(x: u64) -> usize {
    if x < 0x100 {
        1
    } else if x < 0x1_0000 {
        2
    } else if x < 0x1_0000_0000 {
        4
    } else {
        8
    }
}

fn code(w: usize) -> u8 {
    match w {
        1 => 0,
        2 => 1,
        4 => 2,
        _ => 3,
    }
}

/// A block's field widths in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Widths {
    o: usize,
    l: usize,
    f: usize,
}

impl Widths {
    const MIN: Widths = Widths { o: 1, l: 1, f: 1 };

    fn of_code(c: u8) -> Widths {
        Widths {
            o: 1 << (c & 3),
            l: 1 << ((c >> 2) & 3),
            f: 1 << ((c >> 4) & 3),
        }
    }

    fn code(self) -> u8 {
        code(self.o) | (code(self.l) << 2) | (code(self.f) << 4)
    }

    fn entry(self) -> usize {
        self.o + self.l + self.f
    }

    fn fits(self, r: &Raw) -> bool {
        need(r.off) <= self.o && need(r.lf) <= self.l && need(r.leaf) <= self.f
    }

    fn with(self, r: &Raw) -> Widths {
        Widths {
            o: self.o.max(need(r.off)),
            l: self.l.max(need(r.lf)),
            f: self.f.max(need(r.leaf)),
        }
    }
}

/// The `w`-byte (0, 1, 2, 4 or 8) little-endian field at `at`; 0 past the end. Fixed-size reads,
/// never a call to copy a run-time length: this is every read of a block and a leaf.
#[inline(always)]
pub(crate) fn rd(b: &[u8], at: usize, w: usize) -> u64 {
    let Some(s) = b.get(at..) else { return 0 };
    match w {
        1 => s.first().map_or(0, |x| u64::from(*x)),
        2 => s
            .first_chunk::<2>()
            .map_or(0, |x| u64::from(u16::from_le_bytes(*x))),
        4 => s
            .first_chunk::<4>()
            .map_or(0, |x| u64::from(u32::from_le_bytes(*x))),
        8 => s.first_chunk::<8>().map_or(0, |x| u64::from_le_bytes(*x)),
        _ => 0,
    }
}

/// Write `v`'s low `w` bytes (0, 1, 2, 4 or 8) at `at`, little-endian.
#[inline(always)]
pub(crate) fn wr(b: &mut [u8], at: usize, w: usize, v: u64) {
    let Some(s) = b.get_mut(at..) else { return };
    match w {
        1 => {
            if let Some(d) = s.first_mut() {
                *d = v as u8;
            }
        }
        2 => {
            if let Some(d) = s.first_chunk_mut::<2>() {
                *d = (v as u16).to_le_bytes();
            }
        }
        4 => {
            if let Some(d) = s.first_chunk_mut::<4>() {
                *d = (v as u32).to_le_bytes();
            }
        }
        8 => {
            if let Some(d) = s.first_chunk_mut::<8>() {
                *d = v.to_le_bytes();
            }
        }
        _ => {}
    }
}

fn write_raw(b: &mut [u8], w: Widths, i: usize, r: &Raw) {
    let at = HDR + i * w.entry();
    wr(b, at, w.o, r.off);
    wr(b, at + w.o, w.l, r.lf);
    wr(b, at + w.o + w.l, w.f, r.leaf);
}

/// The allocation of an `Arc<[u8]>` of `len` bytes: its two counts and the bytes, padded to 8.
fn alloc_bytes(len: usize) -> usize {
    (16 + len + 7) & !7
}

/// One block (module docs): `[count, widths, entries…, room]`, its length a multiple of 8.
#[derive(Clone, Debug)]
struct Block(Arc<[u8]>);

impl Block {
    fn n(&self) -> usize {
        self.0.first().copied().unwrap_or(0) as usize
    }

    fn w(&self) -> Widths {
        Widths::of_code(self.0.get(1).copied().unwrap_or(0))
    }

    /// Entries it has room for.
    fn room(&self) -> usize {
        self.0.len().saturating_sub(HDR) / self.w().entry()
    }

    fn heap(&self) -> usize {
        alloc_bytes(self.0.len())
    }

    fn get(&self, i: usize) -> Raw {
        let w = self.w();
        let at = HDR + i * w.entry();
        Raw {
            off: rd(&self.0, at, w.o),
            lf: rd(&self.0, at + w.o, w.l),
            leaf: rd(&self.0, at + w.o + w.l, w.f),
        }
    }

    /// The last entry whose offset is ≤ `off` (`None`: none).
    fn floor(&self, off: u64) -> Option<usize> {
        let w = self.w();
        let e = w.entry();
        let (mut lo, mut hi) = (0usize, self.n());
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if rd(&self.0, HDR + mid * e, w.o) <= off {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo.checked_sub(1)
    }

    /// The entry at offset `off`, or where it would go.
    fn find(&self, off: u64) -> Result<usize, usize> {
        match self.floor(off) {
            Some(i) if self.get(i).off == off => Ok(i),
            Some(i) => Err(i + 1),
            None => Err(0),
        }
    }

    fn decode(&self) -> Vec<Raw> {
        (0..self.n()).map(|i| self.get(i)).collect()
    }

    /// A block of `es` (at most [`BLOCK`], offsets ascending from 0) in the narrowest widths
    /// holding them and at least `min`, with room for `spare` more entries.
    fn encode(es: &[Raw], min: Widths, spare: usize) -> Block {
        let w = es.iter().fold(min, |w, r| w.with(r));
        let len = (HDR + (es.len() + spare) * w.entry() + 7) & !7;
        let fill = |b: &mut [u8]| {
            if let Some(x) = b.get_mut(0) {
                *x = es.len() as u8;
            }
            if let Some(x) = b.get_mut(1) {
                *x = w.code();
            }
            for (i, r) in es.iter().enumerate() {
                write_raw(b, w, i, r);
            }
        };
        // one allocation: the `Arc`'s, the bytes laid out on the stack first
        let mut stack = [0u8; STACK_BLOCK];
        match stack.get_mut(..len) {
            Some(b) => {
                fill(b);
                Block(Arc::from(&*b))
            }
            None => {
                let mut b = vec![0u8; len];
                fill(&mut b);
                Block(Arc::from(b))
            }
        }
    }

    /// This block with `r` inserted at `i` (its fields fit and there is no room): its bytes
    /// copied into a block with room, nothing decoded.
    fn grown(&self, i: usize, r: &Raw) -> Block {
        let (n, w) = (self.n(), self.w());
        let e = w.entry();
        let used = HDR + n * e;
        let len = (used + (1 + SPARE) * e + 7) & !7;
        let mut stack = [0u8; STACK_BLOCK];
        let mut heap = Vec::new();
        let b: &mut [u8] = match stack.get_mut(..len) {
            Some(b) => b,
            None => {
                heap.resize(len, 0u8);
                &mut heap
            }
        };
        if let (Some(d), Some(s)) = (b.get_mut(..HDR + i * e), self.0.get(..HDR + i * e)) {
            d.copy_from_slice(s);
        }
        if let (Some(d), Some(s)) = (
            b.get_mut(HDR + (i + 1) * e..used + e),
            self.0.get(HDR + i * e..used),
        ) {
            d.copy_from_slice(s);
        }
        write_raw(b, w, i, r);
        if let Some(x) = b.first_mut() {
            *x = (n + 1) as u8;
        }
        Block(Arc::from(&*b))
    }

    /// Its bytes, writable (copied first if a clone shares them: the same length).
    fn bytes_mut(&mut self) -> &mut [u8] {
        if Arc::get_mut(&mut self.0).is_none() {
            self.0 = Arc::from(&*self.0);
        }
        match Arc::get_mut(&mut self.0) {
            Some(b) => b,
            None => &mut [],
        }
    }

    /// Entry `i` written as `r`, in place, if `r` fits the widths (or `force`, planted only).
    fn set_in_place(&mut self, i: usize, r: &Raw, force: bool) -> bool {
        let w = self.w();
        if !force && !w.fits(r) {
            return false;
        }
        write_raw(self.bytes_mut(), w, i, r);
        true
    }

    /// `r` inserted at `i`, in place, if it fits the widths (or `force`) and there is room.
    fn insert_in_place(&mut self, i: usize, r: &Raw, force: bool) -> bool {
        let (n, w) = (self.n(), self.w());
        if (!force && !w.fits(r)) || n + 1 > self.room() || n + 1 > BLOCK || i > n {
            return false;
        }
        let e = w.entry();
        let b = self.bytes_mut();
        b.copy_within(HDR + i * e..HDR + n * e, HDR + (i + 1) * e);
        write_raw(b, w, i, r);
        if let Some(x) = b.get_mut(0) {
            *x = (n + 1) as u8;
        }
        true
    }

    /// Entry `i` removed, in place (the bytes freed at the end are zeroed).
    fn remove_in_place(&mut self, i: usize) {
        let (n, w) = (self.n(), self.w());
        if i >= n {
            return;
        }
        let e = w.entry();
        let b = self.bytes_mut();
        b.copy_within(HDR + (i + 1) * e..HDR + n * e, HDR + i * e);
        if let Some(x) = b.get_mut(HDR + (n - 1) * e..HDR + n * e) {
            x.fill(0);
        }
        if let Some(x) = b.get_mut(0) {
            *x = (n - 1) as u8;
        }
    }
}

/// A resident run's explicit placement and right origin (side map `res`): two IDs, the tag in
/// the parent's agent's top byte (agents are below 2^53), 32 B. An absent ID is `(0, 0)`: agent 0 is
/// never an agent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Res {
    /// The parent's agent (low 56 bits) and the tag (top 8).
    agent_tag: u64,
    /// The parent's seq.
    seq: u64,
    ro: RawId,
}

const R_PLACED: u8 = 1;
const R_LEFT: u8 = 2;
const R_PARENT: u8 = 4;
const R_RO: u8 = 8;
const NONE: RawId = RawId::new(0, 0);
/// Where the tag sits in `Res::agent_tag`.
const TAG_SHIFT: u32 = 56;

impl Res {
    fn of(place: Option<Place>, ro: Option<RawId>) -> Res {
        let mut tag = 0u8;
        let mut parent = NONE;
        if let Some(p) = place {
            tag |= R_PLACED;
            if p.side == Side::Left {
                tag |= R_LEFT;
            }
            if let Some(x) = p.parent {
                tag |= R_PARENT;
                parent = x;
            }
        }
        let ro = match ro {
            Some(x) => {
                tag |= R_RO;
                x
            }
            None => NONE,
        };
        debug_assert!(
            parent.agent < 1 << TAG_SHIFT,
            "Res: agent {} reaches the tag byte",
            parent.agent
        );
        let agent_tag = parent.agent | (u64::from(tag) << TAG_SHIFT);
        Res {
            agent_tag,
            seq: parent.seq,
            ro,
        }
    }

    fn tag(&self) -> u8 {
        (self.agent_tag >> TAG_SHIFT) as u8
    }

    fn parent(&self) -> RawId {
        RawId::new(self.agent_tag & ((1 << TAG_SHIFT) - 1), self.seq)
    }

    fn place(&self) -> Option<Place> {
        let tag = self.tag();
        let parent = (tag & R_PARENT != 0).then(|| self.parent());
        let side = if tag & R_LEFT != 0 {
            Side::Left
        } else {
            Side::Right
        };
        (tag & R_PLACED != 0).then_some(Place { parent, side })
    }

    fn ro(&self) -> Option<RawId> {
        (self.tag() & R_RO != 0).then_some(self.ro)
    }
}

/// Planted bugs (set by the self-check only), each of which it must catch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IdxPlant {
    /// A value written in place without widening the block (truncated).
    NoWiden,
    /// A split's right block keeps its offsets from the left block's first seq.
    SplitNoRebase,
    /// A removed first entry's block keeps its key (the next entry's offset not rebased).
    RekeyNoRebase,
    /// A merge of a low block into its previous one keeps the moved entries' offsets.
    NoMergeRebase,
    /// A write changing what a later run inherits doesn't give that run an entry first.
    NoPin,
    /// A test-only bug: a removal never gives a
    /// block's room back (an index that never shrinks), caught by the slack bound's absolute arm.
    NeverShrinks,
    /// A test-only bug: a low block is never
    /// merged back, so under net removal the block count stays where splits left it; caught by the
    /// block-count bound's net-removal arm.
    NeverMerges,
}

/// The write paths a self-check reached, to show it reached them (test builds).
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cov {
    /// A full block split in two.
    pub splits: u64,
    /// A full block split by an insert at its end (it stays full).
    pub append_splits: u64,
    /// A low block merged with a neighbour.
    pub merges: u64,
    /// A block re-keyed because its first entry went.
    pub rekeys: u64,
    /// A block re-keyed because an entry went before it.
    pub prepends: u64,
    /// A block re-encoded wider.
    pub widens: u64,
    /// A block giving back room.
    pub shrinks: u64,
    /// A block copied by a write because a clone shared it.
    pub cow_copies: u64,
    /// A later run given its own entry, so a write doesn't change what it inherits.
    pub pins: u64,
}

/// The ID index (module docs).
#[derive(Clone, Debug, Default)]
pub(crate) struct IdIndex {
    blocks: ChunkMap<RawId, Block>,
    /// Entries held.
    n: usize,
    /// The blocks' own allocations.
    heap: usize,
    res: ChunkMap<RawId, Res>,
    prov: ChunkMap<RawId, RawId>,
}

/// An index of collapsed runs alone, built once (a checkpoint's load): the pieces pushed strictly
/// ascending by first ID, none overlapping, laid
/// out bottom up as [`IdIndex::repack`] leaves an index (every block full, [`BLOCK`] entries, an
/// agent's last fewer, in the narrowest widths, no spare room), each block closed as it fills and
/// put straight into the tree's bottom-up build ([`SortedBuilder`]), the provenance roots
/// likewise. No placement map: a collapsed run has none. O(n), holding one block's entries
/// besides the index itself.
#[derive(Debug, Default)]
pub(crate) struct CollapsedIndexBuilder {
    blocks: SortedBuilder<RawId, Block, ()>,
    prov: SortedBuilder<RawId, RawId, ()>,
    cur: Option<RawId>,
    buf: Vec<Raw>,
    n: usize,
    heap: usize,
}

impl CollapsedIndexBuilder {
    /// The next piece: its first ID (above every one pushed before), length, leaf number, flags
    /// (a collapsed run's) and provenance root.
    pub(crate) fn push(&mut self, id: RawId, len: u64, leaf: u64, col: u8, prov: Option<RawId>) {
        debug_assert!(col & COL != 0, "a collapsed run's entry");
        let mut f = u64::from(col) & F_COLS;
        if let Some(p) = prov {
            self.prov.push(id, p);
            f |= F_PROV;
        }
        let r = Raw {
            off: 0,
            lf: len.saturating_mul(FLAG_SCALE) | f,
            leaf,
        };
        match self.cur {
            Some(ck) if ck.agent == id.agent && self.buf.len() < BLOCK => self.buf.push(Raw {
                off: id.seq - ck.seq,
                ..r
            }),
            _ => {
                self.close();
                self.cur = Some(id);
                if self.buf.capacity() == 0 {
                    self.buf.reserve_exact(BLOCK);
                }
                self.buf.push(r);
            }
        }
        self.n += 1;
    }

    fn close(&mut self) {
        if let Some(k) = self.cur.take() {
            let b = Block::encode(&self.buf, Widths::MIN, 0);
            self.heap += b.heap();
            self.blocks.push(k, b);
        }
        self.buf.clear();
    }

    /// The index.
    pub(crate) fn finish(mut self) -> IdIndex {
        self.close();
        IdIndex {
            blocks: self.blocks.finish(),
            n: self.n,
            heap: self.heap,
            prov: self.prov.finish(),
            ..IdIndex::default()
        }
    }
}

/// One write's new blocks: key and entries.
type NewBlock = (RawId, Vec<Raw>);

impl IdIndex {
    #[inline(always)]
    fn planted(&self, _: IdxPlant) -> bool {
        false
    }

    #[inline(always)]
    fn note(&mut self, _: impl FnOnce(&mut Cov)) {}

    /// Entries (runs) held.
    pub(crate) fn len(&self) -> usize {
        self.n
    }

    pub(crate) fn heap_bytes(&self) -> usize {
        self.blocks.heap_bytes() + self.heap + self.res.heap_bytes() + self.prov.heap_bytes()
    }

    /// The heap by part: the block tree's nodes, the blocks, the side maps (`res`, `prov`); and
    /// the counts: blocks, `res` entries, `prov` entries.
    #[allow(dead_code)]
    pub(crate) fn heap_split(&self) -> [(usize, usize); 4] {
        [
            (self.blocks.heap_bytes(), self.blocks.len()),
            (self.heap, self.n),
            (self.res.heap_bytes(), self.res.len()),
            (self.prov.heap_bytes(), self.prov.len()),
        ]
    }

    /// The block holding `id`'s agent's entries at or before `id`.
    fn block_of(&self, id: RawId) -> Option<(RawId, &Block)> {
        let (k, b) = self.blocks.floor(&id)?;
        (k.agent == id.agent).then_some((k, b))
    }

    /// The run holding `id`: its first ID and entry without side maps.
    pub(crate) fn slim_of(&self, id: RawId) -> Option<(RawId, Slim)> {
        let (k, b) = self.block_of(id)?;
        let off = id.seq - k.seq;
        let r = b.get(b.floor(off)?);
        let s = slim(&r);
        (off - r.off < s.len).then_some((RawId::new(k.agent, k.seq + r.off), s))
    }

    /// The run holding `id`: its first ID and whole entry.
    pub(crate) fn ent_of(&self, id: RawId) -> Option<(RawId, Ent)> {
        let (k, s) = self.slim_of(id)?;
        Some((k, self.full(k, s)))
    }

    fn full(&self, k: RawId, s: Slim) -> Ent {
        let (place, ro) = if s.col & COL != 0 {
            (None, None)
        } else if s.res {
            let r = self.res.get(&k);
            (r.and_then(Res::place), r.and_then(Res::ro))
        } else {
            (None, self.inherited(k))
        };
        Ent {
            len: s.len,
            leaf: s.leaf,
            place,
            ro,
            prov: if s.prov {
                self.prov.get(&k).copied()
            } else {
                None
            },
            col: s.col,
        }
    }

    /// The right origin a run at `k` with no entry of its own would inherit: the agent's nearest
    /// entry before `k`'s.
    fn inherited(&self, k: RawId) -> Option<RawId> {
        let before = RawId::new(k.agent, k.seq.checked_sub(1)?);
        let (x, r) = self.res.floor(&before)?;
        if x.agent == k.agent {
            r.ro()
        } else {
            None
        }
    }

    /// The agent's first resident run after `x`: the rest of `x`'s block, then the next blocks.
    fn next_resident(&self, x: RawId) -> Option<(RawId, Slim)> {
        let after = RawId::new(x.agent, x.seq.checked_add(1)?);
        let from = |k: RawId, b: &Block, i: usize| -> Option<(RawId, Slim)> {
            (i..b.n())
                .map(|j| b.get(j))
                .find(|r| r.lf & u64::from(COL) == 0)
                .map(|r| (RawId::new(k.agent, k.seq + r.off), slim(&r)))
        };
        if let Some((k, b)) = self.block_of(after) {
            if let Some(hit) = from(k, b, b.find(after.seq - k.seq).unwrap_or_else(|i| i)) {
                return Some(hit);
            }
        }
        // the blocks after: an agent's last run ends here at once, on another agent's block
        for (k, b) in self.blocks.range_from(&after) {
            if k.agent != x.agent {
                return None;
            }
            if let Some(hit) = from(*k, b, 0) {
                return Some(hit);
            }
        }
        None
    }

    /// The first resident run after `x` of its agent, if it inherits, gets its own entry: what is
    /// written at `x` next would change what it inherits (and what later runs inherit from it).
    fn pin_next(&mut self, x: RawId) {
        if self.planted(IdxPlant::NoPin) {
            return;
        }
        let Some((y, s)) = self.next_resident(x) else {
            return;
        };
        if s.res {
            return;
        }
        let ro = self.inherited(y);
        self.res.insert(y, Res::of(None, ro));
        if let Some((bk, b)) = self.block_of(y) {
            if let Ok(i) = b.find(y.seq - bk.seq) {
                let r = b.get(i);
                self.write_at(
                    bk,
                    i,
                    Raw {
                        lf: r.lf | F_RES,
                        ..r
                    },
                );
            }
        }
        self.note(|c| c.pins += 1);
    }

    /// The entry of the run whose first ID is `first`, without side maps.
    pub(crate) fn get_slim(&self, first: RawId) -> Option<Slim> {
        self.slim_of(first)
            .filter(|(k, _)| *k == first)
            .map(|(_, s)| s)
    }

    /// The entry of the run whose first ID is `first`.
    pub(crate) fn get(&self, first: RawId) -> Option<Ent> {
        self.get_slim(first).map(|s| self.full(first, s))
    }

    /// Whether a run starts at `first`.
    pub(crate) fn contains_key(&self, first: RawId) -> bool {
        self.get_slim(first).is_some()
    }

    /// The side maps of the run at `first` rewritten for `e`; the flags saying what is there.
    fn put_side(&mut self, first: RawId, e: &Ent) -> u64 {
        let mut f = u64::from(e.col) & F_COLS;
        let inherits = self.inherited(first);
        let had = self.res.get(&first).copied();
        // what later runs see from here: the entry's right origin, or what this run inherits
        let seen = |r: Option<&Res>| r.map_or(inherits, |x| x.ro());
        let want = (e.col & COL == 0 && (e.place.is_some() || e.ro != inherits))
            .then(|| Res::of(e.place, e.ro));
        if seen(want.as_ref()) != seen(had.as_ref()) {
            self.pin_next(first);
        }
        match want {
            Some(r) => {
                if had != Some(r) {
                    self.res.insert(first, r);
                }
                f |= F_RES;
            }
            None => {
                if had.is_some() {
                    self.res.remove(&first);
                }
            }
        }
        match e.prov {
            Some(p) => {
                if self.prov.get(&first) != Some(&p) {
                    self.prov.insert(first, p);
                }
                f |= F_PROV;
            }
            None => {
                self.prov.remove(&first);
            }
        }
        f
    }

    /// Replace block `old` (if any) by `new` (each a key and its entries, offsets from it).
    fn replace(&mut self, old: Option<RawId>, new: Vec<NewBlock>, spare: usize) {
        if let Some(k) = old {
            if let Some(b) = self.blocks.remove(&k) {
                self.heap -= b.heap();
            }
        }
        for (k, es) in new {
            if es.is_empty() {
                continue;
            }
            let b = Block::encode(&es, Widths::MIN, spare);
            self.heap += b.heap();
            self.blocks.insert(k, b);
        }
    }

    /// Entry `i` of block `bk` written as `r`: in place when it fits, else the block widened.
    fn write_at(&mut self, bk: RawId, i: usize, r: Raw) {
        let force = self.planted(IdxPlant::NoWiden);
        let Some((_, b)) = self.blocks.floor_mut(&bk) else {
            return;
        };
        let shared = Arc::strong_count(&b.0) > 1;
        if b.set_in_place(i, &r, force) {
            if shared {
                self.note(|c| c.cow_copies += 1);
            }
            return;
        }
        let before = b.heap();
        let w = b.w();
        let mut es = b.decode();
        if let Some(x) = es.get_mut(i) {
            *x = r;
        }
        *b = Block::encode(&es, w, SPARE);
        self.heap = self.heap + b.heap() - before;
        self.note(|c| c.widens += 1);
    }

    /// `r` inserted at `i` of block `bk` (offset already from `bk`); a full block splits.
    fn insert_at(&mut self, bk: RawId, i: usize, r: Raw) {
        let force = self.planted(IdxPlant::NoWiden);
        let no_rebase = self.planted(IdxPlant::SplitNoRebase);
        let Some((_, b)) = self.blocks.floor_mut(&bk) else {
            return;
        };
        if b.insert_in_place(i, &r, force) {
            return;
        }
        // no room, the value fits: its bytes copied into a bigger block, nothing decoded
        if b.n() < BLOCK && (force || b.w().fits(&r)) && i <= b.n() {
            let before = b.heap();
            *b = b.grown(i, &r);
            self.heap = self.heap + b.heap() - before;
            return;
        }
        let w = b.w();
        let mut es = b.decode();
        es.insert(i.min(es.len()), r);
        if es.len() <= BLOCK {
            let before = b.heap();
            let wider = !w.fits(&r);
            *b = Block::encode(&es, w, SPARE);
            self.heap = self.heap + b.heap() - before;
            if wider {
                self.note(|c| c.widens += 1);
            }
            return;
        }
        // full: split; an insert at the end keeps the left block full (an agent typing on)
        let append = i + 1 == es.len();
        self.note(|c| {
            if append {
                c.append_splits += 1
            } else {
                c.splits += 1
            }
        });
        let cut = if append { BLOCK } else { es.len() / 2 };
        let right = es.split_off(cut);
        let base = right.first().map_or(0, |x| x.off);
        let right: Vec<Raw> = right
            .into_iter()
            .map(|x| Raw {
                off: if no_rebase { x.off } else { x.off - base },
                ..x
            })
            .collect();
        self.replace(
            Some(bk),
            vec![(bk, es), (RawId::new(bk.agent, bk.seq + base), right)],
            SPARE,
        );
    }

    /// A new explicit run (the rope's first piece of a segment): its entry written with no
    /// lookup, and what it would change for a later run settled only if there is one.
    pub(crate) fn insert_placed(&mut self, first: RawId, e: Ent) {
        if self.next_resident(first).is_some_and(|(_, s)| !s.res) && self.inherited(first) != e.ro {
            self.pin_next(first);
        }
        self.res.insert(first, Res::of(e.place, e.ro));
        let mut side = F_RES | (u64::from(e.col) & F_COLS);
        if let Some(p) = e.prov {
            self.prov.insert(first, p);
            side |= F_PROV;
        }
        self.insert_core(
            first,
            Raw {
                off: 0,
                lf: e.len.saturating_mul(FLAG_SCALE) | side,
                leaf: e.leaf,
            },
        );
    }

    /// The new entry `r` (its offset to be set) in its block: the block at or before `first`, else
    /// the agent's next block, re-keyed, when it has room, else a block of its own.
    fn insert_core(&mut self, first: RawId, r: Raw) {
        self.n += 1;
        if let Some((bk, b)) = self.block_of(first) {
            let off = first.seq - bk.seq;
            if let Err(i) = b.find(off) {
                self.insert_at(bk, i, Raw { off, ..r });
            }
            return;
        }
        let next = self
            .blocks
            .range_from(&first)
            .next()
            .map(|(k, b)| (*k, b.clone()));
        if let Some((nk, nb)) = next {
            if nk.agent == first.agent && nb.n() < BLOCK {
                let d = nk.seq - first.seq;
                let mut es = vec![Raw { off: 0, ..r }];
                es.extend(nb.decode().into_iter().map(|x| Raw {
                    off: x.off + d,
                    ..x
                }));
                self.replace(Some(nk), vec![(first, es)], SPARE);
                self.note(|c| c.prepends += 1);
                return;
            }
        }
        self.replace(None, vec![(first, vec![Raw { off: 0, ..r }])], SPARE);
    }

    /// A split's second piece: a new run continuing the run before it (no placement, its right
    /// origin inherited), with no lookup in the placement map.
    pub(crate) fn insert_piece(
        &mut self,
        first: RawId,
        len: u64,
        leaf: u64,
        prov: Option<RawId>,
        col: u8,
    ) {
        let mut side = u64::from(col) & F_COLS;
        if let Some(p) = prov {
            self.prov.insert(first, p);
            side |= F_PROV;
        }
        self.insert_core(
            first,
            Raw {
                off: 0,
                lf: len.saturating_mul(FLAG_SCALE) | side,
                leaf,
            },
        );
    }

    /// Remove the entry of the run whose first ID is `first`; returns it.
    pub(crate) fn remove(&mut self, first: RawId) -> Option<Ent> {
        let s = self.get_slim(first)?;
        let e = self.full(first, s);
        if s.res {
            if self.inherited(first) != e.ro {
                self.pin_next(first);
            }
            self.res.remove(&first);
        }
        let (bk, i, n, all) = {
            let (bk, b) = self.block_of(first)?;
            let i = b.find(first.seq - bk.seq).ok()?;
            // a first entry going re-keys the block: its entries, read before any write
            let all = if i == 0 && b.n() > 1 {
                b.decode()
            } else {
                Vec::new()
            };
            (bk, i, b.n(), all)
        };
        if s.prov {
            self.prov.remove(&first);
        }
        self.n -= 1;
        if n <= 1 {
            self.replace(Some(bk), Vec::new(), 0);
            return Some(e);
        }
        let key = if i == 0 {
            // the block's key goes: re-keyed to its next entry
            let mut es = all;
            es.remove(0);
            let base = es.first().map_or(0, |x| x.off);
            if !self.planted(IdxPlant::RekeyNoRebase) {
                for x in &mut es {
                    x.off -= base;
                }
            }
            let nk = RawId::new(bk.agent, bk.seq + base);
            self.replace(Some(bk), vec![(nk, es)], SPARE);
            self.note(|c| c.rekeys += 1);
            nk
        } else {
            let never_shrinks = self.planted(IdxPlant::NeverShrinks);
            let (_, b) = self.blocks.floor_mut(&bk)?;
            b.remove_in_place(i);
            // a block holding far less than its room gives it back
            if b.room() > b.n() + 2 * SPARE && !never_shrinks {
                let before = b.heap();
                let es = b.decode();
                *b = Block::encode(&es, Widths::MIN, SPARE);
                self.heap = self.heap + b.heap() - before;
                self.note(|c| c.shrinks += 1);
            }
            bk
        };
        self.merge_low(key);
        Some(e)
    }

    /// Block `k`, if at or below [`LOW`] entries, merged with its previous block of the same
    /// agent, or else its next one, when the two fit in one.
    fn merge_low(&mut self, k: RawId) {
        if self.planted(IdxPlant::NeverMerges) {
            return;
        }
        let Some(b) = self.blocks.get(&k).cloned() else {
            return;
        };
        if b.n() > LOW {
            return;
        }
        let prev = k
            .seq
            .checked_sub(1)
            .and_then(|s| self.block_of(RawId::new(k.agent, s)))
            .map(|(pk, pb)| (pk, pb.clone()));
        if let Some((pk, pb)) = prev {
            if pb.n() + b.n() <= BLOCK {
                let d = if self.planted(IdxPlant::NoMergeRebase) {
                    0
                } else {
                    k.seq - pk.seq
                };
                let mut es = pb.decode();
                es.extend(b.decode().into_iter().map(|x| Raw {
                    off: x.off + d,
                    ..x
                }));
                self.replace(Some(k), Vec::new(), 0);
                self.replace(Some(pk), vec![(pk, es)], SPARE);
                self.note(|c| c.merges += 1);
                return;
            }
        }
        let next = self
            .blocks
            .range_from(&k)
            .nth(1)
            .map(|(nk, nb)| (*nk, nb.clone()));
        if let Some((nk, nb)) = next {
            if nk.agent == k.agent && nb.n() + b.n() <= BLOCK {
                let d = nk.seq - k.seq;
                let mut es = b.decode();
                es.extend(nb.decode().into_iter().map(|x| Raw {
                    off: x.off + d,
                    ..x
                }));
                self.replace(Some(nk), Vec::new(), 0);
                self.replace(Some(k), vec![(k, es)], SPARE);
                self.note(|c| c.merges += 1);
            }
        }
    }

    /// Apply `f` to the entry of the run whose first ID is `first`; `None` if there is none.
    pub(crate) fn update<T>(&mut self, first: RawId, f: impl FnOnce(&mut Ent) -> T) -> Option<T> {
        let s0 = self.get_slim(first)?;
        let old = self.full(first, s0);
        let mut e = old;
        let out = f(&mut e);
        // a change of placement, right origin, provenance or collapse: the side maps follow
        let side = if (e.place, e.ro, e.prov, e.col & COL)
            != (old.place, old.ro, old.prov, old.col & COL)
        {
            self.put_side(first, &e) & (F_RES | F_PROV)
        } else if s0.res {
            F_RES | if s0.prov { F_PROV } else { 0 }
        } else if s0.prov {
            F_PROV
        } else {
            0
        };
        // (a pin may have rewritten this very block: found after the side maps)
        let (bk, b) = self.block_of(first)?;
        let i = b.find(first.seq - bk.seq).ok()?;
        let r0 = b.get(i);
        let r = Raw {
            off: r0.off,
            lf: e.len.saturating_mul(FLAG_SCALE) | (u64::from(e.col) & F_COLS) | side,
            leaf: e.leaf,
        };
        if r != r0 {
            self.write_at(bk, i, r);
        }
        Some(out)
    }

    /// The run's length and collapsed flags set, its side maps untouched: a split's first piece
    /// and a merge (one walk down when the values fit its block).
    pub(crate) fn set_len_col(&mut self, first: RawId, len: u64, col: u8) -> Option<()> {
        let force = self.planted(IdxPlant::NoWiden);
        let (bk, b) = self.blocks.floor_mut(&first)?;
        if bk.agent != first.agent {
            return None;
        }
        let i = b.find(first.seq - bk.seq).ok()?;
        let r0 = b.get(i);
        let r = Raw {
            lf: len.saturating_mul(FLAG_SCALE)
                | (u64::from(col) & F_COLS)
                | (r0.lf & (F_RES | F_PROV)),
            ..r0
        };
        if r != r0 && !b.set_in_place(i, &r, force) {
            self.write_at(bk, i, r);
        }
        Some(())
    }

    /// The runs holding a provenance root (the side map's entries), O(1).
    pub(crate) fn prov_len(&self) -> usize {
        self.prov.len()
    }

    /// The provenance root of the run whose first ID is `first` (no placement read).
    pub(crate) fn prov_first(&self, first: RawId) -> Option<Option<RawId>> {
        let s = self.get_slim(first)?;
        Some(if s.prov {
            self.prov.get(&first).copied()
        } else {
            None
        })
    }

    /// The leaf number of the run whose first ID is `first` set to `leaf` (a leaf split).
    pub(crate) fn set_leaf(&mut self, first: RawId, leaf: u64) -> Option<()> {
        let (bk, b) = self.block_of(first)?;
        let i = b.find(first.seq - bk.seq).ok()?;
        let r0 = b.get(i);
        if r0.leaf != leaf {
            self.write_at(bk, i, Raw { leaf, ..r0 });
        }
        Some(())
    }

    /// The entries from the first at or after `id` on, in key order, without side maps.
    pub(crate) fn range_from(&self, id: RawId) -> impl Iterator<Item = (RawId, Slim)> + '_ {
        let start = self.blocks.floor(&id).map_or(id, |(k, _)| k);
        self.blocks
            .range_from(&start)
            .flat_map(|(k, b)| {
                let k = *k;
                (0..b.n()).map(move |i| {
                    let r = b.get(i);
                    (RawId::new(k.agent, k.seq + r.off), slim(&r))
                })
            })
            .skip_while(move |(k, _)| *k < id)
    }

    /// Rebuild every block full ([`BLOCK`] entries, the last of each agent's fewer), in the
    /// narrowest widths, with no spare room: after a load, which inserts in list order. O(n).
    pub(crate) fn repack(&mut self) {
        let mut out: Vec<NewBlock> = Vec::new();
        let mut cur: Option<NewBlock> = None;
        for (k, b) in self.blocks.iter() {
            for i in 0..b.n() {
                let r = b.get(i);
                let id = RawId::new(k.agent, k.seq + r.off);
                match &mut cur {
                    Some((ck, es)) if ck.agent == id.agent && es.len() < BLOCK => es.push(Raw {
                        off: id.seq - ck.seq,
                        ..r
                    }),
                    _ => {
                        out.extend(cur.take());
                        cur = Some((id, vec![Raw { off: 0, ..r }]));
                    }
                }
            }
        }
        out.extend(cur);
        self.blocks = ChunkMap::new();
        self.heap = 0;
        self.replace(None, out, 0);
    }
}

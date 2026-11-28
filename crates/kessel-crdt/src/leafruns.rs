//! `[agents: na × 8 B][entries: n × W]`. An entry is fixed width **per leaf**:
//! - the run's agent as an index into the leaf's table (no bytes when the leaf has one agent);
//! - its first seq as an offset from the leaf's least seq;
//! - `len << 2 | col << 1 | vis`;
//! - its live bytes, in no bytes at all while every run in the leaf has as many bytes as a live
//!   run has scalars and none as a hidden one (ASCII).
//!
//! Each field takes the bytes the leaf's largest value needs, so a run is read in O(1), the run
//! holding an ID found by scanning one column, and a write is in place. **A value that doesn't
//! fit rewrites the leaf**. Widths
//! only grow within a leaf and a split gives both halves their narrowest, so each leaf rewrites
//! at most a few times between splits. A new agent shifts the entries.
//!
//! The collapsed-run count is kept here, so every path changing the runs keeps it exact.

use crate::graph::RawId;
use crate::idx::{need, rd, wr};
use crate::rope::Run;

/// The bytes of one agent in the table.
const AGENT: usize = 8;
/// Entries of room added when the vector must grow (at least: an eighth of what it holds, for a
/// paste, which fills one leaf before splitting it): small, as a live document's leaves stay here.
const GROW: usize = 4;

/// Field widths in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct W {
    a: u8,
    o: u8,
    l: u8,
    y: u8,
}

impl Default for W {
    fn default() -> W {
        W {
            a: 0,
            o: 1,
            l: 1,
            y: 0,
        }
    }
}

impl W {
    fn entry(self) -> usize {
        usize::from(self.a) + usize::from(self.o) + usize::from(self.l) + usize::from(self.y)
    }
}

/// `len << 2 | col << 1 | vis`.
fn lf(r: &Run) -> u64 {
    r.len.saturating_mul(4) | (u64::from(r.col) << 1) | u64::from(r.vis)
}

/// Whether `r`'s bytes follow from its length and liveness.
fn plain_bytes(r: &Run) -> bool {
    r.bytes == if r.vis { r.len } else { 0 }
}

/// The runs of one leaf (module docs).
#[derive(Clone, Debug, Default)]
pub(crate) struct Runs {
    b: Vec<u8>,
    /// The seq the offsets are from: at most every run's.
    base: u64,
    n: u32,
    na: u32,
    ncol: u32,
    w: W,
}

impl Runs {
    /// Runs held.
    pub(crate) fn len(&self) -> usize {
        self.n as usize
    }

    /// Collapsed runs held.
    pub(crate) fn ncol(&self) -> u64 {
        u64::from(self.ncol)
    }

    /// Its heap: the vector's capacity.
    pub(crate) fn heap(&self) -> usize {
        self.b.capacity()
    }

    /// The vector's bytes in use (what a copy of the leaf copies).
    #[allow(dead_code)]
    pub(crate) fn bytes_used(&self) -> usize {
        self.b.len()
    }

    /// Give back the room.
    pub(crate) fn shrink_to_fit(&mut self) {
        self.b.shrink_to_fit();
    }

    fn start(&self) -> usize {
        self.na as usize * AGENT
    }

    fn agent(&self, ai: u64) -> u64 {
        rd(&self.b, ai as usize * AGENT, AGENT)
    }

    /// The agent's index in the table.
    fn agent_index(&self, agent: u64) -> Option<u64> {
        // the table's bytes as 8-byte chunks: scanned on every write and most lookups, 64 agents
        // in a leaf on a many-agent document
        let t = self.b.get(..self.start())?;
        let want = agent.to_le_bytes();
        t.as_chunks::<AGENT>()
            .0
            .iter()
            .position(|c| *c == want)
            .map(|i| i as u64)
    }

    /// Run `i`.
    pub(crate) fn get(&self, i: usize) -> Option<Run> {
        if i >= self.n as usize {
            return None;
        }
        let w = self.w;
        let mut at = self.start() + i * w.entry();
        let ai = rd(&self.b, at, usize::from(w.a));
        at += usize::from(w.a);
        let off = rd(&self.b, at, usize::from(w.o));
        at += usize::from(w.o);
        let f = rd(&self.b, at, usize::from(w.l));
        at += usize::from(w.l);
        let len = f / 4;
        let vis = f & 1 != 0;
        let bytes = if w.y == 0 {
            if vis {
                len
            } else {
                0
            }
        } else {
            rd(&self.b, at, usize::from(w.y))
        };
        Some(Run {
            id: RawId::new(self.agent(ai), self.base + off),
            len,
            bytes,
            vis,
            col: f & 2 != 0,
        })
    }

    /// The runs in order.
    pub(crate) fn iter(&self) -> impl DoubleEndedIterator<Item = Run> + '_ {
        (0..self.n as usize).filter_map(|i| self.get(i))
    }

    /// The first run's first ID.
    pub(crate) fn first_id(&self) -> Option<RawId> {
        self.get(0).map(|r| r.id)
    }

    /// The index of the run whose first ID is `id`: a scan of the offset column.
    pub(crate) fn position(&self, id: RawId) -> Option<usize> {
        let off = id.seq.checked_sub(self.base)?;
        let w = self.w;
        if need(off) > usize::from(w.o) {
            return None;
        }
        let ai = if self.na == 1 {
            (self.agent(0) == id.agent).then_some(0)
        } else {
            self.agent_index(id.agent)
        }?;
        let (stride, col) = (w.entry(), self.start() + usize::from(w.a));
        let t = off.to_le_bytes();
        let hit = |i: usize| rd(&self.b, self.start() + i * stride, usize::from(w.a)) == ai;
        let n = self.n as usize;
        match w.o {
            1 => scan::<1>(&self.b, col, stride, n, &t, hit),
            2 => scan::<2>(&self.b, col, stride, n, &t, hit),
            4 => scan::<4>(&self.b, col, stride, n, &t, hit),
            _ => scan::<8>(&self.b, col, stride, n, &t, hit),
        }
    }

    /// The live bytes of the first `ri` runs.
    pub(crate) fn bytes_before(&self, ri: usize) -> usize {
        let w = self.w;
        let n = ri.min(self.n as usize);
        let stride = w.entry();
        let mut sum = 0u64;
        if w.y == 0 {
            let mut at = self.start() + usize::from(w.a) + usize::from(w.o);
            for _ in 0..n {
                let f = rd(&self.b, at, usize::from(w.l));
                if f & 1 != 0 {
                    sum += f / 4;
                }
                at += stride;
            }
        } else {
            let mut at = self.start() + usize::from(w.a) + usize::from(w.o) + usize::from(w.l);
            for _ in 0..n {
                sum += rd(&self.b, at, usize::from(w.y));
                at += stride;
            }
        }
        sum as usize
    }

    /// Whether `r` fits run `i`'s fields as they are: its agent's index, or `None`.
    fn fits(&self, r: &Run, new_agent_ok: bool) -> Option<u64> {
        let w = self.w;
        let ai = match self.agent_index(r.id.agent) {
            Some(i) => i,
            None if new_agent_ok && need_a(u64::from(self.na)) <= w.a => u64::from(self.na),
            None => return None,
        };
        self.fields_fit(r).then_some(ai)
    }

    /// Whether `r`'s offset, length and bytes fit the fields as they are.
    fn fields_fit(&self, r: &Run) -> bool {
        let w = self.w;
        let Some(off) = r.id.seq.checked_sub(self.base) else {
            return false;
        };
        let y_ok = if w.y == 0 {
            plain_bytes(r)
        } else {
            need(r.bytes) <= usize::from(w.y)
        };
        need(off) <= usize::from(w.o) && need(lf(r)) <= usize::from(w.l) && y_ok
    }

    fn write_entry(&mut self, i: usize, ai: u64, r: &Run) {
        let w = self.w;
        let mut at = self.start() + i * w.entry();
        let off = r.id.seq - self.base;
        wr(&mut self.b, at, usize::from(w.a), ai);
        at += usize::from(w.a);
        wr(&mut self.b, at, usize::from(w.o), off);
        at += usize::from(w.o);
        wr(&mut self.b, at, usize::from(w.l), lf(r));
        at += usize::from(w.l);
        wr(&mut self.b, at, usize::from(w.y), r.bytes);
    }

    /// Run `i` written as `r`. The same agent keeps its index, with no scan of the table.
    pub(crate) fn set(&mut self, i: usize, r: Run) {
        let Some(old) = self.get(i) else { return };
        let same = (r.id.agent == old.id.agent).then(|| {
            rd(
                &self.b,
                self.start() + i * self.w.entry(),
                usize::from(self.w.a),
            )
        });
        let fit = match same {
            Some(ai) => self.fields_fit(&r).then_some(ai),
            None => self.fits(&r, false),
        };
        match fit {
            Some(ai) => self.write_entry(i, ai, &r),
            None => {
                let mut all: Vec<Run> = self.iter().collect();
                if let Some(x) = all.get_mut(i) {
                    *x = r;
                }
                self.rewrite(&all);
                return;
            }
        }
        self.ncol = self.ncol + u32::from(r.col) - u32::from(old.col);
    }

    /// `r` inserted at `i` (at most the count).
    pub(crate) fn insert(&mut self, i: usize, r: Run) {
        let n = self.n as usize;
        let i = i.min(n);
        if n == 0 {
            self.rewrite(std::slice::from_ref(&r));
            return;
        }
        let Some(ai) = self.fits(&r, true) else {
            let mut all: Vec<Run> = self.iter().collect();
            all.insert(i, r);
            self.rewrite(&all);
            return;
        };
        let e = self.w.entry();
        let add_agent = ai == u64::from(self.na);
        if self.b.len() + e + if add_agent { AGENT } else { 0 } > self.b.capacity() {
            self.b
                .reserve_exact((n / 8).max(GROW) * e + if add_agent { AGENT } else { 0 });
        }
        if add_agent {
            count!(CountLeafAgentAdd, 1);
            let s = self.start();
            self.b.extend_from_slice(&[0u8; AGENT]);
            let end = self.b.len() - AGENT;
            self.b.copy_within(s..end, s + AGENT);
            wr(&mut self.b, s, AGENT, r.id.agent);
            self.na += 1;
        }
        let at = self.start() + i * e;
        let end = self.b.len();
        self.b.resize(end + e, 0);
        self.b.copy_within(at..end, at + e);
        self.write_entry(i, ai, &r);
        self.n += 1;
        self.ncol += u32::from(r.col);
    }

    /// Run `i` removed (the table and the base stay until the next rewrite).
    pub(crate) fn remove(&mut self, i: usize) {
        let Some(old) = self.get(i) else { return };
        let e = self.w.entry();
        let at = self.start() + i * e;
        let end = self.b.len();
        self.b.copy_within(at + e..end, at);
        self.b.truncate(end - e);
        self.n -= 1;
        self.ncol -= u32::from(old.col);
    }

    /// The runs from `i` on, moved out; both parts take their narrowest fields, exact.
    pub(crate) fn split_off(&mut self, i: usize) -> Runs {
        let all: Vec<Run> = self.iter().collect();
        let i = i.min(all.len());
        let (l, r) = all.split_at(i);
        *self = Runs::of(l, W::default(), 0);
        Runs::of(r, W::default(), 0)
    }

    /// Exact, in the narrowest fields (a load's packed leaves).
    pub(crate) fn from_runs(rs: &[Run]) -> Runs {
        Runs::of(rs, W::default(), 0)
    }

    /// [`Runs::from_runs`] with the agent table built in `agents`, a scratch the caller keeps
    /// between leaves (a load's bulk build: no temporary allocation per leaf).
    /// The same bytes.
    pub(crate) fn from_runs_in(rs: &[Run], agents: &mut Vec<u64>) -> Runs {
        Runs::of_in(rs, W::default(), 0, agents)
    }

    /// A value didn't fit: every entry written again, its fields no narrower than they were.
    fn rewrite(&mut self, rs: &[Run]) {
        count!(CountLeafRewrite, 1);
        count!(CountLeafRewriteBytes, self.b.len() as u64);
        *self = Runs::of(rs, self.w, GROW);
    }

    fn of(rs: &[Run], at_least: W, spare: usize) -> Runs {
        Runs::of_in(rs, at_least, spare, &mut Vec::new())
    }

    /// [`Runs::of`], its agent table (in first-seen order) built in `agents`.
    fn of_in(rs: &[Run], at_least: W, spare: usize, agents: &mut Vec<u64>) -> Runs {
        agents.clear();
        for r in rs {
            if !agents.contains(&r.id.agent) {
                agents.push(r.id.agent);
            }
        }
        let base = rs.iter().map(|r| r.id.seq).min().unwrap_or(0);
        let mut w = W {
            a: at_least
                .a
                .max(need_a(agents.len().saturating_sub(1) as u64)),
            o: at_least.o,
            l: at_least.l,
            y: at_least.y,
        };
        for r in rs {
            w.o = w.o.max(need(r.id.seq - base) as u8);
            w.l = w.l.max(need(lf(r)) as u8);
        }
        // once any run needs the column, every run's bytes are in it (a long ASCII run beside a
        // non-ASCII one too: the self-check's seed 7 found it truncated)
        if w.y > 0 || rs.iter().any(|r| !plain_bytes(r)) {
            let y = rs.iter().map(|r| need(r.bytes)).max().unwrap_or(1) as u8;
            w.y = w.y.max(y);
        }
        let mut out = Runs {
            b: Vec::new(),
            base,
            n: rs.len() as u32,
            na: agents.len() as u32,
            ncol: rs.iter().filter(|r| r.col).count() as u32,
            w,
        };
        let len = agents.len() * AGENT + rs.len() * w.entry();
        out.b.reserve_exact(len + spare * w.entry());
        out.b.resize(len, 0);
        for (i, a) in agents.iter().enumerate() {
            wr(&mut out.b, i * AGENT, AGENT, *a);
        }
        for (i, r) in rs.iter().enumerate() {
            let ai = agents.iter().position(|a| *a == r.id.agent).unwrap_or(0);
            out.write_entry(i, ai as u64, r);
        }
        out
    }
}

/// The agent-index width holding `i` (none for a one-agent table).
fn need_a(i: u64) -> u8 {
    if i == 0 {
        0
    } else {
        need(i) as u8
    }
}

/// The first of `n` entries (`stride` apart from `at`) whose `N`-byte field is `t`'s low bytes and
/// that `hit` accepts.
#[inline]
fn scan<const N: usize>(
    b: &[u8],
    mut at: usize,
    stride: usize,
    n: usize,
    t: &[u8; 8],
    hit: impl Fn(usize) -> bool,
) -> Option<usize> {
    let want = t.first_chunk::<N>()?;
    for i in 0..n {
        if b.get(at..)?.first_chunk::<N>()? == want && hit(i) {
            return Some(i);
        }
        at += stride;
    }
    None
}

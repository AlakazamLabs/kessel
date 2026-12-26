//! The easy path: one text document with one writer, saved as a list of records.
//!
//! Feature `opt-easy` (off by default): without it this module isn't built and the crate doesn't
//! depend on `getrandom`. It is a supported feature, not an unstable one: the same 0.0.x rules
//! apply as to the default build (any break is listed in the CHANGELOG with how to migrate), and
//! the file format of [`write_records`] stays readable by later versions. docs.rs builds it.
//!
//! **What each cut gives up.** The document keeps its records short by cutting them: when enough
//! records have built up since the last cut, the next save starts a new generation whose first
//! records hold the document as it is now, not the edits that made it. The text, blame (who wrote
//! each live part of the text) and every later edit are as they would be without the cut. The
//! history from before the last cut is gone: through the full API ([`TextDoc::into_parts`]), the
//! text at an older version, a change from before the cut, what changed since a point before it, an
//! update since a version before it, and whether one event before it came before another are each
//! refused with `MPCE-E262 history_compacted`, never answered wrongly. With compaction on, a read
//! that reaches back to a point after the last cut may be refused the same way. The old
//! generation's records can't be read with the new one: [`TextDoc::open_single_writer`] refuses
//! records of two generations mixed (`MPCE-E563 load_check`), which is why [`Save::Replace`] is
//! written as a new file.
#![cfg_attr(
    feature = "unstable-history-archive",
    doc = "",
    doc = "**A store that keeps a history archive** (feature `unstable-history-archive`; another host",
    doc = "started it) is never cut here, because this layer has no way to hand out the records a cut",
    doc = "drops: no save starts a new generation, and the store, with the memory it takes and the time",
    doc = "an open takes, grows with every change. No limit on its length stops it, until a host cuts it",
    doc = "through the full API ([`TextDoc::into_parts`]) with its archive at hand.",
    doc = "[`TextDoc::cut_held_for_archive`] says when a cut is due and held back."
)]
//! **No keys, no document.** A saved document can't be reopened without its [`Keys`], and
//! nothing recovers it. The keys protect integrity (a store's records can't be changed or
//! reordered unnoticed), not secrecy: the records are not encrypted.
//!
//! **One live copy per document.** A copy of a saved store that is edited is a fork, not a
//! replica: two copies edited in two places are one author saying two different things, and
//! must never be merged.
//!
//! **A second writer.** The easy layer refuses the second writers it can see, each with its code
//! and next step. Keys and records that don't belong together (another document's keys or records)
//! are `MPCE-E571 store_keys_wrong` at [`TextDoc::open_single_writer`]: check the host's keys, and
//! never create new ones for an existing store. The document doesn't merge or receive another
//! replica's changes while it has one writer: the default build has no sync calls, and with feature
//! `unstable-multi-writer` every sync call through the full API is `MPCE-E1008
//! single_replica_mode`, nothing changed. Once this layer has cut the store, it stays
//! single-writer: leaving the mode (`leave_single_replica`, feature `unstable-multi-writer`) is
//! `MPCE-E1040 single_replica_store`, nothing changed; before the first cut, leave the mode first.
//! What it can't see is a copy: a saved store that is copied, or restored from a backup, and then
//! edited in two places is two histories under one agent, and nothing local can tell. Never merge
//! two copies: that is the only guard.
//!
//! **One set of keys per document; never reuse keys.** The document's agent id is derived from its
//! keys, so the same keys always write as the same agent: two documents made with one set of keys
//! are that one agent saying two things. [`TextDoc::single_writer`] makes new keys for every
//! document.
//!
//! Every method is one call sequence of the full API ([`crate::api::Engine`] on
//! [`crate::engine::Doc`]), with no rules of its own beyond building the edit: offsets are UTF-8
//! bytes and hunks are the full API's ([`Hunk`]); every refusal is the full API's [`Refusal`],
//! with its code and next step. The document runs in single-replica mode, and it cuts its own
//! store (fork, cut, adopt) once the records since the last cut reach the cadence `T = min(200,
//! max(100, n/30))`, `n` the document's element ops. The cut runs only inside a save
//! ([`TextDoc::save`] or [`TextDoc::save_at`]), never inside an edit: the save that finds a cut
//! due takes the whole cut, in time proportional to the document's size, and hands the host the
//! new generation as a [`Save::Replace`] that carries the cut's switch. The host writes it, makes
//! it durable, and only then releases the switch with [`TextDoc::generation_switched`]; between
//! that save and the release, a change can't be stored (`MPCE-E584 purge_switch_pending`, nothing
//! taken). A host that writes each save before its next edit never meets that refusal.
//!
//! **Memory between saves.** Opt-easy holds every change since the last save in memory, so its
//! memory grows with the number of edits since the last save. Between saves it can use much more
//! memory than the default path, which compacts as it goes. When you save, the library frees that
//! memory; the process hands it back to the OS when the allocator releases it.
//!
//! The records live in memory and are lost at drop unless the host writes them somewhere:
//! [`TextDoc::save`] says what to write, and [`write_records`] / [`read_records`] are a file format
//! for them.
//!
//! **Pacing.** How many calls one stored change holds is the host's one setting, [`Pacing`], set
//! with [`TextDoc::set_pacing`] at any time and not saved with the document. Under
//! [`Pacing::PerKeystroke`] every insert, delete and edit is stored as its own change at once.
//! Under batched pacing (the default) a call changes the text at once ([`TextDoc::text`] shows it)
//! and waits in memory with the calls before it as ONE pending change, stored at the next store
//! point: [`TextDoc::save`] or [`TextDoc::save_at`] (the host's write slot is free),
//! [`TextDoc::end_action`] (the host's action ends, for text the end of a typing burst), a call
//! that would take the pending change past its bound ([`TextDoc::set_pending_bound`]), a pacing
//! change, and [`TextDoc::into_parts`]. The layer never ends an action by itself. Text the calls
//! didn't touch is never deleted and re-inserted, so it keeps its ids and its blame; text typed
//! and erased between two store points is never stored.
//!
//! Guarantee: with Batched pacing, the crate never holds an accepted edit back from the next store point for longer than the pause (at most MAX_PAUSE_MS), except while a cut's switch is held (see [`TextDoc::generation_switched`]); when it reaches disk is the host's save.
//!
//! In plain words: with batched pacing, edits wait in memory and are stored together at the next
//! store point (a save, the end of an action, and the others listed above). With a pause set,
//! `save_at` may wait up to that pause before it stores them (never more than `MAX_PAUSE_MS`),
//! and while a cut's switch waits for the host nothing new is stored. When they reach disk
//! depends on when the host writes the save.
//!
//! A host that wants longer batches saves less often: the pause limits how long the crate holds
//! an edit, not when the host writes. The rules no setting changes hold under both pacings: each
//! stored change is one full-API edit with every check, written by the document's one agent, and
//! no call is split across two changes. A store that is refused keeps the pending change whole
//! ([`TextDoc::has_pending`] returns the refusal), calls keep joining, and the next store point
//! tries again. If stores keep failing until the pending change reaches its bound, the call that
//! would pass it is `MPCE-E1053 easy_pending_full`, nothing taken, carrying the refused store's
//! refusal: saves are failing, tell the person. Fix what that refusal names, then save; a host
//! that expects long stretches without a store (offline) raises the bound first. Nothing pending
//! survives a drop: call [`TextDoc::save`] before dropping the document.
//!
//! ```
//! use kessel_crdt::easy::{Keys, TextDoc};
//! # fn main() -> Result<(), kessel_crdt::easy::Refusal> {
//! let (mut doc, keys) = TextDoc::single_writer()?;
//! doc.insert(0, "hello")?;
//! doc.insert(5, " world")?;
//! doc.end_action()?; // a store point: the two calls are one stored change
//! let saved: Vec<Vec<u8>> = doc.records().to_vec(); // what a host writes to disk
//! let kept = keys.to_bytes(); // kept beside the records, secret
//! let keys = Keys::from_bytes(&kept)?;
//! let again = TextDoc::open_single_writer(&keys, saved)?;
//! assert_eq!(again.text()?, "hello world");
//! # Ok(())
//! # }
//! ```

use std::io::Write;

use crate::admit::{DigestKey, StoreNonce, StoreSecret};
use crate::api::{Engine, ReadText};
use crate::change::{Edit, EditOptions};
use crate::codec::format::RecordIndex;
use crate::engine::Doc;
use crate::history::RecordSource;
use crate::refusal::KeyPart;
use crate::AgentId;

pub use crate::erase::SwitchPending;
pub use crate::refusal::Refusal;
pub use crate::text::Hunk;

/// The document's one text root.
const ROOT: &str = "text";

/// The longest pause [`Pacing::Batched`] may ask for: 1,000 ms. A longer one is
/// `MPCE-E1052 pause_over_bound`.
///
/// ```
/// use kessel_crdt::easy::{Pacing, TextDoc, MAX_PAUSE_MS};
/// # fn main() -> Result<(), kessel_crdt::easy::Refusal> {
/// let (mut doc, _keys) = TextDoc::single_writer()?;
/// doc.set_pacing(Pacing::Batched { pause_ms: MAX_PAUSE_MS })?;
/// let over = Pacing::Batched { pause_ms: MAX_PAUSE_MS + 1 };
/// assert_eq!(doc.set_pacing(over).unwrap_err().code().0, "MPCE-E1052");
/// # Ok(())
/// # }
/// ```
pub const MAX_PAUSE_MS: u32 = 1_000;

/// The default bound on the bytes the edits waiting to be stored may insert: 64 KiB.
///
/// ```
/// # fn main() -> Result<(), kessel_crdt::easy::Refusal> {
/// let (mut doc, _keys) = kessel_crdt::easy::TextDoc::single_writer()?;
/// // a document starts at the default bound; setting it again changes nothing
/// doc.set_pending_bound(
///     kessel_crdt::easy::DEFAULT_PENDING_BYTES,
///     kessel_crdt::easy::DEFAULT_PENDING_HUNKS,
/// )?;
/// # Ok(())
/// # }
/// ```
pub const DEFAULT_PENDING_BYTES: usize = 65_536;

/// The default bound on the hunks the edits waiting to be stored may make: 256.
///
/// ```
/// use kessel_crdt::easy::{TextDoc, DEFAULT_PENDING_BYTES, DEFAULT_PENDING_HUNKS};
/// # fn main() -> Result<(), kessel_crdt::easy::Refusal> {
/// let (mut doc, _keys) = TextDoc::single_writer()?;
/// doc.set_pending_bound(DEFAULT_PENDING_BYTES, DEFAULT_PENDING_HUNKS)?;
/// # Ok(())
/// # }
/// ```
pub const DEFAULT_PENDING_HUNKS: usize = 256;

/// The cap on [`TextDoc::set_pending_bound`]'s bytes: 1 MiB. Over it is
/// `MPCE-E1054 pending_bound_over_cap`.
///
/// ```
/// use kessel_crdt::easy::{TextDoc, DEFAULT_PENDING_HUNKS, MAX_PENDING_BYTES};
/// # fn main() -> Result<(), kessel_crdt::easy::Refusal> {
/// let (mut doc, _keys) = TextDoc::single_writer()?;
/// doc.set_pending_bound(MAX_PENDING_BYTES, DEFAULT_PENDING_HUNKS)?;
/// let over = doc.set_pending_bound(MAX_PENDING_BYTES + 1, DEFAULT_PENDING_HUNKS);
/// assert_eq!(over.unwrap_err().code().0, "MPCE-E1054");
/// # Ok(())
/// # }
/// ```
pub const MAX_PENDING_BYTES: usize = 1_048_576;

/// The cap on [`TextDoc::set_pending_bound`]'s hunks: 4,096. Over it is
/// `MPCE-E1054 pending_bound_over_cap`.
///
/// ```
/// use kessel_crdt::easy::{TextDoc, DEFAULT_PENDING_BYTES, MAX_PENDING_HUNKS};
/// # fn main() -> Result<(), kessel_crdt::easy::Refusal> {
/// let (mut doc, _keys) = TextDoc::single_writer()?;
/// doc.set_pending_bound(DEFAULT_PENDING_BYTES, MAX_PENDING_HUNKS)?;
/// let over = doc.set_pending_bound(DEFAULT_PENDING_BYTES, MAX_PENDING_HUNKS + 1);
/// assert_eq!(over.unwrap_err().code().0, "MPCE-E1054");
/// # Ok(())
/// # }
/// ```
pub const MAX_PENDING_HUNKS: usize = 4_096;

/// How many calls one stored change holds: the host's one pacing setting, set with
/// [`TextDoc::set_pacing`] at any time. It isn't saved with the document: a reopened document
/// starts at the default, batched with no pause. The module docs list the store points.
///
/// Guarantee: with Batched pacing, the crate never holds an accepted edit back from the next store point for longer than the pause (at most MAX_PAUSE_MS), except while a cut's switch is held (see [`TextDoc::generation_switched`]); when it reaches disk is the host's save.
///
/// In plain words: with batched pacing, edits wait in memory and are stored together at the next
/// store point (a save, the end of an action, and the others the module docs list). With a pause
/// set, `save_at` may wait up to that pause before it stores them (never more than `MAX_PAUSE_MS`),
/// and while a cut's switch waits for the host nothing new is stored. When they reach disk
/// depends on when the host writes the save.
///
/// A paste over the pending bound is stored alone, as its own change, and text the calls didn't
/// touch keeps its ids (and so its blame):
///
/// ```
/// use kessel_crdt::easy::{Keys, Pacing, Refusal, TextDoc, DEFAULT_PENDING_BYTES};
/// use kessel_crdt::{IdRun, ReadText};
/// use std::ops::Range;
/// /// The ids of `range` of the stored text, through the full API.
/// fn ids(doc: &TextDoc, keys: &Keys, range: Range<usize>) -> Result<Vec<IdRun>, Refusal> {
///     let (full, _) = TextDoc::open_single_writer(keys, doc.records().to_vec())?
///         .into_parts()
///         .map_err(|(refusal, _doc)| refusal)?;
///     let root = full.schema().roots[0].name.clone();
///     full.span_ids(&root, range)
/// }
/// # fn main() -> Result<(), Refusal> {
/// let (mut doc, keys) = TextDoc::single_writer()?;
/// assert_eq!(doc.pacing(), Pacing::default());
/// doc.insert(0, "left middle right")?;
/// doc.end_action()?;
/// let middle = ids(&doc, &keys, 4..12)?; // " middle "
/// // a burst at both ends is one stored change; the middle it didn't touch keeps its ids
/// doc.insert(0, "> ")?;
/// let end = doc.text()?.len();
/// doc.insert(end, " <")?;
/// doc.end_action()?;
/// assert_eq!(ids(&doc, &keys, 6..14)?, middle);
/// // the typing before a big paste is stored first, then the paste alone, both at once
/// doc.insert(0, "typed ")?;
/// let before = doc.records().len();
/// doc.insert(6, &"x".repeat(DEFAULT_PENDING_BYTES + 1))?;
/// assert!(doc.records().len() > before);
/// assert_eq!(doc.has_pending(), Ok(false));
/// # Ok(())
/// # }
/// ```
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pacing {
    /// Every insert, delete and edit is stored as its own change, at once.
    PerKeystroke,
    /// The default: calls wait as one pending change, stored at the next store point. With a
    /// `pause_ms` above 0, [`TextDoc::save_at`] stores at most once per `pause_ms` of the host's
    /// clock; every other store point stores at once.
    Batched {
        /// The pause, in the host's milliseconds: 0 (the default) is none, at most
        /// [`MAX_PAUSE_MS`].
        pause_ms: u32,
    },
}

impl Default for Pacing {
    /// Batched, with no pause.
    fn default() -> Self {
        Pacing::Batched { pause_ms: 0 }
    }
}

/// One piece of the pending change: a span of the stored text, untouched, or text the calls
/// typed. The current text is the pieces in order.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Piece {
    /// The stored text's bytes from the first offset to the second.
    Keep(usize, usize),
    /// Typed since the last store.
    Ins(String),
}

impl Piece {
    fn len(&self) -> usize {
        match self {
            Piece::Keep(a, b) => b - a,
            Piece::Ins(t) => t.len(),
        }
    }

    /// Bytes `a..b` of this piece (on char boundaries).
    fn part(&self, a: usize, b: usize) -> Piece {
        match self {
            Piece::Keep(s, _) => Piece::Keep(s + a, s + b),
            Piece::Ins(t) => Piece::Ins(t[a..b].to_owned()),
        }
    }
}

/// Appends `p` to `out`: an empty piece is dropped, a Keep contiguous with the last Keep and an
/// Ins after an Ins are merged.
fn push_piece(out: &mut Vec<Piece>, p: Piece) {
    if p.len() == 0 {
        return;
    }
    if let Some(last) = out.last_mut() {
        match (last, &p) {
            (Piece::Keep(_, end), Piece::Keep(a, b)) if *end == *a => {
                *end = *b;
                return;
            }
            (Piece::Ins(t), Piece::Ins(u)) => {
                t.push_str(u);
                return;
            }
            _ => {}
        }
    }
    out.push(p);
}

/// Moves the next `n` bytes of the text `pieces` spell, from the cursor `cur` (a piece and a byte
/// in it), into `out` (`keep`) or drops them; stops at the end of the pieces.
fn take_pieces(
    pieces: &[Piece],
    cur: &mut (usize, usize),
    mut n: usize,
    out: &mut Vec<Piece>,
    keep: bool,
) {
    while n > 0 {
        let Some(p) = pieces.get(cur.0) else {
            return;
        };
        let len = p.len();
        let k = (len - cur.1).min(n);
        if keep && k > 0 {
            push_piece(out, p.part(cur.1, cur.1 + k));
        }
        cur.1 += k;
        n -= k;
        if cur.1 == len {
            *cur = (cur.0 + 1, 0);
        }
    }
}

/// The pieces after `hunks` (checked: sorted, non-overlapping, in the coordinates of the text the
/// pieces spell).
fn splice_pieces(pieces: &[Piece], hunks: &[Hunk]) -> Vec<Piece> {
    let mut out = Vec::with_capacity(pieces.len() + 2 * hunks.len() + 1);
    let (mut cur, mut at) = ((0usize, 0usize), 0usize);
    for h in hunks {
        take_pieces(pieces, &mut cur, h.start - at, &mut out, true);
        take_pieces(pieces, &mut cur, h.end - h.start, &mut out, false);
        push_piece(&mut out, Piece::Ins(h.insert.clone()));
        at = h.end;
    }
    take_pieces(pieces, &mut cur, usize::MAX, &mut out, true);
    out
}

/// The text the pieces spell over the stored text `s`.
fn compose(pieces: &[Piece], s: &str) -> String {
    let mut out = String::with_capacity(pieces.iter().map(Piece::len).sum());
    for p in pieces {
        match p {
            Piece::Keep(a, b) => out.push_str(&s[*a..*b]),
            Piece::Ins(t) => out.push_str(t),
        }
    }
    out
}

/// The stored change the pieces make, over a stored text of `s_len` bytes: each maximal run
/// between two Keeps is one hunk (the stored range it removes and the text it inserts), in the
/// stored text's coordinates, sorted and non-overlapping. Keeps are never part of a hunk.
fn pending_hunks(pieces: &[Piece], s_len: usize) -> Vec<Hunk> {
    let mut out = Vec::new();
    let (mut at, mut ins) = (0usize, String::new());
    for p in pieces {
        match p {
            Piece::Keep(a, b) => {
                if *a > at || !ins.is_empty() {
                    out.push(Hunk {
                        start: at,
                        end: *a,
                        insert: core::mem::take(&mut ins),
                    });
                }
                at = *b;
            }
            Piece::Ins(t) => ins.push_str(t),
        }
    }
    if s_len > at || !ins.is_empty() {
        out.push(Hunk {
            start: at,
            end: s_len,
            insert: ins,
        });
    }
    out
}

/// The bytes the pieces insert and the hunks they make ([`pending_hunks`]'s count).
fn measure(pieces: &[Piece], s_len: usize) -> (usize, usize) {
    let (mut bytes, mut hunks, mut at, mut open) = (0usize, 0usize, 0usize, false);
    for p in pieces {
        match p {
            Piece::Keep(a, b) => {
                if *a > at || open {
                    hunks += 1;
                }
                open = false;
                at = *b;
            }
            Piece::Ins(t) => {
                bytes += t.len();
                open = true;
            }
        }
    }
    if s_len > at || open {
        hunks += 1;
    }
    (bytes, hunks)
}

/// Whether byte `at` of the text the pieces spell over `s` is a char boundary within it.
fn piece_boundary(pieces: &[Piece], s: &str, at: usize) -> bool {
    let mut pos = 0usize;
    for p in pieces {
        let len = p.len();
        if at < pos + len {
            return match p {
                Piece::Keep(a, _) => s.is_char_boundary(a + (at - pos)),
                Piece::Ins(t) => t.is_char_boundary(at - pos),
            };
        }
        pos += len;
    }
    at == pos
}

/// A call's hunks checked against the text the pieces spell, by the full API's rules in its order
/// (`edit_as`): a reversed hunk is `MPCE-E190`, an end off a char boundary or past the end
/// `MPCE-E189`, an unsorted or overlapping pair (or two inserts at one spot) `MPCE-E190`.
fn check_hunks(pieces: &[Piece], s: &str, hunks: &[Hunk]) -> Result<(), Refusal> {
    for (i, h) in hunks.iter().enumerate() {
        if h.start > h.end {
            return Err(Refusal::BadHunks);
        }
        for off in [h.start, h.end] {
            if !piece_boundary(pieces, s, off) {
                return Err(Refusal::BadOffset { offset: off });
            }
        }
        if let Some(n) = hunks.get(i + 1) {
            let same_spot = h.start == h.end && n.start == n.end && n.start == h.start;
            if n.start < h.end || same_spot {
                return Err(Refusal::BadHunks);
            }
        }
    }
    Ok(())
}

/// The document's keys: its digest key, store secret and store nonce (80 bytes in all). Keep
/// them beside the records ([`Keys::to_bytes`]); without them the records can't be reopened.
/// Wiped from memory on drop; `Debug` prints no bytes.
///
/// ```
/// # fn main() -> Result<(), kessel_crdt::easy::Refusal> {
/// let (_doc, keys) = kessel_crdt::easy::TextDoc::single_writer()?;
/// assert_eq!(format!("{keys:?}"), "Keys(..)");
/// # Ok(())
/// # }
/// ```
#[must_use = "without its Keys a saved document can never be reopened"]
pub struct Keys {
    digest: DigestKey,
    secret: StoreSecret,
    nonce: StoreNonce,
}

impl core::fmt::Debug for Keys {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Keys(..)")
    }
}

/// [`Keys`] as bytes: wiped from memory on drop, `Debug` prints no bytes. Dereferences to the
/// 80 bytes.
///
/// ```
/// # fn main() -> Result<(), kessel_crdt::easy::Refusal> {
/// let (_doc, keys) = kessel_crdt::easy::TextDoc::single_writer()?;
/// let kept = keys.to_bytes();
/// assert_eq!(kept.len(), 80);
/// assert_eq!(format!("{kept:?}"), "KeyBytes(..)");
/// # Ok(())
/// # }
/// ```
pub struct KeyBytes([u8; 80]);

impl Drop for KeyBytes {
    fn drop(&mut self) {
        zeroize::Zeroize::zeroize(&mut self.0);
    }
}

impl core::ops::Deref for KeyBytes {
    type Target = [u8; 80];
    fn deref(&self) -> &[u8; 80] {
        &self.0
    }
}

impl core::fmt::Debug for KeyBytes {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("KeyBytes(..)")
    }
}

impl Keys {
    /// The keys as 80 bytes: the digest key, the store secret, then the store nonce. Store them
    /// beside the records and keep them secret.
    ///
    /// ```
    /// use kessel_crdt::easy::{Keys, TextDoc};
    /// # fn main() -> Result<(), kessel_crdt::easy::Refusal> {
    /// let (_doc, keys) = TextDoc::single_writer()?;
    /// let again = Keys::from_bytes(&keys.to_bytes())?;
    /// assert_eq!(again.to_bytes()[..], keys.to_bytes()[..]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn to_bytes(&self) -> KeyBytes {
        let mut b = [0u8; 80];
        let d = <&mut [u8; 32]>::try_from(&mut b[..32]).expect("32 bytes");
        self.digest.write_to(d);
        b[32..64].copy_from_slice(&self.secret.0);
        b[64..].copy_from_slice(&self.nonce.0);
        KeyBytes(b)
    }

    /// The keys from [`Keys::to_bytes`]'s 80 bytes. A digest key or store secret that is all zeros,
    /// one byte repeated, or one of the engine's own test keys is `MPCE-E1019 weak_store_key`,
    /// naming the part (never its bytes); a nonce that is all zero or equal to the first 16 bytes
    /// of either key is `MPCE-E582 store_nonce_invalid`.
    ///
    /// ```
    /// use kessel_crdt::easy::{Keys, TextDoc};
    /// # fn main() -> Result<(), kessel_crdt::easy::Refusal> {
    /// let (_doc, keys) = TextDoc::single_writer()?;
    /// let kept = keys.to_bytes();
    /// let _keys = Keys::from_bytes(&kept)?;
    /// // a weak key protects nothing and is refused
    /// let weak = Keys::from_bytes(&[0u8; 80]).unwrap_err();
    /// assert_eq!(weak.code().0, "MPCE-E1019");
    /// # Ok(())
    /// # }
    /// ```
    pub fn from_bytes(b: &[u8; 80]) -> Result<Keys, Refusal> {
        let mut d = [0u8; 32];
        let mut s = [0u8; 32];
        let mut n = [0u8; 16];
        d.copy_from_slice(&b[..32]);
        s.copy_from_slice(&b[32..64]);
        n.copy_from_slice(&b[64..]);
        let keys = Keys {
            digest: DigestKey::from_bytes(d),
            secret: StoreSecret::from_bytes(s),
            nonce: StoreNonce::from_bytes(n),
        };
        zeroize::Zeroize::zeroize(&mut d);
        zeroize::Zeroize::zeroize(&mut s);
        if keys.digest.is_weak() {
            return Err(Refusal::WeakStoreKey {
                part: KeyPart::DigestKey,
            });
        }
        if keys.secret.is_weak() {
            return Err(Refusal::WeakStoreKey {
                part: KeyPart::StoreSecret,
            });
        }
        // the store's own nonce guard: zero, or the first 16 bytes of either key (MPCE-E582)
        crate::store::checked_nonce(Some(&keys.nonce), &keys.digest, Some(&keys.secret))?;
        Ok(keys)
    }

    /// The configuration this layer uses (single-replica mode, compaction on) under these keys
    /// and the engine's default limits. Single-replica mode is `Config::new`'s default (the
    /// builder that turns it off is feature `unstable-multi-writer` only).
    fn config(&self) -> crate::api::Config {
        crate::api::Config::new(self.digest.clone())
            .with_compaction(true)
            .with_store_secret(self.secret.clone())
            .with_store_nonce(self.nonce)
    }

    /// The nonce a cut's fork takes: a fork at the current version uses none (`Engine::fork`),
    /// and a fresh one is passed anyway, derived from the store secret and the generation so that
    /// no randomness is drawn here.
    fn cut_nonce(&self, generation: u64) -> StoreNonce {
        let out = mac(
            &self.secret.0,
            b"kessel/easy/cut/v1",
            &generation.to_le_bytes(),
        );
        let mut n = [0u8; 16];
        n.copy_from_slice(&out[..16]);
        StoreNonce::from_bytes(n)
    }

    /// The document's agent id, derived from the digest key: the first 8
    /// bytes of HMAC-SHA-256(digest key, "kessel/easy/agent/v1"), little-endian, mapped onto
    /// `2..=2^53 - 1`: 53 bits, never 0 and never the reserved import agent 1. The same keys give
    /// the same agent.
    fn agent(&self) -> AgentId {
        AgentId::new(self.digest.derive_agent(b"kessel/easy/agent/v1"))
            .expect("2..=MAX_JS_SAFE is a valid agent")
    }

    /// New keys from the operating system's random source: the engine's ONE read of it (the
    /// no_ambient_randomness row's one named exemption), reached only from
    /// [`TextDoc::single_writer`]. A failed read is `MPCE-E1020 os_random_unavailable`. A draw that
    /// happens to be weak is refused like any other ([`Keys::from_bytes`]).
    fn from_os_random() -> Result<Keys, Refusal> {
        let mut b = KeyBytes([0u8; 80]);
        let drawn = getrandom::fill(&mut b.0).is_ok();
        if !drawn {
            return Err(Refusal::OsRandomUnavailable);
        }
        Keys::from_bytes(&b)
    }

    /// A second handle on the same keys (the document keeps one; the caller gets the other).
    fn duplicate(&self) -> Keys {
        Keys {
            digest: self.digest.clone(),
            secret: self.secret.clone(),
            nonce: self.nonce,
        }
    }
}

/// HMAC-SHA-256 under `key` of `label` then `extra`.
fn mac(key: &[u8; 32], label: &[u8], extra: &[u8]) -> [u8; 32] {
    use hmac::{Hmac, Mac};
    let mut m = <Hmac<sha2::Sha256> as Mac>::new_from_slice(key)
        .unwrap_or_else(|_| <Hmac<sha2::Sha256> as Mac>::new(&Default::default()));
    m.update(label);
    m.update(extra);
    let mut out = [0u8; 32];
    out.copy_from_slice(&m.finalize().into_bytes());
    out
}

/// What [`TextDoc::save`] asks the host to write.
///
/// A host that saves to one file: a Replace is written as a new file, synced, renamed over the
/// old one, and the directory synced (the rename is durable only then); an Append is appended to
/// the file and synced. A Replace that carries a cut's switch is released with
/// [`TextDoc::generation_switched`] only after all of that: until then no change can be stored
/// (`MPCE-E584`). If its write fails, don't release it: drop the document and open it again from
/// the file, which still holds the generation before the cut.
///
/// ```
/// use kessel_crdt::easy::{read_records, write_records, Save, TextDoc};
/// use std::error::Error;
/// use std::path::Path;
/// /// Save the document to `path`; a cut's switch is released once its Replace is durable.
/// fn save(path: &Path, doc: &mut TextDoc) -> Result<(), Box<dyn Error>> {
///     let s = doc.save()?;
///     match &s {
///         Save::Replace { .. } => {
///             let new = path.with_extension("new");
///             let mut f = std::fs::File::create(&new)?;
///             write_records(&mut f, &s)?;
///             f.sync_all()?;
///             std::fs::rename(&new, path)?;
///             // the rename is durable once the directory is synced
///             #[cfg(unix)]
///             std::fs::File::open(path.parent().ok_or("no directory")?)?.sync_all()?;
///         }
///         Save::Append { .. } => {
///             let mut f = std::fs::OpenOptions::new().append(true).open(path)?;
///             write_records(&mut f, &s)?;
///             f.sync_all()?;
///         }
///     }
///     // durable: now, and only now, release the cut's switch
///     if let Save::Replace { switch: Some(switch), .. } = s {
///         doc.generation_switched(switch)?;
///     }
///     Ok(())
/// }
/// # fn main() -> Result<(), Box<dyn Error>> {
/// let dir = std::env::temp_dir().join(format!("easy-save-{}", std::process::id()));
/// std::fs::create_dir_all(&dir)?;
/// let path = dir.join("doc.records");
/// let (mut doc, keys) = TextDoc::single_writer()?;
/// doc.insert(0, "hello")?;
/// save(&path, &mut doc)?; // the first save is a Replace
/// doc.insert(5, "!")?;
/// save(&path, &mut doc)?; // then Appends, until a save cuts
/// let (_generation, records) = read_records(&std::fs::read(&path)?)?;
/// let again = TextDoc::open_single_writer(&keys, records)?;
/// assert_eq!(again.text()?, "hello!");
/// std::fs::remove_dir_all(&dir)?;
/// # Ok(())
/// # }
/// ```
#[must_use = "a Save not written is lost at drop"]
#[derive(Debug)]
pub enum Save<'a> {
    /// Append these records to the file written for this generation.
    Append {
        /// The generation: every save of one generation goes to one file.
        generation: u64,
        /// The records since the last save, in order.
        records: &'a [Vec<u8>],
    },
    /// Write these records as a NEW file and switch to it: write, sync, then rename it over the
    /// old one (the full API's cut order). Never append them to the old file.
    Replace {
        /// The generation.
        generation: u64,
        /// Every record of the generation, in order.
        records: &'a [Vec<u8>],
        /// The cut's switch, when this save cut (`None` for the first save of a new or reopened
        /// document): write the records, make them durable (the file, its rename and the
        /// directory), then release it with [`TextDoc::generation_switched`]. Until it is
        /// released, no change can be stored (`MPCE-E584`).
        switch: Option<SwitchPending>,
    },
}

/// A single-writer text document and its records.
///
/// ```
/// # fn main() -> Result<(), kessel_crdt::easy::Refusal> {
/// let (mut doc, _keys) = kessel_crdt::easy::TextDoc::single_writer()?;
/// doc.insert(0, "hi")?;
/// assert_eq!(doc.text()?, "hi");
/// # Ok(())
/// # }
/// ```
pub struct TextDoc {
    doc: Doc,
    keys: Keys,
    agent: AgentId,
    records: Vec<Vec<u8>>,
    generation: u64,
    /// Records since the last cut.
    tail: u64,
    /// The last save: its generation and how many records it covered.
    saved: Option<LastSave>,
    /// The host's pacing.
    pacing: Pacing,
    /// The stored text, cached for the pending change (`None`: read it from `doc` when needed).
    stored: Option<String>,
    /// The pending change, as pieces over the stored text; `None` when nothing is pending (then
    /// `stored`, if cached, is the current text). `Some` with no pieces is a pending change that
    /// deletes all of the stored text: an empty piece list never means "nothing pending".
    pending: Option<Vec<Piece>>,
    /// The refusal the last store of the pending change met, while it is still pending.
    refused: Option<Refusal>,
    /// The host's clock at the last store [`TextDoc::save_at`] made.
    last_store_ms: Option<u64>,
    /// The pending bound: inserted bytes, hunks.
    bound: (usize, usize),
    /// A cut's switch is out: a save handed it to the host in its [`Save::Replace`], and the host
    /// hasn't released it yet ([`TextDoc::generation_switched`]).
    switch_out: bool,
}

/// The last save's generation and record count.
type LastSave = (u64, usize);

/// A host store over the record list.
struct Recs<'a>(&'a [Vec<u8>]);

impl RecordSource for Recs<'_> {
    fn len(&self) -> u64 {
        self.0.len() as u64
    }
    fn byte_len(&self) -> u64 {
        self.0.iter().map(|r| r.len() as u64).sum()
    }
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    fn read(&self, at: RecordIndex) -> Option<Vec<u8>> {
        self.0.get(usize::try_from(at.0).ok()?).cloned()
    }
}

/// The document's schema: one text root.
fn schema() -> crate::schema::Schema {
    use crate::schema::{Root, RootKind, Schema};
    Schema::default().with_root(Root::new(ROOT, RootKind::Text))
}

/// The cut cadence: min(200, max(100, n/30)) records, `n` the document's element ops. It may
/// change in a later version.
fn cadence_t(n: u64) -> u64 {
    (n / 30).clamp(100, 200)
}

impl TextDoc {
    /// A new single-writer text document and its new [`Keys`], drawn from the operating system's
    /// random source (`MPCE-E1020 os_random_unavailable` if it fails: nothing is created). Keep
    /// the keys beside the saved records: without them the document can't be reopened. The
    /// document's agent id is derived from the keys, so make new keys for every document.
    ///
    /// ```
    /// # fn main() -> Result<(), kessel_crdt::easy::Refusal> {
    /// let (doc, keys) = kessel_crdt::easy::TextDoc::single_writer()?;
    /// assert_eq!(doc.text()?, "");
    /// let _kept = keys.to_bytes(); // keep these beside the records
    /// # Ok(())
    /// # }
    /// ```
    #[must_use = "without its Keys a saved document can never be reopened"]
    pub fn single_writer() -> Result<(TextDoc, Keys), Refusal> {
        let keys = Keys::from_os_random()?;
        let kept = keys.duplicate();
        let agent = keys.agent();
        Ok((TextDoc::create(keys, agent)?, kept))
    }

    /// Reopen the document `records` hold (in order, as saved) under the `keys` kept beside them.
    /// The first [`TextDoc::save`] after it is a [`Save::Replace`].
    ///
    /// ```
    /// use kessel_crdt::easy::TextDoc;
    /// # fn main() -> Result<(), kessel_crdt::easy::Refusal> {
    /// let (mut doc, keys) = TextDoc::single_writer()?;
    /// doc.insert(0, "kept")?;
    /// doc.end_action()?; // stored
    /// let again = TextDoc::open_single_writer(&keys, doc.records().to_vec())?;
    /// assert_eq!(again.text()?, "kept");
    /// // another document's keys don't open it
    /// let (_, other) = TextDoc::single_writer()?;
    /// assert!(TextDoc::open_single_writer(&other, doc.records().to_vec()).is_err());
    /// # Ok(())
    /// # }
    /// ```
    pub fn open_single_writer(keys: &Keys, records: Vec<Vec<u8>>) -> Result<TextDoc, Refusal> {
        TextDoc::open_with(keys.duplicate(), keys.agent(), records)
    }

    /// A new document under `keys`, written by `agent`.
    pub(crate) fn create(keys: Keys, agent: AgentId) -> Result<TextDoc, Refusal> {
        let doc = Doc::new(schema(), keys.config())?;
        let records = doc
            .encode_records(&Recs(&[]))?
            .into_iter()
            .map(|c| c.into_vec())
            .collect();
        Ok(TextDoc {
            doc,
            keys,
            agent,
            records,
            generation: 0,
            tail: 0,
            saved: None,
            pacing: Pacing::default(),
            stored: None,
            pending: None,
            refused: None,
            last_store_ms: None,
            bound: (DEFAULT_PENDING_BYTES, DEFAULT_PENDING_HUNKS),
            switch_out: false,
        })
    }

    /// The document `records` hold, under `keys`, written by `agent`. The first [`TextDoc::save`]
    /// after it is a [`Save::Replace`].
    pub(crate) fn open_with(
        keys: Keys,
        agent: AgentId,
        mut records: Vec<Vec<u8>>,
    ) -> Result<TextDoc, Refusal> {
        let (doc, report) =
            Doc::load(schema(), keys.config(), &Recs(&records)).map_err(|f| f.refusal)?;
        // the records the load took, no more: an archiving store that ends inside a purge's `0x09`
        // parts holds more, and a write after those would be `MPCE-E1018`
        records.truncate(usize::try_from(report.records).unwrap_or(usize::MAX));
        if let Some(s) = report.stable_record {
            records.push(s.into_vec());
        }
        Ok(TextDoc {
            doc,
            keys,
            agent,
            records,
            generation: 0,
            tail: 0,
            saved: None,
            pacing: Pacing::default(),
            stored: None,
            pending: None,
            refused: None,
            last_store_ms: None,
            bound: (DEFAULT_PENDING_BYTES, DEFAULT_PENDING_HUNKS),
            switch_out: false,
        })
    }

    /// The document's text: every accepted call, the pending ones too.
    ///
    /// ```
    /// # fn main() -> Result<(), kessel_crdt::easy::Refusal> {
    /// let (mut doc, _keys) = kessel_crdt::easy::TextDoc::single_writer()?;
    /// doc.insert(0, "café")?;
    /// assert_eq!(doc.text()?, "café");
    /// # Ok(())
    /// # }
    /// ```
    pub fn text(&self) -> Result<String, Refusal> {
        // the pieces are over the stored text (the document's text); the cache only saves reading
        // it, so a pending change is never read without its pieces
        match (&self.pending, &self.stored) {
            (None, _) => self.doc.text(ROOT),
            (Some(p), Some(s)) => Ok(compose(p, s)),
            (Some(p), None) => Ok(compose(p, &self.doc.text(ROOT)?)),
        }
    }

    /// Insert `s` at byte offset `at`: one call, stored as its own change under
    /// [`Pacing::PerKeystroke`], else joining the pending change. An offset off a char boundary or
    /// past the end is the full API's typed refusal, nothing changed. An empty `s` changes nothing
    /// and writes no record, but its offset is checked the same way.
    ///
    /// Offsets are UTF-8 bytes, not chars: an offset inside a char is refused, but a char count
    /// that happens to fall on a boundary is taken as bytes. Convert a char index with
    /// `char_indices`:
    ///
    /// ```
    /// # fn main() -> Result<(), kessel_crdt::easy::Refusal> {
    /// let (mut doc, _keys) = kessel_crdt::easy::TextDoc::single_writer()?;
    /// doc.insert(0, "naïve café")?;
    /// // 'ï' is two bytes (2..4): byte 3 is inside it
    /// assert_eq!(doc.insert(3, "x").unwrap_err().code().0, "MPCE-E189");
    /// // the 4th char ('v') as a byte offset
    /// let text = doc.text()?;
    /// let at = text.char_indices().nth(3).map_or(text.len(), |(i, _)| i);
    /// doc.insert(at, "X")?;
    /// assert_eq!(doc.text()?, "naïXve café");
    /// # Ok(())
    /// # }
    /// ```
    pub fn insert(&mut self, at: usize, s: &str) -> Result<(), Refusal> {
        if s.is_empty() {
            return self.check_empty(at);
        }
        self.commit(vec![Hunk {
            start: at,
            end: at,
            insert: s.to_owned(),
        }])
    }

    /// Delete the bytes in `range`: one call, as [`TextDoc::insert`]. An empty range changes
    /// nothing and writes no record; a reversed one, or one off a char boundary or past the end
    /// (an empty one too), is the full API's typed refusal, nothing changed.
    ///
    /// ```
    /// # fn main() -> Result<(), kessel_crdt::easy::Refusal> {
    /// let (mut doc, _keys) = kessel_crdt::easy::TextDoc::single_writer()?;
    /// doc.insert(0, "naïve café")?;
    /// doc.delete(2..4)?; // 'ï' is bytes 2..4
    /// assert_eq!(doc.text()?, "nave café");
    /// // 'é' is bytes 8..10: a range ending inside it is refused, nothing changed
    /// assert!(doc.delete(8..9).is_err());
    /// assert_eq!(doc.text()?, "nave café");
    /// # Ok(())
    /// # }
    /// ```
    pub fn delete(&mut self, range: core::ops::Range<usize>) -> Result<(), Refusal> {
        if range.start == range.end {
            return self.check_empty(range.start);
        }
        self.commit(vec![Hunk {
            start: range.start,
            end: range.end,
            insert: String::new(),
        }])
    }

    /// Several hunks as one call (never split across two stored changes), under the full API's
    /// rule: sorted, non-overlapping, each in the coordinates of the text before any of them. An
    /// overlapping or unordered pair is refused, nothing changed.
    ///
    /// ```
    /// use kessel_crdt::easy::{Hunk, TextDoc};
    /// # fn main() -> Result<(), kessel_crdt::easy::Refusal> {
    /// let (mut doc, _keys) = TextDoc::single_writer()?;
    /// doc.insert(0, "naïve café")?;
    /// // both hunks in the coordinates of the text BEFORE the edit
    /// let hunks = [
    ///     Hunk { start: 0, end: 1, insert: "N".into() },
    ///     Hunk { start: 7, end: 12, insert: "cafe".into() },
    /// ];
    /// doc.edit(&hunks)?;
    /// assert_eq!(doc.text()?, "Naïve cafe");
    /// # Ok(())
    /// # }
    /// ```
    pub fn edit(&mut self, hunks: &[Hunk]) -> Result<(), Refusal> {
        self.commit(hunks.to_vec())
    }

    /// The pacing in force ([`Pacing::default`] for a new or reopened document).
    ///
    /// ```
    /// use kessel_crdt::easy::{Pacing, TextDoc};
    /// # fn main() -> Result<(), kessel_crdt::easy::Refusal> {
    /// let (doc, _keys) = TextDoc::single_writer()?;
    /// assert_eq!(doc.pacing(), Pacing::default());
    /// # Ok(())
    /// # }
    /// ```
    pub fn pacing(&self) -> Pacing {
        self.pacing
    }

    /// Set the pacing, at any time: the pending change is stored first (a store point), so no
    /// stored change spans two pacings. A pause over [`MAX_PAUSE_MS`] is
    /// `MPCE-E1052 pause_over_bound`, and a refused store returns its refusal: either way nothing
    /// was changed and the pacing is as it was.
    ///
    /// ```
    /// use kessel_crdt::easy::{Pacing, TextDoc};
    /// # fn main() -> Result<(), kessel_crdt::easy::Refusal> {
    /// let (mut doc, _keys) = TextDoc::single_writer()?;
    /// doc.insert(0, "a")?;
    /// assert_eq!(doc.has_pending(), Ok(true));
    /// doc.set_pacing(Pacing::PerKeystroke)?;
    /// assert_eq!(doc.has_pending(), Ok(false), "stored first");
    /// doc.insert(1, "b")?; // stored at once
    /// assert_eq!(doc.has_pending(), Ok(false));
    /// # Ok(())
    /// # }
    /// ```
    pub fn set_pacing(&mut self, pacing: Pacing) -> Result<(), Refusal> {
        if matches!(pacing, Pacing::Batched { pause_ms } if pause_ms > MAX_PAUSE_MS) {
            return Err(Refusal::PauseOverBound);
        }
        self.store_pending()?;
        self.pacing = pacing;
        Ok(())
    }

    /// Set the bound on the pending change: the bytes its calls may insert and the hunks it may
    /// make (by default [`DEFAULT_PENDING_BYTES`] and [`DEFAULT_PENDING_HUNKS`]). A call that would
    /// take the pending change past it stores the pending change first; a call over it by itself
    /// is stored alone, at once. A host that may be unable to store for a long stretch (offline)
    /// raises it so typing keeps joining. Nothing is stored here: the bound holds from the next
    /// call. Over the cap ([`MAX_PENDING_BYTES`], [`MAX_PENDING_HUNKS`]) is
    /// `MPCE-E1054 pending_bound_over_cap`, nothing changed and the bound as it was.
    ///
    /// ```
    /// use kessel_crdt::easy::{TextDoc, MAX_PENDING_BYTES, MAX_PENDING_HUNKS};
    /// # fn main() -> Result<(), kessel_crdt::easy::Refusal> {
    /// let (mut doc, _keys) = TextDoc::single_writer()?;
    /// doc.set_pending_bound(MAX_PENDING_BYTES, MAX_PENDING_HUNKS)?;
    /// let over = doc.set_pending_bound(MAX_PENDING_BYTES + 1, MAX_PENDING_HUNKS);
    /// assert_eq!(over.unwrap_err().code().0, "MPCE-E1054");
    /// # Ok(())
    /// # }
    /// ```
    pub fn set_pending_bound(&mut self, bytes: usize, hunks: usize) -> Result<(), Refusal> {
        if bytes > MAX_PENDING_BYTES || hunks > MAX_PENDING_HUNKS {
            return Err(Refusal::PendingBoundOverCap);
        }
        self.bound = (bytes, hunks);
        Ok(())
    }

    /// The end of an action (for text, the end of a typing burst; the host says when): a store
    /// point, ignoring any pause. A refused store returns its refusal and keeps the pending
    /// change.
    ///
    /// ```
    /// # fn main() -> Result<(), kessel_crdt::easy::Refusal> {
    /// let (mut doc, _keys) = kessel_crdt::easy::TextDoc::single_writer()?;
    /// let before = doc.records().len();
    /// doc.insert(0, "a burst")?;
    /// assert_eq!(doc.records().len(), before, "pending, not stored yet");
    /// doc.end_action()?;
    /// assert!(doc.records().len() > before);
    /// # Ok(())
    /// # }
    /// ```
    pub fn end_action(&mut self) -> Result<(), Refusal> {
        self.store_pending()
    }

    /// Whether calls are waiting to be stored: `Ok(false)` none, `Ok(true)` some, `Err(r)` some
    /// and the last store of them was refused with `r` (they are kept, and every store point tries
    /// again).
    ///
    /// ```
    /// # fn main() -> Result<(), kessel_crdt::easy::Refusal> {
    /// let (mut doc, _keys) = kessel_crdt::easy::TextDoc::single_writer()?;
    /// assert_eq!(doc.has_pending(), Ok(false));
    /// doc.insert(0, "a")?;
    /// assert_eq!(doc.has_pending(), Ok(true));
    /// let _ = doc.save()?;
    /// assert_eq!(doc.has_pending(), Ok(false));
    /// # Ok(())
    /// # }
    /// ```
    pub fn has_pending(&self) -> Result<bool, &Refusal> {
        match &self.refused {
            _ if self.pending.is_none() => Ok(false),
            Some(r) => Err(r),
            None => Ok(true),
        }
    }

    /// The current generation's STORED records, in order (a cut starts a new generation and drops
    /// the old one's). Calls still pending ([`TextDoc::has_pending`]) aren't in them until the
    /// next store point.
    ///
    /// ```
    /// # fn main() -> Result<(), kessel_crdt::easy::Refusal> {
    /// let (mut doc, _keys) = kessel_crdt::easy::TextDoc::single_writer()?;
    /// let header = doc.records().len();
    /// doc.insert(0, "a")?;
    /// doc.end_action()?;
    /// assert!(doc.records().len() > header);
    /// # Ok(())
    /// # }
    /// ```
    pub fn records(&self) -> &[Vec<u8>] {
        &self.records
    }

    /// The generation: +1 at every cut the document adopts. The cut counts stored changes, and
    /// runs only inside a save: an edit never cuts.
    ///
    /// ```
    /// use kessel_crdt::easy::{Pacing, Save, TextDoc};
    /// # fn main() -> Result<(), kessel_crdt::easy::Refusal> {
    /// let (mut doc, _keys) = TextDoc::single_writer()?;
    /// doc.set_pacing(Pacing::PerKeystroke)?; // one stored change per call
    /// assert_eq!(doc.generation(), 0);
    /// for _ in 0..150 {
    ///     let end = doc.text()?.len();
    ///     doc.insert(end, "a")?;
    /// }
    /// // a cut is due (at the 100th change), but no edit cuts: the next save does
    /// assert_eq!(doc.generation(), 0);
    /// let Save::Replace { switch: Some(switch), .. } = doc.save()? else {
    ///     panic!("the save that cuts is a Replace carrying the cut's switch");
    /// };
    /// assert_eq!(doc.generation(), 1);
    /// // the host writes the Replace and makes it durable ([`Save`] shows how), then:
    /// doc.generation_switched(switch)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Whether a cut is due and held back because the store keeps a history archive: `true` from
    /// the change that reaches the cadence on, `false` before it, and always `false` for a store
    /// that keeps no archive. The changes are counted from the open, so it starts at `false` again
    /// in a reopened document.
    ///
    /// `true` means: cut the document through the full API, with its archive at hand.
    ///
    /// This layer never cuts such a store: a cut drops records that belong in the archive, and a
    /// [`Save`] has no place for them. Nothing is lost or refused while this is `true`; the store
    /// keeps growing. To cut it: [`TextDoc::into_parts`], then the full API's cut, whose
    /// `archive_segment()` the host appends to the archive before it switches, then
    /// [`TextDoc::open_single_writer`] on the new generation's records.
    #[cfg(feature = "unstable-history-archive")]
    #[must_use]
    pub fn cut_held_for_archive(&self) -> bool {
        self.doc.has_archive() && self.cut_due()
    }

    /// Store the pending change, ignoring any pause (the host's "write everything now", at
    /// close), then cut if a cut is due, then say what changed since the last save:
    /// [`Save::Append`] in the same generation, else (the first save, or the save that cut)
    /// [`Save::Replace`]. [`Save`] shows a host writing both. A refused store returns its refusal
    /// and keeps the pending change. A cut that fails leaves the old generation (the save is an
    /// Append) and the next save tries again.
    ///
    /// The save that cuts takes the whole cut, in time proportional to the document's size, and
    /// its Replace carries the cut's switch: release it with [`TextDoc::generation_switched`] once
    /// the Replace is durable. While it is out, this is `MPCE-E584`, nothing stored and nothing
    /// cut. Between saves the records since the last cut stay in memory, uncut: a host that saves
    /// rarely holds more of them.
    ///
    /// The changes that make a cut due are counted from the open: a document always closed before
    /// it takes that many is not cut here, and its store grows. A host can cut it through the full
    /// API ([`TextDoc::into_parts`]).
    ///
    /// ```
    /// use kessel_crdt::easy::{Save, TextDoc};
    /// # fn main() -> Result<(), kessel_crdt::easy::Refusal> {
    /// let (mut doc, _keys) = TextDoc::single_writer()?;
    /// assert!(matches!(doc.save()?, Save::Replace { .. }));
    /// doc.insert(0, "a")?;
    /// assert!(matches!(doc.save()?, Save::Append { .. }));
    /// # Ok(())
    /// # }
    /// ```
    pub fn save(&mut self) -> Result<Save<'_>, Refusal> {
        self.switch_not_out()?;
        self.store_pending()?;
        let switch = self.cut_if_due().ok().flatten();
        Ok(self.saved_records(switch))
    }

    /// [`TextDoc::save`] on the host's clock (`now_ms`, a monotonic millisecond count the host
    /// chooses), honouring the pause: with [`Pacing::Batched`] and a pause above 0, the pending
    /// change is stored only if `now_ms` is at least the pause past the last store this call made
    /// (a clock that went backwards stores at once); otherwise it stays pending and the Save says
    /// what is already stored. A cut that is due runs here as in [`TextDoc::save`], its switch
    /// out the same way. Without a pause it is [`TextDoc::save`].
    ///
    /// ```
    /// use kessel_crdt::easy::{Pacing, TextDoc};
    /// # fn main() -> Result<(), kessel_crdt::easy::Refusal> {
    /// let (mut doc, _keys) = TextDoc::single_writer()?;
    /// doc.set_pacing(Pacing::Batched { pause_ms: 100 })?;
    /// doc.insert(0, "a")?;
    /// let _ = doc.save_at(1_000)?; // stored
    /// doc.insert(1, "b")?;
    /// let _ = doc.save_at(1_050)?; // inside the pause: held
    /// assert_eq!(doc.has_pending(), Ok(true));
    /// let _ = doc.save_at(1_100)?; // the pause is over: stored
    /// assert_eq!(doc.has_pending(), Ok(false));
    /// # Ok(())
    /// # }
    /// ```
    pub fn save_at(&mut self, now_ms: u64) -> Result<Save<'_>, Refusal> {
        self.switch_not_out()?;
        let pause = match self.pacing {
            Pacing::Batched { pause_ms } => u64::from(pause_ms),
            Pacing::PerKeystroke => 0,
        };
        let due = match self.last_store_ms {
            Some(last) if pause > 0 => now_ms < last || now_ms >= last.saturating_add(pause),
            _ => true,
        };
        if due && self.pending.is_some() {
            self.store_pending()?;
            self.last_store_ms = Some(now_ms);
        }
        let switch = self.cut_if_due().ok().flatten();
        Ok(self.saved_records(switch))
    }

    /// Release the cut's switch a [`Save::Replace`] carried, once that Replace is written and
    /// durable (the file, its rename and the directory): changes are stored again. Never release
    /// it before: the saves after the release are Appends to the new generation's file, which must
    /// already be durable. A switch that isn't this document's open one (another document's, or
    /// one already released) is `MPCE-E585`, nothing changed.
    ///
    /// ```
    /// use kessel_crdt::easy::{Pacing, Save, TextDoc};
    /// # fn main() -> Result<(), kessel_crdt::easy::Refusal> {
    /// let (mut doc, _keys) = TextDoc::single_writer()?;
    /// doc.set_pacing(Pacing::PerKeystroke)?;
    /// let _ = doc.save()?; // the first save: a Replace with no switch
    /// let mut n = 0;
    /// let switch = loop {
    ///     doc.insert(n, "a")?;
    ///     n += 1;
    ///     if let Save::Replace { switch: Some(switch), .. } = doc.save()? {
    ///         break switch; // this save cut
    ///     }
    /// };
    /// // the switch is out: no change can be stored until it is released
    /// assert_eq!(doc.insert(n, "b").unwrap_err().code().0, "MPCE-E584");
    /// // the host has written the Replace and made it durable
    /// doc.generation_switched(switch)?;
    /// doc.insert(n, "b")?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn generation_switched(&mut self, switch: SwitchPending) -> Result<(), Refusal> {
        self.doc.generation_switched(switch)?;
        self.switch_out = false;
        Ok(())
    }

    /// The full API's document and its records, for what this layer doesn't cover (leaving
    /// single-writer with `Engine::leave_single_replica`, feature `unstable-multi-writer`; readers;
    /// sync). The pending change is stored first; if that store is refused, the refusal comes
    /// back WITH the document (`Err((refusal, doc))`), its text and its pending change as they
    /// were, so nothing accepted is lost: fix what the refusal names and call this again (or keep
    /// editing). Calling [`TextDoc::save`] first is good practice (a refusal is met while the
    /// document is still in hand), not a requirement. While a cut's switch is out (a
    /// [`Save::Replace`] not yet released), this is `MPCE-E584` with the document back: release
    /// the switch first. No cut runs here: the records come back as they are.
    ///
    /// ```
    /// use kessel_crdt::api::Engine;
    /// use kessel_crdt::history::RecordSource;
    /// use kessel_crdt::codec::format::RecordIndex;
    /// /// The host's records, for the full API.
    /// struct Records(Vec<Vec<u8>>);
    /// impl RecordSource for Records {
    ///     fn len(&self) -> u64 {
    ///         self.0.len() as u64
    ///     }
    ///     fn byte_len(&self) -> u64 {
    ///         self.0.iter().map(|r| r.len() as u64).sum()
    ///     }
    ///     fn is_empty(&self) -> bool {
    ///         self.0.is_empty()
    ///     }
    ///     fn read(&self, at: RecordIndex) -> Option<Vec<u8>> {
    ///         self.0.get(usize::try_from(at.0).ok()?).cloned()
    ///     }
    /// }
    /// # fn main() -> Result<(), kessel_crdt::easy::Refusal> {
    /// let (mut doc, _keys) = kessel_crdt::easy::TextDoc::single_writer()?;
    /// doc.insert(0, "hello")?;
    /// let (mut full, records) = match doc.into_parts() {
    ///     Ok(parts) => parts,
    ///     // the store was refused: the document came back with its pending change kept
    ///     Err((refusal, _doc)) => return Err(refusal),
    /// };
    /// // leave single-writer before this document syncs with other replicas
    /// #[cfg(feature = "unstable-multi-writer")]
    /// full.leave_single_replica(&Records(records))?;
    /// # Ok(())
    /// # }
    /// ```
    // the document itself comes back on a refused store, in the signature itself:
    // no alias hides it from the docs and the API record
    #[allow(clippy::result_large_err, clippy::type_complexity)]
    pub fn into_parts(mut self) -> Result<(Doc, Vec<Vec<u8>>), (Refusal, TextDoc)> {
        if let Err(e) = self.switch_not_out() {
            return Err((e, self));
        }
        if let Err(e) = self.store_pending() {
            return Err((e, self));
        }
        Ok((self.doc, self.records))
    }

    /// What changed since the last save (the records only: nothing is stored here), carrying
    /// `switch`, the cut's switch when this save cut (its generation is new, so it is a Replace).
    fn saved_records(&mut self, switch: Option<SwitchPending>) -> Save<'_> {
        let n = self.records.len();
        let last = self.saved.replace((self.generation, n));
        match last {
            Some((g, k)) if g == self.generation && switch.is_none() => Save::Append {
                generation: g,
                records: &self.records[k..],
            },
            _ => Save::Replace {
                generation: self.generation,
                records: &self.records,
                switch,
            },
        }
    }

    /// `MPCE-E584` while a cut's switch is out (handed to the host, not yet released).
    fn switch_not_out(&self) -> Result<(), Refusal> {
        if self.switch_out {
            return Err(Refusal::PurgeSwitchPending);
        }
        Ok(())
    }

    /// The stored text's length, its cache built from the document if it isn't.
    fn stored_len(&mut self) -> Result<usize, Refusal> {
        if self.stored.is_none() {
            self.stored = Some(self.doc.text(ROOT)?);
        }
        Ok(self.stored.as_ref().map_or(0, String::len))
    }

    /// One call: stored at once under [`Pacing::PerKeystroke`]; else checked against the current
    /// text by the full API's rules (refused: nothing changed) and joined to the pending change,
    /// storing the pending change first where the call would take it past its bound, and storing
    /// a call over the bound by itself alone, at once.
    fn commit(&mut self, hunks: Vec<Hunk>) -> Result<(), Refusal> {
        if self.pacing == Pacing::PerKeystroke {
            self.stored = None;
            return self.store(hunks);
        }
        let s_len = self.stored_len()?;
        let identity;
        let pieces: &[Piece] = match &self.pending {
            None => {
                identity = [Piece::Keep(0, s_len)];
                &identity
            }
            Some(p) => p,
        };
        let s = self.stored.as_deref().unwrap_or_default(); // cached by stored_len() above
        check_hunks(pieces, s, &hunks)?;
        let next = splice_pieces(pieces, &hunks);
        let (bytes, n) = measure(&next, s_len);
        if bytes <= self.bound.0 && n <= self.bound.1 {
            self.join(next, n);
            return Ok(());
        }
        // past the bound: the pending change is stored first (a store point); refused, the call is
        // E1053, nothing taken
        if let Err(e) = self.store_pending() {
            return Err(Refusal::EasyPendingFull {
                last_save: Box::new(e),
            });
        }
        let call_bytes: usize = hunks.iter().map(|h| h.insert.len()).sum();
        let call_hunks = hunks
            .iter()
            .filter(|h| h.start < h.end || !h.insert.is_empty())
            .count();
        if call_bytes > self.bound.0 || call_hunks > self.bound.1 {
            // over the bound by itself (a big paste): stored alone, at once; its hunks are in the
            // stored text's coordinates now
            self.store(hunks)?;
            self.stored = None;
            return Ok(());
        }
        let s_len = self.stored_len()?;
        let next = splice_pieces(&[Piece::Keep(0, s_len)], &hunks);
        let (_, n) = measure(&next, s_len);
        self.join(next, n);
        Ok(())
    }

    /// An empty call (nothing inserted, nothing deleted) at `at`: it changes nothing and stores
    /// nothing, but `at` is checked against the current text (the pending change included) as a
    /// non-empty call's offset is, under both pacings: off a char boundary or past the end is
    /// `MPCE-E189`.
    fn check_empty(&mut self, at: usize) -> Result<(), Refusal> {
        let s_len = self.stored_len()?;
        let identity;
        let pieces: &[Piece] = match &self.pending {
            None => {
                identity = [Piece::Keep(0, s_len)];
                &identity
            }
            Some(p) => p,
        };
        let s = self.stored.as_deref().unwrap_or_default(); // cached by stored_len() above
        check_hunks(
            pieces,
            s,
            &[Hunk {
                start: at,
                end: at,
                insert: String::new(),
            }],
        )
    }

    /// The pending change is `next`, of `n` hunks: none, and nothing is pending.
    fn join(&mut self, next: Vec<Piece>, n: usize) {
        if n == 0 {
            self.pending = None;
            self.refused = None;
        } else {
            self.pending = Some(next);
        }
    }

    /// A store point: the pending change stored as one change. Refused, the change stays pending
    /// whole and the refusal is kept for [`TextDoc::has_pending`]; a store that succeeds clears it.
    fn store_pending(&mut self) -> Result<(), Refusal> {
        if self.pending.is_none() {
            return Ok(());
        }
        // the stored text the pieces are over, read from the document when not cached (never a
        // default)
        if let Err(e) = self.stored_len() {
            self.refused = Some(e.clone());
            return Err(e);
        }
        let (Some(pending), Some(s)) = (&self.pending, self.stored.as_deref()) else {
            return Ok(());
        };
        let now = compose(pending, s);
        let hunks = pending_hunks(pending, s.len());
        if let Err(e) = self.store(hunks) {
            self.refused = Some(e.clone());
            return Err(e);
        }
        self.pending = None;
        self.refused = None;
        self.stored = Some(now);
        Ok(())
    }

    /// One stored change: the full API's `edit_as`, its records written. It never cuts: a cut that
    /// is due waits for the next save ([`TextDoc::save`], [`TextDoc::save_at`]).
    fn store(&mut self, hunks: Vec<Hunk>) -> Result<(), Refusal> {
        let edit = [Edit::Text {
            root: ROOT.into(),
            hunks,
        }];
        let c = self.doc.edit_as(
            self.agent,
            &edit,
            &EditOptions::default(),
            &Recs(&self.records),
        )?;
        if let Some(r) = c.record {
            self.records.push(r.into_vec());
            self.tail += 1;
        }
        if let Some(r) = c.stable_record {
            self.records.push(r.into_vec());
        }
        Ok(())
    }

    /// Whether the records since the last cut have reached the cadence.
    fn cut_due(&self) -> bool {
        self.tail >= cadence_t(self.doc.meter().events)
    }

    /// The cut, if one is due (the records since the last cut have reached the cadence): a fork at
    /// the current version, its cut, then the adopt; the new generation becomes the records, and
    /// the adopt's switch, now out, comes back for the save to hand out in its Replace. `Ok(None)`
    /// when none is due, or the store keeps a history archive (never cut here); an `Err` when the
    /// cut failed (the old generation stays, nothing is replaced, and the next save tries again).
    /// Outside the tests only [`TextDoc::save`] and [`TextDoc::save_at`] call it, and each hands the
    /// switch out.
    fn cut_if_due(&mut self) -> Result<Option<SwitchPending>, Refusal> {
        if !self.cut_due() {
            return Ok(None);
        }
        // the store keeps a history archive, as its own record 0 says: the cut's record 0 would name
        // the records it drops, and nothing here hands those to the host
        #[cfg(feature = "unstable-history-archive")]
        if self.doc.has_archive() {
            return Ok(None);
        }
        let src = Recs(&self.records);
        let fork = self.doc.fork(None, self.keys.cut_nonce(self.generation))?;
        let mut cut = fork.cut(&src)?;
        let planted = false;
        let Some(recs) = cut.records().filter(|_| !planted) else {
            return Err(Refusal::Invariant {
                name: "cut without records",
            });
        };
        let mut gen: Vec<Vec<u8>> = recs.iter().map(|r| r.as_bytes().to_vec()).collect();
        let done = self.doc.adopt_cut(&mut cut, &src)?;
        for r in done.resealed {
            gen.push(r.into_vec());
        }
        drop(fork);
        drop(cut);
        self.records = gen;
        self.generation += 1;
        self.tail = 0;
        self.switch_out = true;
        Ok(Some(done.switch))
    }
}

/// The file format's chunk header: magic, kind, generation, record count.
const MAGIC: [u8; 8] = *b"\xFFKSLREC1";
const REPLACE: u8 = 1;
const APPEND: u8 = 2;
const HEADER: usize = 8 + 1 + 8 + 4;

/// Write `save` to `w` as one chunk: a header (magic, kind, generation, record count), then each
/// record as a u32 little-endian length and its bytes. A [`Save::Replace`] starts a new file; a
/// [`Save::Append`] is appended to its generation's file.
///
/// ```
/// use kessel_crdt::easy::{read_records, write_records, TextDoc};
/// # fn main() -> Result<(), kessel_crdt::easy::Refusal> {
/// let (mut doc, _keys) = TextDoc::single_writer()?;
/// doc.insert(0, "hi")?;
/// let mut file = Vec::new();
/// write_records(&mut file, &doc.save()?).expect("write");
/// let (_generation, records) = read_records(&file)?;
/// assert_eq!(records, doc.records());
/// # Ok(())
/// # }
/// ```
pub fn write_records(w: &mut impl Write, save: &Save<'_>) -> std::io::Result<()> {
    let (kind, generation, records) = match save {
        Save::Append {
            generation,
            records,
        } => (APPEND, *generation, *records),
        Save::Replace {
            generation,
            records,
            ..
        } => (REPLACE, *generation, *records),
    };
    let count = u32::try_from(records.len())
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "too many records"))?;
    w.write_all(&MAGIC)?;
    w.write_all(&[kind])?;
    w.write_all(&generation.to_le_bytes())?;
    w.write_all(&count.to_le_bytes())?;
    for r in records {
        let n = u32::try_from(r.len()).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "record too large")
        })?;
        w.write_all(&n.to_le_bytes())?;
        w.write_all(r)?;
    }
    Ok(())
}

/// The generation and records of a file [`write_records`] wrote. A Replace chunk starts over (an
/// appended Replace supersedes what came before it); an Append chunk must follow its
/// generation's. A file that ends inside a chunk header, a length or a record is
/// `MPCE-E562 store_torn`, naming the record it ends in: the file ends inside a record; drop the
/// partial tail and reopen. A chunk that isn't one, a Replace of no records, or an Append of
/// another generation, is `MPCE-E561 store_corrupt`.
///
/// It takes the whole store file in memory, which is fine at the sizes the easy path targets.
///
/// ```
/// use kessel_crdt::easy::{read_records, write_records, TextDoc};
/// # fn main() -> Result<(), kessel_crdt::easy::Refusal> {
/// let (mut doc, _keys) = TextDoc::single_writer()?;
/// doc.insert(0, "hi")?;
/// let saved = doc.generation();
/// let mut file = Vec::new();
/// write_records(&mut file, &doc.save()?).expect("write");
/// // the host checks the generation it reads back against the one it saved
/// let (generation, records) = read_records(&file)?;
/// assert_eq!(generation, saved, "the file holds the generation that was saved");
/// assert_eq!(records, doc.records());
/// // a file cut off inside a record is refused: drop the partial tail and reopen
/// let torn = read_records(&file[..file.len() - 1]).unwrap_err();
/// assert_eq!(torn.code().0, "MPCE-E562");
/// # Ok(())
/// # }
/// ```
pub fn read_records(bytes: &[u8]) -> Result<(u64, Vec<Vec<u8>>), Refusal> {
    let mut out: Vec<Vec<u8>> = Vec::new();
    let mut generation: Option<u64> = None;
    let mut at = 0usize;
    let torn = |out: Vec<Vec<u8>>, generation: Option<u64>| {
        let _ = generation;
        Err(Refusal::StoreTorn {
            record: RecordIndex(out.len() as u64),
        })
    };
    if bytes.is_empty() {
        return torn(out, generation);
    }
    while at < bytes.len() {
        let Some(h) = bytes.get(at..at + HEADER) else {
            return torn(out, generation);
        };
        let corrupt = Refusal::StoreCorrupt {
            record: RecordIndex(out.len() as u64),
        };
        if h[..8] != MAGIC {
            return Err(corrupt);
        }
        let g = u64::from_le_bytes(h[9..17].try_into().unwrap_or_default());
        let n = u32::from_le_bytes(h[17..21].try_into().unwrap_or_default());
        match h[8] {
            // a Replace of no records is no document: every honest store's Replace holds at least
            // its first record (create writes it, a cut rewrites them all)
            REPLACE if n > 0 => {
                out.clear();
                generation = Some(g);
            }
            APPEND if generation == Some(g) => {}
            _ => return Err(corrupt),
        }
        at += HEADER;
        for _ in 0..n {
            let Some(l) = bytes.get(at..at + 4) else {
                return torn(out, generation);
            };
            let l = u32::from_le_bytes(l.try_into().unwrap_or_default()) as usize;
            let Some(r) = bytes.get(at + 4..at + 4 + l) else {
                return torn(out, generation);
            };
            out.push(r.to_vec());
            at += 4 + l;
        }
    }
    match generation {
        Some(g) => Ok((g, out)),
        None => torn(out, generation),
    }
}

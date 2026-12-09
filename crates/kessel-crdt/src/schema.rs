//! Roots, kinds and the host's own check on each edit ([`SchemaHook`]).

use crate::refusal::Refusal;
use crate::structured::{Key, Value};
use crate::{AgentId, EventId};

/// What a root holds. A root can't hold a document, a value can't hold a document, and
/// nothing the engine decodes can name one. Nested roots are later and are roots of
/// this document.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RootKind {
    /// Plain text: a FugueMax list of Unicode scalars.
    Text,
    /// A keyed movable list: elements with a caller-chosen, never-reused key, a position
    /// register, a value register and an existence state.
    MovableList,
    /// A map from string keys to values, the last write wins per key.
    Map,
}

/// One root: a name and a kind. Names are 1 to 64 bytes, unique in a schema, without NUL
/// or `/` (`/` is kept for layouts that nest roots by name).
///
/// `#[non_exhaustive]`: built with [`Root::new`] and the `with_*` setters.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Root {
    /// The root's name.
    pub name: String,
    /// What it holds.
    pub kind: RootKind,
}

/// A document's roots, fixed when it is created (the host's pack schema). Every read and
/// write names a root by its name; an unknown name is `MPCE-E191` and a wrong kind
/// `MPCE-E192`, never a panic.
///
/// `#[non_exhaustive]`: built from `Schema::default()` and the `with_*` setters.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct Schema {
    /// The roots, in schema order.
    pub roots: Vec<Root>,
}

impl Root {
    /// A root named `name` holding `kind`.
    pub fn new(name: impl Into<String>, kind: RootKind) -> Root {
        Root {
            name: name.into(),
            kind,
        }
    }

    /// With this name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// With this kind.
    pub fn with_kind(mut self, kind: RootKind) -> Self {
        self.kind = kind;
        self
    }
}

impl Schema {
    /// Its heap, exactly: the roots' vector by capacity and each name's string by capacity (the
    /// document's meter, `Engine::meter`).
    pub(crate) fn heap_bytes(&self) -> u64 {
        (self.roots.capacity() * std::mem::size_of::<Root>()
            + self.roots.iter().map(|r| r.name.capacity()).sum::<usize>()) as u64
    }

    /// With `root` appended (schema order is the order added).
    pub fn with_root(mut self, root: Root) -> Self {
        self.roots.push(root);
        self
    }

    /// With exactly these roots.
    pub fn with_roots(mut self, roots: Vec<Root>) -> Self {
        self.roots = roots;
        self
    }
}

/// One op as the schema hook sees it. It holds the op and
/// nothing about concurrent state.
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub enum OpView<'a> {
    /// A text insertion of `text` into `root`.
    TextInsert {
        /// The root.
        root: &'a str,
        /// The inserted scalars.
        text: &'a str,
    },
    /// A list element insert.
    #[doc(hidden)]
    ListInsert {
        /// The root.
        root: &'a str,
        /// The element's key.
        key: &'a Key,
        /// Its first value.
        value: &'a Value,
    },
    /// A list value set (it carries its element's key).
    #[doc(hidden)]
    ListSet {
        /// The root.
        root: &'a str,
        /// The element's key.
        key: &'a Key,
        /// The new value.
        value: &'a Value,
    },
    /// A map set.
    #[doc(hidden)]
    MapSet {
        /// The root.
        root: &'a str,
        /// The map key.
        key: &'a str,
        /// The new value.
        value: &'a Value,
    },
    /// A list element's drop (never restorable). With
    /// [`CausalPast::origin`], a host can allow drops only in its own local edits (the owner's
    /// verb) and refuse them in a client's update.
    #[doc(hidden)]
    ListDrop {
        /// The root.
        root: &'a str,
        /// The element's key.
        key: &'a Key,
    },
    /// Any other op (move, delete, undel, map delete, text delete): only its root.
    Other {
        /// The root.
        root: &'a str,
    },
}

/// Sealed: implemented only by this crate's types, so methods can be added later.
pub trait CausalPast: crate::sealed::Sealed {
    /// The op's author.
    fn author(&self) -> AgentId;

    /// The op's event ID.
    fn event(&self) -> EventId;

    /// Where the op comes from: a local edit, a client's update, a
    /// relayed update, or a record of the host's own store being loaded.
    fn origin(&self) -> OpOrigin;
}

/// Where an op the hook sees comes from ([`CausalPast::origin`]).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OpOrigin {
    /// `Engine::edit_as` on this replica.
    Local,
    /// An update admitted with `Admission::Client` (feature `unstable-multi-writer`).
    Client,
    /// An update admitted with `Admission::Relay` (feature `unstable-multi-writer`): the host's own replicas. **The hook never
    /// sees it** (its events passed the hook at admission).
    Relay,
    /// A record of the host's store, replayed by `Engine::load`. **The hook never sees it**:
    /// a stored change was checked when it was made or admitted and is never re-checked on
    /// load, so a hook that tightens later can't refuse an old record. Kept so a
    /// host's own replay code can name it.
    Store,
    /// An update admitted with `Admission::Peer`: a replica outside the host. Checked.
    Peer,
}

/// The host's per-op schema check: pack rules such as key format, value size,
/// no NUL.
///
/// The host implements it. A method added to it later has a default body, so an implementation
/// outside the crate keeps compiling.
pub trait SchemaHook: Send + Sync {
    /// Check op `index` of a batch. `Err` refuses the whole batch.
    fn check(&self, index: usize, op: OpView<'_>, past: &dyn CausalPast) -> Result<(), Refusal>;
}

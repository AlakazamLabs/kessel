//! The decoder bounds.

/// Bounds the decoder enforces on every input, before allocating. The host
/// chooses the values; [`DEFAULT_LIMITS`] (= `Limits::default()`) holds the initial ones.
///
/// `#[non_exhaustive]`: a host builds one from the default and the `with_*` setters, e.g.
/// `Limits::default().with_frame_bytes(1 << 20)`, so a bound added later never breaks its
/// build. The fields stay public to read.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Largest wire frame (an update, a version), in bytes. **Set by the host** (there is
    /// no engine default), at least [`Limits::FLOOR`]'s. Store records have
    /// their own bound, [`Self::record_bytes`]; version vectors have [`Self::vv_part_bytes`].
    pub frame_bytes: usize,
    /// The decoder's count per update: 65,536. Despite the name it counts an update's roots, its
    /// runs, its segments in total and each of its tables, not the scalars inside a segment (a
    /// 4,096-scalar insert loads at 16). A segment's size is bounded by
    /// [`Self::string_bytes_per_op`] and [`Self::record_bytes`].
    pub events_per_update: u32,
    /// Not enforced in this release.
    #[deprecated(
        note = "not enforced: a client update may carry only the client's own agent; the engine refuses a new run of any other agent (E177)"
    )]
    pub agents_per_client_update: u32,
    /// Distinct authors per update in a host's re-encoded relay (a relay batch's authors), at
    /// least [`Limits::FLOOR`]'s. It bounds nothing else: a version vector's entries and a
    /// version's IDs are bounded by their bytes alone.
    pub agents_per_relay: u32,
    /// Parents per event: 16.
    pub parents_per_event: u32,
    /// String bytes per op: 4 MiB.
    pub string_bytes_per_op: usize,
    /// Bytes of a root name: 256.
    pub root_name_bytes: usize,
    /// Not enforced in this release.
    pub nesting_depth: u32,
    /// The document's size budget B, in content bytes, per pack (Markdown: 4 MiB): the bound on
    /// `kessel-crdt`'s `Engine::doc_bytes` (the UTF-8 bytes of text and of list and map values its
    /// store holds, live and deleted, not yet erased). A **client's** update that would take it past
    /// this is refused `MPCE-E961`, nothing changed; a peer's update, a relay, the host's own edits
    /// and a load are metered (`Meter::doc_bytes_above_budget`), never refused, so a replica's
    /// state never depends on its budget. Client updates admitted at once on several replicas end
    /// at most replicas × [`Self::frame_bytes`] past it once merged, under the host's
    /// one-unacknowledged-update backpressure; the host's own edits are outside that bound.
    pub live_doc_bytes: usize,
    /// Allocation per input byte (64) …
    pub alloc_per_input_byte: usize,
    /// … plus this constant (4 KiB).
    pub alloc_slack: usize,
    /// Base age for inline integration, in runs: 10^4.
    pub base_age_runs: u64,
    /// Base age for inline integration, in seconds: 24 h.
    pub base_age_secs: u64,
    /// Largest store record (a log record, a checkpoint, a compaction marker, the header),
    /// header to checksum, in bytes: 64 MiB. It bounds records on
    /// decode and so on encode (every encoder decodes what it wrote), for a store's load and
    /// for `checkpoint()`; over it is `MPCE-E171 frame_too_large`. Wire frames keep
    /// [`Self::frame_bytes`].
    /// A host keeps it at least `frame_bytes`, since a change's
    /// log record holds what its update holds plus its metadata.
    pub record_bytes: usize,
    /// The part size a checkpoint is cut at when it takes several records: each
    /// record, header to checksum, at most this, and at most [`Self::record_bytes`]: 16 MiB.
    /// The engine stores it in the cut, and a load re-splits with the stored value, never this
    /// one, so a changed value affects only new cuts.
    pub checkpoint_part_bytes: usize,
    /// The largest version-vector frame (a kind-2 single form, or a kind-4 "vv range" part),
    /// in bytes: 64 KiB. Requesters cut their vector's parts at, and receivers decode vector
    /// frames under, [`Limits::vv_part_limit`]: the smallest of this, `FLOOR.vv_part_bytes` and
    /// [`Self::frame_bytes`], so at a host whose limits are at least [`Limits::FLOOR`] it is
    /// exactly `FLOOR.vv_part_bytes`, and every such host takes every part any other sends.
    /// The entries in a frame are bounded by its bytes only (2 B each at least).
    pub vv_part_bytes: usize,
}

/// The initial bounds. `frame_bytes` and `live_doc_bytes` are placeholders the
/// host must set; the host's own limits are the ones in force.
// the crate itself must still construct the deprecated `agents_per_client_update`
#[allow(deprecated)]
pub const DEFAULT_LIMITS: Limits = Limits {
    frame_bytes: 4_194_304,
    events_per_update: 65_536,
    agents_per_client_update: 1,
    agents_per_relay: 65_536,
    parents_per_event: 16,
    string_bytes_per_op: 4_194_304,
    root_name_bytes: 256,
    nesting_depth: 32,
    live_doc_bytes: 4_194_304,
    alloc_per_input_byte: 64,
    alloc_slack: 4_096,
    base_age_runs: 10_000,
    base_age_secs: 86_400,
    record_bytes: 67_108_864,
    checkpoint_part_bytes: 16_777_216,
    vv_part_bytes: 65_536,
};

impl Default for Limits {
    /// [`DEFAULT_LIMITS`].
    fn default() -> Self {
        DEFAULT_LIMITS
    }
}

impl Limits {
    /// The interop floor: the least limits every valid
    /// host accepts. A host's limits are valid iff each floored field is at least this one's
    /// ([`Limits::check`]); a document refuses below-floor limits (`MPCE-E985`). The floored
    /// fields:
    /// `frame_bytes` 4 MiB, `events_per_update` 65,536, `agents_per_relay` 64 (a relay batch's
    /// authors) and `vv_part_bytes` 64 KiB. The other fields are [`DEFAULT_LIMITS`]' and are
    /// not a floor.
    pub const FLOOR: Limits = Limits {
        frame_bytes: 4_194_304,
        events_per_update: 65_536,
        agents_per_relay: 64,
        vv_part_bytes: 65_536,
        ..DEFAULT_LIMITS
    };

    /// `Ok` if every floored field is at least [`Limits::FLOOR`]'s, else the first field below
    /// it, by name.
    pub const fn check(&self) -> Result<(), &'static str> {
        let f = Limits::FLOOR;
        if self.frame_bytes < f.frame_bytes {
            Err("frame_bytes")
        } else if self.events_per_update < f.events_per_update {
            Err("events_per_update")
        } else if self.agents_per_relay < f.agents_per_relay {
            Err("agents_per_relay")
        } else if self.vv_part_bytes < f.vv_part_bytes {
            Err("vv_part_bytes")
        } else {
            Ok(())
        }
    }

    /// The version-vector frame size these limits cut at and decode under: the smallest of
    /// [`Self::vv_part_bytes`], `FLOOR.vv_part_bytes` and [`Self::frame_bytes`]
    /// (`FLOOR.vv_part_bytes` exactly at valid limits).
    pub const fn vv_part_limit(&self) -> usize {
        let mut v = self.vv_part_bytes;
        if Limits::FLOOR.vv_part_bytes < v {
            v = Limits::FLOOR.vv_part_bytes;
        }
        if self.frame_bytes < v {
            v = self.frame_bytes;
        }
        v
    }

    /// The bounds a store's log record body decodes under, and a request of several parts is
    /// checked under: these, with only the cut bounds
    /// ([`Self::frame_bytes`], [`Self::events_per_update`], [`Self::agents_per_relay`]) lifted to
    /// the record's bound (the larger of [`Self::record_bytes`] and `frame_bytes`). One request is
    /// one record, so a log record may hold what one update can't. The allocation budget per input
    /// byte, `record_bytes` itself and every other bound are unchanged.
    pub const fn record_limits(&self) -> Limits {
        let bound = if self.record_bytes > self.frame_bytes {
            self.record_bytes
        } else {
            self.frame_bytes
        };
        let count = if bound > u32::MAX as usize {
            u32::MAX
        } else {
            bound as u32
        };
        self.with_frame_bytes(bound)
            .with_events_per_update(count)
            .with_agents_per_relay(count)
    }

    /// This bound with [`Self::vv_part_bytes`] set to `v`.
    pub const fn with_vv_part_bytes(mut self, v: usize) -> Self {
        self.vv_part_bytes = v;
        self
    }

    /// This bound with [`Self::frame_bytes`] set to `v`.
    pub const fn with_frame_bytes(mut self, v: usize) -> Self {
        self.frame_bytes = v;
        self
    }

    /// This bound with [`Self::events_per_update`] set to `v`.
    pub const fn with_events_per_update(mut self, v: u32) -> Self {
        self.events_per_update = v;
        self
    }

    /// This bound with [`Self::agents_per_client_update`] set to `v`. **Deprecated**, as that
    /// field: not enforced in this release.
    #[deprecated(
        note = "not enforced: a client update may carry only the client's own agent; the engine refuses a new run of any other agent (E177)"
    )]
    // the setter writes the deprecated field
    #[allow(deprecated)]
    pub const fn with_agents_per_client_update(mut self, v: u32) -> Self {
        self.agents_per_client_update = v;
        self
    }

    /// This bound with [`Self::agents_per_relay`] set to `v`.
    pub const fn with_agents_per_relay(mut self, v: u32) -> Self {
        self.agents_per_relay = v;
        self
    }

    /// This bound with [`Self::parents_per_event`] set to `v`.
    pub const fn with_parents_per_event(mut self, v: u32) -> Self {
        self.parents_per_event = v;
        self
    }

    /// This bound with [`Self::string_bytes_per_op`] set to `v`.
    pub const fn with_string_bytes_per_op(mut self, v: usize) -> Self {
        self.string_bytes_per_op = v;
        self
    }

    /// This bound with [`Self::root_name_bytes`] set to `v`.
    pub const fn with_root_name_bytes(mut self, v: usize) -> Self {
        self.root_name_bytes = v;
        self
    }

    /// This bound with [`Self::nesting_depth`] set to `v`.
    pub const fn with_nesting_depth(mut self, v: u32) -> Self {
        self.nesting_depth = v;
        self
    }

    /// This bound with [`Self::live_doc_bytes`] set to `v`.
    pub const fn with_live_doc_bytes(mut self, v: usize) -> Self {
        self.live_doc_bytes = v;
        self
    }

    /// This bound with [`Self::alloc_per_input_byte`] set to `v`.
    pub const fn with_alloc_per_input_byte(mut self, v: usize) -> Self {
        self.alloc_per_input_byte = v;
        self
    }

    /// This bound with [`Self::alloc_slack`] set to `v`.
    pub const fn with_alloc_slack(mut self, v: usize) -> Self {
        self.alloc_slack = v;
        self
    }

    /// This bound with [`Self::base_age_runs`] set to `v`.
    pub const fn with_base_age_runs(mut self, v: u64) -> Self {
        self.base_age_runs = v;
        self
    }

    /// This bound with [`Self::base_age_secs`] set to `v`.
    pub const fn with_base_age_secs(mut self, v: u64) -> Self {
        self.base_age_secs = v;
        self
    }

    /// This bound with [`Self::record_bytes`] set to `v`.
    pub const fn with_record_bytes(mut self, v: usize) -> Self {
        self.record_bytes = v;
        self
    }

    /// This bound with [`Self::checkpoint_part_bytes`] set to `v`.
    pub const fn with_checkpoint_part_bytes(mut self, v: usize) -> Self {
        self.checkpoint_part_bytes = v;
        self
    }
}

//! The fuzz rig's entry to the store's load path (cargo-fuzz's `cfg(fuzzing)`; never in a normal build).
//! The fuzz harness's store-load target (the harness is not part of this package) splits its
//! input into entries and calls [`load`] under
//! the counting allocator, then [`check`] for the load's properties.

use crate::codec::DEFAULT_LIMITS;

use super::{load as load_store, MemSource};
use crate::admit::DigestKey;
use crate::refusal::Refusal;

const KEY: DigestKey = DigestKey::from_bytes([0x5A; 32]);

/// A refused load: its code, the record it names, and the valid prefix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refused {
    /// `MPCE-E560`…`E565`, `E571`, `E572`, `E575`…`E579`, `E1083`, or another code (a bug: a keyless load
    /// refuses only with those).
    pub code: &'static str,
    /// The record named.
    pub record: Option<u64>,
    /// The valid prefix.
    pub valid_prefix: u64,
}

fn code(r: &Refusal) -> &'static str {
    match r {
        Refusal::StoreNewer { .. } | Refusal::StoreNewerFeatures { .. } => "MPCE-E560",
        Refusal::StoreCorrupt { .. } => "MPCE-E561",
        // a whole record over the default limits: no input a fuzzer makes is that long
        Refusal::StoreRecordOverLimit { .. } => "MPCE-E1083",
        Refusal::StoreTorn { .. } => "MPCE-E562",
        Refusal::LoadCheck { .. } => "MPCE-E563",
        Refusal::WrongEngine => "MPCE-E564",
        Refusal::CheckpointIncomplete { .. } => "MPCE-E565",
        Refusal::RecordMac { .. } => "MPCE-E575",
        Refusal::RecordKindMismatch { .. } => "MPCE-E577",
        Refusal::UnstampedStoreRefused => "MPCE-E578",
        Refusal::StoreKeysWrong if !false => "MPCE-E571",
        // raised by a keyless load too (`load_with`, `Mode::Load`): a record's walk
        // over its ceiling (every load has one), an S record that moves S back, and a stamped log
        // record naming another S record than the latest before it
        Refusal::LoadWalkCeiling { .. } => "MPCE-E572",
        Refusal::StableRecordRegressed { .. } => "MPCE-E576",
        Refusal::SIndexInvalid { .. } => "MPCE-E579",
        _ => "other",
    }
}

/// On this thread, checkpoint MACs aren't checked, so a hostile checkpoint's body reaches the load
/// under a store's own header and secret (no store opens with no secret).
pub fn skip_macs(on: bool) {
    super::MAC_SKIPPED.with(|c| c.set(on));
}

/// Load `entries` (one record each) under the default limits: the records loaded, or the
/// refusal.
pub fn load(entries: &[Vec<u8>]) -> Result<u64, Refused> {
    match load_store(KEY, &DEFAULT_LIMITS, None, &MemSource(entries.to_vec())) {
        Ok((_, rep)) => Ok(rep.records),
        Err(f) => Err(Refused {
            code: code(&f.refusal),
            record: f.record.map(|r| r.0),
            valid_prefix: f.valid_prefix,
        }),
    }
}

/// The load allocation bound for `entries`: the codec's per-entry bound plus the store's
/// share per input byte (`store::pt::LOAD_BYTES_PER_BYTE`, measured).
pub fn alloc_bound(entries: &[Vec<u8>]) -> usize {
    entries
        .iter()
        .map(|e| {
            crate::codec::alloc_bound(e.len(), &DEFAULT_LIMITS)
                .saturating_add(LOAD_BYTES_PER_BYTE.saturating_mul(e.len()))
        })
        .sum()
}

/// Allocation per input byte the store adds to the codec's bound (see `store::pt`).
pub const LOAD_BYTES_PER_BYTE: usize = super::LOAD_BYTES_PER_BYTE;

/// The load's properties on `entries`, as a panic naming the property (never input bytes):
/// - an accepted store re-encodes to exactly its entries, and its prefix without
///   the last entry loads too, unless that last entry is inside the last purge's new generation
///   (restated for a purge's new generation; old: every accepted store's prefix was checked; new: not when the cut is
///   below `Store::gen_end`). The generation is the purge's record, its marker(s) and its S record,
///   switched in whole or not at all, so its own prefixes are not states a host leaves. The
///   loader can't tell a purge that rewrote nothing from one whose marker was cut off, so a store
///   whose LAST record is a purge with no marker after it is not checked here either: exactly
///   that case, and nothing else (`store::seed_corpus_check`'s row
///   `gen_end_excludes_only_a_generation_or_a_last_record_purge`, counted on the seeds and the
///   committed fixtures). What this no longer checks there (a crash state cut inside a purge's
///   writes) is covered by the write-order row
///   (`a_prefix_of_a_loaded_store_reopens_at_every_cut_in_write_order`) and the recovery rows
///   (`recovery_rows_for_seed_09_1_s_refused_cut`,
///   `as_one_atomic_transaction_every_commit_of_seed_09_1_s_writer_opens`). A later format change
///   that stores a purge's rewrite count is the way to narrow it again;
pub fn check(entries: &[Vec<u8>]) {
    let n = entries.len() as u64;
    let src = MemSource(entries.to_vec());
    match load_store(KEY, &DEFAULT_LIMITS, None, &src) {
        Ok((s, _)) => {
            let again: Vec<Vec<u8>> = match s.encode_records(&src) {
                Ok(v) => v.into_iter().map(|c| c.into_vec()).collect(),
                Err(_) => panic!("store property violated: a loaded store doesn't re-encode"),
            };
            assert!(
                again == entries,
                "store property violated: save(load(b)) != b"
            );
            // a prefix that cuts into the last purge's new generation (its record, marker(s)
            // and S record, switched in whole or not at all) isn't checked
            let cut = entries.len().checked_sub(1);
            // a tests-only plant: the old property (no exclusion)
            let gen_end = if false { 0 } else { s.gen_end() };
            if let Some(cut) = cut.filter(|&c| c as u64 >= gen_end) {
                // a prefix that ends inside a checkpoint is refused loudly
                let inside = (cut as u64) <= s.checkpoint_records() && cut >= 2;
                match load(&entries[..cut]) {
                    Ok(_) => assert!(
                        !inside,
                        "store property violated: a prefix inside a checkpoint loads"
                    ),
                    Err(f) => assert!(
                        inside && f.code == "MPCE-E565" && f.valid_prefix == 1,
                        "store property violated: a prefix of a loaded store is refused"
                    ),
                }
            }
        }
        Err(f) => {
            let c = code(&f.refusal);
            assert!(
                c != "other",
                "store property violated: load refused with a non-store code"
            );
            assert!(
                f.valid_prefix < n,
                "store property violated: a refusal past the end"
            );
            // (inside a checkpoint's records, and for E565, the valid prefix is the header alone)
            assert!(
                f.record == Some(crate::codec::format::RecordIndex(f.valid_prefix))
                    || f.valid_prefix == 1,
                "store property violated: the record named isn't the prefix's end"
            );
            assert!(
                c != "MPCE-E562" || f.record.map(|r| r.0 + 1) == Some(n),
                "store property violated: a tear before the last record"
            );
            let cut = usize::try_from(f.valid_prefix).unwrap_or(usize::MAX);
            assert!(
                load(&entries[..cut]).is_ok(),
                "store property violated: the valid prefix doesn't load"
            );
        }
    }
}

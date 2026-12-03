//! The byte-level primitives every decoder uses: a bounds-checked reader, minimal varints,
//! bounded counts, UTF-8 strings, and the allocation budget.
//!
//! Nothing here indexes, unwraps or does unchecked arithmetic: reads go through `slice::get`,
//! offsets through saturating or checked operations, and every failure is a typed
//! [`DecodeRefusal`] carrying an absolute input offset (never input bytes).

use crate::codec::id::MAX_JS_SAFE;
use crate::codec::{DecodeRefusal, Limits};

/// The longest minimal varint of a u64: 10 bytes (the last carrying one bit).
pub(crate) const MAX_VARINT_BYTES: usize = 10;

/// A read position over one slice of the input. `base` is the slice's offset in the whole
/// input, so refusals report absolute offsets.
#[derive(Clone, Debug)]
pub(crate) struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
    base: usize,
}

impl<'a> Reader<'a> {
    /// A reader over `buf`, which starts at offset `base` of the input.
    pub(crate) fn new(buf: &'a [u8], base: usize) -> Reader<'a> {
        Reader { buf, pos: 0, base }
    }

    /// The absolute offset of the next byte.
    pub(crate) fn offset(&self) -> usize {
        self.base.saturating_add(self.pos)
    }

    /// Bytes left in this reader.
    pub(crate) fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    /// What is left, unread (for the planted check and for sub-readers).
    pub(crate) fn rest(&self) -> &'a [u8] {
        self.buf.get(self.pos..).unwrap_or(&[])
    }

    pub(crate) fn finish(&self) -> Result<(), DecodeRefusal> {
        match self.remaining() {
            0 => Ok(()),
            count => Err(DecodeRefusal::TrailingBytes { count }),
        }
    }

    /// One byte.
    pub(crate) fn u8(&mut self) -> Result<u8, DecodeRefusal> {
        let at = self.offset();
        let b = *self
            .buf
            .get(self.pos)
            .ok_or(DecodeRefusal::Truncated { at })?;
        self.pos = self.pos.saturating_add(1);
        Ok(b)
    }

    pub(crate) fn bytes(&mut self, n: usize) -> Result<&'a [u8], DecodeRefusal> {
        let at = self.offset();
        let end = self
            .pos
            .checked_add(n)
            .ok_or(DecodeRefusal::Truncated { at })?;
        let s = self
            .buf
            .get(self.pos..end)
            .ok_or(DecodeRefusal::Truncated { at })?;
        self.pos = end;
        Ok(s)
    }

    /// A sub-reader over the next `n` bytes, which this reader skips. `n` over the bytes
    /// remaining is `outer` (Truncated for a frame or record that the input cuts short;
    /// CountOverBound for a length inside one).
    pub(crate) fn sub(&mut self, n: usize, outer: bool) -> Result<Reader<'a>, DecodeRefusal> {
        let at = self.offset();
        if n > self.remaining() {
            return Err(if outer {
                DecodeRefusal::Truncated { at }
            } else {
                DecodeRefusal::CountOverBound {
                    bound: "bytes_remaining",
                }
            });
        }
        let s = self.bytes(n)?;
        Ok(Reader::new(s, at))
    }

    pub(crate) fn u16_le(&mut self) -> Result<u16, DecodeRefusal> {
        let s = self.bytes(2)?;
        match s {
            [a, b] => Ok(u16::from_le_bytes([*a, *b])),
            _ => Err(DecodeRefusal::Truncated { at: self.offset() }),
        }
    }

    pub(crate) fn u32_le(&mut self) -> Result<u32, DecodeRefusal> {
        let s = self.bytes(4)?;
        match s {
            [a, b, c, d] => Ok(u32::from_le_bytes([*a, *b, *c, *d])),
            _ => Err(DecodeRefusal::Truncated { at: self.offset() }),
        }
    }

    /// An unsigned LEB128 varint, **minimal**: no zero final byte after the
    /// first, at most 10 bytes, and the 10th at most 1. Anything else is `NonCanonical`.
    pub(crate) fn varint(&mut self) -> Result<u64, DecodeRefusal> {
        let at = self.offset();
        let mut v: u64 = 0;
        let mut shift: u32 = 0;
        for i in 0..MAX_VARINT_BYTES {
            let b = match self.u8() {
                Ok(b) => b,
                Err(_) => return Err(DecodeRefusal::Truncated { at }),
            };
            if i == MAX_VARINT_BYTES.saturating_sub(1) && b > 1 {
                return Err(DecodeRefusal::NonCanonical { at });
            }
            let low = u64::from(b & 0x7f);
            v |= low.checked_shl(shift).unwrap_or(0);
            if b & 0x80 == 0 {
                if b == 0 && i > 0 {
                    return Err(DecodeRefusal::NonCanonical { at });
                }
                return Ok(v);
            }
            shift = shift.saturating_add(7);
        }
        Err(DecodeRefusal::NonCanonical { at })
    }

    pub(crate) fn js(&mut self) -> Result<u64, DecodeRefusal> {
        let at = self.offset();
        let v = self.varint()?;
        if v > MAX_JS_SAFE {
            return Err(DecodeRefusal::IntOverJsSafe { at });
        }
        Ok(v)
    }

    /// A JS-safe varint that must be at least 1 (a length, an agent): 0 is `NonCanonical`
    /// (a value with no meaning has no canonical encoding).
    pub(crate) fn js_nonzero(&mut self) -> Result<u64, DecodeRefusal> {
        let at = self.offset();
        let v = self.js()?;
        if v == 0 {
            return Err(DecodeRefusal::NonCanonical { at });
        }
        Ok(v)
    }

    pub(crate) fn count(
        &mut self,
        min_entry: usize,
        limit: u64,
        bound: &'static str,
    ) -> Result<usize, DecodeRefusal> {
        let c = self.varint()?;
        bounded_count(c, self.remaining(), min_entry, limit, bound)
    }

    /// A length-prefixed UTF-8 string of 1..=`max` bytes, copied, charged to
    /// `budget` before the copy: [`Reader::str_view`]'s checks and charge, then the copy.
    pub(crate) fn string(
        &mut self,
        max: usize,
        bound: &'static str,
        budget: &mut Budget,
    ) -> Result<String, DecodeRefusal> {
        self.str_view(max, bound, budget).map(String::from)
    }

    pub(crate) fn str_view(
        &mut self,
        max: usize,
        bound: &'static str,
        budget: &mut Budget,
    ) -> Result<&'a str, DecodeRefusal> {
        self.str_view_from(1, max, bound, budget)
    }

    pub(crate) fn string_or_empty(
        &mut self,
        max: usize,
        bound: &'static str,
        budget: &mut Budget,
    ) -> Result<String, DecodeRefusal> {
        self.str_view_from(0, max, bound, budget).map(String::from)
    }

    /// [`Reader::str_view`] with the least length `min` (0 or 1): a shorter one is `NonCanonical`.
    fn str_view_from(
        &mut self,
        min: u64,
        max: usize,
        bound: &'static str,
        budget: &mut Budget,
    ) -> Result<&'a str, DecodeRefusal> {
        let at = self.offset();
        let n = self.varint()?;
        if n < min {
            return Err(DecodeRefusal::NonCanonical { at });
        }
        let n = usize::try_from(n).map_err(|_| DecodeRefusal::CountOverBound { bound })?;
        if n > max {
            return Err(DecodeRefusal::CountOverBound { bound });
        }
        if n > self.remaining() {
            return Err(DecodeRefusal::CountOverBound {
                bound: "bytes_remaining",
            });
        }
        let start = self.offset();
        let raw = self.bytes(n)?;
        let s = std::str::from_utf8(raw).map_err(|e| DecodeRefusal::BadUtf8 {
            at: start.saturating_add(e.valid_up_to()),
        })?;
        budget.charge(n)?;
        Ok(s)
    }
}

/// KN2's statement as a function: `c` entries of at least `min_entry` bytes fit in
/// `remaining` bytes and under `limit`, or the count is refused.
pub(crate) fn bounded_count(
    c: u64,
    remaining: usize,
    min_entry: usize,
    limit: u64,
    bound: &'static str,
) -> Result<usize, DecodeRefusal> {
    let fit = remaining.checked_div(min_entry.max(1)).unwrap_or(0);
    if c > limit {
        return Err(DecodeRefusal::CountOverBound { bound });
    }
    let c = usize::try_from(c).map_err(|_| DecodeRefusal::CountOverBound {
        bound: "bytes_remaining",
    })?;
    if c > fit {
        return Err(DecodeRefusal::CountOverBound {
            bound: "bytes_remaining",
        });
    }
    Ok(c)
}

/// The allocation budget of one decode: `alloc_per_input_byte · n + alloc_slack` bytes for an
/// n-byte input (by default 64·n + 4 KiB). Every allocation the decoder makes is charged here
/// **before** it is made, at its exact size; going over is refused (E168). The
/// counting-allocator tests and the fuzz harness check that the real allocations stay within
/// the same bound.
#[derive(Debug)]
pub(crate) struct Budget {
    left: usize,
}

impl Budget {
    /// The budget for an `n`-byte input under `limits`.
    pub(crate) fn for_input(n: usize, limits: &Limits) -> Budget {
        Budget {
            left: bound_for(n, limits),
        }
    }

    /// Charge `bytes`.
    pub(crate) fn charge(&mut self, bytes: usize) -> Result<(), DecodeRefusal> {
        self.left = self
            .left
            .checked_sub(bytes)
            .ok_or(DecodeRefusal::Amplification)?;
        Ok(())
    }

    /// A `Vec` with room for exactly `n` items, charged first ([`Budget::charge_vec`]).
    pub(crate) fn vec<T>(&mut self, n: usize) -> Result<Vec<T>, DecodeRefusal> {
        self.charge_vec::<T>(n)?;
        Ok(Vec::with_capacity(n))
    }

    /// Room for one more item in `v`, which will hold at most `max` (the peak bound): the
    /// capacity doubles from 16, never past `max`, each new capacity charged in
    /// full before it is reserved. So a vector holds about what was parsed, never what a count
    /// declared.
    pub(crate) fn grow<T>(&mut self, v: &mut Vec<T>, max: usize) -> Result<(), DecodeRefusal> {
        if v.len() < v.capacity() {
            return Ok(());
        }
        let cap = v.capacity().saturating_mul(2).max(16).min(max);
        if cap <= v.len() {
            return Err(DecodeRefusal::Amplification);
        }
        self.charge_vec::<T>(cap)?;
        v.reserve_exact(cap.saturating_sub(v.len()));
        Ok(())
    }

    /// What [`Budget::vec`] charges for `n` items of `T`, with nothing allocated (the streaming
    /// checkpoint reader charges what the full decode would allocate, so both refuse alike).
    pub(crate) fn charge_vec<T>(&mut self, n: usize) -> Result<(), DecodeRefusal> {
        let bytes = n
            .checked_mul(std::mem::size_of::<T>())
            .ok_or(DecodeRefusal::Amplification)?;
        self.charge(bytes)
    }
}

/// The decode bound for an `n`-byte input under `limits`, saturating.
pub fn bound_for(n: usize, limits: &Limits) -> usize {
    n.saturating_mul(limits.alloc_per_input_byte)
        .saturating_add(limits.alloc_slack)
}

/// Writes canonical bytes. Infallible: the encoders check their input first (or re-decode
/// what they wrote), so a `Writer` never has to refuse.
#[derive(Debug, Default)]
pub(crate) struct Writer {
    pub(crate) out: Vec<u8>,
}

impl Writer {
    pub(crate) fn u8(&mut self, b: u8) {
        self.out.push(b);
    }

    pub(crate) fn bytes(&mut self, b: &[u8]) {
        self.out.extend_from_slice(b);
    }

    /// The minimal LEB128 encoding of `v`.
    pub(crate) fn varint(&mut self, mut v: u64) {
        loop {
            let low = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                self.out.push(low);
                return;
            }
            self.out.push(low | 0x80);
        }
    }

    /// A length-prefixed byte string.
    pub(crate) fn lp(&mut self, b: &[u8]) {
        self.varint(b.len() as u64);
        self.bytes(b);
    }

    /// A writer with room for `n` bytes (one allocation, not several grown from empty).
    pub(crate) fn with_capacity(n: usize) -> Writer {
        Writer {
            out: Vec::with_capacity(n),
        }
    }

    /// A length-prefixed string of `n` zero bytes: what [`Writer::lp`] writes for `&vec![0; n]`,
    /// without the vector.
    pub(crate) fn lp_zeros(&mut self, n: usize) {
        self.varint(n as u64);
        self.out.resize(self.out.len().saturating_add(n), 0);
    }
}

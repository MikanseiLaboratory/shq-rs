//! Block semantics: DC prediction, dequantisation, AC decoding and the inverse DCT.
//!
//! This module implements §4.5–§4.9 and the exact arithmetic of §6.1–§6.3. The
//! summation order of the transform is part of the arithmetic (§6.2): rows accumulate
//! in increasing `u`, and the second pass accumulates rows in increasing `v`.
//!
//! # Precision mode (§6.5)
//!
//! The wrapper may flag a high-precision source (§3.4). A decoder may then also
//! reconstruct samples with three fraction bits: the same sums scaled by eight,
//! clamped to `0..=2047`, rounded half up, then shifted left by five; blocks without
//! AC use `clamp(D, 0, 255) << 8` in short-DC mode and `clamp(D, 0, 2047) << 5`
//! otherwise (§4.11, §6.5). This decoder produces 8-bit planes only, so the precise
//! planes are **not supported**; the bitstream itself is unaffected by the flag. The
//! arithmetic above is recorded here so that adding the path later does not require
//! reading §6.5 again.

use crate::Error;

#[cfg(target_arch = "x86_64")]
use crate::simd::avx2_available;

use crate::basis;
use crate::bits::BitReader;
use crate::tables::{self, AcSymbol, INTRA_QUANT, ZIGZAG};

/// The kind of a coded block (§4.9). The prefix codes are in §5.7.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockKind {
    /// A DC difference and AC symbols up to end-of-block: DC and AC dequantised,
    /// then the inverse DCT.
    Full,
    /// A DC difference only: every sample is replaced by the predictor's value.
    DcOnly,
    /// No bits at all: every sample is the predictor's value and the predictor is
    /// unchanged.
    Repeat,
}

/// One reconstructed 8×8 block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    /// The 64 samples in raster order, `8·y + x`.
    pub samples: [u8; 64],

    /// Whether the block carried at least one AC coefficient.
    ///
    /// A FULL block that ends at its first end-of-block symbol did not carry AC and
    /// is filled rather than transformed (§4.3, §6.3, §9.1).
    pub has_ac: bool,
}

/// The prediction and dequantisation state of one macroblock row.
///
/// Each plane has one DC predictor and all four are reset at the start of every row
/// (§4.5); no state crosses a row.
#[derive(Clone, Debug)]
pub struct Context {
    /// The AC dequantisation scale `100 − Q` (§4.3).
    ac_scale: i32,

    /// Whether short-DC mode is in force, from wrapper byte 6 (§3.4, §4.3).
    short_dc: bool,

    /// The DC predictors for planes 0 = Y, 1 = Cb, 2 = Cr and 3 = A (§4.5).
    ///
    /// The predictor wraps to 16 bits; negative values are possible and §6.3 gives
    /// the fill rule for them.
    predictors: [i16; 4],
}

impl Context {
    /// Creates a context for one macroblock row.
    ///
    /// `quality` is `Q` in 1..=99 and `short_dc` comes from wrapper byte 6.
    pub fn new(quality: u8, short_dc: bool) -> Self {
        let mut context = Self {
            ac_scale: 100 - i32::from(quality),
            short_dc,
            predictors: [0; 4],
        };

        context.reset();

        context
    }

    /// Resets every DC predictor to 1024, or to 128 in short-DC mode (§4.5).
    pub fn reset(&mut self) {
        self.predictors = [if self.short_dc { 128 } else { 1024 }; 4];
    }

    /// Decodes one block of `kind` for plane index `plane` (§4.7, §4.9).
    ///
    /// A [`BlockKind::Repeat`] block consumes no bits, which is also how a skipped
    /// macroblock's blocks are handled (§4.8).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] when the block's bits cross the end of the row
    /// chunk, when an AC code is invalid, when the AC scan position passes 63, or when
    /// `plane` is above three.
    pub fn decode_block(
        &mut self,
        reader: &mut BitReader<'_>,
        plane: usize,
        kind: BlockKind,
    ) -> Result<Block, Error> {
        if plane > 3 {
            return Err(Error::Invalid("block plane index is above three"));
        }

        match kind {
            BlockKind::Repeat => Ok(Block {
                samples: self.fill(plane),
                has_ac: false,
            }),
            BlockKind::DcOnly => {
                self.read_dc(reader, plane)?;

                Ok(Block {
                    samples: self.fill(plane),
                    has_ac: false,
                })
            }
            BlockKind::Full => {
                let dc = self.read_dc(reader, plane)?;
                let (mut coefficients, has_ac) = self.read_ac(reader)?;

                // §4.3, §6.1: the DC coefficient enters the same dequantisation
                // formula as the AC coefficients, with a fixed multiplier of 16, or
                // 128 in short-DC mode. Scan position 0 is never overwritten by AC
                // symbols, so writing it after them is equivalent.
                coefficients[0] = dequantise(i32::from(dc), self.dc_multiplier());

                // §6.3 lists DC-only, REPEAT and skipped blocks as filled. A FULL
                // block that carries no AC must be filled too: §4.3 says an encoder
                // chooses a multiple of eight for D "so that the decoder's truncating
                // fill reproduces it exactly", and §9.1 defines the AC mask as "1
                // where the sample came from a block reconstructed by the inverse
                // DCT (a block that carried AC)".
                // UNVERIFIED: §6.3 itself does not name the FULL-with-no-AC case.
                let samples = if has_ac {
                    inverse_dct(&coefficients)
                } else {
                    self.fill(plane)
                };

                Ok(Block { samples, has_ac })
            }
        }
    }

    /// Fills every sample from the plane's predictor, without transforming (§6.3).
    fn fill(&self, plane: usize) -> [u8; 64] {
        let predictor = self.predictors[plane];

        // §6.3: `clamp(D, 0, 255)` in short-DC mode, and
        // `min(255, max(0, D) >> 3)` otherwise. The clamp at zero follows the
        // reference; §8.3 notes that the standard may not define a negative
        // predictor.
        // UNVERIFIED: negative predictors (§8.3).
        let value = if self.short_dc {
            predictor.clamp(0, 255) as u8
        } else {
            (i32::from(predictor).max(0) >> 3).min(255) as u8
        };

        [value; 64]
    }

    /// Reads a DC difference, updates this plane's predictor and returns the new
    /// predictor (§4.5, §4.6).
    fn read_dc(&mut self, reader: &mut BitReader<'_>, plane: usize) -> Result<i16, Error> {
        // Alpha uses the luma table; the chroma tables apply only to planes 1 and 2
        // (§4.5).
        let chroma = plane == 1 || plane == 2;
        let size = tables::read_dc_size(reader, chroma)?;

        let difference = if size == 0 {
            0i32
        } else {
            // §4.6: `sz` bits follow, least significant bit first.
            let value = reader.read(u32::from(size))? as i32;
            let top_bit = 1i32 << (size - 1);

            if value & top_bit != 0 {
                value
            } else {
                value - ((1i32 << size) - 1)
            }
        };

        // §4.5: `pred = (pred − diff) as i16`, so the predictor wraps to 16 bits.
        self.predictors[plane] = (i32::from(self.predictors[plane]) - difference) as i16;

        Ok(self.predictors[plane])
    }

    /// Reads AC symbols up to end-of-block and dequantises each coefficient (§4.7).
    ///
    /// Returns the raster-order coefficient block and whether any coefficient was
    /// coded.
    fn read_ac(&mut self, reader: &mut BitReader<'_>) -> Result<([i16; 64], bool), Error> {
        let mut coefficients = [0i16; 64];
        let mut scan = 0usize;
        let mut has_ac = false;

        loop {
            match tables::read_ac_symbol(reader)? {
                AcSymbol::Eob => return Ok((coefficients, has_ac)),
                AcSymbol::Escape => {
                    // §5.3: a 6-bit run, then a 12-bit `level + 2048`, both LSB first.
                    // The sign is inside the 12-bit field, so no sign bit follows.
                    let run = reader.read(6)? as usize;
                    let level = reader.read(12)? as i32 - 2048;

                    scan += run + 1;
                    if scan > 63 {
                        return Err(Error::Invalid("AC scan index is above 63 (§3.9)"));
                    }

                    let index = usize::from(ZIGZAG[scan]);
                    coefficients[index] = dequantise(level, self.ac_multiplier(index));
                    has_ac = true;
                }
                AcSymbol::RunLevel { run, level } => {
                    // §4.7: a sign bit follows every table entry, 1 = negative.
                    let level = if reader.read(1)? == 1 {
                        -i32::from(level)
                    } else {
                        i32::from(level)
                    };

                    scan += usize::from(run) + 1;
                    if scan > 63 {
                        return Err(Error::Invalid("AC scan index is above 63 (§3.9)"));
                    }

                    let index = usize::from(ZIGZAG[scan]);
                    coefficients[index] = dequantise(level, self.ac_multiplier(index));
                    has_ac = true;
                }
            }
        }
    }

    /// The AC dequantisation multiplier for raster index `index` (§4.3, §6.1).
    fn ac_multiplier(&self, index: usize) -> i32 {
        i32::from(INTRA_QUANT[index]) * self.ac_scale
    }

    /// The DC dequantisation multiplier: 16 normally, 128 in short-DC mode (§4.3).
    fn dc_multiplier(&self) -> i32 {
        if self.short_dc { 128 } else { 16 }
    }
}

/// Dequantises one coefficient (§6.1).
///
/// The product is computed in at least 32-bit signed arithmetic, truncated to 16
/// bits, then shifted right by four with an arithmetic shift (a floor, not a round).
/// Encoders keep `|level · m| <= 32767`, so a conforming stream never sees the wrap,
/// but the truncation is part of the specified arithmetic.
fn dequantise(level: i32, multiplier: i32) -> i16 {
    ((level * multiplier) as i16) >> 4
}

/// The separable 8×8 inverse DCT of §6.2, in double precision.
///
/// [`inverse_dct_scalar`] is the definition; on a machine that reports AVX2 the same
/// sums run through [`inverse_dct_avx2`], which keeps their order.
fn inverse_dct(coefficients: &[i16; 64]) -> [u8; 64] {
    #[cfg(target_arch = "x86_64")]
    if avx2_available() {
        // SAFETY: the kernel only reads the 64 coefficients it is handed and the shared
        // basis, both of which outlive the call, and the CPU reports AVX2.
        return unsafe { inverse_dct_avx2(coefficients) };
    }

    inverse_dct_scalar(coefficients)
}

/// The columns of one coefficient row that hold a non-zero coefficient, as one bit per
/// column.
///
/// A zero coefficient adds exactly nothing to a double-precision sum, so the first pass
/// can leave it out: `cell + w · 0.0` is `cell` for every `cell` except `-0.0`, and
/// `-0.0` rounds to the same sample as `+0.0` (see [`round_clamped`]). Skipping is what
/// lets a block that carried a handful of coefficients — which is what a low quality
/// picture produces — cost a handful of terms instead of sixty-four.
#[inline]
fn nonzero_columns(row: &[i16; 8]) -> u8 {
    let mut mask = 0u8;

    for (u, &coefficient) in row.iter().enumerate() {
        if coefficient != 0 {
            mask |= 1 << u;
        }
    }

    mask
}

/// The separable 8×8 inverse DCT of §6.2, in double precision, one sum at a time.
///
/// Rows are accumulated in increasing `u` and the second pass in increasing `v`; an
/// all-zero row is skipped, and a zero coefficient inside a used row adds exactly
/// nothing in double precision, so only the non-zero columns of a row are summed.
/// `round_clamped` clamps before it rounds. The basis of §6.2 comes from
/// [`basis::table`], so no `cos()` is evaluated per coefficient and the sums keep the
/// order they had when it was.
///
/// This is the definition [`inverse_dct_avx2`] is tested against.
fn inverse_dct_scalar(coefficients: &[i16; 64]) -> [u8; 64] {
    let table = basis::table();
    let mut intermediate = [[0.0f64; 8]; 8];

    // First pass over rows: `intermediate[v][x]`.
    for (v, row) in coefficients.as_chunks::<8>().0.iter().enumerate() {
        let mut remaining = nonzero_columns(row);

        while remaining != 0 {
            let u = remaining.trailing_zeros() as usize;
            remaining &= remaining - 1;

            let value = f64::from(row[u]);
            let weights = &table[u];

            for (x, cell) in intermediate[v].iter_mut().enumerate() {
                *cell += weights[x] * value;
            }
        }
    }

    // The rows that carry anything into the second pass are the rows the first pass
    // filled. Deriving them from `intermediate` keeps the transform free of a side
    // array: a row that no coefficient reached is zero here too.
    let mut used = 0u8;

    for (v, row) in intermediate.iter().enumerate() {
        if row.iter().any(|&cell| cell != 0.0) {
            used |= 1 << v;
        }
    }

    // Second pass over rows: `s[x]`, then round and clamp to a sample.
    let mut samples = [0u8; 64];

    for (y, line) in samples.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let mut sum = [0.0f64; 8];

        for v in 0..8 {
            if used & (1 << v) == 0 {
                continue;
            }

            // `B[y][v]`, one weight for the whole row.
            let weight = table[v][y];

            for (cell, &value) in sum.iter_mut().zip(intermediate[v].iter()) {
                *cell += weight * value;
            }
        }

        for (sample, &value) in line.iter_mut().zip(sum.iter()) {
            *sample = round_clamped(value);
        }
    }

    samples
}

/// The separable 8×8 inverse DCT of §6.2 with AVX2, four output samples at a time.
///
/// Every output sample is a sum over 64 terms in a fixed order (§6.2), and this kernel
/// keeps that order: the lanes are four **different** output samples, so each lane's
/// additions happen in the order the scalar pass makes them, in the same double
/// precision, with the multiply and the add written out separately (no fused multiply
/// add, which would round differently). The result is the same sample bits the scalar
/// definition produces.
///
/// The first pass computes `intermediate[v][x]` four `x` at a time and the second
/// `s[x]` four `x` at a time; both keep the scalar pass's skip of a row that carries
/// nothing, so even the additions by zero happen the same number of times.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(
    unsafe_op_in_unsafe_fn,
    reason = "the whole body is one kernel; every operation in it needs the target feature the caller checked for"
)]
unsafe fn inverse_dct_avx2(coefficients: &[i16; 64]) -> [u8; 64] {
    use core::arch::x86_64::*;

    let table = basis::table();
    let mut intermediate = [[0.0f64; 8]; 8];

    // First pass over rows: `intermediate[v][x]`, four `x` per vector.
    for (v, row) in coefficients.as_chunks::<8>().0.iter().enumerate() {
        let mut remaining = nonzero_columns(row);

        if remaining == 0 {
            continue;
        }

        let mut low = _mm256_setzero_pd();
        let mut high = _mm256_setzero_pd();

        while remaining != 0 {
            let u = remaining.trailing_zeros() as usize;
            remaining &= remaining - 1;

            let value = _mm256_set1_pd(f64::from(row[u]));
            let weights = table[u].as_ptr();

            low = _mm256_add_pd(low, _mm256_mul_pd(_mm256_loadu_pd(weights), value));
            high = _mm256_add_pd(high, _mm256_mul_pd(_mm256_loadu_pd(weights.add(4)), value));
        }

        _mm256_storeu_pd(intermediate[v].as_mut_ptr(), low);
        _mm256_storeu_pd(intermediate[v].as_mut_ptr().add(4), high);
    }

    // The rows that carry anything into the second pass, from `intermediate` itself.
    let mut used = 0u8;

    for (v, row) in intermediate.iter().enumerate() {
        if row.iter().any(|&cell| cell != 0.0) {
            used |= 1 << v;
        }
    }

    // Second pass over rows: `s[x]`, then round and clamp to a sample.
    let mut samples = [0u8; 64];

    for (y, line) in samples.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let mut low = _mm256_setzero_pd();
        let mut high = _mm256_setzero_pd();

        for v in 0..8 {
            if used & (1 << v) == 0 {
                continue;
            }

            let weight = _mm256_set1_pd(table[v][y]);
            let cells = intermediate[v].as_ptr();

            low = _mm256_add_pd(low, _mm256_mul_pd(weight, _mm256_loadu_pd(cells)));
            high = _mm256_add_pd(high, _mm256_mul_pd(weight, _mm256_loadu_pd(cells.add(4))));
        }

        let packed = _mm_packus_epi16(
            _mm_packs_epi32(round_clamped_avx2(low), round_clamped_avx2(high)),
            _mm_setzero_si128(),
        );

        _mm_storel_epi64(line.as_mut_ptr().cast::<__m128i>(), packed);
    }

    samples
}

/// Clamps four lanes to `0..=255` and rounds them half up (§6.2).
///
/// This is [`round_clamped`] four times over: the clamp is before the round, and the
/// round adds one exactly when the clamped fraction reaches a half.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(
    unsafe_op_in_unsafe_fn,
    reason = "the whole body is one kernel; every operation in it needs the target feature the caller checked for"
)]
unsafe fn round_clamped_avx2(value: core::arch::x86_64::__m256d) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;

    let zero = _mm256_setzero_pd();
    let top = _mm256_set1_pd(255.0);
    let clamped = _mm256_min_pd(_mm256_max_pd(value, zero), top);
    let floor = _mm256_floor_pd(clamped);
    let fraction = _mm256_sub_pd(clamped, floor);
    let half = _mm256_cmp_pd(fraction, _mm256_set1_pd(0.5), _CMP_GE_OQ);
    let rounded = _mm256_add_pd(floor, _mm256_and_pd(half, _mm256_set1_pd(1.0)));

    _mm256_cvttpd_epi32(rounded)
}

/// Clamps to `0..=255` and then rounds half up (§6.2).
///
/// `round_half_up(v) = floor(v) + (1 if v − floor(v) >= 0.5 else 0)` on the clamped,
/// non-negative value.
fn round_clamped(value: f64) -> u8 {
    let clamped = value.clamp(0.0, 255.0);
    let floor = clamped.floor();
    let rounded = floor + if clamped - floor >= 0.5 { 1.0 } else { 0.0 };

    rounded as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Packs a code written in transmission order into LSB-first bytes.
    fn pack(code: &str) -> Vec<u8> {
        let mut bytes = vec![0u8; code.len().div_ceil(8)];

        for (index, byte) in code.bytes().enumerate() {
            if byte == b'1' {
                bytes[index / 8] |= 1u8 << (index % 8);
            }
        }

        bytes
    }

    #[test]
    fn dc_only_transform_is_a_flat_block() {
        let mut coefficients = [0i16; 64];

        // A flat block of value v has F[0] = 8·v (§4.2), so 1024 reconstructs to 128.
        coefficients[0] = 1024;
        assert!(
            inverse_dct(&coefficients)
                .iter()
                .all(|&sample| sample == 128)
        );

        coefficients[0] = 8 * 100;
        assert!(
            inverse_dct(&coefficients)
                .iter()
                .all(|&sample| sample == 100)
        );

        coefficients[0] = 8 * 255;
        assert!(
            inverse_dct(&coefficients)
                .iter()
                .all(|&sample| sample == 255)
        );
    }

    #[test]
    fn zero_coefficients_reconstruct_to_black() {
        assert!(inverse_dct(&[0i16; 64]).iter().all(|&sample| sample == 0));
    }

    #[test]
    fn predictors_reset_to_1024_or_128() {
        let mut normal = Context::new(98, false);

        assert_eq!(normal.predictors, [1024; 4]);
        assert!(normal.fill(0).iter().all(|&sample| sample == 128));

        let short = Context::new(52, true);

        assert_eq!(short.predictors, [128; 4]);
        assert!(short.fill(0).iter().all(|&sample| sample == 128));

        normal.predictors = [7; 4];
        normal.reset();
        assert_eq!(normal.predictors, [1024; 4]);
    }

    #[test]
    fn fill_follows_the_short_dc_and_truncating_rules() {
        let mut normal = Context::new(98, false);
        normal.predictors[0] = 300;
        assert!(normal.fill(0).iter().all(|&sample| sample == 37));

        let mut short = Context::new(52, true);
        short.predictors[0] = 300;
        assert!(short.fill(0).iter().all(|&sample| sample == 255));

        normal.predictors[0] = -9;
        assert!(normal.fill(0).iter().all(|&sample| sample == 0));
    }

    #[test]
    fn a_full_block_without_ac_is_filled_not_transformed() {
        // D = 1004 is not a multiple of eight. The truncating fill (§6.3) yields
        // 1004 >> 3 = 125, while the inverse DCT would round 125.5 up to 126.
        // The DC difference is 1024 − 1004 = 20, whose size is 5: the luma sz-5 code
        // "1110" followed by 20 LSB-first ("00101"), then EOB "0110".
        let bytes = pack("1110001010110");
        let mut reader = BitReader::new(&bytes);
        let mut context = Context::new(98, false);

        let block = context
            .decode_block(&mut reader, 0, BlockKind::Full)
            .expect("block");

        assert!(!block.has_ac);
        assert_eq!(context.predictors[0], 1004);
        assert!(block.samples.iter().all(|&sample| sample == 125));
    }

    #[test]
    fn escape_carries_its_own_sign_and_level() {
        // ESC, run 0, level +5 (2053 = 2048 + 5), then EOB.
        let bytes = pack("0000010000001010000000010110");
        let mut reader = BitReader::new(&bytes);
        let mut context = Context::new(98, false);

        let (coefficients, has_ac) = context.read_ac(&mut reader).expect("coefficients");

        // s = 100 − 98 = 2; M[1] = 16·2 = 32; f[1] = (5·32) >> 4 = 10.
        assert!(has_ac);
        assert_eq!(coefficients[1], 10);
        assert!(
            coefficients[2..]
                .iter()
                .all(|&coefficient| coefficient == 0)
        );
    }

    #[test]
    fn a_direct_ac_entry_applies_its_following_sign_bit() {
        // Run 0 level 1 ("10"), sign bit 1 (negative), then EOB.
        let bytes = pack("1010110");
        let mut reader = BitReader::new(&bytes);
        let mut context = Context::new(98, false);

        let (coefficients, has_ac) = context.read_ac(&mut reader).expect("coefficients");

        // f[1] = (−1 · 32) as i16 >> 4 = −2.
        assert!(has_ac);
        assert_eq!(coefficients[1], -2);
    }

    #[test]
    fn dequantisation_truncates_to_16_bits_then_shifts() {
        // Normal DC has multiplier 16, so the level passes through unchanged.
        assert_eq!(dequantise(1004, 16), 1004);

        // Short DC has multiplier 128.
        assert_eq!(dequantise(5, 128), 40);

        // (2047 · 17) = 34799 does not fit in 16 bits: it wraps to −30737 and the
        // arithmetic shift floors the result (§6.1).
        assert_eq!(dequantise(2047, 17), -1922);
    }

    #[test]
    fn a_full_block_with_ac_transforms_its_dc_and_ac() {
        // Luma DC sz 0 ("100") leaves D = 1024; run 0 level 1 ("10") with a zero sign
        // bit follows, then EOB ("0110").
        let bytes = pack("1001000110");
        let mut reader = BitReader::new(&bytes);
        let mut context = Context::new(98, false);

        let block = context
            .decode_block(&mut reader, 0, BlockKind::Full)
            .expect("block");

        let mut coefficients = [0i16; 64];
        coefficients[0] = 1024; // (1024 · 16) >> 4
        coefficients[1] = 2; // (1 · 16 · 2) >> 4

        assert!(block.has_ac);
        assert_eq!(block.samples, inverse_dct(&coefficients));
        assert_ne!(block.samples, inverse_dct(&[0i16; 64]));
    }

    #[test]
    fn ac_scan_past_63_is_rejected() {
        // ESC, run 63, level −2048 (zero in the 12-bit field): the first coefficient
        // would land at scan position 64.
        let bytes = pack("000001111111000000000000");
        let mut reader = BitReader::new(&bytes);
        let mut context = Context::new(98, false);

        assert!(context.read_ac(&mut reader).is_err());
    }

    /// The vector kernel must produce the scalar definition's samples, bit for bit.
    #[test]
    fn the_inverse_dct_kernel_matches_its_scalar_definition() {
        // The scalar path is the definition, so it is exercised on every machine; the
        // kernel only exists on x86-64 and only runs where AVX2 is reported.
        #[cfg(target_arch = "x86_64")]
        {
            if !avx2_available() {
                return;
            }

            let mut noise = 0x6a09_e667u32;
            let check = |coefficients: &[i16; 64]| {
                // SAFETY: the coefficients are a full 8 × 8 block (as the kernel's
                // chunks require) and the CPU reports AVX2.
                let vector = unsafe { inverse_dct_avx2(coefficients) };

                assert_eq!(
                    vector,
                    inverse_dct_scalar(coefficients),
                    "the kernel differs from the scalar definition for {coefficients:?}"
                );
            };

            // The degenerate blocks: no AC at all, a single DC, and the extremes.
            check(&[0i16; 64]);

            for value in [-32768i16, -2048, -1, 1, 8, 32767] {
                let mut block = [0i16; 64];
                block[0] = value;
                check(&block);

                for position in [1usize, 7, 8, 63] {
                    block[position] = value;
                    check(&block);
                }
            }

            // Random blocks at every sparsity, which is what a bitstream produces.
            for block in 0..2048u32 {
                let mut coefficients = [0i16; 64];

                for coefficient in &mut coefficients {
                    noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);

                    *coefficient = match block % 8 {
                        0 => 0,
                        1 => (noise >> 16) as i16,
                        2 => ((noise >> 16) as i16).saturating_neg(),
                        3 => i16::MAX,
                        4 => i16::MIN,
                        _ => {
                            // Mostly small, as real dequantised coefficients are.
                            ((noise >> 24) as i16) - 128
                        }
                    };
                }

                check(&coefficients);
            }
        }
    }
}

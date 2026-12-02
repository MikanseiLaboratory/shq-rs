//! The codec's bitstream tables, transcribed from `docs/protocol/video.md` §5.
//!
//! Every code and coefficient here is data from the specification; nothing is
//! regenerated from a rule the document does not state. Code words are written in
//! **transmission order**: the leftmost character is the first bit on the wire (§3.8,
//! §5 introduction). Small functions decode those words through a [`BitReader`].

use crate::Error;

use super::bits::BitReader;
use super::block::BlockKind;

/// One skip-run code as transmitted, split into the `00000` groups of §5.1.
///
/// A group `00000` contributes 31 macroblocks; the final group terminates the run.
#[cfg(test)]
pub type SkipRunCode = &'static [&'static str];

/// The skip-run code examples of §5.1 (runs 0–7, 30, 31, 32, 62 and 64).
///
/// These are the worked examples the encoder's own tests assert. The decoder should
/// derive every run through [`read_skip_run`]; this table exists so the rule and its
/// examples stay auditable side by side.
#[cfg(test)]
pub const SKIP_RUN_EXAMPLES: [(u32, SkipRunCode); 13] = [
    (0, &["1"]),
    (1, &["010"]),
    (2, &["011"]),
    (3, &["00100"]),
    (4, &["00110"]),
    (5, &["00101"]),
    (6, &["00111"]),
    (7, &["0001000"]),
    (30, &["000011111"]),
    (31, &["00000", "1"]),
    (32, &["00000", "010"]),
    (62, &["00000", "00000", "1"]),
    (64, &["00000", "00000", "011"]),
];

/// The DC size codes for luma, indexed by the bit length of the absolute difference.
///
/// Luma covers plane indices 0 and 3 (alpha uses the luma table, §4.5); see §5.2.
pub const DC_LUMA_CODES: [&str; 12] = [
    "100",       // sz 0
    "00",        // sz 1
    "01",        // sz 2
    "101",       // sz 3
    "110",       // sz 4
    "1110",      // sz 5
    "11110",     // sz 6
    "111110",    // sz 7
    "1111110",   // sz 8
    "11111110",  // sz 9
    "111111110", // sz 10
    "111111111", // sz 11
];

/// The DC size codes for chroma, indexed by the bit length of the absolute difference.
///
/// Chroma covers plane indices 1 and 2 only; see §5.2.
pub const DC_CHROMA_CODES: [&str; 12] = [
    "00",         // sz 0
    "01",         // sz 1
    "10",         // sz 2
    "110",        // sz 3
    "1110",       // sz 4
    "11110",      // sz 5
    "111110",     // sz 6
    "1111110",    // sz 7
    "11111110",   // sz 8
    "111111110",  // sz 9
    "1111111110", // sz 10
    "1111111111", // sz 11
];

/// The longest DC size code is 10 bits, so the reader peeks at most that many (§5.2).
const DC_CODE_MAX_BITS: u32 = 10;

/// The windows one DC size table resolves: one per 10-bit peek.
const DC_LOOKUP_LEN: usize = 1 << DC_CODE_MAX_BITS;

/// One window of a DC size table: the `sz` the first bits of the window name, and how
/// many bits name it (§5.2).
///
/// The DC size codes are prefix-free like the AC ones, so one lookup in the table built
/// from the same codes replaces the per-length scan the decoder used to do — ten peeks
/// and twelve comparisons per block, once for every block of a picture.
#[derive(Clone, Copy)]
struct DcLookupEntry {
    /// `sz` in 0..=11, or 0 when the window is not a code.
    size: u8,

    /// The code length in bits, or 0 when the window is not a code.
    length: u8,
}

/// A window that is not a DC size code.
const DC_LOOKUP_NONE: DcLookupEntry = DcLookupEntry { size: 0, length: 0 };

/// The luma DC size codes of §5.2, resolved by one peek.
static DC_LUMA_LOOKUP: [DcLookupEntry; DC_LOOKUP_LEN] = build_dc_lookup(&DC_LUMA_CODES);

/// The chroma DC size codes of §5.2, resolved by one peek.
static DC_CHROMA_LOOKUP: [DcLookupEntry; DC_LOOKUP_LEN] = build_dc_lookup(&DC_CHROMA_CODES);

/// Builds one DC size table from its documented codes at compile time (§5.2).
///
/// A code covers every window that starts with it, so the windows are filled with a
/// stride of `2^length`; the codes are prefix-free (asserted by
/// [`tests::dc_size_codes_are_prefix_free`]), so no fill overwrites another code's
/// windows.
const fn build_dc_lookup(codes: &[&str; 12]) -> [DcLookupEntry; DC_LOOKUP_LEN] {
    let mut table = [DC_LOOKUP_NONE; DC_LOOKUP_LEN];
    let mut size = 0;

    while size < codes.len() {
        let (value, length) = code_value(codes[size]);
        let entry = DcLookupEntry {
            size: size as u8,
            length,
        };
        let stride = 1usize << length;
        let mut window = value as usize;

        while window < DC_LOOKUP_LEN {
            table[window] = entry;

            window += stride;
        }

        size += 1;
    }

    table
}

/// End-of-block code (§5.3).
pub const EOB_CODE: &str = "0110";

/// Escape code (§5.3). A 6-bit run and a 12-bit `level + 2048` follow it.
pub const ESC_CODE: &str = "000001";

/// One AC run/level entry: `(run, absolute level, code)` (§5.4).
pub type AcEntry = (u8, u8, &'static str);

/// The 121 AC run/level codes of §5.4, ordered by run and then by level.
///
/// A sign bit follows every entry of this table (1 = negative); runs 32 and above and
/// levels above the tabulated maximum use [`ESC_CODE`] instead. The longest code is
/// 16 bits.
pub const AC_CODES: [AcEntry; 121] = [
    // Run 0, levels 1..=40 (§5.4).
    (0, 1, "10"),
    (0, 2, "110"),
    (0, 3, "0111"),
    (0, 4, "11100"),
    (0, 5, "11101"),
    (0, 6, "000101"),
    (0, 7, "000100"),
    (0, 8, "1111011"),
    (0, 9, "1111100"),
    (0, 10, "00100011"),
    (0, 11, "00100010"),
    (0, 12, "11111010"),
    (0, 13, "11111011"),
    (0, 14, "11111110"),
    (0, 15, "11111111"),
    (0, 16, "00000000011111"),
    (0, 17, "00000000011110"),
    (0, 18, "00000000011101"),
    (0, 19, "00000000011100"),
    (0, 20, "00000000011011"),
    (0, 21, "00000000011010"),
    (0, 22, "00000000011001"),
    (0, 23, "00000000011000"),
    (0, 24, "00000000010111"),
    (0, 25, "00000000010110"),
    (0, 26, "00000000010101"),
    (0, 27, "00000000010100"),
    (0, 28, "00000000010011"),
    (0, 29, "00000000010010"),
    (0, 30, "00000000010001"),
    (0, 31, "00000000010000"),
    (0, 32, "000000000011000"),
    (0, 33, "000000000010111"),
    (0, 34, "000000000010110"),
    (0, 35, "000000000010101"),
    (0, 36, "000000000010100"),
    (0, 37, "000000000010011"),
    (0, 38, "000000000010010"),
    (0, 39, "000000000010001"),
    (0, 40, "000000000010000"),
    // Run 1, levels 1..=20.
    (1, 1, "010"),
    (1, 2, "00110"),
    (1, 3, "1111001"),
    (1, 4, "00100111"),
    (1, 5, "00100000"),
    (1, 6, "0000000010110"),
    (1, 7, "0000000010101"),
    (1, 8, "000000000011111"),
    (1, 9, "000000000011110"),
    (1, 10, "000000000011101"),
    (1, 11, "000000000011100"),
    (1, 12, "000000000011011"),
    (1, 13, "000000000011010"),
    (1, 14, "000000000011001"),
    (1, 15, "0000000000010011"),
    (1, 16, "0000000000010010"),
    (1, 17, "0000000000010001"),
    (1, 18, "0000000000010000"),
    (1, 19, "0000000011000"),
    (1, 20, "0000000010111"),
    // Run 2, levels 1..=11.
    (2, 1, "00101"),
    (2, 2, "0000111"),
    (2, 3, "11111100"),
    (2, 4, "0000001100"),
    (2, 5, "0000000010100"),
    (2, 6, "000000011000"),
    (2, 7, "000000010100"),
    (2, 8, "000000010011"),
    (2, 9, "000000010000"),
    (2, 10, "0000000011010"),
    (2, 11, "0000000011001"),
    // Run 3, levels 1..=5.
    (3, 1, "00111"),
    (3, 2, "00100110"),
    (3, 3, "000000011100"),
    (3, 4, "0000000010011"),
    (3, 5, "000000011011"),
    // Run 4, levels 1..=4.
    (4, 1, "000110"),
    (4, 2, "11111101"),
    (4, 3, "000000010010"),
    (4, 4, "000000011101"),
    // Run 5, levels 1..=3.
    (5, 1, "000111"),
    (5, 2, "000000100"),
    (5, 3, "0000000010010"),
    // Run 6, levels 1..=3.
    (6, 1, "0000110"),
    (6, 2, "000000011110"),
    (6, 3, "0000000000010100"),
    // Runs 7..=16, levels 1..=2.
    (7, 1, "0000100"),
    (7, 2, "000000010101"),
    (8, 1, "0000101"),
    (8, 2, "000000010001"),
    (9, 1, "1111000"),
    (9, 2, "0000000010001"),
    (10, 1, "1111010"),
    (10, 2, "0000000010000"),
    (11, 1, "00100001"),
    (11, 2, "0000000000011010"),
    (12, 1, "00100101"),
    (12, 2, "0000000000011001"),
    (13, 1, "00100100"),
    (13, 2, "0000000000011000"),
    (14, 1, "000000101"),
    (14, 2, "0000000000010111"),
    (15, 1, "000000111"),
    (15, 2, "0000000000010110"),
    (16, 1, "0000001101"),
    (16, 2, "0000000000010101"),
    // Runs 17..=31 have level 1 only.
    (17, 1, "000000011111"),
    (18, 1, "000000011010"),
    (19, 1, "000000011001"),
    (20, 1, "000000010111"),
    (21, 1, "000000010110"),
    (22, 1, "0000000011111"),
    (23, 1, "0000000011110"),
    (24, 1, "0000000011101"),
    (25, 1, "0000000011100"),
    (26, 1, "0000000011011"),
    (27, 1, "0000000000011111"),
    (28, 1, "0000000000011110"),
    (29, 1, "0000000000011101"),
    (30, 1, "0000000000011100"),
    (31, 1, "0000000000011011"),
];

/// The longest AC code is 16 bits (§5.4), which fixes the peek window.
const AC_CODE_MAX_BITS: u32 = 16;

/// The number of bits the first level of the AC lookup resolves in one load (§5.4).
///
/// One byte is most of the code space: 38 of the 123 code words are at most eight bits
/// long and cover 252 of the 256 first-level windows, so nearly every symbol is decided
/// by one lookup in a table small enough to stay in the first-level cache.
const AC_FIRST_BITS: u32 = 8;

/// The number of tail bits the second level resolves (§5.4).
///
/// The longest code is `AC_FIRST_BITS + AC_SECOND_BITS` bits, so one 16-bit peek still
/// holds every code whole.
const AC_SECOND_BITS: u32 = 8;

/// The windows one level holds: `2^8`.
const AC_FIRST_LEN: usize = 1 << AC_FIRST_BITS;

/// The tails one second-level bucket holds: `2^8`.
const AC_SECOND_STRIDE: usize = 1 << AC_SECOND_BITS;

/// The mask that keeps the first byte of a window.
const AC_FIRST_MASK: u32 = AC_FIRST_LEN as u32 - 1;

/// One window of the AC lookup tables: the symbol the first bits of the window stand
/// for, in the code space of §5.3 and §5.4.
///
/// The lookup exists because that code space is prefix-free, so the first matching
/// length is the only one there can be: a window holding a code at its low end stands
/// for that code whatever follows it, and a window that is no code at any length is
/// rejected.
#[derive(Clone, Copy)]
struct AcLookupEntry {
    /// The symbol form: [`KIND_NONE`], [`KIND_EOB`], [`KIND_ESCAPE`],
    /// [`KIND_RUN_LEVEL`] or [`KIND_SECOND_LEVEL`].
    kind: u8,

    /// The code length in bits, or 0 when the window is not a code.
    length: u8,

    /// The run of a run/level entry; unused by the other forms. A [`KIND_SECOND_LEVEL`]
    /// entry uses it for the bucket of the second level.
    run: u8,

    /// The absolute level of a run/level entry; unused by the other forms.
    level: u8,
}

/// The window that is not a code at any length in 1..=16 (§3.9).
const KIND_NONE: u8 = 0;

/// The window that starts with [`EOB_CODE`] (§5.3).
const KIND_EOB: u8 = 1;

/// The window that starts with [`ESC_CODE`] (§5.3).
const KIND_ESCAPE: u8 = 2;

/// The window that starts with an entry of [`AC_CODES`] (§5.4).
const KIND_RUN_LEVEL: u8 = 3;

/// The window whose first byte starts a code longer than that byte, so the second level
/// decides it (§5.4).
const KIND_SECOND_LEVEL: u8 = 4;

impl AcLookupEntry {
    /// A window that is not a code.
    const NONE: Self = Self {
        kind: KIND_NONE,
        length: 0,
        run: 0,
        level: 0,
    };

    /// A window holding a direct table entry, whose sign bit follows (§5.4).
    const fn run_level(run: u8, level: u8) -> Self {
        Self {
            kind: KIND_RUN_LEVEL,
            length: 0,
            run,
            level,
        }
    }

    /// A window that is an end-of-block code (§5.3).
    const EOB: Self = Self {
        kind: KIND_EOB,
        length: 0,
        run: 0,
        level: 0,
    };

    /// A window that is an escape code (§5.3).
    const ESCAPE: Self = Self {
        kind: KIND_ESCAPE,
        length: 0,
        run: 0,
        level: 0,
    };

    /// A window that hands the rest of the peek window to a second-level bucket.
    const fn second_level(bucket: u8) -> Self {
        Self {
            kind: KIND_SECOND_LEVEL,
            length: AC_FIRST_BITS as u8,
            run: bucket,
            level: 0,
        }
    }

    /// The same symbol with its code length recorded.
    const fn with_length(self, length: u8) -> Self {
        Self { length, ..self }
    }
}

/// The number of distinct codes in the AC code space: the table plus EOB and ESC.
const AC_CODE_COUNT: usize = AC_CODES.len() + 2;

/// Code `index` of the AC code space, in the order the tables are filled: the
/// [`AC_CODES`] entries of §5.4, then [`EOB_CODE`] and [`ESC_CODE`] of §5.3.
const fn ac_code(index: usize) -> &'static str {
    if index < AC_CODES.len() {
        AC_CODES[index].2
    } else if index == AC_CODES.len() {
        EOB_CODE
    } else {
        ESC_CODE
    }
}

/// The symbol code `index` of the AC code space stands for.
const fn ac_entry(index: usize) -> AcLookupEntry {
    if index < AC_CODES.len() {
        AcLookupEntry::run_level(AC_CODES[index].0, AC_CODES[index].1)
    } else if index == AC_CODES.len() {
        AcLookupEntry::EOB
    } else {
        AcLookupEntry::ESCAPE
    }
}

/// The number of second-level buckets: one per distinct first byte of a code longer
/// than [`AC_FIRST_BITS`].
///
/// Codes that share a first byte start with the same eight bits, so their tails are
/// prefix-free within that bucket: a bucket of `2^AC_SECOND_BITS` tails is enough to
/// resolve them. The documented table needs four buckets, because every code longer
/// than a byte begins with eight or more zero bits (§5.4).
const AC_SECOND_BUCKETS: usize = count_second_level_buckets();

/// The windows the second level holds: one bucket per first byte that needs one.
const AC_SECOND_LEN: usize = AC_SECOND_BUCKETS * AC_SECOND_STRIDE;

/// Counts the distinct first bytes among the codes longer than [`AC_FIRST_BITS`].
const fn count_second_level_buckets() -> usize {
    let mut seen = [false; AC_FIRST_LEN];
    let mut count = 0usize;
    let mut index = 0;

    while index < AC_CODE_COUNT {
        let (value, length) = code_value(ac_code(index));

        if length > AC_FIRST_BITS as u8 {
            let prefix = (value & AC_FIRST_MASK) as usize;

            if !seen[prefix] {
                seen[prefix] = true;
                count += 1;
            }
        }

        index += 1;
    }

    count
}

/// The AC code space of §5.3 and §5.4, resolved by one peek instead of a scan.
///
/// This replaced a flat table of one entry per 16-bit window: 256 KB, because every
/// code covered the `2^(16 − length)` windows that start with it. Splitting the window
/// in two keeps the same answers in a small fraction of that memory — the first level is
/// `AC_FIRST_LEN` entries and the second `AC_SECOND_BUCKETS × AC_SECOND_STRIDE`, four
/// bytes each — and the first level holds every code that fits in a byte.
struct AcTables {
    /// `first[window & 0xFF]` is the code that window starts with, or the bucket the
    /// second level must resolve the rest with.
    first: [AcLookupEntry; AC_FIRST_LEN],

    /// The tails of the codes longer than one byte, `AC_SECOND_STRIDE` per bucket.
    second: [AcLookupEntry; AC_SECOND_LEN],
}

/// [`AcTables`] as the decoder reads them.
static AC_TABLES: AcTables = build_ac_tables();

/// Builds the two levels from the documented codes at compile time.
///
/// The tables are filled in the order of §5.3 and §5.4; the codes are prefix-free
/// (asserted by [`tests::ac_codes_are_prefix_free`]), so no fill overwrites a different
/// code's window, and the tails inside a bucket are prefix-free for the same reason.
const fn build_ac_tables() -> AcTables {
    let mut first = [AcLookupEntry::NONE; AC_FIRST_LEN];
    let mut second = [AcLookupEntry::NONE; AC_SECOND_LEN];
    let mut bucket_of = [0u8; AC_FIRST_LEN];
    let mut used = [false; AC_FIRST_LEN];
    let mut buckets = 0u8;
    let mut index = 0;

    // Number the buckets in first-byte order, so a bucket's address is fixed by the
    // byte alone.
    while index < AC_CODE_COUNT {
        let (value, length) = code_value(ac_code(index));

        if length > AC_FIRST_BITS as u8 {
            let prefix = (value & AC_FIRST_MASK) as usize;

            if !used[prefix] {
                used[prefix] = true;
                bucket_of[prefix] = buckets;
                buckets += 1;
            }
        }

        index += 1;
    }

    // First level: a code that fits in a byte covers every window sharing its bits.
    let mut walk = 0;

    while walk < AC_CODE_COUNT {
        let (value, length) = code_value(ac_code(walk));

        if length <= AC_FIRST_BITS as u8 {
            fill_ac_code(
                &mut first,
                value as usize,
                AC_FIRST_LEN,
                length,
                ac_entry(walk).with_length(length),
            );
        }

        walk += 1;
    }

    // First level: a window that starts a longer code names that code's bucket.
    let mut prefix = 0;

    while prefix < AC_FIRST_LEN {
        if used[prefix] {
            first[prefix] = AcLookupEntry::second_level(bucket_of[prefix]);
        }

        prefix += 1;
    }

    // Second level: a longer code fills the tails of its bucket.
    let mut walk = 0;

    while walk < AC_CODE_COUNT {
        let (value, length) = code_value(ac_code(walk));

        if length > AC_FIRST_BITS as u8 {
            let prefix = (value & AC_FIRST_MASK) as usize;
            let start = bucket_of[prefix] as usize * AC_SECOND_STRIDE;
            let tail = (value >> AC_FIRST_BITS) as usize;

            fill_ac_code(
                &mut second,
                start + tail,
                start + AC_SECOND_STRIDE,
                length - AC_FIRST_BITS as u8,
                ac_entry(walk).with_length(length),
            );
        }

        walk += 1;
    }

    AcTables { first, second }
}

/// Writes `entry` into every window of `table[(start)..(end)]` whose first `fill_bits`
/// bits are the low bits of `start`.
///
/// A code covers the windows that share its bits and differ in the bits after it, so
/// they are `start`, `start + 2^fill_bits`, and so on. `end` is the end of the level or
/// bucket being filled, so a run never spills into the next one.
const fn fill_ac_code(
    table: &mut [AcLookupEntry],
    start: usize,
    end: usize,
    fill_bits: u8,
    entry: AcLookupEntry,
) {
    let stride = 1usize << fill_bits;
    let mut window = start;

    while window < end {
        table[window] = entry;

        window += stride;
    }
}

/// Resolves a 16-bit peek window through both levels (§5.3, §5.4).
///
/// The first level decides every code that fits in a byte; the four first bytes that
/// start a longer code name a bucket, whose entry holds the whole code's length.
#[inline]
fn ac_lookup(window: u32) -> AcLookupEntry {
    let entry = AC_TABLES.first[(window & AC_FIRST_MASK) as usize];

    if entry.kind == KIND_SECOND_LEVEL {
        let bucket = usize::from(entry.run) * AC_SECOND_STRIDE;
        let tail = (window >> AC_FIRST_BITS) as usize;

        AC_TABLES.second[bucket + tail]
    } else {
        entry
    }
}

/// The LSB-first value of a code written in transmission order, and its length (§3.8).
///
/// Character `i` of the code is bit `i` of the value, which is how
/// [`BitReader::peek`] presents the stream.
const fn code_value(code: &str) -> (u32, u8) {
    let bytes = code.as_bytes();
    let mut value = 0u32;
    let mut index = 0;

    while index < bytes.len() {
        if bytes[index] == b'1' {
            value |= 1u32 << index;
        }

        index += 1;
    }

    (value, bytes.len() as u8)
}

/// Scan position to raster index `8·v + u` (§5.5, MPEG-2 `alternate_scan = 0`).
pub const ZIGZAG: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// The MPEG-2 default intra quantisation matrix in raster order, `8·v + u` (§5.6).
///
/// Entry 0 is 8 but is never used: the DC multiplier is set separately (§4.3).
pub const INTRA_QUANT: [u8; 64] = [
    8, 16, 19, 22, 26, 27, 29, 34, // v = 0
    16, 16, 22, 24, 27, 29, 34, 37, // v = 1
    19, 22, 26, 27, 29, 34, 34, 38, // v = 2
    22, 22, 26, 27, 29, 34, 37, 40, // v = 3
    22, 26, 27, 29, 32, 35, 40, 48, // v = 4
    26, 27, 29, 32, 35, 40, 48, 58, // v = 5
    26, 27, 29, 34, 38, 46, 56, 69, // v = 6
    27, 29, 35, 38, 46, 56, 69, 83, // v = 7
];

/// The macroblock mode bit value that selects per-block block kinds (§5.7).
#[cfg(test)]
pub const MODE_PER_BLOCK: u8 = 0;

/// The macroblock mode bit value that makes every colour block FULL (§5.7).
pub const MODE_ALL_FULL: u8 = 1;

/// The alpha switch value that makes every alpha block REPEAT (§5.7).
pub const ALPHA_REPEAT: u8 = 1;

/// The alpha switch value that makes alpha blocks follow individually (§5.7).
pub const ALPHA_FOLLOW: u8 = 0;

/// The block-kind prefix for FULL, `0` (§5.7).
#[cfg(test)]
pub const KIND_FULL_CODE: &str = "0";

/// The block-kind prefix for REPEAT, `10` (§5.7).
#[cfg(test)]
pub const KIND_REPEAT_CODE: &str = "10";

/// The block-kind prefix for DC-only, `11` (§5.7).
#[cfg(test)]
pub const KIND_DC_ONLY_CODE: &str = "11";

/// One decoded AC symbol (§5.3, §5.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcSymbol {
    /// End of block: no more AC coefficients follow.
    Eob,
    /// Escape: a 6-bit run and a 12-bit `level + 2048` follow (§5.3).
    Escape,
    /// A direct table entry, with the sign bit that follows its code applied (§5.4).
    RunLevel {
        /// Zero run before the coefficient, in scan positions.
        run: u8,
        /// Absolute level of the coefficient.
        level: u8,
    },
}

/// The most bits one skip-run group occupies: four zeros, a one, and four extra bits
/// (§5.1). A fifth zero makes the group an open `00000` instead.
const SKIP_RUN_MAX_BITS: u32 = 9;

/// The windows one skip-run table resolves: one per 9-bit peek.
const SKIP_RUN_LOOKUP_LEN: usize = 1 << SKIP_RUN_MAX_BITS;

/// One window of the skip-run table: the macroblocks one group of §5.1 contributes,
/// how many bits it takes, and whether the run continues.
#[derive(Clone, Copy)]
struct SkipRunEntry {
    /// Macroblocks this group contributes: `31` for an open `00000` group, otherwise
    /// the `1 << zeros` part of the terminating group.
    run: u16,

    /// The number of bits the group occupies.
    length: u8,

    /// Whether this was an open `00000` group, so another group follows.
    more: bool,
}

/// A window that is no skip-run group; every 9-bit window is one, so this never occurs.
const SKIP_RUN_NONE: SkipRunEntry = SkipRunEntry {
    run: 0,
    length: 0,
    more: false,
};

/// The skip-run groups of §5.1, resolved by one peek instead of a bit loop.
///
/// A group is `zeros` zero bits, a one, and `zeros` extra bits, for `zeros` in 0..=4;
/// five zeros instead stand for the open group worth 31 macroblocks. Every 9-bit window
/// therefore names a group, and the table replaces up to nine single-bit reads per group
/// with one peek and one consume — which is most of what a low-quality row costs, since
/// such a row is mostly skipped macroblocks.
static SKIP_RUN_LOOKUP: [SkipRunEntry; SKIP_RUN_LOOKUP_LEN] = build_skip_run_lookup();

/// Builds [`SKIP_RUN_LOOKUP`] from the rule of §5.1 at compile time.
const fn build_skip_run_lookup() -> [SkipRunEntry; SKIP_RUN_LOOKUP_LEN] {
    let mut table = [SKIP_RUN_NONE; SKIP_RUN_LOOKUP_LEN];

    // The open group: five zeros, worth 31 macroblocks, and the run goes on.
    let mut window = 0;

    while window < SKIP_RUN_LOOKUP_LEN {
        table[window] = SkipRunEntry {
            run: 31,
            length: 5,
            more: true,
        };

        window += 1 << 5;
    }

    // The terminating groups: `zeros` zeros, a one, then `zeros` extra bits.
    let mut zeros = 0u32;

    while zeros < 5 {
        let base = 1usize << zeros;
        let length = 2 * zeros + 1;
        let stride = 1usize << length;
        let mut extra = 0;

        while extra < base {
            let entry = SkipRunEntry {
                run: (base - 1 + extra) as u16,
                length: length as u8,
                more: false,
            };
            let start = (extra << (zeros + 1)) | base;
            let mut window = start;

            while window < SKIP_RUN_LOOKUP_LEN {
                table[window] = entry;

                window += stride;
            }

            extra += 1;
        }

        zeros += 1;
    }

    table
}

/// Reads one skip run, bounded by the macroblocks left in the row (§5.1, §4.8).
///
/// A run is a sequence of `00000` groups worth 31 macroblocks each, terminated by a
/// shorter code. The shortest terminator is `1`, a run of zero; a bare `00000` never
/// terminates a run.
///
/// # Errors
///
/// Returns [`Error::Invalid`] when the run exceeds `remaining` (a skip run past
/// the end of the row, §3.9) or when the code crosses the end of its chunk.
pub fn read_skip_run(reader: &mut BitReader<'_>, remaining: usize) -> Result<usize, Error> {
    let mut total = 0usize;

    loop {
        let entry = SKIP_RUN_LOOKUP[reader.peek(SKIP_RUN_MAX_BITS) as usize];

        if entry.length == 0 {
            return Err(Error::Invalid(
                "skip run is not one of the documented groups (§5.1)",
            ));
        }

        reader.consume(u32::from(entry.length))?;
        total += usize::from(entry.run);

        if total > remaining {
            return Err(Error::Invalid("skip run past the end of the row (§3.9)"));
        }

        if !entry.more {
            return Ok(total);
        }
    }
}

/// Reads a DC size code and returns `sz` in 0..=11 (§5.2).
///
/// `chroma` selects the chroma table for plane indices 1 and 2; every other plane,
/// alpha included, uses the luma table (§4.5). The code space is prefix-free, so the
/// table built from the same codes decides the size and its length in one peek.
///
/// # Errors
///
/// Returns [`Error::Invalid`] when the next bits are not one of the documented
/// codes, or when the code crosses the end of its chunk.
pub fn read_dc_size(reader: &mut BitReader<'_>, chroma: bool) -> Result<u8, Error> {
    let table: &[DcLookupEntry; DC_LOOKUP_LEN] = if chroma {
        &DC_CHROMA_LOOKUP
    } else {
        &DC_LUMA_LOOKUP
    };
    let entry = table[reader.peek(DC_CODE_MAX_BITS) as usize];

    if entry.length == 0 {
        return Err(Error::Invalid(
            "DC size code is not one of the documented codes (§5.2)",
        ));
    }

    reader.consume(u32::from(entry.length))?;

    Ok(entry.size)
}

/// Reads one AC symbol: end-of-block, escape, or a run/level table entry (§5.3, §5.4).
///
/// The escape payload and the sign bit of a direct entry are left to the caller,
/// because their layout differs (§5.3, §4.7). The code space is prefix-free, so a single
/// 16-bit peek decides the symbol through the two levels of the AC lookup: the first
/// byte of the window through the first level, and the byte after it through the second
/// when the code is longer than a byte. The entry carries the code's whole length, so
/// one consume follows.
///
/// # Errors
///
/// Returns [`Error::Invalid`] for the twelve-zero-bit prefix, which is not a
/// code at all (§3.9), for any other non-code, or when a matched code crosses the end of
/// its chunk.
pub fn read_ac_symbol(reader: &mut BitReader<'_>) -> Result<AcSymbol, Error> {
    let window = reader.peek(AC_CODE_MAX_BITS);
    let entry = ac_lookup(window);
    let length = u32::from(entry.length);

    if length == 0 {
        return Err(Error::Invalid(
            "AC code is the twelve-zero pattern or otherwise not in the table (§3.9, §5.4)",
        ));
    }

    if entry.kind != KIND_RUN_LEVEL {
        reader.consume(length)?;

        return Ok(if entry.kind == KIND_EOB {
            AcSymbol::Eob
        } else {
            AcSymbol::Escape
        });
    }

    // §5.4: a sign bit follows every table entry and the caller reads it.
    reader.consume(length)?;

    Ok(AcSymbol::RunLevel {
        run: entry.run,
        level: entry.level,
    })
}

/// Reads a block-kind prefix (§5.7).
///
/// # Errors
///
/// Returns [`Error::Invalid`] when the prefix crosses the end of its chunk.
pub fn read_block_kind(reader: &mut BitReader<'_>) -> Result<BlockKind, Error> {
    // `KIND_FULL_CODE` is `0`; otherwise `KIND_REPEAT_CODE` is `10` and
    // `KIND_DC_ONLY_CODE` is `11` (§5.7). One peek of two bits decides which, and how
    // many of them belong to the prefix.
    let window = reader.peek(2);

    if window & 1 == 0 {
        reader.consume(1)?;

        return Ok(BlockKind::Full);
    }

    reader.consume(2)?;

    if window & 2 == 0 {
        Ok(BlockKind::Repeat)
    } else {
        Ok(BlockKind::DcOnly)
    }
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

    fn ac_code(run: u8, level: u8) -> &'static str {
        AC_CODES
            .iter()
            .find(|(entry_run, entry_level, _)| *entry_run == run && *entry_level == level)
            .map(|(_, _, code)| *code)
            .expect("documented AC entry")
    }

    #[test]
    fn ac_table_has_121_entries() {
        assert_eq!(AC_CODES.len(), 121);
    }

    #[test]
    fn ac_table_spot_entries_match_the_document() {
        assert_eq!(ac_code(0, 1), "10");
        assert_eq!(ac_code(0, 3), "0111");
        assert_eq!(ac_code(0, 40), "000000000010000");
        assert_eq!(ac_code(1, 2), "00110");
        assert_eq!(ac_code(1, 20), "0000000010111");
        assert_eq!(ac_code(2, 11), "0000000011001");
        assert_eq!(ac_code(3, 5), "000000011011");
        assert_eq!(ac_code(6, 3), "0000000000010100");
        assert_eq!(ac_code(16, 2), "0000000000010101");
        assert_eq!(ac_code(17, 1), "000000011111");
        assert_eq!(ac_code(31, 1), "0000000000011011");
    }

    #[test]
    fn ac_table_is_complete_and_well_formed() {
        for (run, level, code) in AC_CODES {
            assert!(run <= 31, "runs 32 and above use ESC");
            assert!(level >= 1, "a table entry has a non-zero level");
            assert!(!code.is_empty());
            assert!(code.len() <= AC_CODE_MAX_BITS as usize);
            assert!(code.bytes().all(|byte| byte == b'0' || byte == b'1'));
        }

        // Runs 17..=31 carry level 1 only (§5.4).
        for run in 17..=31 {
            assert_eq!(
                AC_CODES
                    .iter()
                    .filter(|(entry_run, _, _)| *entry_run == run)
                    .count(),
                1
            );
        }
    }

    #[test]
    fn end_of_block_and_escape_codes_match_the_document() {
        assert_eq!(EOB_CODE, "0110");
        assert_eq!(ESC_CODE, "000001");
    }

    #[test]
    fn zigzag_starts_and_ends_at_the_document_boundaries() {
        assert_eq!(ZIGZAG.len(), 64);
        assert_eq!(ZIGZAG[0], 0);
        assert_eq!(ZIGZAG[1], 1);
        assert_eq!(ZIGZAG[2], 8);
        assert_eq!(ZIGZAG[15], 5);
        assert_eq!(ZIGZAG[62], 62);
        assert_eq!(ZIGZAG[63], 63);

        let mut seen = [false; 64];
        for index in ZIGZAG {
            assert!(!seen[usize::from(index)], "scan order is a permutation");
            seen[usize::from(index)] = true;
        }
    }

    #[test]
    fn intra_quant_matrix_matches_the_document() {
        assert_eq!(INTRA_QUANT.len(), 64);
        assert_eq!(INTRA_QUANT[0], 8);
        assert_eq!(INTRA_QUANT[1], 16);
        assert_eq!(INTRA_QUANT[2], 19);
        assert_eq!(INTRA_QUANT[7], 34);
        assert_eq!(INTRA_QUANT[8], 16);
        assert_eq!(INTRA_QUANT[9], 16);
        assert_eq!(INTRA_QUANT[56], 27);
        assert_eq!(INTRA_QUANT[63], 83);
    }

    #[test]
    fn ac_codes_are_prefix_free() {
        // The decoder recognizes a code by its first matching length, so no code may
        // be a prefix of another. EOB and ESC join the same code space (§5.3, §5.4);
        // the twelve-zero prefix is the only 12-bit pattern left uncovered.
        let mut codes: Vec<&str> = AC_CODES
            .iter()
            .map(|&(_, _, code)| code)
            .chain([EOB_CODE, ESC_CODE])
            .collect();

        codes.sort_unstable();

        for (index, code) in codes.iter().enumerate() {
            for other in &codes[index + 1..] {
                assert!(
                    !other.starts_with(code),
                    "code {code} is a prefix of {other}"
                );
            }
        }
    }

    /// The LSB-first value of a code written in transmission order, for the reference
    /// scan below.
    fn code_value_of(code: &str) -> u32 {
        let mut value = 0u32;

        for (index, byte) in code.bytes().enumerate() {
            if byte == b'1' {
                value |= 1u32 << index;
            }
        }

        value
    }

    /// The symbol a lookup entry holds, unless the window is not a code.
    fn entry_symbol(entry: AcLookupEntry) -> Option<(AcSymbol, usize)> {
        if entry.length == 0 {
            return None;
        }

        let symbol = match entry.kind {
            KIND_EOB => AcSymbol::Eob,
            KIND_ESCAPE => AcSymbol::Escape,
            _ => AcSymbol::RunLevel {
                run: entry.run,
                level: entry.level,
            },
        };

        Some((symbol, usize::from(entry.length)))
    }

    /// The reference decoder this table replaced: at each length 1..=16, the first
    /// documented code of that length matching the window's low bits wins.
    fn reference_scan(
        window: u32,
        by_length: &[Vec<(u32, AcSymbol)>; AC_CODE_MAX_BITS as usize + 1],
    ) -> Option<(AcSymbol, usize)> {
        for (length, codes) in by_length.iter().enumerate().skip(1) {
            let prefix = window & ((1u32 << length) - 1);

            for &(value, symbol) in codes {
                if value == prefix {
                    return Some((symbol, length));
                }
            }
        }

        None
    }

    #[test]
    fn every_documented_ac_code_resolves_through_one_peek() {
        // Every code, with the bits that follow it, and how many bits the reader must
        // use: a table entry leaves its sign bit to the caller.
        let mut cases: Vec<(&str, AcSymbol, usize)> = AC_CODES
            .iter()
            .map(|&(run, level, code)| (code, AcSymbol::RunLevel { run, level }, code.len()))
            .collect();

        cases.push((EOB_CODE, AcSymbol::Eob, EOB_CODE.len()));
        cases.push((ESC_CODE, AcSymbol::Escape, ESC_CODE.len()));

        for (code, expected, consumed) in cases {
            // Bits after the code must not change what it resolves to.
            let bits = format!("{code}1010101");
            let bytes = pack(&bits);
            let mut reader = BitReader::new(&bytes);

            assert_eq!(
                read_ac_symbol(&mut reader).expect("symbol"),
                expected,
                "code {code}"
            );
            assert_eq!(
                reader.remaining(),
                bytes.len() * 8 - consumed,
                "code {code} must consume exactly its own length"
            );
        }
    }

    #[test]
    fn ac_lookup_agrees_with_the_reference_scan_for_every_window() {
        let mut by_length: [Vec<(u32, AcSymbol)>; AC_CODE_MAX_BITS as usize + 1] =
            std::array::from_fn(|_| Vec::new());

        for &(run, level, code) in &AC_CODES {
            by_length[code.len()].push((code_value_of(code), AcSymbol::RunLevel { run, level }));
        }

        by_length[EOB_CODE.len()].push((code_value_of(EOB_CODE), AcSymbol::Eob));
        by_length[ESC_CODE.len()].push((code_value_of(ESC_CODE), AcSymbol::Escape));

        // Every 16-bit window, valid or not: the two levels must accept exactly the bit
        // patterns the scan accepted, with the same symbol and the same length.
        for window in 0..=u32::from(u16::MAX) {
            assert_eq!(
                entry_symbol(ac_lookup(window)),
                reference_scan(window, &by_length),
                "window {window:#018b}"
            );
        }
    }

    #[test]
    fn the_two_level_tables_hold_what_the_flat_table_held() {
        // The flat table this replaced held one entry per 16-bit window: 256 KB. The
        // two levels hold one entry per first-level window and one per second-level
        // tail, which is a fifty-second of that, and the first level is the whole of
        // what a decoder reads for 38 of the 123 code words.
        let entry = std::mem::size_of::<AcLookupEntry>();
        let flat = (1usize << AC_CODE_MAX_BITS) * entry;
        let split = (AC_FIRST_LEN + AC_SECOND_LEN) * entry;

        assert_eq!(entry, 4);
        assert_eq!(flat, 262_144);
        assert_eq!(AC_SECOND_BUCKETS, 4);
        assert_eq!(split, 5_120);
    }

    #[test]
    fn only_the_long_prefixes_leave_the_first_level() {
        // The first level decides every window outright except the four first bytes
        // that start a code longer than a byte.
        let second = AC_TABLES
            .first
            .iter()
            .filter(|entry| entry.kind == KIND_SECOND_LEVEL)
            .count();

        assert_eq!(second, AC_SECOND_BUCKETS);
        assert_eq!(second, 4);
        assert!(AC_TABLES.first.iter().all(|entry| entry.kind != KIND_NONE));

        // Every long code is reachable at its own length through its bucket.
        for &(_, _, code) in &AC_CODES {
            if code.len() > AC_FIRST_BITS as usize {
                let value = code_value_of(code);
                let bucket = AC_TABLES.first[(value & AC_FIRST_MASK) as usize];

                assert_eq!(bucket.kind, KIND_SECOND_LEVEL);
                assert_eq!(u32::from(bucket.length), AC_FIRST_BITS);
                assert_eq!(ac_lookup(value).length as usize, code.len());
                assert_eq!(ac_lookup(value).kind, KIND_RUN_LEVEL);
            }
        }
    }

    /// The symbol a DC lookup entry holds, unless the window is not a code.
    fn dc_entry_symbol(entry: DcLookupEntry) -> Option<(u8, usize)> {
        if entry.length == 0 {
            return None;
        }

        Some((entry.size, usize::from(entry.length)))
    }

    /// The scan the DC tables replaced: at each length 1..=10, the first documented
    /// code of that length matching the window's low bits wins.
    fn dc_reference_scan(window: u32, codes: &[&str; 12]) -> Option<(u8, usize)> {
        for length in 1..=DC_CODE_MAX_BITS as usize {
            let prefix = window & ((1u32 << length) - 1);

            for (size, code) in codes.iter().enumerate() {
                if code.len() == length && code_value_of(code) == prefix {
                    return Some((size as u8, length));
                }
            }
        }

        None
    }

    #[test]
    fn dc_size_codes_are_prefix_free() {
        for codes in [&DC_LUMA_CODES, &DC_CHROMA_CODES] {
            let mut sorted: Vec<&str> = codes.to_vec();

            sorted.sort_unstable();

            for (index, code) in sorted.iter().enumerate() {
                for other in &sorted[index + 1..] {
                    assert!(
                        !other.starts_with(code),
                        "code {code} is a prefix of {other}"
                    );
                }
            }
        }
    }

    #[test]
    fn dc_lookup_agrees_with_the_reference_scan_for_every_window() {
        for (codes, table) in [
            (&DC_LUMA_CODES, &DC_LUMA_LOOKUP),
            (&DC_CHROMA_CODES, &DC_CHROMA_LOOKUP),
        ] {
            // Every 10-bit window: the table must accept exactly the patterns the scan
            // accepted, with the same size and the same length.
            for window in 0..DC_LOOKUP_LEN as u32 {
                assert_eq!(
                    dc_entry_symbol(table[window as usize]),
                    dc_reference_scan(window, codes),
                    "window {window:#012b}"
                );
            }
        }
    }

    #[test]
    fn dc_size_codes_decode_to_their_index() {
        let cases: [(&str, bool, u8); 8] = [
            ("100", false, 0),
            ("00", false, 1),
            ("101", false, 3),
            ("111111111", false, 11),
            ("00", true, 0),
            ("01", true, 1),
            ("10", true, 2),
            ("1111111111", true, 11),
        ];

        for (code, chroma, expected) in cases {
            let bytes = pack(code);
            let mut reader = BitReader::new(&bytes);

            assert_eq!(read_dc_size(&mut reader, chroma).expect("size"), expected);
        }
    }

    #[test]
    fn skip_run_worked_examples_decode() {
        for (run, groups) in SKIP_RUN_EXAMPLES {
            let code = groups.concat();
            let bytes = pack(&code);
            let mut reader = BitReader::new(&bytes);

            assert_eq!(
                read_skip_run(&mut reader, run as usize).expect("run"),
                run as usize,
                "code {code} should decode to run {run}"
            );
        }
    }

    #[test]
    fn skip_run_is_bounded_by_the_row() {
        // Run 4 ("00110") does not fit in a row with three macroblocks left.
        let bytes = pack("00110");
        let mut reader = BitReader::new(&bytes);

        assert!(read_skip_run(&mut reader, 3).is_err());
    }

    #[test]
    fn skip_run_continues_after_a_31_group() {
        // Run 32 is "00000 010": one 31 group and then a run of one.
        let bytes = pack("00000010");
        let mut reader = BitReader::new(&bytes);

        assert_eq!(read_skip_run(&mut reader, 40).expect("run"), 32);
    }

    #[test]
    fn ac_symbols_decode_including_eob_and_escape() {
        // A table entry is followed by its sign bit, so the packed code carries one.
        let cases: [(&str, AcSymbol); 4] = [
            ("100", AcSymbol::RunLevel { run: 0, level: 1 }),
            ("0110", AcSymbol::Eob),
            ("000001", AcSymbol::Escape),
            (
                "00000000000110110",
                AcSymbol::RunLevel { run: 31, level: 1 },
            ),
        ];

        for (code, expected) in cases {
            let bytes = pack(code);
            let mut reader = BitReader::new(&bytes);

            assert_eq!(read_ac_symbol(&mut reader).expect("symbol"), expected);
        }
    }

    #[test]
    fn twelve_zero_bits_are_not_an_ac_code() {
        let bytes = pack("000000000000");
        let mut reader = BitReader::new(&bytes);

        assert!(read_ac_symbol(&mut reader).is_err());
    }

    #[test]
    fn block_kind_prefixes_decode() {
        for (code, expected) in [
            ("0", BlockKind::Full),
            ("10", BlockKind::Repeat),
            ("11", BlockKind::DcOnly),
        ] {
            let bytes = pack(code);
            let mut reader = BitReader::new(&bytes);

            assert_eq!(read_block_kind(&mut reader).expect("kind"), expected);
        }
    }

    #[test]
    fn block_kind_codes_match_the_document() {
        assert_eq!(KIND_FULL_CODE, "0");
        assert_eq!(KIND_REPEAT_CODE, "10");
        assert_eq!(KIND_DC_ONLY_CODE, "11");
        assert_eq!(MODE_PER_BLOCK, 0);
        assert_eq!(MODE_ALL_FULL, 1);
        assert_eq!(ALPHA_REPEAT, 1);
        assert_eq!(ALPHA_FOLLOW, 0);
    }
}

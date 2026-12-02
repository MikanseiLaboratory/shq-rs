//! The intra picture encoder of `docs/protocol/video.md`.
//!
//! [`encode`] writes exactly one new-format payload, as §3.3–§3.5 describe: the first
//! byte `100 + Q` (§3.3), the eight-byte wrapper of §3.4, one row chunk per macroblock
//! row with its three-byte little-endian size (§3.5), and four trailing zeroes. Inside a
//! chunk it writes the macroblock syntax of §4.8 from the tables of §5: a forward DCT
//! (§4.2), the quantisation of §4.3, the DC differential prediction of §4.5/§4.6, and AC
//! run/level codes with the escape of §4.7. The tests at the bottom of this module read
//! every layout back through [`crate::decode`].
//!
//! [`picture_from_rgba`] builds the [`Picture`] that both directions share from 8-bit
//! RGBA: limited-range Y′CbCr (§2.2), pair-averaged chroma, alpha copied straight
//! through, and planes padded to whole macroblocks with the visible size reported
//! (§2.5, §6.4).
//!
//! # The syntax choices of §7.1
//!
//! §7.1 lists syntax that carries no information. This encoder takes the simplest legal
//! option in each case:
//!
//! - **mode bit**: always `1`, "every colour block is FULL" (§5.7), so no block-kind
//!   prefix is written for a colour block.
//! - **skip runs**: never. Every macroblock is coded, and the run before it is the code
//!   for a run of zero, `1` (§5.1).
//! - **block kinds**: every block — colour and alpha — is FULL. No DC-only or REPEAT
//!   block is emitted, and a block with no AC still ends with its end-of-block code
//!   (§4.7, §6.3).
//! - **alpha switch**: `0`, "alpha blocks follow, each with a kind prefix unless the mode
//!   bit was 1" (§5.7). Because the mode bit is 1, the alpha blocks are FULL and carry no
//!   kind prefix either.
//! - **escape versus direct AC codes**: a direct table entry whenever §5.4 has one for the
//!   (run, level) pair, the escape otherwise.
//! - **chunk length**: exactly the bytes the row's symbols need, no slack.
//! - **padding**: the last byte of a chunk is padded with zero bits.
//! - **trailer**: the four bytes after the last chunk are zero (§3.5).
//! - **wrapper bytes 1–5**: written faithfully to the geometry and layout being encoded,
//!   even though the decoder takes both from the extension header (§3.4, §7.1).
//! - **short DC**: never. Wrapper byte 6 is zero, so the DC multiplier is 16 and the
//!   predictors start at 1024 (§4.3, §4.5).
//!
//! # Measured round trips
//!
//! Every test below decodes its own payload with [`crate::decode`]. A picture whose blocks
//! carry no AC reconstructs exactly (§6.3). Otherwise the quantiser of §4.3 is the whole
//! loss: the measured worst sample error is 1–3 at Q98 (PSNR 54–57 dB), 4 for a gradient and
//! 16 for a single bright pixel at Q90, and 10 and 70 at Q70. §9.3's encoder floors — 45 dB
//! at Q98, 32 dB at Q70 and 28 dB at Q52 — are asserted for the gradient.
//!
//! # What is still unverified
//!
//! Points where the document is silent or ambiguous and this encoder had to choose.
//! Each is also marked with a `UNVERIFIED:` comment at the decision site.
//!
//! - **Edge replication in the transform.** Blocks that reach past the visible picture are
//!   still coded (§4.1), but the document does not say what a sample outside the visible
//!   area means to an encoder. This encoder replicates the nearest visible sample, which
//!   §7.2 records as the reference encoder's policy; the choice changes the levels of that
//!   block only, never a visible sample.
//! - **Chroma at an odd edge.** §2.2 says chroma is pair-averaged, but not what a pair or a
//!   2 × 2 footprint does at an odd width or height. This encoder averages the samples that
//!   exist, so the last chroma column or row of an odd picture is a single sample's colour.
//! - **The high-precision flag.** Wrapper byte 6 bit 2 stays zero: this encoder only ever
//!   receives 8-bit planes, so it cannot claim a deeper source (§3.4, §6.5).
//! - **Implementation limit.** §2.5's "8192 × 8192 samples and 8192 × 4320 pixels in total"
//!   is read exactly as [`crate::decode`] reads it.

use crate::Error;

use std::ops::Range;

#[cfg(target_arch = "x86_64")]
use crate::simd::avx2_available;

use crate::tables::{
    self, AC_CODES, DC_CHROMA_CODES, DC_LUMA_CODES, EOB_CODE, ESC_CODE, INTRA_QUANT, ZIGZAG,
};
use crate::wire::{Layout, Sampling};
use crate::{Picture, Plane};

/// The side of one coded block, in samples (§4.1).
const BLOCK: u32 = 8;

/// The side of one macroblock, in luma samples (§4.1).
const MACROBLOCK: u32 = 16;

/// Length of the new-format wrapper, first byte included (§3.4).
const WRAPPER_LEN: usize = 8;

/// Length of a row chunk's little-endian size field (§3.5).
const CHUNK_SIZE_LEN: usize = 3;

/// The four zero bytes that close the picture (§3.5).
const TRAILER: [u8; 4] = [0; 4];

/// The largest a row chunk's size field can express, because it is 24 bits wide (§3.5).
const CHUNK_SIZE_MAX: usize = 0xFF_FFFF;

/// The DC predictor's value at the start of every macroblock row in normal mode (§4.5).
const PREDICTOR_INITIAL: i16 = 1024;

/// The widest level the syntax carries, `|level| <= 2047` (§4.3).
const MAX_LEVEL: i32 = 2047;

/// The widest DC difference the size table signals, `sz` 0..=11 (§4.6).
const MAX_DC_SIZE: u32 = 11;

/// The largest side of a picture the reference decoder accepts (§2.5).
const MAX_DIMENSION: u32 = 8192;

/// The largest total pixel count the reference decoder accepts, 8192 × 4320 (§2.5).
const MAX_PIXELS: u64 = 8192 * 4320;

/// The largest width or height the wrapper's own 16-bit fields can hold (§2.5, §3.4).
const MAX_WRAPPER_DIMENSION: u32 = u16::MAX as u32;

/// The `00000` group that stands for 31 skipped macroblocks (§5.1).
const SKIP_RUN_GROUP: &str = "00000";

/// How many macroblocks one `00000` group of §5.1 stands for.
const SKIP_RUN_GROUP_RUN: u32 = 31;

/// The fewest macroblock rows worth splitting a picture over threads for.
///
/// The same floor the decoder uses ([`crate::decode`]): below it the thread hand-off
/// costs more than the rows it shares.
const PARALLEL_MINIMUM_ROWS: u32 = 8;

/// The fewest pixels worth splitting a picture over threads for, as the decoder has it.
const PARALLEL_MINIMUM_PIXELS: u64 = 256 * 256;

/// The most bands one picture is encoded in, however many cores there are.
const MAXIMUM_BANDS: u32 = 16;

/// The macroblock mode bit this encoder writes: `1`, every colour block FULL (§5.7).
const MODE_BIT: bool = tables::MODE_ALL_FULL == 1;

/// The alpha switch this encoder writes: `0`, the alpha blocks follow (§5.7).
const ALPHA_SWITCH: bool = tables::ALPHA_FOLLOW == 1;

/// The luma weight of red for the BT.709 matrix, the default of §2.4.
const KR: f64 = 0.2126;

/// The luma weight of blue for the BT.709 matrix, the default of §2.4.
const KB: f64 = 0.0722;

/// The luma weight of green, derived and never transmitted (§2.4).
const KG: f64 = 1.0 - KR - KB;

/// Encodes one picture as a new-format payload.
///
/// `quality` is `Q` in 1..=99; the payload's first byte is `100 + Q` (§3.3). The geometry
/// and the layout are the picture's own, and a decoder is expected to be told them by
/// the video extension header (§3.2, §3.4).
///
/// The planes are read over their visible area only: a block that reaches past the last
/// visible sample is coded with edge replication (§7.2).
///
/// # Errors
///
/// Returns [`Error::Invalid`] when `quality` is outside 1..=99, when a dimension is
/// zero or above the wrapper's 16-bit fields (§2.5), when the picture is above the
/// implementation limit (§2.5), when the layout is not one of the five intra layouts
/// (§2.2), when a plane is shorter than the geometry the layout declares, or when a row's
/// bitstream would not fit the chunk's 24-bit size field (§3.5).
pub fn encode(picture: &Picture, quality: u8) -> Result<Vec<u8>, Error> {
    if quality == 0 || quality > 99 {
        return Err(Error::Invalid(
            "quality is outside 1..=99 for the new format (§3.3)",
        ));
    }

    check_geometry(picture.width, picture.height)?;

    let digit = layout_digit(picture.layout).ok_or(Error::Invalid(
        "FourCC is not one of the five intra layouts (§2.2)",
    ))?;

    let rows = picture.height.div_ceil(MACROBLOCK);

    let mut payload = vec![0u8; WRAPPER_LEN];
    payload[0] = 100 + quality;
    payload[1..3].copy_from_slice(&(picture.width as u16).to_le_bytes());
    payload[3..5].copy_from_slice(&(picture.height as u16).to_le_bytes());
    // §3.4: the layout digit sits in the high nibble and the low nibble is zero.
    payload[5] = digit;
    // §3.4: bits 0–1 select short-DC mode and bit 2 flags a high-precision source; this
    // encoder uses neither, and bytes 6 and 7 are otherwise zero.
    payload[6] = 0;
    payload[7] = 0;

    let bands = row_bands(rows, parallel_band_count(picture.width, picture.height));

    for body in encode_bands(picture, quality, &bands)? {
        for data in body {
            let size = CHUNK_SIZE_LEN + data.len();
            let bytes = (size as u32).to_le_bytes();

            payload.extend_from_slice(&bytes[..CHUNK_SIZE_LEN]);
            payload.extend_from_slice(&data);
        }
    }

    payload.extend_from_slice(&TRAILER);

    Ok(payload)
}

/// Encodes every macroblock row, in bands the caller may run in parallel.
///
/// The body of each row is returned with the rows in order, whichever way the bands were
/// run, because §3.5 puts one row chunk per macroblock row and the payload is their
/// concatenation. The band boundaries fall on macroblock rows only, and every row of §4.8
/// starts from the same predictor state ([`PREDICTOR_INITIAL`]), so a band is an
/// independent unit of work: the bytes cannot depend on where the bands are cut.
///
/// # Errors
///
/// Returns the first error in row order. A band that fails stops that band only; the
/// bands before it are still joined first, so the error reported is the one the
/// sequential encoder would have stopped at.
fn encode_bands(
    picture: &Picture,
    quality: u8,
    bands: &[Range<u32>],
) -> Result<Vec<Vec<Vec<u8>>>, Error> {
    let Some(first) = bands.first() else {
        return Ok(Vec::new());
    };

    if bands.len() == 1 {
        return Ok(vec![encode_band(picture, quality, first)?]);
    }

    #[cfg(feature = "rayon")]
    if crate::parallel::use_rayon() {
        use rayon::prelude::*;

        crate::parallel::init();
        let results: Vec<Result<Vec<Vec<u8>>, Error>> = bands
            .par_iter()
            .map(|band| encode_band(picture, quality, band))
            .collect();
        let mut bodies = Vec::with_capacity(results.len());

        // The results arrive in band order, so the first failure is the earliest row.
        for result in results {
            bodies.push(result?);
        }

        return Ok(bodies);
    }

    {
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(bands.len());

            for band in bands {
                handles.push(scope.spawn(move || encode_band(picture, quality, band)));
            }

            let mut bodies = Vec::with_capacity(bands.len());
            let mut failure = None;

            for handle in handles {
                match handle.join() {
                    Ok(Ok(rows)) => bodies.push(rows),
                    Ok(Err(error)) => failure = failure.or(Some(error)),
                    Err(_) => {
                        return Err(Error::Invalid("a row encoder thread panicked"));
                    }
                }
            }

            match failure {
                Some(error) => Err(error),
                None => Ok(bodies),
            }
        })
    }
}

/// Encodes the macroblock rows of one band, in row order.
fn encode_band(picture: &Picture, quality: u8, band: &Range<u32>) -> Result<Vec<Vec<u8>>, Error> {
    let mut encoder = RowEncoder::new(picture, quality)?;
    let mut rows = Vec::with_capacity((band.end - band.start) as usize);

    for row in band.clone() {
        rows.push(encoder.encode_row(row)?);
    }

    Ok(rows)
}

/// The number of bands one picture is encoded in.
///
/// A small picture stays on the calling thread, because the hand-off would cost more than
/// the rows it shares. A large one is split as wide as the process may run in parallel,
/// no wider than [`MAXIMUM_BANDS`] and no wider than the rows it has. The thresholds are
/// the decoder's ([`crate::decode`] splits a payload up the same way), so a picture is
/// never divided more finely than the picture on the other side of the wire.
fn parallel_band_count(width: u32, height: u32) -> u32 {
    let rows = height.div_ceil(MACROBLOCK);

    if rows < PARALLEL_MINIMUM_ROWS
        || u64::from(width) * u64::from(height) < PARALLEL_MINIMUM_PIXELS
    {
        return 1;
    }

    let available = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);

    u32::try_from(available)
        .map_or(MAXIMUM_BANDS, |count| count.min(MAXIMUM_BANDS))
        .min(rows)
}

/// Splits `rows` macroblock rows into `count` contiguous bands, as evenly as possible.
fn row_bands(rows: u32, count: u32) -> Vec<Range<u32>> {
    let count = count.min(rows).max(1);
    let base = rows / count;
    let extra = rows % count;
    let mut bands = Vec::with_capacity(count as usize);
    let mut first = 0;

    for index in 0..count {
        let size = base + u32::from(index < extra);

        bands.push(first..first + size);
        first += size;
    }

    bands
}

/// Converts 8-bit RGBA pixels into the planes one layout needs.
///
/// The conversion is the limited-range BT.709 Y′CbCr of §2.2 and §2.4: luma 16–235,
/// chroma 16–240 with 128 for no colour, chroma pair-averaged horizontally and, for
/// 4:2:0, vertically as well, and alpha copied straight through.
///
/// The returned planes are the ones a decoder delivers: padded to whole macroblocks as
/// §2.5 describes, `width` and `height` naming the visible samples and `stride` the
/// padded row length (§6.4). The padding replicates the last visible sample on each side.
///
/// # Errors
///
/// Returns [`Error::Invalid`] when a dimension is zero or above the wrapper's
/// 16-bit fields (§2.5), when the picture is above the implementation limit (§2.5), when
/// the layout is not one of the five intra layouts (§2.2), or when `rgba` is shorter than
/// `width × height × 4` bytes.
pub fn picture_from_rgba(
    width: u32,
    height: u32,
    layout: Layout,
    rgba: &[u8],
) -> Result<Picture, Error> {
    check_geometry(width, height)?;

    let dims = visible_dims(layout, width, height)?;
    let sampling = layout
        .sampling()
        .ok_or(Error::Invalid("FourCC has no sampling (§2.2)"))?;
    let (chroma_mb_width, chroma_mb_height) = layout
        .chroma_mb()
        .ok_or(Error::Invalid("FourCC has no chroma macroblock (§2.2)"))?;

    let needed = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or(Error::Invalid("picture size overflows"))?;

    if rgba.len() < needed {
        return Err(Error::Invalid(
            "RGBA buffer is shorter than width × height × 4",
        ));
    }

    // §4.1: a picture is `ceil(w/16)` by `ceil(h/16)` macroblocks, so the padded luma
    // plane is `16·columns` by `16·rows` and the chroma planes use their macroblock size
    // from §2.2.
    let columns = width.div_ceil(MACROBLOCK);
    let rows = height.div_ceil(MACROBLOCK);

    let padded = [
        (MACROBLOCK * columns, MACROBLOCK * rows),
        (chroma_mb_width * columns, chroma_mb_height * rows),
        (chroma_mb_width * columns, chroma_mb_height * rows),
        if dims[3].0 == 0 {
            (0, 0)
        } else {
            (MACROBLOCK * columns, MACROBLOCK * rows)
        },
    ];

    let mut planes: [Plane; 4] = std::array::from_fn(|index| {
        let (plane_width, plane_height) = padded[index];

        Plane {
            width: dims[index].0,
            height: dims[index].1,
            stride: plane_width as usize,
            data: vec![0u8; plane_width as usize * plane_height as usize],
        }
    });

    fill_planes(
        &mut planes,
        width,
        height,
        rgba,
        sampling,
        parallel_band_count(width, height),
    );

    Ok(Picture {
        width,
        height,
        layout,
        planes,
    })
}

/// Rejects a geometry the payload cannot describe (§2.5).
///
/// UNVERIFIED: §2.5 gives "8192 × 8192 samples and 8192 × 4320 pixels in total"; this
/// encoder reads that as the per-side limit and the total pixel limit, exactly as the
/// decoder does.
fn check_geometry(width: u32, height: u32) -> Result<(), Error> {
    if width == 0 || height == 0 {
        return Err(Error::Invalid("picture has a zero width or height (§2.5)"));
    }

    // §2.5: the payload's own width and height fields are 16 bits each.
    if width > MAX_WRAPPER_DIMENSION || height > MAX_WRAPPER_DIMENSION {
        return Err(Error::Invalid(
            "picture is wider or taller than the wrapper's 16-bit fields (§2.5)",
        ));
    }

    if width > MAX_DIMENSION
        || height > MAX_DIMENSION
        || u64::from(width) * u64::from(height) > MAX_PIXELS
    {
        return Err(Error::Invalid(
            "picture exceeds the implementation limit (§2.5)",
        ));
    }

    Ok(())
}

/// The visible size of each plane for a layout, in the order Y, Cb, Cr, A (§2.2).
fn visible_dims(layout: Layout, width: u32, height: u32) -> Result<[(u32, u32); 4], Error> {
    if !layout.is_decoded_picture() {
        return Err(Error::Invalid(
            "FourCC is not one of the five intra layouts (§2.2)",
        ));
    }

    layout
        .plane_dims(width, height)
        .ok_or(Error::Invalid("FourCC has no intra plane layout (§2.2)"))
}

/// The layout digit of wrapper byte 5, in the high nibble (§3.4).
fn layout_digit(layout: Layout) -> Option<u8> {
    match layout {
        Layout::Shq0 => Some(0x00),
        Layout::Shq2 => Some(0x20),
        Layout::Shq4 => Some(0x40),
        Layout::Shq7 => Some(0x70),
        Layout::Shq9 => Some(0x90),
        _ => None,
    }
}

/// Reads a block's samples from the visible area of a plane (§4.1).
///
/// One picture's geometry, shared by every row.
struct PlaneSource<'a> {
    /// The picture the samples come from.
    picture: &'a Picture,

    /// The visible size of each plane, in the order Y, Cb, Cr, A (§2.2).
    dims: [(u32, u32); 4],
}

impl<'a> PlaneSource<'a> {
    /// Checks that every plane the layout needs is large enough, and records the visible
    /// geometry.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] when the layout is not one of the five intra
    /// layouts or a plane is shorter than the geometry the layout declares.
    fn new(picture: &'a Picture) -> Result<Self, Error> {
        let dims = visible_dims(picture.layout, picture.width, picture.height)?;

        for (&(width, height), plane) in dims.iter().zip(picture.planes.iter()) {
            // A layout without alpha declares an empty fourth plane, which nothing reads.
            if width == 0 || height == 0 {
                continue;
            }

            // The last sample of the last visible row is the furthest one a block can
            // reach, once its rows are clamped to the visible height.
            let needed = plane
                .stride
                .checked_mul(height as usize - 1)
                .and_then(|rows| rows.checked_add(width as usize));

            let Some(needed) = needed else {
                return Err(Error::Invalid("plane size overflows"));
            };

            if plane.width < width
                || plane.height < height
                || plane.stride < width as usize
                || plane.data.len() < needed
            {
                return Err(Error::Invalid(
                    "plane is shorter than the geometry its layout declares (§2.5)",
                ));
            }
        }

        Ok(Self { picture, dims })
    }

    /// Returns the 8 × 8 samples of the block whose top-left sample is at `(x, y)`.
    ///
    /// Samples past the visible edge repeat the nearest visible sample, so the padding a
    /// caller may hold behind the visible area is never read.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] when `plane` is above three or the plane's buffer
    /// is shorter than the size the constructor checked.
    fn block(&self, plane: usize, x: u32, y: u32) -> Result<[u8; 64], Error> {
        let source = self
            .picture
            .planes
            .get(plane)
            .ok_or(Error::Invalid("block plane index is above three"))?;
        let &(width, height) = self
            .dims
            .get(plane)
            .ok_or(Error::Invalid("block plane index is above three"))?;

        if width == 0 || height == 0 {
            return Err(Error::Invalid(
                "block refers to a plane its layout does not carry (§2.2)",
            ));
        }

        let mut samples = [0u8; 64];

        // A block wholly inside the visible area needs no replication, and the
        // constructor has already checked that the visible area of the plane is in the
        // buffer: eight whole rows can be copied instead of clamping every sample. The
        // copy is still fallible, because index arithmetic that can wrap must not.
        if x + BLOCK <= width && y + BLOCK <= height {
            for (line, target) in samples.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                let start = (y as usize + line).wrapping_mul(source.stride) + x as usize;
                let row = source
                    .data
                    .get(start..start + BLOCK as usize)
                    .ok_or(Error::Invalid(
                        "plane is shorter than the geometry its layout declares (§2.5)",
                    ))?;

                target.copy_from_slice(row);
            }

            return Ok(samples);
        }

        for line in 0..BLOCK {
            let row = (y + line).min(height - 1) as usize;

            for column in 0..BLOCK {
                let sample = (x + column).min(width - 1) as usize;
                let at = row * source.stride + sample;

                samples[(line * BLOCK + column) as usize] = *source.data.get(at).ok_or(
                    Error::Invalid("plane is shorter than the geometry its layout declares (§2.5)"),
                )?;
            }
        }

        Ok(samples)
    }
}

/// One macroblock row's syntax writer, with the row's prediction state (§4.5, §4.8).
struct RowEncoder<'a> {
    /// The visible samples of the picture.
    planes: PlaneSource<'a>,

    /// The layout, which fixes the block order and chroma macroblock size (§4.1).
    layout: Layout,

    /// The quantisation constants `Q` implies, shared by every block of the picture.
    plan: QuantPlan,

    /// Macroblocks per row, `ceil(width / 16)` (§4.1).
    columns: u32,

    /// The chroma macroblock size from §2.2.
    chroma_mb: (u32, u32),

    /// The DC predictors of the row, one per plane, reset per row (§4.5).
    predictors: [i16; 4],
}

impl<'a> RowEncoder<'a> {
    /// Prepares one picture's row encoder.
    ///
    /// # Errors
    ///
    /// Returns the errors [`PlaneSource::new`] reports.
    fn new(picture: &'a Picture, quality: u8) -> Result<Self, Error> {
        let chroma_mb = picture
            .layout
            .chroma_mb()
            .ok_or(Error::Invalid("FourCC has no chroma macroblock (§2.2)"))?;

        Ok(Self {
            planes: PlaneSource::new(picture)?,
            layout: picture.layout,
            plan: QuantPlan::new(quality),
            columns: picture.width.div_ceil(MACROBLOCK),
            chroma_mb,
            predictors: [PREDICTOR_INITIAL; 4],
        })
    }

    /// Encodes one macroblock row into its own chunk body (§3.5, §4.8).
    ///
    /// # Errors
    ///
    /// Returns the errors block encoding and plane reading report, and
    /// [`Error::Invalid`] when the row's bits do not fit the chunk's 24-bit size
    /// field (§3.5).
    fn encode_row(&mut self, row: u32) -> Result<Vec<u8>, Error> {
        let mut writer = BitWriter::with_capacity(self.columns as usize * 96);

        // §4.5: all four predictors are reset at the start of every macroblock row.
        self.predictors = [PREDICTOR_INITIAL; 4];

        for column in 0..self.columns {
            // §4.8: a skip run precedes every macroblock. This encoder never skips, so the
            // run is zero and its code is the single bit `1` (§5.1).
            write_skip_run(&mut writer, 0);

            // §5.7: the mode bit `1` makes every colour block FULL, so no kind prefix
            // follows for any of them.
            writer.write_bit(MODE_BIT);

            for &spec in colour_blocks(self.layout) {
                self.encode_block(&mut writer, spec, row, column)?;
            }

            if self.layout.has_alpha() {
                // §5.7: the alpha switch `0` means the alpha blocks follow; the mode bit
                // already made them FULL, so they carry no kind prefix either.
                writer.write_bit(ALPHA_SWITCH);

                for spec in ALPHA_BLOCKS {
                    self.encode_block(&mut writer, spec, row, column)?;
                }
            }
        }

        let data = writer.finish();

        if CHUNK_SIZE_LEN + data.len() > CHUNK_SIZE_MAX {
            return Err(Error::Invalid(
                "row chunk is larger than the 24-bit size field (§3.5)",
            ));
        }

        Ok(data)
    }

    /// Encodes one FULL block: its DC difference and its AC symbols up to end-of-block
    /// (§4.7, §4.9).
    fn encode_block(
        &mut self,
        writer: &mut BitWriter,
        spec: BlockSpec,
        row: u32,
        column: u32,
    ) -> Result<(), Error> {
        let (x, y) = self.origin(spec, row, column);
        let plane = usize::from(spec.plane);
        let samples = self.planes.block(plane, x, y)?;
        let quantised = quantise(&samples, &self.plan);

        // §4.5: `pred = (pred − diff) as i16`, so the difference the decoder must read is
        // the old predictor minus the level this block wants.
        let difference = i32::from(self.predictors[plane]) - quantised.dc;

        write_dc_difference(writer, plane, difference)?;
        write_ac(writer, &quantised.levels);

        self.predictors[plane] = quantised.dc as i16;

        Ok(())
    }

    /// The plane origin of one block, in samples (§4.1).
    ///
    /// Luma and alpha use `16·column`, `16·row`; chroma uses the macroblock size of §2.2.
    fn origin(&self, spec: BlockSpec, row: u32, column: u32) -> (u32, u32) {
        match spec.plane {
            0 | 3 => (MACROBLOCK * column + spec.dx, MACROBLOCK * row + spec.dy),
            _ => (
                self.chroma_mb.0 * column + spec.dx,
                self.chroma_mb.1 * row + spec.dy,
            ),
        }
    }
}

/// A block's plane and its offset inside the macroblock (§4.1).
#[derive(Clone, Copy)]
struct BlockSpec {
    /// Plane index: 0 = Y, 1 = Cb, 2 = Cr, 3 = A.
    plane: u8,

    /// Horizontal offset inside the macroblock, in samples of that plane.
    dx: u32,

    /// Vertical offset inside the macroblock, in samples of that plane.
    dy: u32,
}

/// Shorthand for a [`BlockSpec`] in the orders of §4.1.
const fn at(plane: u8, dx: u32, dy: u32) -> BlockSpec {
    BlockSpec { plane, dx, dy }
}

/// Colour block order for SHQ0: four luma blocks, then Cb and Cr (§4.1).
const COLOUR_SHQ0: [BlockSpec; 6] = [
    at(0, 0, 0),
    at(0, 8, 0),
    at(0, 0, 8),
    at(0, 8, 8),
    at(1, 0, 0),
    at(2, 0, 0),
];

/// Colour block order for SHQ2 and SHQ7: four luma blocks, then two chroma rows (§4.1).
const COLOUR_SHQ2: [BlockSpec; 8] = [
    at(0, 0, 0),
    at(0, 8, 0),
    at(0, 0, 8),
    at(0, 8, 8),
    at(1, 0, 0),
    at(2, 0, 0),
    at(1, 0, 8),
    at(2, 0, 8),
];

/// Colour block order for SHQ4 and SHQ9: four luma blocks, then Cb/Cr per quadrant in the
/// order (0,0), (0,8), (8,0), (8,8) (§4.1).
const COLOUR_SHQ4: [BlockSpec; 12] = [
    at(0, 0, 0),
    at(0, 8, 0),
    at(0, 0, 8),
    at(0, 8, 8),
    at(1, 0, 0),
    at(2, 0, 0),
    at(1, 0, 8),
    at(2, 0, 8),
    at(1, 8, 0),
    at(2, 8, 0),
    at(1, 8, 8),
    at(2, 8, 8),
];

/// Alpha block order: the four quadrants in the luma order (§4.1).
const ALPHA_BLOCKS: [BlockSpec; 4] = [at(3, 0, 0), at(3, 8, 0), at(3, 0, 8), at(3, 8, 8)];

/// The colour blocks of a layout, in the order of §4.1.
///
/// The order is the one the decoder reads; it is repeated here because §4.8 codes the
/// blocks of a macroblock strictly in it.
fn colour_blocks(layout: Layout) -> &'static [BlockSpec] {
    match layout {
        Layout::Shq0 => &COLOUR_SHQ0,
        Layout::Shq2 | Layout::Shq7 => &COLOUR_SHQ2,
        Layout::Shq4 | Layout::Shq9 => &COLOUR_SHQ4,
        _ => &[],
    }
}

/// One block's quantised levels and DC (§4.3).
struct Quantised {
    /// The DC level `D` of §4.3, which is also the decoder's predictor afterwards.
    dc: i32,

    /// The AC levels in raster order; index 0 is zero and unused.
    levels: [i32; 64],
}

/// The per-payload quantisation constants of §4.3.
///
/// The quality fixes the AC multiplier `M[k] = INTRA_QUANT[k]·(100 − Q)` of every raster
/// position, and with it the divisor of §4.3 and the widest level the 16-bit dequantiser
/// can take. Both are integer divisions of a constant, so they are evaluated once per
/// payload instead of once per coefficient: a block would otherwise divide 63 times.
struct QuantPlan {
    /// `M[k]` as the divisor of §4.3, indexed by raster position.
    divisors: [f64; 64],

    /// The largest `|level|` position `k` may take (§4.3).
    limits: [i32; 64],
}

impl QuantPlan {
    /// The constants one quality implies. `Q` is in 1..=99, so `100 − Q` is at least 1.
    fn new(quality: u8) -> Self {
        let scale = i32::from(100 - quality);
        let multipliers: [i32; 64] = std::array::from_fn(|k| i32::from(INTRA_QUANT[k]) * scale);

        Self {
            divisors: multipliers.map(f64::from),
            limits: multipliers.map(|multiplier| (32767 / multiplier).min(MAX_LEVEL)),
        }
    }
}

/// Transforms, quantises and clamps one block (§4.2, §4.3).
fn quantise(samples: &[u8; 64], plan: &QuantPlan) -> Quantised {
    #[cfg(target_arch = "x86_64")]
    if avx2_available() {
        // SAFETY: the block is a full 8 × 8 sample array and `plan` holds the 64 divisors
        // and limits the kernel reads, which the CPU reports AVX2 for.
        return unsafe { quantise_avx2(samples, plan) };
    }

    quantise_scalar(samples, plan)
}

/// Transforms, quantises and clamps one block, one coefficient at a time.
///
/// This is the definition the AVX2 path is tested against.
fn quantise_scalar(samples: &[u8; 64], plan: &QuantPlan) -> Quantised {
    let coefficients = forward_dct(samples);

    let mut levels = [0i32; 64];
    let mut has_ac = false;

    for ((level, &coefficient), position) in levels[1..]
        .iter_mut()
        .zip(coefficients[1..].iter())
        .zip(1..64)
    {
        *level = quantise_level(coefficient, plan.divisors[position], plan.limits[position]);
        has_ac |= *level != 0;
    }

    let dc = quantise_dc(coefficients[0], has_ac);

    Quantised { dc, levels }
}

/// The DC level of one block, from its transform's `F[0]` and whether it has AC (§4.3).
fn quantise_dc(coefficient: f64, has_ac: bool) -> i32 {
    if has_ac {
        // §4.3: the DC level is `round(F[0])`, clamped to 0..2047.
        round_half_away(coefficient).clamp(0, MAX_LEVEL)
    } else {
        // §4.3: a block without AC is filled with `D >> 3`, so `D` must be a multiple of
        // eight for the fill of §6.3 to reproduce the block's mean exactly.
        (round_half_away(coefficient / 8.0) * 8).clamp(0, MAX_LEVEL)
    }
}

/// Transforms, quantises and clamps one block four coefficients at a time with AVX2.
///
/// Both passes of the transform keep the accumulation order of [`forward_dct`]: the row
/// pass sums over `x` in order into one lane per frequency `u`, and the column pass sums
/// over `y` in order into one lane per frequency `u`. The quantisation of §4.3 keeps the
/// scalar expression — `F·16 / M`, rounded half away from zero, clamped to the widest
/// level `M` allows — evaluated four positions at a time. Every operation is the double
/// precision and integer operation the scalar path performs, so the levels match bit for
/// bit.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(
    unsafe_op_in_unsafe_fn,
    reason = "the whole body is one kernel; every operation in it needs the target feature the caller checked for"
)]
unsafe fn quantise_avx2(samples: &[u8; 64], plan: &QuantPlan) -> Quantised {
    use core::arch::x86_64::*;

    let basis = crate::basis::table();

    // The two halves of each column of `B`: `lower[x]` holds `B[0][x]..B[3][x]` and
    // `upper[x]` holds `B[4][x]..B[7][x]`, so a lane is one frequency `u`.
    let lower: [__m256d; 8] =
        std::array::from_fn(|x| _mm256_set_pd(basis[3][x], basis[2][x], basis[1][x], basis[0][x]));
    let upper: [__m256d; 8] =
        std::array::from_fn(|x| _mm256_set_pd(basis[7][x], basis[6][x], basis[5][x], basis[4][x]));

    // Rows first: `intermediate[y][u]`, summed over `x` in order.
    let mut intermediate = [[0.0f64; 8]; 8];

    for y in 0..8 {
        let line: [f64; 8] = std::array::from_fn(|x| f64::from(samples[y * 8 + x]));
        let mut low = _mm256_setzero_pd();
        let mut high = _mm256_setzero_pd();

        for x in 0..8 {
            let sample = _mm256_set1_pd(line[x]);

            low = _mm256_add_pd(low, _mm256_mul_pd(lower[x], sample));
            high = _mm256_add_pd(high, _mm256_mul_pd(upper[x], sample));
        }

        _mm256_storeu_pd(intermediate[y].as_mut_ptr(), low);
        _mm256_storeu_pd(intermediate[y].as_mut_ptr().add(4), high);
    }

    // Then down the columns: `F[v][u]`, summed over `y` in order.
    let mut coefficients = [0.0f64; 64];

    for (v, weights) in basis.iter().enumerate() {
        let mut low = _mm256_setzero_pd();
        let mut high = _mm256_setzero_pd();

        for y in 0..8 {
            let weight = _mm256_set1_pd(weights[y]);

            low = _mm256_add_pd(
                low,
                _mm256_mul_pd(weight, _mm256_loadu_pd(intermediate[y].as_ptr())),
            );
            high = _mm256_add_pd(
                high,
                _mm256_mul_pd(weight, _mm256_loadu_pd(intermediate[y].as_ptr().add(4))),
            );
        }

        _mm256_storeu_pd(coefficients.as_mut_ptr().add(v * 8), low);
        _mm256_storeu_pd(coefficients.as_mut_ptr().add(v * 8 + 4), high);
    }

    // §4.3: the levels of four raster positions at a time. Position 0 is the DC
    // coefficient, which the vector path must leave alone, so its lane is zeroed.
    let mut levels = [0i32; 64];
    let mut any = _mm_setzero_si128();

    for chunk in 0..16 {
        let index = chunk * 4;
        let scaled = _mm256_div_pd(
            _mm256_mul_pd(
                _mm256_loadu_pd(coefficients.as_ptr().add(index)),
                _mm256_set1_pd(16.0),
            ),
            _mm256_loadu_pd(plan.divisors.as_ptr().add(index)),
        );

        // `round_half_away`: `trunc(x + 0.5)` for a positive `x` and `trunc(x − 0.5)` for a
        // negative one, which is `trunc(x + copysign(0.5, x))`.
        let signed_half = _mm256_or_pd(
            _mm256_and_pd(scaled, _mm256_set1_pd(-0.0)),
            _mm256_set1_pd(0.5),
        );
        let mut integers = _mm256_cvttpd_epi32(_mm256_add_pd(scaled, signed_half));

        if chunk == 0 {
            integers = _mm_and_si128(integers, _mm_set_epi32(-1, -1, -1, 0));
        }

        let limits = _mm_loadu_si128(plan.limits.as_ptr().add(index).cast());
        let clamped = _mm_min_epi32(
            _mm_max_epi32(integers, _mm_sub_epi32(_mm_setzero_si128(), limits)),
            limits,
        );

        any = _mm_or_si128(any, clamped);
        _mm_storeu_si128(levels.as_mut_ptr().add(index).cast(), clamped);
    }

    // §4.3: a block has AC when any level outside position 0 is non-zero.
    let has_ac = _mm_testz_si128(any, any) == 0;
    let dc = quantise_dc(coefficients[0], has_ac);

    Quantised { dc, levels }
}

/// Quantises one AC coefficient (§4.3).
///
/// `divisor` is `M[k]` and `limit` the widest level that position may take. The level is
/// `round_half_away_from_zero(F·16 / M)`, clamped so that `|level·M| <= 32767` and
/// `|level| <= 2047`, which is what keeps the decoder's 16-bit dequantisation free of the
/// truncation §6.1 describes.
fn quantise_level(coefficient: f64, divisor: f64, limit: i32) -> i32 {
    let scaled = coefficient * 16.0 / divisor;

    round_half_away(scaled).clamp(-limit, limit)
}

/// Rounds half away from zero (§4.3; §6.2's decoder rule is half up).
fn round_half_away(value: f64) -> i32 {
    if value < 0.0 {
        (value - 0.5).ceil() as i32
    } else {
        (value + 0.5).floor() as i32
    }
}

/// The separable 8 × 8 forward DCT matching §6.2's inverse.
///
/// `F[v][u] = Σ_y Σ_x B[y][v]·B[x][u]·s[y][x]` with the basis of §6.2, evaluated in
/// double precision. A flat block of value `v` has one non-zero coefficient,
/// `F[0] = 8·v` (§4.2).
///
/// The basis is the one the decoder reads — [`super::basis::table`], the very `cos()`
/// results of §6.2 — so no caller evaluates the formula again per coefficient. The sums
/// are accumulated term by term in the order §6.2 writes them, which is what keeps the
/// coefficients bit-identical to a direct evaluation.
fn forward_dct(samples: &[u8; 64]) -> [f64; 64] {
    let basis = crate::basis::table();
    let mut intermediate = [[0.0f64; 8]; 8];

    // Rows first: `intermediate[y][u]`.
    for (y, row) in samples.as_chunks::<8>().0.iter().enumerate() {
        let samples: [f64; 8] = std::array::from_fn(|x| f64::from(row[x]));

        for (u, cell) in intermediate[y].iter_mut().enumerate() {
            let weights = &basis[u];
            let mut sum = 0.0;

            for x in 0..8 {
                sum += weights[x] * samples[x];
            }

            *cell = sum;
        }
    }

    // Then down the columns: `F[v][u]`.
    let mut coefficients = [0.0f64; 64];

    for (v, target) in coefficients.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let weights = &basis[v];

        for (u, cell) in target.iter_mut().enumerate() {
            let mut sum = 0.0;

            for y in 0..8 {
                sum += weights[y] * intermediate[y][u];
            }

            *cell = sum;
        }
    }

    coefficients
}

/// Writes the skip-run code for `run` skipped macroblocks (§5.1).
fn write_skip_run(writer: &mut BitWriter, mut run: u32) {
    // §5.1: each `00000` group is worth 31 macroblocks; a shorter code terminates the run
    // and a bare `00000` never does.
    while run >= SKIP_RUN_GROUP_RUN {
        writer.write_word(SKIP_RUN);
        run -= SKIP_RUN_GROUP_RUN;
    }

    // The terminator covers runs 0..=30: `k` zero bits, then `1`, then `k` bits holding
    // `run − (2^k − 1)` least significant bit first.
    let k = 31 - (run + 1).leading_zeros();
    writer.write_bits(0, k);
    writer.write_bit(true);
    writer.write_bits(run - ((1 << k) - 1), k);
}

/// Writes one DC difference: its size code, then the difference itself (§4.6).
fn write_dc_difference(writer: &mut BitWriter, plane: usize, difference: i32) -> Result<(), Error> {
    let magnitude = difference.unsigned_abs();
    let size = bit_length(magnitude);

    if size > MAX_DC_SIZE {
        return Err(Error::Invalid(
            "DC difference is wider than eleven bits (§4.6)",
        ));
    }

    // §4.5: alpha uses the luma table; the chroma tables apply only to planes 1 and 2.
    let table: &[CodeWord; 12] = if plane == 1 || plane == 2 {
        &DC_CHROMA_WORDS
    } else {
        &DC_LUMA_WORDS
    };

    let code = table.get(size as usize).ok_or(Error::Invalid(
        "the DC size table has no code for this size (§5.2)",
    ))?;

    // §4.6: a positive difference keeps its top bit set and a negative one is shifted down
    // by `2^sz − 1`, so its top bit is zero.
    let field = if difference < 0 {
        (1u32 << size) - 1 - magnitude
    } else {
        magnitude
    };

    // The code and the field go into one reservoir append: the field sits directly above
    // the code word's last bit, which is the byte sequence the two separate writes would
    // produce.
    writer.write_bits(
        u32::from(code.bits) | (field << code.length),
        u32::from(code.length) + size,
    );

    Ok(())
}

/// Writes a block's AC symbols in scan order, ending with end-of-block (§4.7).
///
/// A block with no non-zero level writes the end-of-block code alone, which is how
/// §6.3's fill is signalled.
fn write_ac(writer: &mut BitWriter, levels: &[i32; 64]) {
    // Scan position 0 is the DC coefficient, which is never an AC symbol (§4.7).
    let mut previous = 0usize;

    for scan in 1..ZIGZAG.len() {
        let level = levels[usize::from(ZIGZAG[scan])];

        if level == 0 {
            continue;
        }

        write_ac_symbol(writer, scan - previous - 1, level);
        previous = scan;
    }

    writer.write_word(EOB);
}

/// Writes one AC run/level pair, directly from §5.4 when the table has it and as an escape
/// otherwise (§4.7, §5.3).
fn write_ac_symbol(writer: &mut BitWriter, run: usize, level: i32) {
    let magnitude = level.unsigned_abs();

    if let Some(code) = ac_code(run, magnitude) {
        // §5.4: a sign bit follows every table entry, 1 = negative. One append instead of
        // two keeps the same bits and halves the calls into the reservoir.
        writer.write_bits(
            u32::from(code.bits) | (u32::from(level < 0) << code.length),
            u32::from(code.length) + 1,
        );
    } else {
        // §5.3: the escape code, then a 6-bit run and a 12-bit `level + 2048`, both least
        // significant bit first. The sign travels inside the 12-bit field, and the three
        // fields are contiguous in the reservoir, so one append writes all 24 bits.
        let bits = u32::from(ESCAPE.bits)
            | ((run as u32) << ESCAPE.length)
            | (((level + 2048) as u32) << (ESCAPE.length + 6));

        writer.write_bits(bits, u32::from(ESCAPE.length) + 6 + 12);
    }
}

/// The direct code for a `(run, |level|)` pair, when §5.4 tabulates one.
///
/// One indexed lookup replaces the scan of [`AC_CODES`] that the table's order would
/// otherwise force on every coefficient. A run or level the table does not hold is
/// `None`, which §4.7 writes with the escape code.
fn ac_code(run: usize, magnitude: u32) -> Option<CodeWord> {
    let magnitude = usize::try_from(magnitude).ok()?;

    AC_DIRECT.get(run)?.get(magnitude).copied().flatten()
}

/// The bit length of a magnitude: 0 for zero, otherwise `floor(log2|v|) + 1` up to 11
/// (§4.6).
fn bit_length(value: u32) -> u32 {
    if value == 0 {
        0
    } else {
        32 - value.leading_zeros()
    }
}

/// One code word of §5 packed for the writer: its bits in transmission order, and how
/// many there are.
///
/// §3.8 sends the leftmost bit of a code word first, so the first bit of the text is bit 0
/// here, which is the order [`BitWriter::write_bits`] appends in.
#[derive(Clone, Copy)]
struct CodeWord {
    /// The bits of the code word, the first one in bit 0.
    bits: u16,

    /// How many bits of `bits` are used, at most 16 (§5.4).
    length: u8,
}

impl CodeWord {
    /// Packs a code word written out as §5 writes it: `'0'` and `'1'` left to right.
    const fn new(code: &str) -> Self {
        let bytes = code.as_bytes();
        let mut bits = 0u16;
        let mut index = 0;

        while index < bytes.len() {
            if bytes[index] == b'1' {
                bits |= 1 << index;
            }

            index += 1;
        }

        Self {
            bits,
            length: bytes.len() as u8,
        }
    }
}

/// The most runs §5.4 tabulates, 0..=31.
const AC_DIRECT_RUNS: usize = 32;

/// The most levels §5.4 tabulates for one run, 1..=40.
const AC_DIRECT_LEVELS: usize = 41;

/// §5.4's codes indexed by `(run, |level|)`.
///
/// An entry the table leaves `None` — a run of 32 or more, or a level above the tabulated
/// maximum — is written with the escape code of §5.3, exactly as the scan of [`AC_CODES`]
/// it replaces decided.
static AC_DIRECT: [[Option<CodeWord>; AC_DIRECT_LEVELS]; AC_DIRECT_RUNS] = build_ac_direct();

/// Packs [`AC_CODES`] into [`AC_DIRECT`], once, at compile time.
const fn build_ac_direct() -> [[Option<CodeWord>; AC_DIRECT_LEVELS]; AC_DIRECT_RUNS] {
    let mut table = [[None; AC_DIRECT_LEVELS]; AC_DIRECT_RUNS];
    let mut index = 0;

    while index < AC_CODES.len() {
        let (run, level, code) = AC_CODES[index];

        table[run as usize][level as usize] = Some(CodeWord::new(code));
        index += 1;
    }

    table
}

/// Packs one of the DC size tables of §5.2.
const fn pack_dc_codes(codes: &[&str; 12]) -> [CodeWord; 12] {
    let mut packed = [CodeWord { bits: 0, length: 0 }; 12];
    let mut index = 0;

    while index < packed.len() {
        packed[index] = CodeWord::new(codes[index]);
        index += 1;
    }

    packed
}

/// The luma DC size codes of §5.2, packed.
const DC_LUMA_WORDS: [CodeWord; 12] = pack_dc_codes(&DC_LUMA_CODES);

/// The chroma DC size codes of §5.2, packed.
const DC_CHROMA_WORDS: [CodeWord; 12] = pack_dc_codes(&DC_CHROMA_CODES);

/// The end-of-block code of §5.3, packed.
const EOB: CodeWord = CodeWord::new(EOB_CODE);

/// The escape code of §5.3, packed.
const ESCAPE: CodeWord = CodeWord::new(ESC_CODE);

/// The `00000` group of §5.1 that stands for 31 skipped macroblocks, packed.
const SKIP_RUN: CodeWord = CodeWord::new(SKIP_RUN_GROUP);

/// Writes bit fields packed least-significant-bit first (§3.8).
///
/// The completed bytes are accumulated in a little-endian reservoir and drained one byte at
/// a time, so appending a field costs the same whatever its width; the byte sequence is the
/// one a bit-at-a-time writer produces.
#[derive(Debug)]
struct BitWriter {
    /// The bytes already completed.
    bytes: Vec<u8>,

    /// The bits not yet drained, bit 0 being the next bit on the wire (§3.8).
    reservoir: u64,

    /// How many bits of `reservoir` are used, 0..=64.
    used: u32,
}

impl BitWriter {
    /// Creates an empty writer; the tests use it, the encoder always reserves room.
    #[cfg(test)]
    fn new() -> Self {
        Self::with_capacity(0)
    }

    /// Creates an empty writer with room for `capacity` bytes.
    fn with_capacity(capacity: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(capacity),
            reservoir: 0,
            used: 0,
        }
    }

    /// Appends one bit; the first bit written lands in bit 0 of the first byte (§3.8).
    fn write_bit(&mut self, set: bool) {
        self.reservoir |= u64::from(set) << self.used;
        self.used += 1;
        self.drain();
    }

    /// Appends `count` bits of `value`, least significant bit first (§3.8).
    fn write_bits(&mut self, value: u32, count: u32) {
        if count == 0 {
            return;
        }

        // Only the low `count` bits of `value` are written.
        let mask = if count >= u32::BITS {
            u32::MAX
        } else {
            (1u32 << count) - 1
        };

        self.reservoir |= u64::from(value & mask) << self.used;
        self.used += count;
        self.drain();
    }

    /// Appends a packed code word in transmission order, its first bit first (§3.8).
    fn write_word(&mut self, word: CodeWord) {
        self.write_bits(u32::from(word.bits), u32::from(word.length));
    }

    /// Moves every whole byte of the reservoir into the byte stream.
    ///
    /// `used` is at most 64, so at most eight bytes leave the reservoir here and the shift
    /// afterwards is at most 56 bits.
    fn drain(&mut self) {
        while self.used >= 8 {
            self.bytes.push(self.reservoir as u8);
            self.reservoir >>= 8;
            self.used -= 8;
        }
    }

    /// Closes the stream, padding the last byte with zero bits (§7.1).
    fn finish(mut self) -> Vec<u8> {
        if self.used != 0 {
            self.bytes.push(self.reservoir as u8);
        }

        self.bytes
    }
}

/// Writes the visible area of every plane from `rgba`, replicating the edges into the
/// padding (§2.2, §6.4).
///
/// Each plane's rows are independent and write only their own samples, so `bands` rows
/// bands per plane may run at once; the padding of §6.4 needs the finished visible area,
/// so it is filled after every band has been joined. A small picture is filled on the
/// calling thread, in one band per plane.
fn fill_planes(
    planes: &mut [Plane; 4],
    width: u32,
    height: u32,
    rgba: &[u8],
    sampling: Sampling,
    bands: u32,
) {
    let mut jobs = Vec::new();
    let work: [usize; 4] = std::array::from_fn(|index| planes[index].data.len());
    let total: usize = work.iter().sum();
    let source = FillSource {
        rgba,
        width: width as usize,
        height: height as usize,
        sampling,
    };
    let [luma, chroma_b, chroma_r, alpha] = planes;

    for (index, plane) in [luma, chroma_b, chroma_r, alpha].into_iter().enumerate() {
        let stride = plane.stride.max(1);
        let rows = plane.data.len() / stride;
        let visible_rows = rows.min(plane.height as usize);

        if visible_rows == 0 {
            continue;
        }

        // The bands of one plane are sized in proportion to the samples it costs, so the
        // luma plane gets twice the bands of a 4:2:2 chroma plane instead of the same.
        let share = (u64::from(bands) * work[index] as u64 / total as u64) as u32;
        let mut rest = plane.data.as_mut_slice();

        for band in row_bands(visible_rows as u32, share.max(1)) {
            let first = band.start as usize;
            let count = (band.end - band.start) as usize;
            let length = count * stride;
            // The bands are contiguous and in row order, so splitting the remainder keeps
            // the slices disjoint.
            let (slice, tail) = std::mem::take(&mut rest).split_at_mut(length);
            rest = tail;

            jobs.push(RowBand {
                plane: index as u8,
                first,
                count,
                stride,
                data: slice,
            });
        }
    }

    if bands <= 1 {
        for band in &mut jobs {
            fill_band(band, &source);
        }
    } else {
        fill_bands(jobs, &source);
    }

    // §6.4: the rows past the visible height repeat the last visible row.
    for plane in planes.iter_mut() {
        let stride = plane.stride.max(1);
        let rows = plane.data.len() / stride;
        let visible_rows = rows.min(plane.height as usize);

        replicate_rows(&mut plane.data, stride, visible_rows, rows);
    }
}

/// Runs the colour-conversion bands on the smaller colour pool, or on scopes.
///
/// The conversion is memory-bound, so the full-width Rayon pool is slower than a few
/// workers on this workload (see [`crate::parallel::color_pool`]). This keeps the measured
/// better scheduler for it while the codec itself uses the full pool.
#[cfg_attr(not(feature = "rayon"), allow(unused_mut))]
fn fill_bands(mut jobs: Vec<RowBand<'_>>, source: &FillSource<'_>) {
    #[cfg(feature = "rayon")]
    if crate::parallel::use_rayon() {
        use rayon::prelude::*;

        if let Some(pool) = crate::parallel::color_pool() {
            pool.install(|| {
                jobs.par_iter_mut().for_each(|band| fill_band(band, source));
            });

            return;
        }
    }

    std::thread::scope(|scope| {
        for mut band in jobs {
            scope.spawn(move || fill_band(&mut band, source));
        }
    });
}

/// What every band worker needs to know about the picture it fills (§2.2).
#[derive(Clone, Copy)]
struct FillSource<'a> {
    /// The RGBA frame the samples come from.
    rgba: &'a [u8],

    /// The visible width of the picture in pixels.
    width: usize,

    /// The visible height of the picture in pixels.
    height: usize,

    /// The chroma sampling of the layout (§2.2).
    sampling: Sampling,
}

/// One band of visible rows of one plane, ready for a worker.
struct RowBand<'a> {
    /// Which plane the rows belong to: 0 = Y, 1 = Cb, 2 = Cr, 3 = A.
    plane: u8,

    /// The plane row the band starts at, in the visible area.
    first: usize,

    /// How many rows the band holds.
    count: usize,

    /// The plane's row length in samples.
    stride: usize,

    /// The band's own rows, `count × stride` samples.
    data: &'a mut [u8],
}

/// Fills one band of one plane.
fn fill_band(band: &mut RowBand<'_>, source: &FillSource<'_>) {
    let data = &mut *band.data;
    let stride = band.stride;
    let first = band.first;
    let count = band.count;

    match band.plane {
        0 => fill_luma_rows(data, stride, first, count, source),
        3 => fill_alpha_rows(data, stride, first, count, source),
        plane => fill_chroma_rows(data, stride, first, count, plane == 1, source),
    }
}

/// Fills `count` luma rows of `data`, starting at the plane row `first` (§2.2, §6.4).
///
/// `data` holds whole rows of `stride` samples and begins at row `first`; the columns from
/// the visible width on repeat the last visible sample.
///
/// The arithmetic of §2.2 is done four pixels at a time where the CPU has AVX2 (see
/// [`luma_samples_avx2`]) and one pixel at a time everywhere else; the two produce the
/// same bytes, because both evaluate the same double-precision expression in the same
/// order.
fn fill_luma_rows(
    data: &mut [u8],
    stride: usize,
    first: usize,
    count: usize,
    source: &FillSource<'_>,
) {
    let rgba = source.rgba;
    let visible_width = source.width;

    for offset in 0..count {
        let start = (first + offset) * visible_width * 4;
        let target = &mut data[offset * stride..offset * stride + stride];
        #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
        let mut done = 0;

        #[cfg(target_arch = "x86_64")]
        if avx2_available() {
            // SAFETY: the row holds `stride >= visible_width` samples and the source row
            // holds `visible_width` pixels, both of which the caller checked, and the CPU
            // reports AVX2.
            done = unsafe { luma_samples_avx2(target, &rgba[start..], visible_width) };
        }

        for (offset, sample) in target[done..visible_width].iter_mut().enumerate() {
            let (red, green, blue) = rgb(rgba, start + (done + offset) * 4);

            *sample = luma_code(red, green, blue);
        }

        replicate_tail(target, visible_width);
    }
}

/// Fills `count` alpha rows of `data`, starting at the plane row `first` (§2.2, §6.4).
///
/// Alpha is copied, not converted, so the visible columns are the fourth byte of each
/// source pixel and the rest repeat the last visible sample.
fn fill_alpha_rows(
    data: &mut [u8],
    stride: usize,
    first: usize,
    count: usize,
    source: &FillSource<'_>,
) {
    let rgba = source.rgba;
    let visible_width = source.width;

    for offset in 0..count {
        let start = (first + offset) * visible_width * 4;
        let target = &mut data[offset * stride..offset * stride + stride];
        #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
        let mut done = 0;

        #[cfg(target_arch = "x86_64")]
        if avx2_available() {
            // SAFETY: the row holds `stride >= visible_width` samples and the source row
            // holds `visible_width` pixels, both of which the caller checked, and the CPU
            // reports AVX2.
            done = unsafe { alpha_samples_avx2(target, &rgba[start..], visible_width) };
        }

        for (offset, sample) in target[done..visible_width].iter_mut().enumerate() {
            *sample = rgba[start + (done + offset) * 4 + 3];
        }

        replicate_tail(target, visible_width);
    }
}

/// Fills the first `width` samples of one luma row with AVX2, four pixels at a time.
///
/// Returns how many samples it filled: a multiple of four, and zero when the row is
/// shorter than one group. The caller fills the rest with the scalar path, which is the
/// definition this is tested against.
///
/// The arithmetic is the scalar one, in the same order and in double precision: the
/// division by 255 of each channel, the three products summed left to right, `16 + 219·Y′`,
/// the clamp to 16..=235 and the half-up rounding of §2.2. Each of those is a correctly
/// rounded double operation, so the codes match bit for bit.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(
    unsafe_op_in_unsafe_fn,
    reason = "the whole body is one kernel; every operation in it needs the target feature the caller checked for"
)]
unsafe fn luma_samples_avx2(target: &mut [u8], rgba: &[u8], width: usize) -> usize {
    use core::arch::x86_64::*;

    let groups = width / 4;

    if groups == 0 {
        return 0;
    }

    let denominator = _mm256_set1_pd(255.0);
    let kr = _mm256_set1_pd(KR);
    let kg = _mm256_set1_pd(KG);
    let kb = _mm256_set1_pd(KB);
    let offset = _mm256_set1_pd(16.0);
    let gain = _mm256_set1_pd(219.0);
    let low = _mm256_set1_pd(16.0);
    let high = _mm256_set1_pd(235.0);
    let red_mask = load_channel_mask(0);
    let green_mask = load_channel_mask(1);
    let blue_mask = load_channel_mask(2);

    for group in 0..groups {
        let pixels = _mm_loadu_si128(rgba.as_ptr().add(group * 16).cast());
        let red = _mm256_div_pd(
            _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_shuffle_epi8(pixels, red_mask))),
            denominator,
        );
        let green = _mm256_div_pd(
            _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_shuffle_epi8(pixels, green_mask))),
            denominator,
        );
        let blue = _mm256_div_pd(
            _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm_shuffle_epi8(pixels, blue_mask))),
            denominator,
        );

        // §2.2: `16 + 219·(Kr·R′ + Kg·G′ + Kb·B′)`, summed in that order.
        let luma = _mm256_add_pd(
            _mm256_add_pd(_mm256_mul_pd(kr, red), _mm256_mul_pd(kg, green)),
            _mm256_mul_pd(kb, blue),
        );
        let value = _mm256_add_pd(offset, _mm256_mul_pd(gain, luma));
        let clamped = _mm256_min_pd(_mm256_max_pd(value, low), high);

        // The clamp leaves 16..=235, so truncation is the floor of the scalar path.
        let rounded = _mm256_cvttpd_epi32(_mm256_add_pd(clamped, _mm256_set1_pd(0.5)));
        let packed = _mm_packus_epi16(
            _mm_packus_epi32(rounded, rounded),
            _mm_packus_epi32(rounded, rounded),
        );
        let word = _mm_cvtsi128_si32(packed) as u32;

        target[group * 4..group * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }

    groups * 4
}

/// Fills `count` chroma rows of `data`, starting at the plane row `first`, pair-averaging
/// as §2.2 describes and replicating the edge into the padding.
///
/// As with [`fill_luma_rows`], the averaging and the colour maths are done four samples at
/// a time where the CPU has AVX2 (see [`chroma_samples_avx2`]) and one at a time
/// everywhere else, with the same expression in the same order in both.
fn fill_chroma_rows(
    data: &mut [u8],
    stride: usize,
    first: usize,
    count: usize,
    blue: bool,
    source: &FillSource<'_>,
) {
    // §2.2: chroma is halved horizontally for every subsampled layout and vertically only
    // for 4:2:0.
    let (step_x, step_y) = match source.sampling {
        Sampling::Yuv420 => (2usize, 2usize),
        Sampling::Yuv422 => (2, 1),
        Sampling::Yuv444 => (1, 1),
    };

    let rgba = source.rgba;
    let source_width = source.width;
    let source_height = source.height;
    let visible_width = source_width.div_ceil(step_x);

    // A group of four chroma samples covers eight source columns, so only the groups
    // whose whole footprint is inside the visible picture are vectorised; the scalar loop
    // repeats the nearest sample at the right edge, as §2.2 says.
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_variables))]
    let groups = (source_width / 8).min(visible_width / 4);

    for offset in 0..count {
        let line = (first + offset) * step_y;
        #[cfg_attr(not(target_arch = "x86_64"), allow(unused_variables))]
        let upper = line.min(source_height - 1);
        #[cfg_attr(not(target_arch = "x86_64"), allow(unused_variables))]
        let lower = (line + step_y - 1).min(source_height - 1);
        let target = &mut data[offset * stride..offset * stride + stride];
        #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
        let mut done = 0;

        #[cfg(target_arch = "x86_64")]
        if step_x == 2 && avx2_available() {
            // SAFETY: only whole groups inside the visible picture are asked for, so the
            // two source rows hold the eight pixels each group reads; both rows are inside
            // the buffer the caller checked, and the CPU reports AVX2.
            done = unsafe {
                chroma_samples_avx2(
                    target,
                    &rgba[upper * source_width * 4..],
                    &rgba[lower * source_width * 4..],
                    groups,
                    step_y == 2,
                    blue,
                )
            };
        }

        for (offset, sample) in target[done..visible_width].iter_mut().enumerate() {
            let x = done + offset;
            let (red, green, blue_mean) = average_rgb(
                rgba,
                source_width,
                source_height,
                x * step_x,
                line,
                step_x,
                step_y,
            );

            let luma = KR * red + KG * green + KB * blue_mean;

            *sample = if blue {
                // §2.2: Cb = 128 + 224·(B′ − Y′)/(2(1 − Kb)).
                chroma_code(blue_mean, luma, 1.0 - KB)
            } else {
                // §2.2: Cr = 128 + 224·(R′ − Y′)/(2(1 − Kr)).
                chroma_code(red, luma, 1.0 - KR)
            };
        }

        replicate_tail(target, visible_width);
    }
}

/// Fills `groups` whole groups of four chroma samples with AVX2.
///
/// A 4:2:0 or 4:2:2 footprint is two horizontally adjacent pixels, and 4:2:0 adds the two
/// below them. The mean is `((r00 + r01) + r10) + r11` divided by four — the order the
/// scalar loop accumulates in, which is what makes the codes identical — and a 4:2:2
/// footprint simply stops after the first two terms. Dividing by a power of two is exact,
/// so scaling by a quarter or a half is the same value the scalar division produces.
///
/// Returns how many samples it filled, `4·groups`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(
    unsafe_op_in_unsafe_fn,
    reason = "the whole body is one kernel; every operation in it needs the target feature the caller checked for"
)]
unsafe fn chroma_samples_avx2(
    target: &mut [u8],
    first: &[u8],
    second: &[u8],
    groups: usize,
    vertical: bool,
    blue: bool,
) -> usize {
    use core::arch::x86_64::*;

    let denominator = _mm256_set1_pd(255.0);
    let kr = _mm256_set1_pd(KR);
    let kg = _mm256_set1_pd(KG);
    let kb = _mm256_set1_pd(KB);
    let gain = _mm256_set1_pd(224.0);
    let middle = _mm256_set1_pd(128.0);
    let low = _mm256_set1_pd(16.0);
    let high = _mm256_set1_pd(240.0);
    let half = _mm256_set1_pd(0.5);
    let share = _mm256_set1_pd(if vertical { 0.25 } else { 0.5 });
    // §2.2: the Cb weight is `1 − Kb` and the Cr weight `1 − Kr`.
    let weight = if blue { 1.0 - KB } else { 1.0 - KR };
    let divisor = _mm256_set1_pd(2.0 * weight);
    let red_mask = load_channel_mask(0);
    let green_mask = load_channel_mask(1);
    let blue_mask = load_channel_mask(2);

    for group in 0..groups {
        let pixels = _mm256_loadu_si256(first.as_ptr().add(group * 32).cast());
        let (red_evens, red_odds) = channel_pairs(pixels, red_mask, denominator);
        let (green_evens, green_odds) = channel_pairs(pixels, green_mask, denominator);
        let (blue_evens, blue_odds) = channel_pairs(pixels, blue_mask, denominator);

        // The first row of the footprint: `r00 + r01`, and so on.
        let (mut red, mut green, mut blue_values) = (
            _mm256_add_pd(red_evens, red_odds),
            _mm256_add_pd(green_evens, green_odds),
            _mm256_add_pd(blue_evens, blue_odds),
        );

        if vertical {
            let pixels = _mm256_loadu_si256(second.as_ptr().add(group * 32).cast());
            let (red_evens, red_odds) = channel_pairs(pixels, red_mask, denominator);
            let (green_evens, green_odds) = channel_pairs(pixels, green_mask, denominator);
            let (blue_evens, blue_odds) = channel_pairs(pixels, blue_mask, denominator);

            // Then `+ r10`, then `+ r11`, so the sum is the scalar one term for term.
            red = _mm256_add_pd(_mm256_add_pd(red, red_evens), red_odds);
            green = _mm256_add_pd(_mm256_add_pd(green, green_evens), green_odds);
            blue_values = _mm256_add_pd(_mm256_add_pd(blue_values, blue_evens), blue_odds);
        }

        let red = _mm256_mul_pd(red, share);
        let green = _mm256_mul_pd(green, share);
        let blue_values = _mm256_mul_pd(blue_values, share);
        let component = if blue { blue_values } else { red };
        let luma = _mm256_add_pd(
            _mm256_add_pd(_mm256_mul_pd(kr, red), _mm256_mul_pd(kg, green)),
            _mm256_mul_pd(kb, blue_values),
        );
        let value = _mm256_add_pd(
            middle,
            _mm256_div_pd(_mm256_mul_pd(gain, _mm256_sub_pd(component, luma)), divisor),
        );
        let clamped = _mm256_min_pd(_mm256_max_pd(value, low), high);
        let rounded = _mm256_cvttpd_epi32(_mm256_add_pd(clamped, half));
        // The lanes hold the samples in the order (0, 2, 1, 3), which one shuffle fixes.
        let ordered = _mm_shuffle_epi32(rounded, 0b11_01_10_00);
        let packed = _mm_packus_epi16(
            _mm_packus_epi32(ordered, ordered),
            _mm_packus_epi32(ordered, ordered),
        );
        let word = _mm_cvtsi128_si32(packed) as u32;

        target[group * 4..group * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }

    groups * 4
}

/// The eight pixels of one group, split into the even and odd pixel of each chroma
/// footprint and normalised by 255.
///
/// Eight pixels give four footprints. The returned vectors hold the even samples in the
/// order `(0, 2, 1, 3)` of their footprints and the odd ones in the same order, so lane `i`
/// of the first pairs with lane `i` of the second.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(
    unsafe_op_in_unsafe_fn,
    reason = "the whole body is one kernel; every operation in it needs the target feature the caller checked for"
)]
unsafe fn channel_pairs(
    pixels: core::arch::x86_64::__m256i,
    mask: core::arch::x86_64::__m128i,
    denominator: core::arch::x86_64::__m256d,
) -> (core::arch::x86_64::__m256d, core::arch::x86_64::__m256d) {
    use core::arch::x86_64::*;

    let gathered = _mm256_shuffle_epi8(pixels, _mm256_broadcastsi128_si256(mask));
    let lower = _mm256_div_pd(
        _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm256_castsi256_si128(gathered))),
        denominator,
    );
    let upper = _mm256_div_pd(
        _mm256_cvtepi32_pd(_mm_cvtepu8_epi32(_mm256_extracti128_si256(gathered, 1))),
        denominator,
    );

    (
        _mm256_shuffle_pd(lower, upper, 0b0000),
        _mm256_shuffle_pd(lower, upper, 0b1111),
    )
}

/// The `pshufb` control that gathers one channel of four pixels into a register's low
/// bytes (§2.2's RGBA byte order).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(
    unsafe_op_in_unsafe_fn,
    reason = "the whole body is one kernel; every operation in it needs the target feature the caller checked for"
)]
unsafe fn load_channel_mask(channel: i8) -> core::arch::x86_64::__m128i {
    let mut mask = [-128i8; 16];
    let mut pixel = 0;

    while pixel < 4 {
        mask[pixel] = channel + 4 * pixel as i8;
        pixel += 1;
    }

    core::arch::x86_64::_mm_loadu_si128(mask.as_ptr().cast())
}

/// Copies the fourth byte of four pixels at a time with AVX2, returning how many samples
/// it filled.
///
/// Alpha is copied, not converted, so this is the byte extract of §2.2 and nothing else.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(
    unsafe_op_in_unsafe_fn,
    reason = "the whole body is one kernel; every operation in it needs the target feature the caller checked for"
)]
unsafe fn alpha_samples_avx2(target: &mut [u8], rgba: &[u8], width: usize) -> usize {
    use core::arch::x86_64::*;

    let groups = width / 4;

    if groups == 0 {
        return 0;
    }

    let mask = load_channel_mask(3);

    for group in 0..groups {
        let pixels = _mm_loadu_si128(rgba.as_ptr().add(group * 16).cast());
        let gathered = _mm_shuffle_epi8(pixels, mask);
        let word = _mm_cvtsi128_si32(gathered) as u32;

        target[group * 4..group * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }

    groups * 4
}

/// Repeats the last visible sample over the padding columns of one row (§6.4).
fn replicate_tail(target: &mut [u8], visible_width: usize) {
    let last = target[visible_width - 1];

    for sample in &mut target[visible_width..] {
        *sample = last;
    }
}

/// Repeats the last visible row over the padding rows of a plane (§6.4).
fn replicate_rows(data: &mut [u8], stride: usize, visible_rows: usize, rows: usize) {
    if visible_rows == 0 || visible_rows >= rows {
        return;
    }

    let (head, tail) = data.split_at_mut(visible_rows * stride);
    let Some(last) = head.get((visible_rows - 1) * stride..) else {
        return;
    };

    for row in tail.chunks_exact_mut(stride) {
        row.copy_from_slice(last);
    }
}

/// One RGBA pixel as normalised red, green and blue.
fn rgb(rgba: &[u8], at: usize) -> (f64, f64, f64) {
    (
        f64::from(rgba[at]) / 255.0,
        f64::from(rgba[at + 1]) / 255.0,
        f64::from(rgba[at + 2]) / 255.0,
    )
}

/// The mean colour of one chroma sample's footprint, normalised (§2.2).
///
/// A footprint that runs past the visible edge contributes the nearest visible sample,
/// so an odd width or height averages only the samples that exist.
fn average_rgb(
    rgba: &[u8],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    step_x: usize,
    step_y: usize,
) -> (f64, f64, f64) {
    let mut red = 0.0;
    let mut green = 0.0;
    let mut blue = 0.0;
    let mut count = 0.0;

    for line in 0..step_y {
        let row = (y + line).min(height - 1);

        for column in 0..step_x {
            let column = (x + column).min(width - 1);
            let (r, g, b) = rgb(rgba, (row * width + column) * 4);

            red += r;
            green += g;
            blue += b;
            count += 1.0;
        }
    }

    (red / count, green / count, blue / count)
}

/// The limited-range luma code of one colour, 16–235 (§2.2).
fn luma_code(red: f64, green: f64, blue: f64) -> u8 {
    // §2.2: luma is nominally 16–235 and the sender clamps to that range.
    clamp_rounded(16.0 + 219.0 * (KR * red + KG * green + KB * blue), 235.0)
}

/// The limited-range chroma code of one component, 16–240 with 128 for no colour (§2.2).
///
/// `weight` is `1 − Kb` for Cb and `1 − Kr` for Cr, and `luma` is the normalised luma of
/// the same colour.
fn chroma_code(component: f64, luma: f64, weight: f64) -> u8 {
    clamp_rounded(128.0 + 224.0 * (component - luma) / (2.0 * weight), 240.0)
}

/// Rounds half away from zero and clamps to the code space, `lo` being fixed per plane.
fn clamp_rounded(value: f64, high: f64) -> u8 {
    let clamped = value.clamp(16.0, high);

    (clamped + 0.5).floor() as u8
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode;
    use crate::wire::Field;

    /// The quality most round trips use: high enough that the AC quantiser of §4.3 is
    /// fine, low enough to be a real round trip.
    const QUALITY: u8 = 98;

    /// A picture whose planes are all one value, with visible-size planes.
    ///
    /// Visible-size planes are what a decoder hands back (§6.4); the encoder clamps block
    /// reads to the visible area, so a padded picture encodes the same way.
    fn synthetic_picture(width: u32, height: u32, layout: Layout, values: [u8; 4]) -> Picture {
        let dims = layout.plane_dims(width, height).expect("layout geometry");

        let planes = std::array::from_fn(|index| {
            let (plane_width, plane_height) = dims[index];

            Plane {
                width: plane_width,
                height: plane_height,
                stride: plane_width as usize,
                data: vec![values[index]; (plane_width * plane_height) as usize],
            }
        });

        Picture {
            width,
            height,
            layout,
            planes,
        }
    }

    /// Encodes a picture and decodes the payload with the production decoder.
    fn round_trip(picture: &Picture, quality: u8) -> Picture {
        let payload = encode(picture, quality).expect("encode");

        decode(
            &payload,
            picture.layout,
            picture.width,
            picture.height,
            Field::Progressive,
        )
        .expect("decode")
    }

    /// Visits every visible sample of two planes in step, row by row (§6.4).
    fn for_each_sample(source: &Plane, decoded: &Plane, mut visit: impl FnMut(u8, u8)) {
        let width = source.width.min(decoded.width) as usize;
        let height = source.height.min(decoded.height) as usize;

        for row in 0..height {
            for column in 0..width {
                visit(
                    source.data[row * source.stride + column],
                    decoded.data[row * decoded.stride + column],
                );
            }
        }
    }

    /// The largest absolute sample difference between two planes over the visible area.
    fn worst_error(source: &Plane, decoded: &Plane) -> u32 {
        let mut worst = 0u32;

        for_each_sample(source, decoded, |original, reconstructed| {
            worst = worst.max(u32::from(original.abs_diff(reconstructed)));
        });

        worst
    }

    /// The peak signal-to-noise ratio of a round trip over the three colour planes.
    ///
    /// §9.3 defines it as `10·log10(255²·N / Σd²)` and sets the encoder's own round trips
    /// at "above 45 dB at Q98, 32 dB at Q70 and 28 dB at Q52".
    fn psnr(source: &Picture, decoded: &Picture) -> f64 {
        let mut squared_error = 0.0f64;
        let mut count = 0.0f64;

        for index in 0..3 {
            for_each_sample(&source.planes[index], &decoded.planes[index], |a, b| {
                let difference = f64::from(a.abs_diff(b));

                squared_error += difference * difference;
                count += 1.0;
            });
        }

        if squared_error == 0.0 {
            return f64::INFINITY;
        }

        10.0 * (255.0 * 255.0 * count / squared_error).log10()
    }

    /// A width × height RGBA picture built pixel by pixel.
    fn rgba_picture(width: u32, height: u32, pixel: impl Fn(u32, u32) -> [u8; 4]) -> Vec<u8> {
        let mut rgba = Vec::with_capacity((width * height * 4) as usize);

        for y in 0..height {
            for x in 0..width {
                rgba.extend_from_slice(&pixel(x, y));
            }
        }

        rgba
    }

    #[test]
    fn forward_dct_of_a_flat_block_keeps_only_its_dc() {
        // §4.2: "a flat block of value v has one non-zero coefficient, F[0] = 8·v".
        for value in [0u8, 1, 128, 255] {
            let coefficients = forward_dct(&[value; 64]);

            assert!(
                (coefficients[0] - 8.0 * f64::from(value)).abs() < 1e-9,
                "F[0] of a flat block of {value} is {}",
                coefficients[0]
            );

            for &coefficient in &coefficients[1..] {
                assert!(
                    coefficient.abs() < 1e-9,
                    "a flat block has no AC, saw {coefficient}"
                );
            }
        }
    }

    #[test]
    fn skip_run_codes_match_the_documented_examples() {
        // §5.1's own table and the examples its encoder tests assert, run through the
        // writer: runs 0–7, 30, 31, 32, 62 and 64.
        for (run, groups) in tables::SKIP_RUN_EXAMPLES {
            let expected = groups.concat();
            let mut writer = BitWriter::new();

            write_skip_run(&mut writer, run);

            let bytes = writer.finish();
            let mut packed = vec![0u8; expected.len().div_ceil(8)];

            for (index, byte) in expected.bytes().enumerate() {
                if byte == b'1' {
                    packed[index / 8] |= 1u8 << (index % 8);
                }
            }

            assert_eq!(bytes, packed, "run {run} should be {expected}");
        }
    }

    #[test]
    fn wrapper_and_chunk_sizes_match_the_document() {
        // §3.4's published conformance wrapper for a 64 × 16 SHQ2 picture at Q 98 is
        // `c6 40 00 10 00 20 00 00`; §3.5's worked check is 8 wrapper + one chunk of four
        // bytes + four trailer bytes = 16 bytes for a row of four skipped macroblocks.
        let picture = synthetic_picture(64, 16, Layout::Shq2, [126, 128, 128, 0]);
        let payload = encode(&picture, 98).expect("encode");

        assert_eq!(
            &payload[..8],
            &[0xc6, 0x40, 0x00, 0x10, 0x00, 0x20, 0x00, 0x00],
            "byte 0 is 100 + Q, 1–4 the geometry, 5 the layout digit, 6–7 zero"
        );

        let size = usize::from(payload[8])
            | (usize::from(payload[9]) << 8)
            | (usize::from(payload[10]) << 16);

        assert!(size >= 4, "§3.5 needs at least one data byte per chunk");
        assert_eq!(
            size,
            payload.len() - WRAPPER_LEN - TRAILER.len(),
            "the single chunk covers everything between wrapper and trailer"
        );
        assert_eq!(&payload[payload.len() - 4..], &TRAILER);

        // One row of four macroblocks is one chunk, so the size field is byte-exact.
        let expected = (payload.len() - WRAPPER_LEN - TRAILER.len()) as u32;
        assert_eq!(&payload[8..11], &expected.to_le_bytes()[..3]);
    }

    #[test]
    fn every_layout_writes_its_documented_digit() {
        // §3.4: `0x00` SHQ0, `0x20` SHQ2, `0x40` SHQ4, `0x70` SHQ7, `0x90` SHQ9, low
        // nibble zero.
        for (layout, digit) in [
            (Layout::Shq0, 0x00u8),
            (Layout::Shq2, 0x20),
            (Layout::Shq4, 0x40),
            (Layout::Shq7, 0x70),
            (Layout::Shq9, 0x90),
        ] {
            let picture = synthetic_picture(16, 16, layout, [128, 128, 128, 128]);
            let payload = encode(&picture, QUALITY).expect("encode");

            assert_eq!(payload[5], digit, "{layout:?} writes its digit");
        }
    }

    #[test]
    fn a_flat_midgrey_picture_decodes_to_the_documented_fill() {
        // §6.3: "a block whose DC is 1024 alone reconstructs to 128, which is how a
        // skipped macroblock in a fresh row becomes mid-grey". Every block here wants
        // DC 1024, carries no AC, and is therefore filled rather than transformed, so the
        // round trip is exact.
        let source = synthetic_picture(64, 16, Layout::Shq2, [128, 128, 128, 0]);
        let decoded = round_trip(&source, QUALITY);

        for index in 0..3 {
            assert_eq!(
                worst_error(&source.planes[index], &decoded.planes[index]),
                0,
                "plane {index} decodes to the exact fill of §6.3"
            );
        }

        assert!(decoded.planes[0].data.iter().all(|&sample| sample == 128));

        // The syntax is then fully determined: per macroblock one skip-run bit (§5.1, run
        // zero), one mode bit (§5.7), four luma blocks of a 3-bit size-0 DC difference and a
        // 4-bit end-of-block (§5.2, §5.3), and four chroma blocks of a 2-bit size-0
        // difference and end-of-block. That is 2 + 4·7 + 4·6 = 54 bits per macroblock, and
        // the single row holds four of them, so the payload is 8 wrapper + 3 size + 27 data
        // + 4 trailer = 42 bytes with nothing to pad.
        let payload = encode(&source, QUALITY).expect("encode");

        assert_eq!(payload.len(), 42, "the whole payload of a flat 64 × 16 row");
        assert_eq!(
            &payload[8..11],
            &30u32.to_le_bytes()[..3],
            "chunk size 3 + 27"
        );
    }

    #[test]
    fn a_flat_rgba_picture_round_trips_exactly() {
        // 128 in every channel is 16 + 219·(128/255) = 125.9, so luma is 126, not 128
        // (§2.2); chroma is the neutral 128. Encoded at Q98 the blocks carry no AC and the
        // truncating fill of §6.3 reproduces the codes exactly.
        let rgba = rgba_picture(40, 24, |_, _| [128, 128, 128, 255]);
        let source = picture_from_rgba(40, 24, Layout::Shq2, &rgba).expect("planes");

        assert!(
            source.planes[0].data.iter().all(|&sample| sample == 126),
            "128 in every channel is limited-range luma 126"
        );
        assert!(
            source.planes[1].data.iter().all(|&sample| sample == 128),
            "a grey picture has no chroma"
        );

        let decoded = round_trip(&source, QUALITY);

        assert_eq!(worst_error(&source.planes[0], &decoded.planes[0]), 0);
        assert_eq!(worst_error(&source.planes[1], &decoded.planes[1]), 0);
        assert_eq!(worst_error(&source.planes[2], &decoded.planes[2]), 0);
        assert_eq!(psnr(&source, &decoded), f64::INFINITY);
    }

    #[test]
    fn gradients_round_trip_within_the_documented_tolerance() {
        // A ramp in both axes, so every block carries AC and the inverse DCT of §6.2 is
        // exercised. 40 × 24 leaves partial macroblocks at the right and bottom edges.
        //
        // Tolerance: this round trip is lossy in the encoder's quantiser (§4.3), so it is
        // not the one-step difference §7.3 allows between decoders — the decoder here is
        // the same code on both sides. §9.3 gives the only numeric bound for an encoder's
        // own round trips: "above 45 dB at Q98, 32 dB at Q70 and 28 dB at Q52". Those
        // PSNR floors are asserted below, and the per-sample bound is the measured worst
        // case at Q98 plus one:
        //
        // | layout | Q98       | Q70      | Q52      |
        // |--------|-----------|----------|----------|
        // | SHQ2   | 1 / 54.9  | 7 / 41.3 | 10 / 36.4|
        // | SHQ0   | 2 / 54.7  | 10 / 40.4| 12 / 36.3|
        // | SHQ4   | 1 / 54.9  | 6 / 41.7 | 9 / 37.7 |
        //
        // (worst sample error / PSNR in dB, measured with this module's encoder and the
        // crate's decoder.)
        for layout in [Layout::Shq2, Layout::Shq0, Layout::Shq4] {
            let rgba = rgba_picture(40, 24, |x, y| {
                [(x * 255 / 39) as u8, (y * 255 / 23) as u8, 128, 0xFF]
            });
            let source = picture_from_rgba(40, 24, layout, &rgba).expect("planes");
            let decoded = round_trip(&source, QUALITY);

            let worst = (0..3)
                .map(|index| worst_error(&source.planes[index], &decoded.planes[index]))
                .max()
                .unwrap_or(0);
            let measured = psnr(&source, &decoded);

            assert!(
                worst <= 3,
                "{layout:?}: worst sample error {worst} at Q{QUALITY}"
            );
            assert!(
                measured >= 45.0,
                "{layout:?}: PSNR {measured:.1} dB is below §9.3's 45 dB at Q98"
            );

            for (quality, floor) in [(70u8, 32.0f64), (52, 28.0)] {
                let decoded = round_trip(&source, quality);
                let measured = psnr(&source, &decoded);

                assert!(
                    measured >= floor,
                    "{layout:?} at Q{quality}: PSNR {measured:.1} dB is below §9.3's \
                     {floor} dB"
                );
            }
        }
    }

    #[test]
    fn a_single_bright_pixel_round_trips_within_tolerance() {
        // One white pixel in a black field is the hardest block for the AC quantiser: its
        // energy lands in the high-frequency coefficients, whose step is the coarsest in
        // §5.6 at any given quality.
        //
        // Measured with this module's encoder and the crate's decoder: worst sample error
        // 3 with PSNR 57.5 dB at Q98, 16 with 44.7 dB at Q90 and 70 with 35.5 dB at Q70.
        // The bound asserted here is the Q98 measurement plus one; the PSNR gate is
        // §9.3's 45 dB at Q98.
        let rgba = rgba_picture(32, 16, |x, y| {
            if (x, y) == (5, 5) {
                [255, 255, 255, 255]
            } else {
                [0, 0, 0, 255]
            }
        });
        let source = picture_from_rgba(32, 16, Layout::Shq2, &rgba).expect("planes");
        let decoded = round_trip(&source, QUALITY);

        let worst = (0..3)
            .map(|index| worst_error(&source.planes[index], &decoded.planes[index]))
            .max()
            .unwrap_or(0);

        assert!(
            worst <= 4,
            "worst sample error {worst} around a single bright pixel at Q{QUALITY}"
        );
        assert!(
            psnr(&source, &decoded) >= 45.0,
            "PSNR {:.1} dB is below §9.3's 45 dB at Q98",
            psnr(&source, &decoded)
        );
    }

    #[test]
    fn alpha_survives_for_the_keyed_layouts() {
        for layout in [Layout::Shq7, Layout::Shq9] {
            let rgba = rgba_picture(32, 16, |x, y| {
                [(x * 8) as u8, (y * 16) as u8, 64, (x * 255 / 31) as u8]
            });
            let source = picture_from_rgba(32, 16, layout, &rgba).expect("planes");

            // §2.2: alpha is full range and travels straight, so the plane is the source
            // channel sample for sample.
            for row in 0..16usize {
                for column in 0..32usize {
                    let at = (row * 32 + column) * 4;

                    assert_eq!(
                        source.planes[3].data[row * source.planes[3].stride + column],
                        rgba[at + 3],
                        "{layout:?}: alpha is copied straight through"
                    );
                }
            }

            let decoded = round_trip(&source, QUALITY);

            assert_eq!(decoded.planes[3].width, 32);
            assert_eq!(decoded.planes[3].height, 16);

            let worst = worst_error(&source.planes[3], &decoded.planes[3]);

            // Measured at Q98: worst alpha error 1 with PSNR 54.7 dB for SHQ7 and 54.4 dB
            // for SHQ9; at Q90 the alpha error is still 1. The bound is that measurement
            // plus one.
            assert!(
                worst <= 2,
                "{layout:?}: worst alpha error {worst} at Q{QUALITY}"
            );
            assert!(
                psnr(&source, &decoded) >= 45.0,
                "{layout:?}: PSNR {:.1} dB is below §9.3's 45 dB at Q98",
                psnr(&source, &decoded)
            );
        }
    }

    #[test]
    fn quality_outside_the_new_format_range_is_rejected() {
        // §3.3: the first byte encodes Q in 1..=99, so 0 and 100 have no representation.
        let picture = synthetic_picture(16, 16, Layout::Shq2, [128, 128, 128, 0]);

        for quality in [0u8, 100, 199, 255] {
            assert!(
                matches!(encode(&picture, quality), Err(Error::Invalid(_))),
                "quality {quality} must be rejected"
            );
        }

        for quality in [1u8, 99] {
            assert!(
                encode(&picture, quality).is_ok(),
                "quality {quality} is legal"
            );
        }
    }

    #[test]
    fn odd_geometry_round_trips_within_tolerance() {
        // 17 × 9 is two macroblock columns and one row, so the right column and the last
        // line are edge-replicated (§4.1, §7.2), and chroma is 9 × 9 for 4:2:2.
        //
        // Measured at Q98: worst sample error 1 for both layouts (7 and 9 at Q70). The
        // bound is that measurement plus one.
        for layout in [Layout::Shq2, Layout::Shq0] {
            let rgba = rgba_picture(17, 9, |x, y| [(x * 15) as u8, (y * 28) as u8, 200, 0xFF]);
            let source = picture_from_rgba(17, 9, layout, &rgba).expect("planes");
            let decoded = round_trip(&source, QUALITY);

            assert_eq!(decoded.planes[0].width, 17);
            assert_eq!(decoded.planes[0].height, 9);

            let worst = (0..3)
                .map(|index| worst_error(&source.planes[index], &decoded.planes[index]))
                .max()
                .unwrap_or(0);

            assert!(
                worst <= 2,
                "{layout:?}: worst sample error {worst} on an odd geometry at Q{QUALITY}"
            );
        }
    }

    #[test]
    fn planes_are_padded_to_whole_macroblocks_and_report_the_visible_size() {
        // §2.5, §6.4: 20 × 12 is two macroblock columns (32 samples wide) and one
        // macroblock row (16 samples tall); 4:2:0 halves both chroma axes.
        for (layout, chroma_width, chroma_height, chroma_stride, chroma_rows) in [
            (Layout::Shq2, 10, 12, 16usize, 16usize),
            (Layout::Shq0, 10, 6, 16, 8),
            (Layout::Shq4, 20, 12, 32, 16),
        ] {
            let rgba = rgba_picture(20, 12, |_, _| [10, 20, 30, 40]);
            let picture = picture_from_rgba(20, 12, layout, &rgba).expect("planes");

            let luma = &picture.planes[0];
            assert_eq!(luma.width, 20, "{layout:?}: visible width is reported");
            assert_eq!(luma.height, 12, "{layout:?}: visible height is reported");
            assert_eq!(luma.stride, 32, "{layout:?}: luma is two macroblocks wide");
            assert_eq!(luma.data.len(), 32 * 16, "{layout:?}: luma is one row tall");

            let chroma = &picture.planes[1];
            assert_eq!((chroma.width, chroma.height), (chroma_width, chroma_height));
            assert_eq!(chroma.stride, chroma_stride);
            assert_eq!(chroma.data.len(), chroma_stride * chroma_rows);
            assert_eq!(
                (picture.planes[2].width, picture.planes[2].height),
                (chroma_width, chroma_height),
                "{layout:?}: both chroma planes share the geometry"
            );
        }

        // A layout without alpha carries no fourth plane (§2.2).
        let picture = synthetic_picture(16, 16, Layout::Shq2, [128, 128, 128, 0]);
        assert_eq!(picture.planes[3].width, 0);
        assert_eq!(picture.planes[3].data.len(), 0);
    }

    #[test]
    fn rejects_inputs_it_cannot_describe() {
        let picture = synthetic_picture(16, 16, Layout::Shq2, [128, 128, 128, 0]);

        // §2.5: zero dimensions and geometry the wrapper cannot name.
        for (width, height) in [(0, 16), (16, 0), (65_535, 16), (16, 65_535), (8193, 16)] {
            let mut broken = picture.clone();
            broken.width = width;
            broken.height = height;

            assert!(
                matches!(encode(&broken, QUALITY), Err(Error::Invalid(_))),
                "{width} × {height} must be rejected"
            );
        }

        // §2.2: only the five intra layouts are payloads this codec writes.
        for layout in [Layout::H264, Layout::Hevc, Layout::Av01, Layout::Regions] {
            let mut broken = picture.clone();
            broken.layout = layout;

            assert!(matches!(encode(&broken, QUALITY), Err(Error::Invalid(_))));
            assert!(matches!(
                picture_from_rgba(16, 16, layout, &[0u8; 16 * 16 * 4]),
                Err(Error::Invalid(_))
            ));
        }

        // A plane shorter than its layout needs is not a picture.
        let mut broken = picture.clone();
        broken.planes[1] = Plane {
            width: 8,
            height: 8,
            stride: 8,
            data: vec![0u8; 8 * 8],
        };

        assert!(matches!(encode(&broken, QUALITY), Err(Error::Invalid(_))));

        // An RGBA buffer that does not hold the whole picture.
        assert!(matches!(
            picture_from_rgba(16, 16, Layout::Shq2, &[0u8; 16 * 16 * 4 - 1]),
            Err(Error::Invalid(_))
        ));
    }

    /// The planes the scalar wording of §2.2 produces, written out independently of the
    /// row loop and the vector kernels [`picture_from_rgba`] uses.
    ///
    /// Every sample is clamped to the nearest visible one and every code comes from the
    /// scalar helpers, so this is the definition the vector paths are tested against.
    fn reference_planes(width: u32, height: u32, layout: Layout, rgba: &[u8]) -> [Plane; 4] {
        let dims = layout.plane_dims(width, height).expect("layout geometry");
        let sampling = layout.sampling().expect("layout sampling");
        let (chroma_mb_width, chroma_mb_height) =
            layout.chroma_mb().expect("layout chroma macroblock");
        let columns = width.div_ceil(MACROBLOCK);
        let rows = height.div_ceil(MACROBLOCK);
        let padded = [
            (MACROBLOCK * columns, MACROBLOCK * rows),
            (chroma_mb_width * columns, chroma_mb_height * rows),
            (chroma_mb_width * columns, chroma_mb_height * rows),
            (MACROBLOCK * columns, MACROBLOCK * rows),
        ];
        let mut planes: [Plane; 4] = std::array::from_fn(|index| {
            let (plane_width, plane_height) = if dims[index].0 == 0 {
                (0, 0)
            } else {
                padded[index]
            };

            Plane {
                width: dims[index].0,
                height: dims[index].1,
                stride: plane_width as usize,
                data: vec![0u8; plane_width as usize * plane_height as usize],
            }
        });

        let (step_x, step_y) = match sampling {
            Sampling::Yuv420 => (2usize, 2usize),
            Sampling::Yuv422 => (2, 1),
            Sampling::Yuv444 => (1, 1),
        };
        let source_width = width as usize;
        let source_height = height as usize;

        for (index, plane) in planes.iter_mut().enumerate() {
            for y in 0..plane.data.len() / plane.stride.max(1) {
                for x in 0..plane.stride {
                    let column = x.min(plane.width.max(1) as usize - 1);
                    let line = y.min(plane.height.max(1) as usize - 1);

                    plane.data[y * plane.stride + x] = match index {
                        0 => {
                            let (red, green, blue) = rgb(rgba, (line * source_width + column) * 4);

                            luma_code(red, green, blue)
                        }
                        3 => rgba[(line * source_width + column) * 4 + 3],
                        plane_index => {
                            let (red, green, blue) = average_rgb(
                                rgba,
                                source_width,
                                source_height,
                                column * step_x,
                                line * step_y,
                                step_x,
                                step_y,
                            );
                            let luma = KR * red + KG * green + KB * blue;

                            if plane_index == 1 {
                                chroma_code(blue, luma, 1.0 - KB)
                            } else {
                                chroma_code(red, luma, 1.0 - KR)
                            }
                        }
                    };
                }
            }
        }

        planes
    }

    #[test]
    fn the_colour_conversion_matches_its_scalar_definition() {
        // Sizes that cover the vector groups and the scalar tails of every plane, the
        // padding of the last macroblock row and column, and the odd geometry where a
        // chroma footprint runs past the picture: two pixels wide is below one vector
        // group, 1280 × 720 is the benchmark's own second size.
        for (width, height) in [
            (1u32, 1u32),
            (2, 2),
            (3, 5),
            (7, 9),
            (8, 8),
            (16, 16),
            (17, 15),
            (33, 9),
            (1280, 720),
            (1920, 1080),
        ] {
            let rgba = rgba_picture(width, height, |x, y| {
                let noise = (x * 7 + y * 13) as u8;

                [x as u8, y as u8 ^ noise, (x + y) as u8, 255 - (x as u8)]
            });

            for layout in [Layout::Shq0, Layout::Shq2, Layout::Shq4, Layout::Shq7] {
                let produced = picture_from_rgba(width, height, layout, &rgba).expect("planes");
                let reference = reference_planes(width, height, layout, &rgba);

                for (index, (made, expected)) in
                    produced.planes.iter().zip(reference.iter()).enumerate()
                {
                    assert_eq!(
                        made.data, expected.data,
                        "{layout:?} {width} × {height}: plane {index} differs"
                    );
                }
            }
        }
    }

    #[test]
    fn the_transform_and_quantisation_match_their_scalar_definition() {
        let mut noise = 0x9e37_79b9u32;

        for quality in [1u8, 52, 70, 98, 99] {
            let plan = QuantPlan::new(quality);

            for block in 0..256u32 {
                let mut samples = [0u8; 64];

                for sample in &mut samples {
                    noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    // A spread that reaches both extremes and the flat blocks the DC path
                    // of §4.3 treats specially.
                    *sample = match block % 8 {
                        0 => 0,
                        1 => 255,
                        2 => 128,
                        _ => (noise >> 24) as u8,
                    };
                }

                let produced = quantise(&samples, &plan);
                let reference = quantise_scalar(&samples, &plan);

                assert_eq!(
                    produced.levels, reference.levels,
                    "Q{quality} block {block}: levels differ"
                );
                assert_eq!(
                    produced.dc, reference.dc,
                    "Q{quality} block {block}: the DC level differs"
                );
            }
        }
    }

    #[test]
    fn the_packed_code_words_spell_the_documented_codes() {
        // Every entry of §5.4 must be reachable through the index §4.7 writes with, and
        // must spell the code word the table holds.
        for &(run, level, code) in &AC_CODES {
            let word = ac_code(usize::from(run), u32::from(level)).expect("a tabulated code");

            assert_eq!(u32::from(word.length) as usize, code.len());
            assert_eq!(spell(word), code, "run {run}, level {level}");
        }

        assert_eq!(spell(EOB), EOB_CODE);
        assert_eq!(spell(ESCAPE), ESC_CODE);
        assert_eq!(spell(SKIP_RUN), SKIP_RUN_GROUP);

        for index in 0..12 {
            assert_eq!(spell(DC_LUMA_WORDS[index]), DC_LUMA_CODES[index]);
            assert_eq!(spell(DC_CHROMA_WORDS[index]), DC_CHROMA_CODES[index]);
        }

        // A run or level the table does not hold is written with the escape code (§5.3).
        assert!(ac_code(32, 1).is_none());
        assert!(ac_code(0, 41).is_none());
        assert!(ac_code(0, 0).is_none());
    }

    /// A packed code word as the text §5 writes it, left to right.
    fn spell(word: CodeWord) -> String {
        (0..u32::from(word.length))
            .map(|bit| {
                if (word.bits >> bit) & 1 == 1 {
                    '1'
                } else {
                    '0'
                }
            })
            .collect()
    }

    #[test]
    fn the_writer_packs_the_same_bits_a_bit_at_a_time_writer_does() {
        // The reservoir of [`BitWriter`] must produce the byte sequence a writer that only
        // ever appends one bit produces, whatever order the fields arrive in.
        let mut noise = 0x2545_f491u32;
        let mut fields = Vec::new();

        for _ in 0..512 {
            noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);

            let count = noise % 33;
            fields.push((noise.rotate_left(7), count));
        }

        let mut writer = BitWriter::new();
        let mut expected = Vec::new();
        let mut byte = 0u8;
        let mut used = 0u32;

        for &(value, count) in &fields {
            writer.write_bits(value, count);

            for index in 0..count {
                if (value >> index) & 1 == 1 {
                    byte |= 1 << used;
                }

                used += 1;

                if used == 8 {
                    expected.push(byte);
                    byte = 0;
                    used = 0;
                }
            }
        }

        if used != 0 {
            expected.push(byte);
        }

        assert_eq!(writer.finish(), expected);
    }
}

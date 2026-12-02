//! The SpeedHQ (SHQ) intra picture codec.
//!
//! This crate decodes and encodes the current ("new") bitstream variant: the first-byte variant
//! selection (§3.3), the eight-byte wrapper (§3.4), one row chunk per macroblock row
//! (§3.5), the macroblock syntax (§4.8) and plane assembly (§6.4). Geometry and the
//! colour layout come from the caller, which reads them from the video extension
//! header (§3.2); the wrapper's own width, height and layout digit are informational
//! and are ignored (§7.1).
//!
//! # Provenance and section references
//!
//! This crate is an independent implementation of the SHQ intra picture format, written
//! from observed bitstreams and from the published format description; see `NOTICE`.
//! Section numbers (§) throughout the source refer to that description.
//!
//! # Not implemented
//!
//! - The legacy wrapper and slices (§3.6) are out of scope; [`decode_legacy`] is a
//!   documented placeholder that returns [`Error::Unsupported`].
//! - Changed-region (`IDNR`) payloads (§3.7) are out of scope; [`decode_regions`] is a
//!   placeholder that returns [`Error::Unsupported`].
//! - Precision-mode output (§6.5): the wrapper's high-precision flag is accepted but
//!   this decoder always returns 8-bit planes. The arithmetic is documented in
//!   the `block` module.
//!
//! # What is still unverified
//!
//! Points where the format description is silent or ambiguous and this decoder had
//! to choose. Each is also marked with a `UNVERIFIED:` comment at the decision site.
//!
//! - **FULL blocks without AC are filled, not transformed.** §6.3 names DC-only,
//!   REPEAT and skipped blocks as filled. A FULL block whose first AC symbol is
//!   end-of-block is not named there; this decoder treats it as a block without AC and
//!   fills it, because §4.3 requires an encoder to choose a multiple of eight for `D`
//!   "so that the decoder's truncating fill reproduces it exactly" and §9.1 defines
//!   the AC mask as covering blocks "that carried AC".
//! - **Implementation limit.** §2.5 says 8192 × 8192 samples and 8192 × 4320 pixels
//!   in total. This decoder reads that as a maximum of 8192 for each side and
//!   8192 × 4320 for the total pixel count, and rejects larger geometry before
//!   allocating.
//! - **Negative DC predictors.** §6.3 clamps the predictor at zero before the shift,
//!   and §8.3 states that the standard may not define this. This decoder follows the
//!   reference formula.
//! - **Reserved wrapper bits.** Byte 6 bits 2–7 and byte 7 are ignored, and the
//!   high-precision bit does not change the bitstream (§8.7, §6.5).

#![warn(missing_docs)]

use std::ops::Range;

mod basis;
mod bits;
mod block;
pub mod color;
mod encode;
mod error;
#[cfg(feature = "wgpu")]
pub mod gpu;
#[cfg(feature = "rayon")]
mod parallel;
pub mod simd;
mod tables;
mod wire;

pub use color::{ColorRange, picture_to_rgba, rgba_into};
pub use encode::{encode, picture_from_rgba};
pub use error::Error;
pub use wire::{Field, Layout, Sampling};

use bits::BitReader;
use block::{BlockKind, Context};
use tables::{ALPHA_REPEAT, MODE_ALL_FULL};

/// Length of the new-format wrapper (§3.4).
const WRAPPER_LEN: usize = 8;

/// Length of a row chunk's little-endian size field (§3.5).
const CHUNK_SIZE_LEN: usize = 3;

/// The smallest legal row chunk, including its size field (§3.5).
const CHUNK_MIN_SIZE: usize = CHUNK_SIZE_LEN + 1;

/// The largest side of a picture the reference decoder accepts (§2.5).
const MAX_DIMENSION: u32 = 8192;

/// The largest total pixel count the reference decoder accepts, 8192 × 4320 (§2.5).
const MAX_PIXELS: u64 = 8192 * 4320;

/// The fewest macroblock rows worth sharing between threads.
const PARALLEL_MINIMUM_ROWS: u32 = 8;

/// The fewest samples worth sharing between threads.
const PARALLEL_MINIMUM_PIXELS: u64 = 256 * 256;

/// The most bands, and so the most threads, one picture may be decoded in.
///
/// A band is a whole group of macroblock rows; more bands than this would hand each
/// thread too few rows to pay for its start-up.
const MAXIMUM_BANDS: u32 = 16;

/// One plane of a decoded picture, cropped to its visible size.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plane {
    /// Visible width in samples.
    pub width: u32,

    /// Visible height in samples.
    pub height: u32,

    /// Distance between the starts of two rows, in bytes.
    ///
    /// This decoder uses the visible width, so the delivered planes are already
    /// cropped (§2.5, §6.4).
    pub stride: usize,

    /// The samples, row by row, `stride` bytes apart.
    pub data: Vec<u8>,
}

impl Plane {
    /// Allocates a zeroed visible plane for `width` × `height` samples.
    fn new((width, height): (u32, u32)) -> Self {
        let stride = width as usize;

        Self {
            width,
            height,
            stride,
            data: vec![0u8; stride * height as usize],
        }
    }
}

/// A decoded 8-bit picture.
///
/// The planes are in the order luma, Cb, Cr, alpha. A layout without alpha leaves
/// plane 3 empty (`width`, `height` and `stride` zero).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picture {
    /// Visible width in pixels.
    pub width: u32,

    /// Visible height in pixels: the frame height, or the field height for a field.
    pub height: u32,

    /// The layout the caller selected from the extension header.
    pub layout: Layout,

    /// The four planes, in the order Y, Cb, Cr, A.
    pub planes: [Plane; 4],
}

/// Decodes one new-format SHQ payload into 8-bit planes.
///
/// `width`, `height` and `layout` are the caller's geometry and FourCC from the video
/// extension header (§3.2); `field` is its field position. A field picture carries the
/// field's own height (§2.1), so the caller passes that height.
///
/// # Errors
///
/// Returns [`Error::Invalid`] for every rejection rule of §3.9 that applies to
/// this path — a bad first byte, a FourCC that is not one of the five, `field_id` 3,
/// a zero dimension, geometry above the implementation limit, a short or inconsistent
/// payload, a bad chunk size, a skip run past the row, a malformed AC code, an AC scan
/// index above 63, or any field that crosses the end of its row chunk.
///
/// Returns [`Error::Unsupported`] for the legacy variant (§3.6) and for
/// changed-region payloads (§3.7).
///
/// Rows are independent — each resets its own predictors and writes its own band of
/// every plane (§4.5, §6.4) — so a picture large enough to pay for them is decoded in
/// several bands. The default build schedules them on the Rayon pool; without the
/// `rayon` feature it uses one scoped thread per band. The returned picture is the same
/// either way, and a small picture stays on the calling thread.
pub fn decode(
    payload: &[u8],
    layout: Layout,
    width: u32,
    height: u32,
    field: Field,
) -> Result<Picture, Error> {
    let bands = parallel_band_count(width, height);

    decode_with_band_count(payload, layout, width, height, field, bands)
}

/// [`decode`], with the number of row bands fixed by the caller.
///
/// `bands` decides only how the work is scheduled — one band after another on the
/// calling thread, or one task per band on the scheduler — never what is decoded: the
/// rows of a picture are independent (§4.5, §6.4). The tests pass one band and many to
/// check the sequential and threaded paths against each other.
fn decode_with_band_count(
    payload: &[u8],
    layout: Layout,
    width: u32,
    height: u32,
    field: Field,
    bands: u32,
) -> Result<Picture, Error> {
    // Changed-region payloads are their own container: dispatch before reading
    // anything that would only make sense for a picture (§3.7).
    if layout == Layout::Regions {
        return decode_regions(payload);
    }

    if !layout.is_decoded_picture() {
        return Err(Error::Invalid(
            "FourCC is not one of the five intra layouts (§3.9)",
        ));
    }

    if width == 0 || height == 0 {
        return Err(Error::Invalid("picture has a zero width or height (§3.9)"));
    }

    // UNVERIFIED: §2.5 gives "8192 × 8192 samples and 8192 × 4320 pixels in total";
    // this decoder reads the first as the per-side limit and the second as the total
    // pixel limit.
    if width > MAX_DIMENSION
        || height > MAX_DIMENSION
        || u64::from(width) * u64::from(height) > MAX_PIXELS
    {
        return Err(Error::Invalid(
            "picture exceeds the implementation limit (§2.5, §3.9)",
        ));
    }

    let Some(&first) = payload.first() else {
        return Err(Error::Invalid("payload is empty (§3.3)"));
    };

    if (50..=99).contains(&first) {
        return decode_legacy(payload, layout, width, height, field);
    }

    if !(101..=199).contains(&first) {
        return Err(Error::Invalid("first byte is not a valid quality (§3.3)"));
    }

    let quality = first - 100;

    // §2.1: field_id 3 parses in the media layer but is refused for new-format
    // payloads (§3.9).
    if field == Field::Unspecified {
        return Err(Error::Invalid(
            "field_id 3 is not legal for a new-format payload (§3.9)",
        ));
    }

    if payload.len() < WRAPPER_LEN {
        return Err(Error::Invalid(
            "payload is shorter than the new-format wrapper (§3.4)",
        ));
    }

    // The decoder uses wrapper byte 0 (already read as the quality) and byte 6 only;
    // bytes 1–5 are informational and byte 7 is reserved (§3.4, §7.1, §8.7).
    // Bits 0–1 non-zero select short-DC mode; bit 2 flags a high-precision source.
    let flags = payload[6];
    let short_dc = flags & 0b11 != 0;

    // Bit 2 flags a high-precision source. The bitstream is unchanged and this
    // decoder produces 8-bit planes, so the flag needs no action (§6.5).
    // §4.1: a macroblock is 16 × 16 luma samples, so a picture has ceil(w/16)
    // columns and ceil(h/16) rows of them.
    let columns = width.div_ceil(16);
    let rows = height.div_ceil(16);

    // §3.5: the payload must hold the wrapper plus at least four bytes per row.
    let minimum_length = WRAPPER_LEN + CHUNK_MIN_SIZE * rows as usize;

    if payload.len() < minimum_length {
        return Err(Error::Invalid(
            "payload is too short for its geometry (§3.5)",
        ));
    }

    let Some(dimensions) = layout.plane_dims(width, height) else {
        return Err(Error::Invalid("FourCC has no intra plane layout (§3.9)"));
    };

    let mut planes: [Plane; 4] = std::array::from_fn(|index| Plane::new(dimensions[index]));
    let geometry = RowGeometry {
        layout,
        columns: columns as usize,
    };

    decode_rows(
        payload,
        &geometry,
        rows,
        quality,
        short_dc,
        bands,
        &mut planes,
    )?;

    // Any bytes after the last chunk, including the four trailer bytes of §3.5, are
    // not validated (§7.1, §8.5).

    Ok(Picture {
        width,
        height,
        layout,
        planes,
    })
}

/// Placeholder for the legacy wrapper and slices of §3.6.
///
/// The legacy variant is out of scope: it has no macroblock syntax, no skip runs and
/// no block kinds (§4.10), and its two-field heuristic is marked unverified in the
/// specification itself (§3.6, §8.4). This entry point exists so the gap is visible
/// rather than forgotten; it always returns [`Error::Unsupported`].
///
/// # Errors
///
/// Always returns [`Error::Unsupported`].
pub fn decode_legacy(
    _payload: &[u8],
    _layout: Layout,
    _width: u32,
    _height: u32,
    _field: Field,
) -> Result<Picture, Error> {
    Err(Error::Unsupported(
        "legacy SHQ payloads (§3.6) are not decoded by this build",
    ))
}

/// Placeholder for the changed-region container of §3.7.
///
/// An `IDNR` payload is a list of rectangles, each an independent SHQ picture. It is
/// a different container from a picture and is out of scope here. This entry point
/// exists so the gap is visible rather than forgotten; it always returns
/// [`Error::Unsupported`].
///
/// # Errors
///
/// Always returns [`Error::Unsupported`].
pub fn decode_regions(_payload: &[u8]) -> Result<Picture, Error> {
    Err(Error::Unsupported(
        "changed-region (IDNR) payloads (§3.7) are not decoded by this build",
    ))
}

/// The geometry one row decoder needs.
struct RowGeometry {
    /// The colour layout, which fixes the block order and chroma macroblock size.
    layout: Layout,

    /// Macroblocks per row, `ceil(width / 16)` (§4.1).
    columns: usize,
}

/// A plane's share of one band of macroblock rows, and the geometry `put_block` clips
/// against (§6.4).
struct PlaneBand<'a> {
    /// The band's rows, row by row, `stride` bytes apart.
    data: &'a mut [u8],

    /// The plane's visible width in samples.
    width: u32,

    /// The plane's visible height in samples.
    height: u32,

    /// The distance between the starts of two rows, in bytes.
    stride: usize,

    /// The plane row `data[0]` is.
    first_row: u32,
}

/// The shape of one plane, without borrowing its samples.
#[derive(Clone, Copy)]
struct PlaneMeta {
    /// The plane's visible width in samples.
    width: u32,

    /// The plane's visible height in samples.
    height: u32,

    /// The distance between the starts of two rows, in bytes.
    stride: usize,
}

/// One validated row chunk: where its bits are in the payload, and its row (§3.5).
#[derive(Clone)]
struct RowChunk {
    /// The chunk's bit payload, after its three-byte size field (§3.5).
    data: Range<usize>,

    /// The macroblock row this chunk decodes (§3.5).
    row: u32,
}

/// Decodes every row chunk of `payload` into `planes` (§3.5, §4.8).
///
/// The chunk size fields are validated first, because they are container structure:
/// a bad one must not be reported before an earlier row's own decode error (§3.9). The
/// sound rows are then decoded in `bands` contiguous bands, one after another when
/// there is one and one task per band when there are more.
fn decode_rows(
    payload: &[u8],
    geometry: &RowGeometry,
    rows: u32,
    quality: u8,
    short_dc: bool,
    bands: u32,
    planes: &mut [Plane; 4],
) -> Result<(), Error> {
    let mut chunks = Vec::with_capacity(rows as usize);
    let trailing = read_row_chunks(payload, rows, &mut chunks);

    if chunks.is_empty() {
        return match trailing {
            Some((_, error)) => Err(error),
            None => Ok(()),
        };
    }

    // `chunks` holds at most one chunk per macroblock row, so its length fits.
    let decodable = rows.min(chunks.len() as u32);
    let result = decode_bands(
        payload,
        geometry,
        quality,
        short_dc,
        &chunks,
        bands.clamp(1, decodable),
        planes,
    );

    match (result, trailing) {
        (Err(error), _) => Err(error),
        (Ok(()), Some((_, error))) => Err(error),
        (Ok(()), None) => Ok(()),
    }
}

/// Reads and validates the size field of every row chunk (§3.5).
///
/// `chunks` receives the chunks in row order. A bad size field stops the scan and is
/// returned with its row; `chunks` then holds every earlier row, which [`decode_rows`]
/// decodes before it may report the error.
fn read_row_chunks(payload: &[u8], rows: u32, chunks: &mut Vec<RowChunk>) -> Option<(u32, Error)> {
    let mut offset = WRAPPER_LEN;

    for row in 0..rows {
        if payload.len() < offset + CHUNK_SIZE_LEN {
            return Some((row, Error::Invalid("row chunk size is truncated (§3.5)")));
        }

        let size = read_u24(&payload[offset..offset + CHUNK_SIZE_LEN]);

        if size < CHUNK_MIN_SIZE {
            return Some((row, Error::Invalid("row chunk size is below four (§3.5)")));
        }

        let Some(end) = offset.checked_add(size) else {
            return Some((
                row,
                Error::Invalid("row chunk size overflows the payload length (§3.5)"),
            ));
        };

        if end > payload.len() {
            return Some((
                row,
                Error::Invalid("row chunk runs past the end of the payload (§3.5)"),
            ));
        }

        chunks.push(RowChunk {
            data: offset + CHUNK_SIZE_LEN..end,
            row,
        });

        offset = end;
    }

    None
}

/// Decodes `chunks` in `band_count` contiguous bands of macroblock rows.
fn decode_bands(
    payload: &[u8],
    geometry: &RowGeometry,
    quality: u8,
    short_dc: bool,
    chunks: &[RowChunk],
    band_count: u32,
    planes: &mut [Plane; 4],
) -> Result<(), Error> {
    // One chunk per macroblock row, so the count fits a u32.
    let rows = chunks.len() as u32;
    let meta: [PlaneMeta; 4] = std::array::from_fn(|index| PlaneMeta {
        width: planes[index].width,
        height: planes[index].height,
        stride: planes[index].stride,
    });
    let [luma, cb, cr, alpha] = planes;
    let mut remainders: [&mut [u8]; 4] = [
        luma.data.as_mut_slice(),
        cb.data.as_mut_slice(),
        cr.data.as_mut_slice(),
        alpha.data.as_mut_slice(),
    ];
    let bands = band_ranges(rows, band_count);

    if bands.len() == 1 {
        let mut views = take_band(&mut remainders, &meta, geometry, &bands[0]);

        for chunk in chunks {
            decode_row(
                &payload[chunk.data.clone()],
                geometry,
                chunk.row,
                quality,
                short_dc,
                &mut views,
            )?;
        }

        return Ok(());
    }

    #[cfg(feature = "rayon")]
    if crate::parallel::use_rayon() {
        use rayon::prelude::*;

        // The per-band plane views are disjoint, so they can be handed to the pool
        // before any work starts.
        let mut work: Vec<([PlaneBand<'_>; 4], &[RowChunk])> = bands
            .iter()
            .map(|band| {
                let views = take_band(&mut remainders, &meta, geometry, band);

                (views, &chunks[band.start as usize..band.end as usize])
            })
            .collect();
        let results: Vec<Result<(), Error>> = work
            .par_iter_mut()
            .map(|(views, band_chunks)| {
                decode_band(payload, geometry, quality, short_dc, views, band_chunks)
            })
            .collect();

        // The results arrive in band order, so the first failure is the earliest row.
        for result in results {
            result?;
        }

        return Ok(());
    }

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(bands.len());

        for band in &bands {
            let views = take_band(&mut remainders, &meta, geometry, band);
            let band_chunks = &chunks[band.start as usize..band.end as usize];

            handles.push(scope.spawn(move || {
                let mut views = views;

                decode_band(
                    payload,
                    geometry,
                    quality,
                    short_dc,
                    &mut views,
                    band_chunks,
                )
            }));
        }

        let mut failure = None;

        // Joining in band order means the error reported is the earliest failing row,
        // exactly the row the sequential decoder would have stopped at.
        for handle in handles {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(error)) => failure = failure.or(Some(error)),
                Err(_) => {
                    return Err(Error::Invalid("a row decoder thread panicked"));
                }
            }
        }

        match failure {
            Some(error) => Err(error),
            None => Ok(()),
        }
    })
}

/// Decodes one band's row chunks into its share of every plane.
fn decode_band(
    payload: &[u8],
    geometry: &RowGeometry,
    quality: u8,
    short_dc: bool,
    views: &mut [PlaneBand<'_>; 4],
    band_chunks: &[RowChunk],
) -> Result<(), Error> {
    for chunk in band_chunks {
        decode_row(
            &payload[chunk.data.clone()],
            geometry,
            chunk.row,
            quality,
            short_dc,
            views,
        )?;
    }

    Ok(())
}

/// Borrows the next band of rows from each plane's remaining samples.
fn take_band<'a>(
    remainders: &mut [&'a mut [u8]; 4],
    meta: &[PlaneMeta; 4],
    geometry: &RowGeometry,
    band: &Range<u32>,
) -> [PlaneBand<'a>; 4] {
    std::array::from_fn(|index| {
        let (first_row, length) = band_span(meta[index], geometry.layout, index, band);
        let rest = std::mem::take(&mut remainders[index]);
        let (data, tail) = rest.split_at_mut(length);
        remainders[index] = tail;

        PlaneBand {
            data,
            width: meta[index].width,
            height: meta[index].height,
            stride: meta[index].stride,
            first_row,
        }
    })
}

/// The first plane row, and the number of bytes, that one band of macroblock rows
/// contributes to plane `index` (§6.4).
///
/// Luma and alpha are 16 samples tall per macroblock (§4.1) and chroma uses the
/// layout's chroma macroblock height (§2.2), so every band boundary falls on a block
/// boundary and no block straddles two bands.
fn band_span(meta: PlaneMeta, layout: Layout, index: usize, band: &Range<u32>) -> (u32, usize) {
    let step = if index == 0 || index == 3 {
        16
    } else {
        layout.chroma_mb().map_or(16, |(_, height)| height)
    };

    let first_row = band.start * step;
    let last_row = (band.end * step).min(meta.height);
    let rows = last_row.saturating_sub(first_row);

    (first_row, rows as usize * meta.stride)
}

/// Splits `rows` macroblock rows into `count` contiguous bands, as evenly as possible.
fn band_ranges(rows: u32, count: u32) -> Vec<Range<u32>> {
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

/// The number of bands a picture of `width` × `height` is decoded in.
///
/// A small picture stays on the calling thread: the thread hand-off would cost more
/// than the rows it shares. A large one is split up to [`MAXIMUM_BANDS`] ways, as wide
/// as the process may run in parallel and no wider than the rows it has.
fn parallel_band_count(width: u32, height: u32) -> u32 {
    let rows = height.div_ceil(16);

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

/// Decodes one macroblock row from its own chunk (§3.5, §4.8).
///
/// The predictors reset at the start of the row; the skip run, mode bit, block kinds
/// and the alpha switch are read exactly in the order of §4.8.
fn decode_row(
    data: &[u8],
    geometry: &RowGeometry,
    row: u32,
    quality: u8,
    short_dc: bool,
    planes: &mut [PlaneBand<'_>; 4],
) -> Result<(), Error> {
    let mut reader = BitReader::new(data);
    let mut context = Context::new(quality, short_dc);
    let mut column = 0usize;

    loop {
        let remaining = geometry.columns - column;
        let run = tables::read_skip_run(&mut reader, remaining)?;

        // A skipped macroblock consumes no bits and is filled from the current
        // predictors, exactly as REPEAT is (§4.8, §4.9).
        for _ in 0..run {
            for &spec in colour_blocks(geometry.layout)
                .iter()
                .chain(alpha_blocks(geometry.layout).iter())
            {
                let block = context.decode_block(
                    &mut reader,
                    usize::from(spec.plane),
                    BlockKind::Repeat,
                )?;

                put_block(planes, geometry.layout, row, column, spec, &block.samples);
            }

            column += 1;
        }

        if column == geometry.columns {
            break;
        }

        let all_full = reader.read(1)? == u32::from(MODE_ALL_FULL);

        for &spec in colour_blocks(geometry.layout) {
            let kind = if all_full {
                BlockKind::Full
            } else {
                tables::read_block_kind(&mut reader)?
            };

            let block = context.decode_block(&mut reader, usize::from(spec.plane), kind)?;

            put_block(planes, geometry.layout, row, column, spec, &block.samples);
        }

        if geometry.layout.has_alpha() {
            let alpha_repeat = reader.read(1)? == u32::from(ALPHA_REPEAT);

            for &spec in alpha_blocks(geometry.layout) {
                let kind = if alpha_repeat {
                    BlockKind::Repeat
                } else if all_full {
                    BlockKind::Full
                } else {
                    tables::read_block_kind(&mut reader)?
                };

                let block = context.decode_block(&mut reader, usize::from(spec.plane), kind)?;

                put_block(planes, geometry.layout, row, column, spec, &block.samples);
            }
        }

        column += 1;

        if column == geometry.columns {
            break;
        }
    }

    // §7.1: zero padding to a byte, and any bytes after the last used bit inside the
    // chunk, carry no meaning and are not inspected.

    Ok(())
}

/// Writes an 8×8 block into its plane, clipping at the visible edges (§6.4).
fn put_block(
    planes: &mut [PlaneBand<'_>; 4],
    layout: Layout,
    row: u32,
    column: usize,
    spec: BlockSpec,
    samples: &[u8; 64],
) {
    let (x, y) = block_origin(layout, spec, row, column);
    let plane = &mut planes[usize::from(spec.plane)];

    if x >= plane.width || y >= plane.height || y < plane.first_row {
        return;
    }

    let width = ((plane.width - x) as usize).min(8);
    let height = ((plane.height - y) as usize).min(8);
    let start = (y - plane.first_row) as usize * plane.stride + x as usize;

    for line in 0..height {
        let destination = start + line * plane.stride;
        let source = line * 8;

        // Every band boundary is a block boundary, so `destination` is always inside
        // the band; skipping rather than indexing keeps a malformed layout from
        // panicking.
        if let Some(cell) = plane.data.get_mut(destination..destination + width) {
            cell.copy_from_slice(&samples[source..source + width]);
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

/// Colour block order for SHQ2 and SHQ7: four luma blocks, then two chroma rows
/// (§4.1).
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

/// Colour block order for SHQ4 and SHQ9: four luma blocks, then Cb/Cr per quadrant in
/// the order (0,0), (0,8), (8,0), (8,8) (§4.1).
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
fn colour_blocks(layout: Layout) -> &'static [BlockSpec] {
    match layout {
        Layout::Shq0 => &COLOUR_SHQ0,
        Layout::Shq2 | Layout::Shq7 => &COLOUR_SHQ2,
        Layout::Shq4 | Layout::Shq9 => &COLOUR_SHQ4,
        _ => &[],
    }
}

/// The alpha blocks of a layout; empty when the layout has no alpha plane (§4.1).
fn alpha_blocks(layout: Layout) -> &'static [BlockSpec] {
    if layout.has_alpha() {
        &ALPHA_BLOCKS
    } else {
        &[]
    }
}

/// The plane origin of one block, in samples (§4.1).
///
/// Luma and alpha use `16·column`, `16·row`; chroma uses the macroblock size from
/// §2.2, `cw·column`, `ch·row`.
fn block_origin(layout: Layout, spec: BlockSpec, row: u32, column: usize) -> (u32, u32) {
    let column = column as u32;

    match spec.plane {
        0 | 3 => (16 * column + spec.dx, 16 * row + spec.dy),
        _ => match layout.chroma_mb() {
            Some((cw, ch)) => (cw * column + spec.dx, ch * row + spec.dy),
            // Every layout that reaches here has a chroma macroblock size (§2.2);
            // the fallback only keeps this total.
            None => (16 * column + spec.dx, 16 * row + spec.dy),
        },
    }
}

/// Reads a little-endian 24-bit size; the caller has already checked three bytes.
fn read_u24(bytes: &[u8]) -> usize {
    usize::from(bytes[0]) | (usize::from(bytes[1]) << 8) | (usize::from(bytes[2]) << 16)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;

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

    /// Builds a new-format payload around `chunks`, one chunk per macroblock row.
    ///
    /// The wrapper bytes 1–5 are written faithfully but the decoder ignores them
    /// (§7.1); the four trailer bytes are zeroes and are not validated (§3.5).
    fn make_payload(
        first: u8,
        width: u16,
        height: u16,
        layout_digit: u8,
        flags: u8,
        chunks: &[&[u8]],
    ) -> Vec<u8> {
        let mut bytes = vec![0u8; WRAPPER_LEN];

        bytes[0] = first;
        bytes[1..3].copy_from_slice(&width.to_le_bytes());
        bytes[3..5].copy_from_slice(&height.to_le_bytes());
        bytes[5] = layout_digit;
        bytes[6] = flags;

        for chunk in chunks {
            let size = u32::try_from(CHUNK_SIZE_LEN + chunk.len()).expect("chunk size");
            bytes.extend_from_slice(&size.to_le_bytes()[..CHUNK_SIZE_LEN]);
            bytes.extend_from_slice(chunk);
        }

        bytes.extend_from_slice(&[0u8; 4]);
        bytes
    }

    /// The documented 64 × 16 flat vector: one row of four skipped macroblocks.
    fn flat_payload() -> Vec<u8> {
        let chunk: &[u8] = &[0x0c];

        make_payload(198, 64, 16, 0x20, 0, &[chunk])
    }

    fn assert_flat(plane: &Plane, width: u32, height: u32, value: u8) {
        assert_eq!(plane.width, width);
        assert_eq!(plane.height, height);
        assert_eq!(plane.stride, width as usize);
        assert_eq!(plane.data.len(), width as usize * height as usize);
        assert!(
            plane.data.iter().all(|&sample| sample == value),
            "every sample of a flat plane is {value}"
        );
    }

    #[test]
    fn decodes_the_documented_flat_row() {
        let payload = flat_payload();

        // §3.5's worked check: 8 wrapper + one size-4 chunk + 4 trailer = 16 bytes,
        // wrapper `c6 40 00 10 00 20 00 00`, chunk data `0x0c` = "four macroblocks,
        // all skipped".
        assert_eq!(payload.len(), 16);
        assert_eq!(
            &payload[..8],
            &[0xc6, 0x40, 0x00, 0x10, 0x00, 0x20, 0x00, 0x00]
        );
        assert_eq!(&payload[8..12], &[0x04, 0x00, 0x00, 0x0c]);

        let picture = decode(&payload, Layout::Shq2, 64, 16, Field::Progressive).expect("decode");

        assert_eq!(picture.width, 64);
        assert_eq!(picture.height, 16);
        assert_eq!(picture.layout, Layout::Shq2);

        // Predictors reset to 1024, and 1024 >> 3 = 128 (§4.5, §6.3).
        assert_flat(&picture.planes[0], 64, 16, 128);
        assert_flat(&picture.planes[1], 32, 16, 128);
        assert_flat(&picture.planes[2], 32, 16, 128);
        assert_eq!(picture.planes[3], Plane::new((0, 0)));
    }

    #[test]
    fn decodes_one_chunk_per_row_with_420_geometry() {
        // Run 8 is "0001" + "100": eight macroblocks, all skipped.
        let chunk: &[u8] = &[0x18];
        let payload = make_payload(198, 128, 64, 0x00, 0, &[chunk, chunk, chunk, chunk]);

        let picture = decode(&payload, Layout::Shq0, 128, 64, Field::Progressive).expect("decode");

        assert_flat(&picture.planes[0], 128, 64, 128);
        assert_flat(&picture.planes[1], 64, 32, 128);
        assert_flat(&picture.planes[2], 64, 32, 128);
        assert_eq!(picture.planes[3], Plane::new((0, 0)));
    }

    #[test]
    fn accepts_short_dc_mode() {
        // Q 52, wrapper byte 6 bit 0 set: predictors reset to 128 (§4.3, §4.5).
        let chunk: &[u8] = &[0x0c];
        let payload = make_payload(152, 64, 16, 0x20, 0x01, &[chunk]);

        let picture = decode(&payload, Layout::Shq2, 64, 16, Field::Progressive).expect("decode");

        assert_flat(&picture.planes[0], 64, 16, 128);
        assert_flat(&picture.planes[1], 32, 16, 128);
    }

    #[test]
    fn ignores_padding_bits_after_the_last_symbol() {
        // 0x0c is the run-4 code; the high bits are nonzero padding, which §7.1 says
        // a decoder must not depend on.
        let chunk: &[u8] = &[0xec];
        let payload = make_payload(198, 64, 16, 0x20, 0, &[chunk]);

        let picture = decode(&payload, Layout::Shq2, 64, 16, Field::Progressive).expect("decode");

        assert_flat(&picture.planes[0], 64, 16, 128);
    }

    #[test]
    fn a_large_picture_decodes_the_same_in_one_band_or_many() {
        // Sixteen macroblock rows of sixteen skipped macroblocks each: every plane is
        // flat 128. Decoded once on the calling thread and once shared out.
        let chunk: &[u8] = &[0x30, 0x00];
        let chunks = [chunk; 16];
        let payload = make_payload(198, 256, 256, 0x00, 0, &chunks);

        let sequential =
            decode_with_band_count(&payload, Layout::Shq0, 256, 256, Field::Progressive, 1)
                .expect("one band");
        let threaded =
            decode_with_band_count(&payload, Layout::Shq0, 256, 256, Field::Progressive, 8)
                .expect("eight bands");

        assert_eq!(sequential, threaded);
        assert_flat(&threaded.planes[0], 256, 256, 128);
        assert_flat(&threaded.planes[1], 128, 128, 128);
        assert_flat(&threaded.planes[2], 128, 128, 128);
        assert_eq!(threaded.planes[3], Plane::new((0, 0)));
    }

    #[test]
    fn bands_partition_the_rows() {
        for (rows, count) in [(68u32, 8u32), (16, 8), (45, 3), (1, 1)] {
            let bands = band_ranges(rows, count);
            let mut next = 0;

            assert_eq!(bands.len(), count as usize);

            for band in bands {
                assert_eq!(band.start, next);
                assert!(band.end > band.start, "a band carries at least one row");
                next = band.end;
            }

            assert_eq!(next, rows);
        }
    }

    #[test]
    fn only_pictures_with_work_to_share_are_split() {
        // Too few rows, or too few samples, stays on the calling thread.
        assert_eq!(parallel_band_count(1280, 64), 1);
        assert_eq!(parallel_band_count(32, 1080), 1);
        assert_eq!(parallel_band_count(256, 128), 1);

        // A picture that is large in both is split, but never wider than the cap or
        // the rows it has.
        for (width, height) in [(1920u32, 1080u32), (256, 256)] {
            let bands = parallel_band_count(width, height);

            assert!(bands >= 1);
            assert!(bands <= MAXIMUM_BANDS);
            assert!(bands <= height.div_ceil(16));
        }
    }

    #[test]
    fn rejects_a_bad_first_byte() {
        for first in [0u8, 49, 100, 200, 255] {
            let payload = make_payload(first, 16, 16, 0x20, 0, &[]);
            let result = decode(&payload, Layout::Shq2, 16, 16, Field::Progressive);

            assert!(
                matches!(result, Err(Error::Invalid(_))),
                "first byte {first} must be rejected"
            );
        }
    }

    #[test]
    fn rejects_an_empty_payload() {
        assert!(matches!(
            decode(&[], Layout::Shq2, 16, 16, Field::Progressive),
            Err(Error::Invalid(_))
        ));
    }

    #[test]
    fn dispatches_the_unsupported_containers() {
        // The legacy variant (§3.6) and changed-region payloads (§3.7) are named
        // placeholders, not silently ignored.
        for first in [50u8, 99] {
            let payload = make_payload(first, 16, 16, 0x20, 0, &[]);
            let result = decode(&payload, Layout::Shq2, 16, 16, Field::Progressive);

            assert!(matches!(result, Err(Error::Unsupported(_))));
        }

        assert!(matches!(
            decode(&[], Layout::Regions, 16, 16, Field::Progressive),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn rejects_fourccs_that_are_not_the_five_intra_layouts() {
        for layout in [Layout::H264, Layout::Hevc, Layout::Av01] {
            assert!(matches!(
                decode(&[], layout, 16, 16, Field::Progressive),
                Err(Error::Invalid(_))
            ));
        }
    }

    #[test]
    fn rejects_zero_dimensions_and_field_three() {
        for (width, height) in [(0, 16), (16, 0), (0, 0)] {
            assert!(matches!(
                decode(
                    &flat_payload(),
                    Layout::Shq2,
                    width,
                    height,
                    Field::Progressive
                ),
                Err(Error::Invalid(_))
            ));
        }

        assert!(matches!(
            decode(&flat_payload(), Layout::Shq2, 64, 16, Field::Unspecified),
            Err(Error::Invalid(_))
        ));
    }

    #[test]
    fn rejects_pictures_above_the_implementation_limit() {
        for (width, height) in [(8193, 16), (16, 8193), (8192, 4321)] {
            assert!(matches!(
                decode(
                    &flat_payload(),
                    Layout::Shq2,
                    width,
                    height,
                    Field::Progressive
                ),
                Err(Error::Invalid(_))
            ));
        }
    }

    #[test]
    fn rejects_a_truncated_wrapper_or_geometry() {
        // Fewer than the eight wrapper bytes.
        assert!(matches!(
            decode(&[198u8; 7], Layout::Shq2, 16, 16, Field::Progressive),
            Err(Error::Invalid(_))
        ));

        // Two macroblock rows need 8 + 4·2 = 16 payload bytes; this one has 12.
        let payload = make_payload(198, 64, 32, 0x20, 0, &[]);
        assert!(payload.len() < 16);
        assert!(matches!(
            decode(&payload, Layout::Shq2, 64, 32, Field::Progressive),
            Err(Error::Invalid(_))
        ));
    }

    #[test]
    fn rejects_bad_chunk_sizes() {
        // A chunk of size three has no data byte, so §3.5's `S >= 4` fails.
        let payload = make_payload(198, 64, 16, 0x20, 0, &[&[]]);
        assert!(matches!(
            decode(&payload, Layout::Shq2, 64, 16, Field::Progressive),
            Err(Error::Invalid(_))
        ));

        // A size larger than the whole payload (§3.5 `BadSize`).
        let mut payload = flat_payload();
        payload[8] = 100;
        assert!(matches!(
            decode(&payload, Layout::Shq2, 64, 16, Field::Progressive),
            Err(Error::Invalid(_))
        ));
    }

    #[test]
    fn rejects_a_skip_run_past_the_row() {
        // "00101" is run 5, but the row only has four macroblocks.
        let chunk: &[u8] = &[0x14];
        let payload = make_payload(198, 64, 16, 0x20, 0, &[chunk]);

        assert!(matches!(
            decode(&payload, Layout::Shq2, 64, 16, Field::Progressive),
            Err(Error::Invalid(_))
        ));
    }

    #[test]
    fn rejects_the_twelve_zero_ac_code() {
        // Run 0 ("1"), all-blocks-FULL mode ("1"), luma DC sz 0 ("100"), then twelve
        // zero bits where an AC code is expected.
        let data = pack("11100000000000000");
        let chunk: &[u8] = &data;
        let payload = make_payload(198, 16, 16, 0x20, 0, &[chunk]);

        assert!(matches!(
            decode(&payload, Layout::Shq2, 16, 16, Field::Progressive),
            Err(Error::Invalid(_))
        ));
    }

    #[test]
    fn rejects_an_ac_scan_index_above_63() {
        // ESC, run 63, level -2048: the coefficient would land at scan position 64.
        let data = pack(concat!(
            "11100",        // run 0, all FULL, luma DC sz 0
            "000001",       // ESC
            "111111",       // run 63
            "000000000000"  // level + 2048, i.e. -2048
        ));
        let chunk: &[u8] = &data;
        let payload = make_payload(198, 16, 16, 0x20, 0, &[chunk]);

        assert!(matches!(
            decode(&payload, Layout::Shq2, 16, 16, Field::Progressive),
            Err(Error::Invalid(_))
        ));
    }

    #[test]
    fn rejects_a_field_that_crosses_the_row_chunk() {
        // Run 0, all FULL, DC sz 0, then an end-of-block code of which only three
        // bits remain: reading the fourth bit must fail (`Overrun`).
        let chunk: &[u8] = &[0xc7];
        let payload = make_payload(198, 16, 16, 0x20, 0, &[chunk]);

        assert!(matches!(
            decode(&payload, Layout::Shq2, 16, 16, Field::Progressive),
            Err(Error::Invalid(_))
        ));
    }
}

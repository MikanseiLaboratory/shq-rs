//! Planes-to-RGBA conversion for a decoded picture.
//!
//! [`picture_to_rgba`] is the CPU kernel and the crate's default colour path. It turns
//! the four 8-bit planes of a [`Picture`] into packed RGBA bytes, upsampling chroma by
//! sample replication and copying alpha straight through. The matrix is BT.709, either
//! limited range (the default of §2.2, luma 16–235 and chroma 16–240) or full range
//! (luma 0–255 and chroma 0–255).
//!
//! The arithmetic is integer fixed point, not floating point: the same expressions the
//! optional `wgpu` compute kernel evaluates in [`crate::gpu`], which is what makes the
//! two paths comparable byte for byte. The module's tests keep the fixed-point matrix
//! honest against the floating-point definition.
//!
//! # Why the GPU path can be exact
//!
//! A GPU is free to evaluate floating point differently from the CPU, so the colour path
//! is written with 32-bit integer operations only: multiply, arithmetic shift, add and
//! clamp. Every intermediate value fits 32 bits (the widest product is below 2^29), so
//! the shader and the scalar kernel cannot disagree even in principle. The optional
//! `wgpu` feature is held to that byte-for-byte equality by `tests/gpu.rs`.

use crate::{Error, Picture};

/// The range of the BT.709 matrix used to turn planes back into RGB.
///
/// The SHQ format's own conversion is the limited-range matrix of §2.2. Full range is
/// provided for callers whose pipeline carried full-range samples, which the wrapper's
/// high-precision flag does not distinguish.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ColorRange {
    /// Video range: luma 16–235, chroma 16–240 with 128 for no colour.
    #[default]
    Limited,
    /// Full range: luma 0–255, chroma 0–255 with 128 for no colour.
    Full,
}

impl ColorRange {
    /// The shader's code for this range: 0 = limited, 1 = full.
    #[cfg_attr(not(feature = "wgpu"), allow(dead_code))]
    pub(crate) const fn code(self) -> u32 {
        match self {
            Self::Limited => 0,
            Self::Full => 1,
        }
    }
}

/// The chroma sampling a layout uses, as the shader's small integer code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChromaMode {
    /// 4:2:0: chroma is halved horizontally and vertically.
    Yuv420,
    /// 4:2:2: chroma is halved horizontally.
    Yuv422,
    /// 4:4:4: chroma has the same resolution as luma.
    Yuv444,
}

impl ChromaMode {
    /// The shader's code for this mode: 0 = 4:2:0, 1 = 4:2:2, 2 = 4:4:4.
    #[cfg_attr(not(feature = "wgpu"), allow(dead_code))]
    pub(crate) const fn code(self) -> u32 {
        match self {
            Self::Yuv420 => 0,
            Self::Yuv422 => 1,
            Self::Yuv444 => 2,
        }
    }
}

/// The visible geometry a conversion needs, checked against the picture it came from.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Geometry {
    /// Visible width in pixels.
    pub(crate) width: u32,

    /// Visible height in pixels.
    pub(crate) height: u32,

    /// Visible chroma width in samples.
    pub(crate) chroma_width: u32,

    /// The chroma sampling.
    pub(crate) mode: ChromaMode,

    /// Whether the fourth plane is present.
    pub(crate) has_alpha: bool,
}

impl Geometry {
    /// The packed output length in bytes, `width × height × 4`.
    pub(crate) fn output_len(self) -> Option<usize> {
        (self.width as usize)
            .checked_mul(self.height as usize)
            .and_then(|pixels| pixels.checked_mul(4))
    }
}

/// Checks the picture's planes and returns the geometry of a conversion.
///
/// # Errors
///
/// Returns [`Error::Invalid`] when the layout is not one of the five intra layouts, when
/// a dimension is zero, or when a plane is shorter than the visible geometry its layout
/// declares.
pub(crate) fn geometry(picture: &Picture) -> Result<Geometry, Error> {
    if !picture.layout.is_decoded_picture() {
        return Err(Error::Invalid(
            "FourCC is not one of the five intra layouts (§2.2)",
        ));
    }

    if picture.width == 0 || picture.height == 0 {
        return Err(Error::Invalid("picture has a zero width or height (§2.5)"));
    }

    let dims = picture
        .layout
        .plane_dims(picture.width, picture.height)
        .ok_or(Error::Invalid("FourCC has no intra plane layout (§2.2)"))?;
    let sampling = picture
        .layout
        .sampling()
        .ok_or(Error::Invalid("FourCC has no sampling (§2.2)"))?;

    for (&(width, height), plane) in dims.iter().zip(picture.planes.iter()) {
        // A layout without alpha declares an empty fourth plane, which nothing reads.
        if width == 0 || height == 0 {
            continue;
        }

        // The last sample of the last visible row is the furthest one the kernel reads.
        let needed = plane
            .stride
            .checked_mul(height as usize - 1)
            .and_then(|rows| rows.checked_add(width as usize))
            .ok_or(Error::Invalid("plane size overflows"))?;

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

    let mode = match sampling {
        crate::Sampling::Yuv420 => ChromaMode::Yuv420,
        crate::Sampling::Yuv422 => ChromaMode::Yuv422,
        crate::Sampling::Yuv444 => ChromaMode::Yuv444,
    };

    Ok(Geometry {
        width: picture.width,
        height: picture.height,
        chroma_width: dims[1].0,
        mode,
        has_alpha: picture.layout.has_alpha(),
    })
}

/// Converts a decoded picture's planes to packed RGBA bytes on the CPU.
///
/// The output is `width × height × 4` bytes in R, G, B, A order, the same order
/// [`crate::picture_from_rgba`] consumes. Chroma is upsampled by sample replication:
/// every luma pixel reads the chroma sample its footprint falls in, which is the inverse
/// of the pair-averaging the encoder applies. A layout without alpha writes 255 in its
/// alpha bytes.
///
/// This is the default colour path. With the `wgpu` feature,
/// [`crate::gpu::GpuColorConverter`] evaluates the same integer expressions on a compute
/// device; its result is required to be identical, byte for byte.
///
/// # Errors
///
/// Returns [`Error::Invalid`] when the layout is not one of the five intra layouts, when
/// a dimension is zero, or when a plane is shorter than the visible geometry the layout
/// declares.
pub fn picture_to_rgba(picture: &Picture, range: ColorRange) -> Result<Vec<u8>, Error> {
    let geometry = geometry(picture)?;
    let length = geometry
        .output_len()
        .ok_or(Error::Invalid("RGBA output size overflows"))?;
    let mut rgba = vec![0u8; length];

    rgba_into(picture, range, &mut rgba)?;

    Ok(rgba)
}

/// Converts a decoded picture into a caller-provided RGBA buffer.
///
/// The buffer must hold at least `width × height × 4` bytes; exactly that prefix is
/// written. The conversion is [`picture_to_rgba`] without the allocation, so a caller
/// that reuses one frame buffer pays no allocator per picture.
///
/// # Errors
///
/// Returns [`Error::Invalid`] for the reasons [`picture_to_rgba`] does, and when `rgba`
/// is shorter than `width × height × 4`.
pub fn rgba_into(picture: &Picture, range: ColorRange, rgba: &mut [u8]) -> Result<(), Error> {
    let geometry = geometry(picture)?;
    let length = geometry
        .output_len()
        .ok_or(Error::Invalid("RGBA output size overflows"))?;

    if rgba.len() < length {
        return Err(Error::Invalid(
            "RGBA buffer is shorter than width × height × 4",
        ));
    }

    let planes: [&[u8]; 4] = std::array::from_fn(|index| picture.planes[index].data.as_slice());
    let strides: [usize; 4] = std::array::from_fn(|index| picture.planes[index].stride);
    let width = geometry.width as usize;

    // One output row is one independent unit of work: rows read the planes and write
    // only their own RGBA bytes.
    #[cfg(feature = "rayon")]
    if crate::parallel::use_rayon() {
        use rayon::prelude::*;

        crate::parallel::init();
        rgba[..length]
            .par_chunks_mut(width * 4)
            .enumerate()
            .for_each(|(y, row)| {
                fill_row(row, y, geometry, &planes, &strides, range);
            });
    } else {
        for (y, row) in rgba[..length].chunks_mut(width * 4).enumerate() {
            fill_row(row, y, geometry, &planes, &strides, range);
        }
    }

    #[cfg(not(feature = "rayon"))]
    for (y, row) in rgba[..length].chunks_mut(width * 4).enumerate() {
        fill_row(row, y, geometry, &planes, &strides, range);
    }

    Ok(())
}

/// Fills one output row from the four planes.
fn fill_row(
    out: &mut [u8],
    y: usize,
    geometry: Geometry,
    planes: &[&[u8]; 4],
    strides: &[usize; 4],
    range: ColorRange,
) {
    let width = geometry.width as usize;
    let luma = &planes[0][y * strides[0]..y * strides[0] + width];
    let (chroma_row, chroma_step) = match geometry.mode {
        ChromaMode::Yuv420 => (y / 2, 2),
        ChromaMode::Yuv422 => (y, 2),
        ChromaMode::Yuv444 => (y, 1),
    };
    let chroma_width = geometry.chroma_width as usize;
    let cb = &planes[1][chroma_row * strides[1]..chroma_row * strides[1] + chroma_width];
    let cr = &planes[2][chroma_row * strides[2]..chroma_row * strides[2] + chroma_width];
    let alpha = if geometry.has_alpha {
        Some(&planes[3][y * strides[3]..y * strides[3] + width])
    } else {
        None
    };

    for (x, pixel) in out
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .take(width)
        .enumerate()
    {
        let chroma = x / chroma_step;
        let [red, green, blue] = yuv_to_rgb(luma[x], cb[chroma], cr[chroma], range);

        pixel[0] = red;
        pixel[1] = green;
        pixel[2] = blue;
        pixel[3] = alpha.map_or(255, |samples| samples[x]);
    }
}

/// The limited-range luma gain, `255/219 · 2^12`, rounded.
const LIMITED_Y: i32 = 19_077;

/// The limited-range R gain, `2(1 − Kr) · 255/224 · 2^12`, rounded.
const LIMITED_R: i32 = 29_372;

/// The limited-range G gain from Cb, `2·Kb(1 − Kb)/Kg · 255/224 · 2^12`, rounded.
const LIMITED_G_CB: i32 = 3_494;

/// The limited-range G gain from Cr, `2·Kr(1 − Kr)/Kg · 255/224 · 2^12`, rounded.
const LIMITED_G_CR: i32 = 8_731;

/// The limited-range B gain, `2(1 − Kb) · 255/224 · 2^12`, rounded.
const LIMITED_B: i32 = 34_610;

/// The full-range R gain, `2(1 − Kr) · 2^12`, rounded.
const FULL_R: i32 = 25_796;

/// The full-range G gain from Cb, `2·Kb(1 − Kb)/Kg · 2^12`, rounded.
const FULL_G_CB: i32 = 3_069;

/// The full-range G gain from Cr, `2·Kr(1 − Kr)/Kg · 2^12`, rounded.
const FULL_G_CR: i32 = 7_669;

/// The full-range B gain, `2(1 − Kb) · 2^12`, rounded.
const FULL_B: i32 = 30_402;

/// One Y′CbCr sample to RGB, in the fixed-point arithmetic the GPU kernel repeats.
///
/// The expression is the BT.709 inverse in `Q12`:
///
/// ```text
/// y0 = round(max(Y − 16, 0) · 255/219 · 2^4) // limited
/// y0 = Y · 2^4                               // full
/// R  = clamp((y0 + round(Cr · gR  / 2^10) + 8) >> 4, 0, 255)
/// G  = clamp((y0 − round(Cb · gGcb/ 2^10) − round(Cr · gGcr/ 2^10) + 8) >> 4, 0, 255)
/// B  = clamp((y0 + round(Cb · gB  / 2^10) + 8) >> 4, 0, 255)
/// ```
///
/// where each product is evaluated as `(component << 6) · gain >> 16`, the 16-bit
/// multiply-high form the matrix is written in. Every input is an 8-bit code, so no
/// intermediate can leave 32 bits.
#[inline]
fn yuv_to_rgb(y: u8, cb: u8, cr: u8, range: ColorRange) -> [u8; 3] {
    let (y0, red_gain, green_cb_gain, green_cr_gain, blue_gain) = match range {
        ColorRange::Limited => (
            multiply_high((i32::from(y) - 16).max(0) << 6, LIMITED_Y),
            LIMITED_R,
            LIMITED_G_CB,
            LIMITED_G_CR,
            LIMITED_B,
        ),
        ColorRange::Full => (i32::from(y) << 4, FULL_R, FULL_G_CB, FULL_G_CR, FULL_B),
    };

    let cb = i32::from(cb) - 128;
    let cr = i32::from(cr) - 128;

    let red = y0 + multiply_high(cr << 6, red_gain);
    let green = y0 - multiply_high(cb << 6, green_cb_gain) - multiply_high(cr << 6, green_cr_gain);
    let blue = y0 + multiply_high(cb << 6, blue_gain);

    [round_code(red), round_code(green), round_code(blue)]
}

/// `(a · b) >> 16`, the fixed-point multiply-high the matrix is built on.
#[inline]
fn multiply_high(a: i32, b: i32) -> i32 {
    (a * b) >> 16
}

/// Adds the `+ 8` rounding bias, shifts down the four fractional bits and clamps.
#[inline]
fn round_code(value: i32) -> u8 {
    ((value + 8) >> 4).clamp(0, 255) as u8
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Field, Layout, Plane, decode, encode};

    /// A deterministic picture with every plane filled from an LCG.
    fn textured_picture(width: u32, height: u32, layout: Layout) -> Picture {
        let dims = layout.plane_dims(width, height).expect("layout geometry");
        let mut noise = 0x9e37_79b9u32;
        let planes = std::array::from_fn(|index| {
            let (plane_width, plane_height) = dims[index];
            let mut data = vec![0u8; (plane_width * plane_height) as usize];

            for sample in &mut data {
                noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *sample = (noise >> 24) as u8;
            }

            Plane {
                width: plane_width,
                height: plane_height,
                stride: plane_width as usize,
                data,
            }
        });

        Picture {
            width,
            height,
            layout,
            planes,
        }
    }

    /// The floating-point BT.709 inverse, the definition the fixed-point matrix is
    /// checked against.
    fn reference(y: u8, cb: u8, cr: u8, range: ColorRange) -> [u8; 3] {
        let (y_scale, y_offset, c_scale) = match range {
            ColorRange::Limited => (219.0, 16.0, 224.0),
            ColorRange::Full => (255.0, 0.0, 255.0),
        };
        // Limited-range footroom below code 16 clamps to black, exactly as the fixed-point
        // kernel's `(Y − 16).max(0)` does; the fixed and float definitions must agree on
        // that choice for the comparison to mean anything.
        let luma = ((f64::from(y) - y_offset) / y_scale).max(0.0);
        let cb = (f64::from(cb) - 128.0) / c_scale;
        let cr = (f64::from(cr) - 128.0) / c_scale;
        let kr = 0.2126;
        let kb = 0.0722;
        let kg = 1.0 - kr - kb;

        let red = luma + 2.0 * (1.0 - kr) * cr;
        let blue = luma + 2.0 * (1.0 - kb) * cb;
        let green = luma - 2.0 * kb * (1.0 - kb) / kg * cb - 2.0 * kr * (1.0 - kr) / kg * cr;

        [red, green, blue].map(|value| (value * 255.0).round().clamp(0.0, 255.0) as u8)
    }

    #[test]
    fn the_fixed_point_kernel_is_within_one_code_of_the_float_matrix() {
        for range in [ColorRange::Limited, ColorRange::Full] {
            for y in (0..=255).step_by(3) {
                for cb in (0..=255).step_by(7) {
                    for cr in (0..=255).step_by(11) {
                        let actual = yuv_to_rgb(y, cb, cr, range);
                        let expected = reference(y, cb, cr, range);

                        for (component, (&got, &want)) in
                            actual.iter().zip(expected.iter()).enumerate()
                        {
                            assert!(
                                got.abs_diff(want) <= 1,
                                "{range:?} Y={y} Cb={cb} Cr={cr} component {component}: \
                                 fixed point {got}, float {want}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn neutral_grey_and_the_code_edges_are_sane() {
        // Limited-range 128 is the middle of 16..=235, and full-range 128 is the middle
        // of 0..=255.
        for range in [ColorRange::Limited, ColorRange::Full] {
            let [red, green, blue] = yuv_to_rgb(128, 128, 128, range);

            assert_eq!([red, green, blue], [red; 3], "neutral chroma is grey");
            assert!(red.abs_diff(128) <= 2, "mid grey stayed near the middle");
        }

        assert_eq!(yuv_to_rgb(16, 128, 128, ColorRange::Limited), [0, 0, 0]);
        assert_eq!(
            yuv_to_rgb(235, 128, 128, ColorRange::Limited),
            [255, 255, 255]
        );
        assert_eq!(yuv_to_rgb(0, 128, 128, ColorRange::Full), [0, 0, 0]);
        assert_eq!(yuv_to_rgb(255, 128, 128, ColorRange::Full), [255, 255, 255]);
    }

    #[test]
    fn every_layout_and_odd_size_converts_and_preserves_alpha() {
        let sizes = [(1u32, 1u32), (17, 9), (31, 17), (63, 47), (64, 48)];
        let layouts = [
            Layout::Shq0,
            Layout::Shq2,
            Layout::Shq4,
            Layout::Shq7,
            Layout::Shq9,
        ];

        for layout in layouts {
            for (width, height) in sizes {
                let picture = textured_picture(width, height, layout);

                for range in [ColorRange::Limited, ColorRange::Full] {
                    let rgba =
                        picture_to_rgba(&picture, range).expect("the synthetic picture is valid");

                    assert_eq!(rgba.len(), (width * height * 4) as usize);

                    if layout.has_alpha() {
                        for (index, pixel) in rgba.as_chunks::<4>().0.iter().enumerate() {
                            let y = index / width as usize;
                            let x = index % width as usize;
                            let alpha = picture.planes[3].data[y * picture.planes[3].stride + x];

                            assert_eq!(pixel[3], alpha, "{layout:?} at ({x}, {y})");
                        }
                    } else {
                        assert!(
                            rgba.as_chunks::<4>().0.iter().all(|pixel| pixel[3] == 255),
                            "{layout:?} without alpha writes 255"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn padded_planes_convert_by_their_reported_stride() {
        // `picture_from_rgba` pads every plane to whole macroblocks; the conversion reads
        // the visible samples at the reported stride and ignores the padding.
        let rgba = vec![42u8; 33 * 17 * 4];

        for layout in [
            Layout::Shq0,
            Layout::Shq2,
            Layout::Shq4,
            Layout::Shq7,
            Layout::Shq9,
        ] {
            let picture = crate::picture_from_rgba(33, 17, layout, &rgba).expect("padded planes");

            assert!(picture.planes[0].stride > picture.planes[0].width as usize);

            let converted =
                picture_to_rgba(&picture, ColorRange::Limited).expect("padded conversion");

            assert_eq!(converted.len(), 33 * 17 * 4);
            assert!(
                converted
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|pixel| pixel[0] == pixel[1] && pixel[1] == pixel[2]),
                "{layout:?} stays neutral"
            );
        }
    }

    #[test]
    fn a_flat_grey_picture_round_trips_through_the_codec_as_grey() {
        // picture_from_rgba then decode then picture_to_rgba must keep a flat grey flat.
        let rgba = vec![128u8; 32 * 24 * 4];
        let source = crate::picture_from_rgba(32, 24, Layout::Shq2, &rgba).expect("planes");
        let payload = encode(&source, 98).expect("encode");
        let decoded = decode(&payload, Layout::Shq2, 32, 24, Field::Progressive).expect("decode");
        let converted = picture_to_rgba(&decoded, ColorRange::Limited).expect("rgba");

        for pixel in converted.as_chunks::<4>().0 {
            assert!(
                pixel[0].abs_diff(pixel[1]) <= 1 && pixel[1].abs_diff(pixel[2]) <= 1,
                "a neutral source stays neutral: {pixel:?}"
            );
        }
    }

    #[test]
    fn rgba_into_writes_only_the_visible_prefix_and_rejects_short_buffers() {
        let picture = textured_picture(17, 9, Layout::Shq7);
        let mut buffer = vec![0xAAu8; 17 * 9 * 4 + 16];

        rgba_into(&picture, ColorRange::Limited, &mut buffer).expect("conversion");

        assert_eq!(
            &buffer[..17 * 9 * 4],
            picture_to_rgba(&picture, ColorRange::Limited).expect("rgba")
        );
        assert!(
            buffer[17 * 9 * 4..].iter().all(|&byte| byte == 0xAA),
            "bytes past the frame are untouched"
        );

        let mut short = vec![0u8; 17 * 9 * 4 - 1];
        assert!(matches!(
            rgba_into(&picture, ColorRange::Limited, &mut short),
            Err(Error::Invalid(_))
        ));
    }

    #[test]
    fn rejects_layouts_and_planes_it_cannot_convert() {
        let mut picture = textured_picture(16, 16, Layout::Shq2);

        picture.layout = Layout::H264;
        assert!(matches!(
            picture_to_rgba(&picture, ColorRange::Limited),
            Err(Error::Invalid(_))
        ));

        picture.layout = Layout::Shq2;
        picture.planes[1].data.truncate(8);
        assert!(matches!(
            picture_to_rgba(&picture, ColorRange::Limited),
            Err(Error::Invalid(_))
        ));
    }
}

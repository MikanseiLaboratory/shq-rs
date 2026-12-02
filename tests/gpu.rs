//! Byte-for-byte equality between the GPU colour path and the CPU kernel.
//!
//! Every test here compares whole RGBA buffers with `assert_eq!`, never a tolerance: the
//! GPU shader is integer-only for exactly this reason. The tests cover all five layouts
//! (4:2:0, 4:2:2, 4:2:2:4 and 4:4:4, with and without alpha), both colour ranges, and
//! odd and even sizes, because an odd width or height is where chroma upsampling and the
//! plane strides are easiest to get wrong.
//!
//! A host with no adapter skips the comparisons after printing the exact enumeration; set
//! `SHQ_REQUIRE_GPU=1` to turn that skip into a failure. The `#[ignore]`d
//! [`a_gpu_adapter_is_available`] test is the explicit check for a machine that is
//! supposed to have one.

#![cfg(feature = "wgpu")]

use shq::gpu::{self, ColorConverter, GpuColorConverter};
use shq::{ColorRange, Field, Layout, Picture, Plane, decode, encode, picture_to_rgba};

/// A deterministic picture with textured planes, including alpha when the layout has it.
fn textured_picture(width: u32, height: u32, layout: Layout) -> Picture {
    let dims = layout.plane_dims(width, height).expect("layout geometry");
    let mut noise = 0x9e37_79b9u32;
    let planes = std::array::from_fn(|index| {
        let (plane_width, plane_height) = dims[index];
        let mut data = vec![0u8; (plane_width * plane_height) as usize];

        for sample in &mut data {
            noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *sample = (noise >> 23) as u8;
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

/// The sizes every layout is checked at: tiny, odd, and even.
const SIZES: [(u32, u32); 7] = [
    (1, 1),
    (3, 2),
    (17, 9),
    (31, 17),
    (63, 47),
    (64, 48),
    (127, 65),
];

/// The five intra layouts.
const LAYOUTS: [Layout; 5] = [
    Layout::Shq0,
    Layout::Shq2,
    Layout::Shq4,
    Layout::Shq7,
    Layout::Shq9,
];

/// Serialises the GPU tests in this binary.
///
/// Cargo runs test functions on several threads by default. Creating one DX12 device per
/// test and polling them concurrently occasionally wedged a readback in the driver, while
/// the same tests one after another are reliable. The lock makes the default `cargo test`
/// behave like `--test-threads=1` for these tests without changing any other test.
static GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Takes the GPU test lock, ignoring poisoning (a failed test must not wedge the rest).
fn gpu_guard() -> std::sync::MutexGuard<'static, ()> {
    GPU_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Opens the GPU converter, or reports why it was skipped.
fn converter() -> Option<GpuColorConverter> {
    match GpuColorConverter::new() {
        Ok(converter) => {
            println!("gpu adapter: {}", converter.adapter());

            Some(converter)
        }
        Err(error) => {
            eprintln!("GPU colour path unavailable: {error}");
            eprintln!("adapter enumeration: {}", gpu::adapter_report());

            if std::env::var_os("SHQ_REQUIRE_GPU").is_some() {
                panic!("SHQ_REQUIRE_GPU is set but no adapter works");
            }

            None
        }
    }
}

/// Compares one picture in both ranges and returns how many bytes were checked.
fn compare(converter: &mut GpuColorConverter, picture: &Picture) {
    for range in [ColorRange::Limited, ColorRange::Full] {
        let expected = picture_to_rgba(picture, range).expect("CPU conversion");
        let actual = converter.convert(picture, range).expect("GPU conversion");

        assert_eq!(
            actual, expected,
            "GPU output differs from the CPU kernel for {:?} {}x{} {range:?}",
            picture.layout, picture.width, picture.height
        );
    }
}

#[test]
fn the_adapter_enumeration_is_reported() {
    let _guard = gpu_guard();
    let adapters = gpu::enumerate_adapters();

    if adapters.is_empty() {
        eprintln!("adapter enumeration: none");
    } else {
        for adapter in &adapters {
            println!("adapter: {adapter}");
        }
    }

    // This test only documents the host; the byte-equality tests do the work.
    println!("adapter report: {}", gpu::adapter_report());
}

#[test]
fn gpu_rgba_equals_cpu_for_every_layout_and_size() {
    let _guard = gpu_guard();
    let Some(mut converter) = converter() else {
        return;
    };

    for layout in LAYOUTS {
        for (width, height) in SIZES {
            compare(&mut converter, &textured_picture(width, height, layout));
        }
    }
}

#[test]
fn gpu_rgba_equals_cpu_for_a_full_hd_picture() {
    let _guard = gpu_guard();
    let Some(mut converter) = converter() else {
        return;
    };

    // One 1080p frame per sampling family, which is the size the crate is tuned for.
    for layout in [
        Layout::Shq0,
        Layout::Shq2,
        Layout::Shq4,
        Layout::Shq7,
        Layout::Shq9,
    ] {
        compare(&mut converter, &textured_picture(1920, 1080, layout));
    }
}

#[test]
fn gpu_rgba_equals_cpu_for_decoded_pictures() {
    let _guard = gpu_guard();
    let Some(mut converter) = converter() else {
        return;
    };

    for layout in LAYOUTS {
        for (width, height) in [(33u32, 17u32), (96, 54), (127, 65)] {
            let source = textured_picture(width, height, layout);
            let payload = encode(&source, 98).expect("encode");
            let decoded =
                decode(&payload, layout, width, height, Field::Progressive).expect("decode");

            compare(&mut converter, &decoded);
        }
    }
}

#[test]
fn gpu_rgba_equals_cpu_for_padded_planes() {
    let _guard = gpu_guard();
    let Some(mut converter) = converter() else {
        return;
    };

    // `picture_from_rgba` pads every plane to whole macroblocks and reports the visible
    // size, so the stride is larger than the width. The shader reads by the reported
    // stride, not by the width, and must match the CPU path that does the same.
    let mut rgba = Vec::with_capacity(127 * 65 * 4);

    for index in 0..127 * 65 {
        rgba.extend_from_slice(&[
            (index * 7) as u8,
            (index * 11 + 3) as u8,
            (index * 13 + 5) as u8,
            (index * 17) as u8,
        ]);
    }

    for layout in LAYOUTS {
        let picture = shq::picture_from_rgba(127, 65, layout, &rgba).expect("padded planes");

        assert!(
            picture.planes[0].stride > picture.planes[0].width as usize,
            "the source picture is padded"
        );
        compare(&mut converter, &picture);
    }
}

#[test]
fn repeated_frames_reuse_the_same_resources_and_stay_equal() {
    let _guard = gpu_guard();
    let Some(mut converter) = converter() else {
        return;
    };
    let small = textured_picture(63, 47, Layout::Shq7);
    let large = textured_picture(127, 65, Layout::Shq9);
    let expected_small = picture_to_rgba(&small, ColorRange::Limited).expect("CPU conversion");
    let expected_large = picture_to_rgba(&large, ColorRange::Limited).expect("CPU conversion");

    // Same size, several frames: the pipeline, buffers and staging buffer must be reused.
    for frame in 0..5 {
        let actual = converter
            .convert(&small, ColorRange::Limited)
            .expect("GPU conversion");

        assert_eq!(actual, expected_small, "reused frame {frame}");
    }

    // A larger frame grows the buffers; a smaller one afterwards reuses the grown set.
    let actual = converter
        .convert(&large, ColorRange::Limited)
        .expect("GPU conversion");
    assert_eq!(actual, expected_large, "grown frame");

    let actual = converter
        .convert(&small, ColorRange::Limited)
        .expect("GPU conversion");
    assert_eq!(actual, expected_small, "shrunk frame");

    // `convert_into` must write exactly the frame and leave the rest alone.
    let mut buffer = vec![0xAAu8; expected_small.len() + 12];
    converter
        .convert_into(&small, ColorRange::Limited, &mut buffer)
        .expect("GPU conversion into a buffer");
    assert_eq!(&buffer[..expected_small.len()], expected_small.as_slice());
    assert!(
        buffer[expected_small.len()..]
            .iter()
            .all(|&byte| byte == 0xAA)
    );
}

#[test]
fn the_convenience_converter_matches_the_cpu_kernel() {
    let _guard = gpu_guard();
    let mut converter = ColorConverter::new();
    let picture = textured_picture(33, 17, Layout::Shq7);
    let expected = picture_to_rgba(&picture, ColorRange::Full).expect("CPU conversion");
    let actual = converter
        .convert(&picture, ColorRange::Full)
        .expect("conversion");

    println!("colour backend: {}", converter.backend_name());
    assert_eq!(actual, expected);
}

/// The explicit check for a host that is supposed to have a working adapter.
#[test]
#[ignore = "requires a working wgpu adapter; run with `cargo test --all-features -- --ignored` on a GPU host"]
fn a_gpu_adapter_is_available() {
    let _guard = gpu_guard();
    match GpuColorConverter::new() {
        Ok(converter) => println!("gpu adapter: {}", converter.adapter()),
        Err(error) => panic!(
            "no wgpu adapter works: {error}; enumeration: {}",
            gpu::adapter_report()
        ),
    }
}

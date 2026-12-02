//! CPU versus GPU timings for the planes-to-RGBA colour path, one layout at a time.
//!
//! Every layout the CPU path supports is measured: SHQ0 (4:2:0), SHQ2 (4:2:2), SHQ4
//! (4:4:4), SHQ7 (4:2:2 with alpha) and SHQ9 (4:4:4 with alpha). Before any timing, the
//! GPU's bytes are compared with the CPU kernel's over both colour ranges; a difference is
//! printed as `MISMATCH` and makes the process exit non-zero, because a merely close GPU
//! path is not acceptable here.
//!
//! Usage:
//!
//! ```text
//! cargo run --release --example gpu_bench --features wgpu
//! cargo run --release --example gpu_bench --features wgpu -- 1920 1080 30
//! cargo run --release --example gpu_bench --features wgpu -- 1280 720 50
//! ```
//!
//! Method: the picture is generated once per layout, both paths write into the same reused
//! output buffer (`rgba_into` for the CPU, `GpuColorConverter::convert_into` for the GPU),
//! three warm-up calls precede `iters` samples, and the table reports the median. The GPU
//! sample includes the plane upload, the dispatch, the copy and the blocking readback —
//! everything a caller must do to get the bytes back. The adapter name is printed first so
//! a number is never detached from the device it came from.

use std::hint::black_box;
use std::time::Instant;

use shq::gpu::{self, GpuColorConverter};
use shq::{ColorRange, Layout, Picture, Plane, picture_to_rgba, rgba_into};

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

/// Median of the samples, in milliseconds.
fn median(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|left, right| left.total_cmp(right));

    let count = samples.len();

    if count == 0 {
        return 0.0;
    }

    if count % 2 == 1 {
        samples[count / 2]
    } else {
        (samples[count / 2 - 1] + samples[count / 2]) * 0.5
    }
}

/// Times `body` for `iters` samples after a warm-up.
fn timed(warmup: usize, iters: usize, mut body: impl FnMut()) -> Vec<f64> {
    for _ in 0..warmup {
        body();
    }

    let mut samples = Vec::with_capacity(iters);

    for _ in 0..iters {
        let start = Instant::now();

        body();
        samples.push(start.elapsed().as_secs_f64() * 1000.0);
    }

    samples
}

/// The five intra layouts, with the name the table prints.
const LAYOUTS: [(Layout, &str); 5] = [
    (Layout::Shq0, "SHQ0 4:2:0"),
    (Layout::Shq2, "SHQ2 4:2:2"),
    (Layout::Shq4, "SHQ4 4:4:4"),
    (Layout::Shq7, "SHQ7 4:2:2+4"),
    (Layout::Shq9, "SHQ9 4:4:4+4"),
];

fn main() {
    let mut args = std::env::args().skip(1);
    let width: u32 = args
        .next()
        .and_then(|value| value.parse().ok())
        .unwrap_or(1920);
    let height: u32 = args
        .next()
        .and_then(|value| value.parse().ok())
        .unwrap_or(1080);
    let iters: usize = args
        .next()
        .and_then(|value| value.parse().ok())
        .unwrap_or(30)
        .max(1);

    println!("shq gpu_bench: {width}x{height}, {iters} samples, medians");
    println!(
        "cpu kernel: {}",
        if shq::simd::avx2_available() {
            "avx2"
        } else {
            "scalar"
        }
    );

    let mut converter = match GpuColorConverter::new() {
        Ok(converter) => converter,
        Err(error) => {
            eprintln!("GPU colour path unavailable: {error}");
            eprintln!("adapter enumeration: {}", gpu::adapter_report());
            eprintln!("no GPU timings to report");

            return;
        }
    };

    println!("gpu adapter: {}", converter.adapter());
    println!();
    println!(
        "{:<14} {:>10} {:>10} {:>9} {:>8}",
        "layout", "cpu ms", "gpu ms", "cpu/gpu", "exact"
    );

    let warmup = (iters / 5).clamp(2, 8);
    let mut failures = 0usize;

    for (layout, name) in LAYOUTS {
        let picture = textured_picture(width, height, layout);
        let mut out = vec![0u8; (width as usize) * (height as usize) * 4];

        // Verify both ranges before timing anything.
        let mut exact = true;

        for range in [ColorRange::Limited, ColorRange::Full] {
            let expected = picture_to_rgba(&picture, range).expect("CPU conversion");
            let actual = converter.convert(&picture, range).expect("GPU conversion");

            if actual != expected {
                exact = false;
                failures += 1;
                eprintln!("MISMATCH: {name} {range:?} {width}x{height}");
            }
        }

        let cpu = median(timed(warmup, iters, || {
            rgba_into(
                black_box(&picture),
                ColorRange::Limited,
                black_box(&mut out),
            )
            .expect("CPU conversion");
        }));
        let gpu = median(timed(warmup, iters, || {
            converter
                .convert_into(
                    black_box(&picture),
                    ColorRange::Limited,
                    black_box(&mut out),
                )
                .expect("GPU conversion");
        }));

        println!(
            "{name:<14} {cpu:>10.3} {gpu:>10.3} {:>9.1}x {:>8}",
            cpu / gpu.max(1e-9),
            if exact { "yes" } else { "NO" }
        );
    }

    println!();

    if failures == 0 {
        println!("all layouts: GPU bytes identical to the CPU kernel over limited and full range");
    } else {
        eprintln!("{failures} layout/range combinations differed");

        std::process::exit(1);
    }
}

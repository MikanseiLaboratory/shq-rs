//! Report the live SIMD kernels and time the public CPU (and, with `wgpu`, GPU) work.
//!
//! Usage:
//!
//! ```text
//! cargo run --release --example simd_report
//! cargo run --release --example simd_report -- 1920 1080 30
//! cargo run --release --example simd_report --features wgpu
//! ```
//!
//! The kernel table comes from [`shq::simd::active_kernels`], so it reports what the
//! library actually dispatches on this CPU, not what the build was expected to have.
//! Timings are medians of `iters` samples after a warm-up of `iters / 5` (at least two)
//! calls; every sample is one complete public-API call.
//!
//! Workloads: the RGBA-to-plane conversion, encoding at Q70 and Q98, decoding at Q70 and
//! Q98, and the planes-to-RGBA CPU kernel. The deterministic gradient and the payload are
//! prepared before any timer starts. With the `wgpu` feature the example also opens the GPU
//! converter, verifies its bytes against the CPU kernel, and times both colour paths.

use std::hint::black_box;
use std::time::Instant;

use shq::{ColorRange, Field, Layout, decode, encode, picture_from_rgba, rgba_into};

#[cfg(feature = "wgpu")]
use shq::{Picture, picture_to_rgba};

/// A deterministic frame: a two-axis gradient with grain, as `benches/codec.rs` uses.
fn gradient(width: u32, height: u32) -> Vec<u8> {
    let mut rgba = Vec::with_capacity(width as usize * height as usize * 4);
    let mut noise = 0x2545_f491u32;

    for y in 0..height {
        for x in 0..width {
            noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);

            let grain = (noise >> 27) as u8;

            rgba.push((x * 255 / width) as u8 ^ grain);
            rgba.push((y * 255 / height) as u8 ^ grain);
            rgba.push((x + y) as u8);
            rgba.push(0xFF);
        }
    }

    rgba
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

/// Prints a median, its fps and a throughput in GiB/s against `bytes`.
fn report(label: &str, samples: Vec<f64>, bytes: usize) {
    let median = median(samples);
    let gib = bytes as f64 / (1024.0 * 1024.0 * 1024.0);

    println!(
        "{label:<38} median {median:>8.3} ms   {:>7.1} fps   {:>5.2} GiB/s",
        1000.0 / median.max(1e-9),
        gib / (median.max(1e-9) / 1000.0)
    );
}

/// Reports which kernels the library dispatches on this machine.
fn kernel_table() {
    let threads = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);

    println!(
        "arch={} threads={} avx2={}",
        std::env::consts::ARCH,
        threads,
        shq::simd::avx2_available()
    );
    println!();
    println!("{:<24} live path", "kernel");

    for status in shq::simd::active_kernels() {
        println!("{:<24} {}", status.name, status.path.as_str());
    }

    println!();
}

/// Times the CPU work at one size.
fn bench(width: u32, height: u32, iters: usize) {
    let rgba = gradient(width, height);
    let source = picture_from_rgba(width, height, Layout::Shq2, &rgba).expect("source planes");
    let q70 = encode(&source, 70).expect("Q70 payload");
    let q98 = encode(&source, 98).expect("Q98 payload");
    let frame_bytes = rgba.len();
    let warmup = (iters / 5).clamp(2, 8);

    report(
        "picture_from_rgba (RGBA -> planes)",
        timed(warmup, iters, || {
            let _ = picture_from_rgba(
                black_box(width),
                black_box(height),
                Layout::Shq2,
                black_box(&rgba),
            );
        }),
        frame_bytes,
    );
    report(
        "encode Q70",
        timed(warmup, iters, || {
            let _ = encode(black_box(&source), black_box(70));
        }),
        frame_bytes,
    );
    report(
        "encode Q98",
        timed(warmup, iters, || {
            let _ = encode(black_box(&source), black_box(98));
        }),
        frame_bytes,
    );
    report(
        "decode Q70",
        timed(warmup, iters, || {
            let _ = decode(
                black_box(&q70),
                Layout::Shq2,
                black_box(width),
                black_box(height),
                Field::Progressive,
            );
        }),
        frame_bytes,
    );
    report(
        "decode Q98",
        timed(warmup, iters, || {
            let _ = decode(
                black_box(&q98),
                Layout::Shq2,
                black_box(width),
                black_box(height),
                Field::Progressive,
            );
        }),
        frame_bytes,
    );

    // The colour path back to RGBA: reuse one output buffer, so this is the kernel and not
    // the allocator.
    let decoded = decode(&q98, Layout::Shq2, width, height, Field::Progressive).expect("decode");
    let mut out = vec![0u8; rgba.len()];

    report(
        "picture_to_rgba (planes -> RGBA, CPU)",
        timed(warmup, iters, || {
            rgba_into(
                black_box(&decoded),
                ColorRange::Limited,
                black_box(&mut out),
            )
            .expect("rgba_into");
        }),
        frame_bytes,
    );

    #[cfg(feature = "wgpu")]
    gpu_bench(width, height, iters, &decoded, &mut out);

    println!(
        "payload sizes: Q70 {} bytes, Q98 {} bytes",
        q70.len(),
        q98.len()
    );
}

/// Opens the GPU path, verifies it, and times it against the CPU kernel.
#[cfg(feature = "wgpu")]
fn gpu_bench(width: u32, height: u32, iters: usize, decoded: &Picture, out: &mut [u8]) {
    use shq::gpu::GpuColorConverter;

    let mut converter = match GpuColorConverter::new() {
        Ok(converter) => converter,
        Err(error) => {
            eprintln!("GPU colour path unavailable: {error}");
            eprintln!("adapter enumeration: {}", shq::gpu::adapter_report());

            return;
        }
    };
    let warmup = (iters / 5).clamp(2, 8);
    let gpu_out = converter
        .convert(decoded, ColorRange::Limited)
        .expect("GPU conversion");
    let cpu_out = picture_to_rgba(decoded, ColorRange::Limited).expect("CPU conversion");

    assert_eq!(gpu_out, cpu_out, "GPU and CPU colour paths disagree");

    println!();
    println!("gpu adapter: {}", converter.adapter());
    println!(
        "gpu==cpu: exact ({width}x{height}, {} bytes)",
        cpu_out.len()
    );
    report(
        "picture_to_rgba (planes -> RGBA, GPU)",
        timed(warmup, iters, || {
            converter
                .convert_into(black_box(decoded), ColorRange::Limited, black_box(out))
                .expect("GPU conversion");
        }),
        cpu_out.len(),
    );
    report(
        "picture_to_rgba (planes -> RGBA, CPU)",
        timed(warmup, iters, || {
            rgba_into(black_box(decoded), ColorRange::Limited, black_box(out))
                .expect("CPU conversion");
        }),
        cpu_out.len(),
    );
}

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

    println!("shq simd_report: {width}x{height}, {iters} samples, medians");
    kernel_table();
    bench(width, height, iters);
}

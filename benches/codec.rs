//! Baseline timings for the intra codec.
//!
//! Run with
//!
//! ```text
//! cargo bench --bench codec -- --warm-up-time 1 --measurement-time 1 --sample-size 10
//! ```
//!
//! Criterion requires at least ten samples; a smaller `--sample-size` is rejected by
//! criterion itself before any benchmark runs.
//!
//! The three groups are the send and receive halves of one picture, in the order the
//! session runs them:
//!
//! | Group | Session call | Direction |
//! |---|---|---|
//! | `codec/picture` | [`codec::picture_from_rgba`] | send: RGBA frame to 8-bit planes |
//! | `codec/encode` | [`codec::encode`] | send: planes to one SHQ payload |
//! | `codec/decode` | [`codec::decode`] | receive: one SHQ payload to planes |
//!
//! The source is the source crate's own encoder policy — SHQ2 at quality 98 for the full
//! stream and 70 for the reduced one (`session/encoder.rs`) — and the input is a
//! deterministic gradient with a little grain, not a flat colour: a flat picture is
//! all DC, skips and repeats, and would make the codec look far cheaper than it is
//! on camera content. The numbers are the scalar reference: every vector path added
//! later is compared against these, and a change that moves them in the wrong
//! direction is a regression.
//!
//! Throughput is the same denominator in every group — the bytes of one RGBA frame
//! at that size — so the three groups read on one scale: `codec/picture` and
//! `codec/encode` consume it, `codec/decode` produces the planes of the frame that
//! the receive path then turns into it.
//!
//! The `?` in the setup is deliberate: criterion's `criterion_main!` leaves no way
//! to report an error from a benchmark's setup, and a bench that silently measured
//! nothing would be worse than one that failed loudly.

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput};
use shq::Error;
use shq::{self as codec, Picture};
use shq::{Field, Layout};

/// The layout the session's own encoder writes (`session/encoder.rs`).
const LAYOUT: Layout = Layout::Shq2;

/// `(width, height, quality)`: the two qualities of the encoder policy at 1080p, and
/// the second size at the reduced quality.
const CASES: [(u32, u32, u8); 3] = [(1920, 1080, 70), (1920, 1080, 98), (1280, 720, 70)];

/// One picture prepared for both directions.
struct Case {
    /// `1920x1080_q98`, as the benchmark is named.
    label: String,

    /// Visible width in pixels.
    width: u32,

    /// Visible height in pixels.
    height: u32,

    /// The quality the payload was encoded at.
    quality: u8,

    /// The RGBA frame the source was handed.
    rgba: Vec<u8>,

    /// The planes `picture_from_rgba` made of it.
    picture: Picture,

    /// The payload `encode` made of the planes.
    payload: Vec<u8>,
}

/// A deterministic frame: a two-axis gradient with a little grain in both chroma
/// channels, so that the codec sees AC and the colour conversion sees non-neutral
/// chroma.
fn rgba_pattern(width: u32, height: u32) -> Vec<u8> {
    let pixels = width as usize * height as usize;
    let mut rgba = Vec::with_capacity(pixels * 4);
    let mut noise = 0x2545_f491u32;

    for y in 0..height {
        for x in 0..width {
            // A cheap LCG; its exact sequence does not matter, only that it is stable
            // and not constant.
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

/// Prepares every case once: the same planes and payload feed all three groups.
fn cases() -> Result<Vec<Case>, Error> {
    let mut prepared = Vec::with_capacity(CASES.len());

    for (width, height, quality) in CASES {
        let rgba = rgba_pattern(width, height);
        let picture = codec::picture_from_rgba(width, height, LAYOUT, &rgba)?;
        let payload = codec::encode(&picture, quality)?;

        prepared.push(Case {
            label: format!("{width}x{height}_q{quality}"),
            width,
            height,
            quality,
            rgba,
            picture,
            payload,
        });
    }

    Ok(prepared)
}

/// The colour conversion the source runs before every encode.
///
/// It does not depend on the quality, so it has one bench per size rather than per case.
fn pictures(criterion: &mut Criterion, cases: &[Case]) {
    let mut group = criterion.benchmark_group("codec/picture");
    let mut sizes: Vec<(u32, u32)> = Vec::new();

    for case in cases {
        if sizes.contains(&(case.width, case.height)) {
            continue;
        }

        sizes.push((case.width, case.height));

        group.throughput(Throughput::Bytes(case.rgba.len() as u64));
        group.bench_function(
            BenchmarkId::from_parameter(format!("{}x{}", case.width, case.height)),
            |bencher| {
                bencher.iter(|| {
                    codec::picture_from_rgba(
                        black_box(case.width),
                        black_box(case.height),
                        LAYOUT,
                        black_box(&case.rgba),
                    )
                });
            },
        );
    }

    group.finish();
}

/// Encoding one prepared picture.
fn encode(criterion: &mut Criterion, cases: &[Case]) {
    let mut group = criterion.benchmark_group("codec/encode");

    for case in cases {
        group.throughput(Throughput::Bytes(case.rgba.len() as u64));
        group.bench_function(BenchmarkId::from_parameter(&case.label), |bencher| {
            bencher.iter(|| codec::encode(black_box(&case.picture), black_box(case.quality)));
        });
    }

    group.finish();
}

/// Decoding one prepared payload, as the receiver does after reading a frame.
fn decode(criterion: &mut Criterion, cases: &[Case]) {
    let mut group = criterion.benchmark_group("codec/decode");

    for case in cases {
        group.throughput(Throughput::Bytes(case.rgba.len() as u64));
        group.bench_function(BenchmarkId::from_parameter(&case.label), |bencher| {
            bencher.iter(|| {
                codec::decode(
                    black_box(&case.payload),
                    LAYOUT,
                    black_box(case.width),
                    black_box(case.height),
                    Field::Progressive,
                )
            });
        });
    }

    group.finish();
}

fn main() -> Result<(), Error> {
    let cases = cases()?;
    let mut criterion = Criterion::default().configure_from_args();

    pictures(&mut criterion, &cases);
    encode(&mut criterion, &cases);
    decode(&mut criterion, &cases);

    criterion.final_summary();

    Ok(())
}

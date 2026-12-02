# shq-rs

[![CI](https://github.com/MikanseiLaboratory/shq-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/MikanseiLaboratory/shq-rs/actions/workflows/ci.yml)

Pure Rust SpeedHQ (SHQ0/2/4/7/9) intra codec.

## What it is

`shq` decodes and encodes the intra picture payloads whose wire tags are `SHQ0`, `SHQ2`,
`SHQ4`, `SHQ7` and `SHQ9`: an intra-only, 8 × 8 block-DCT codec with DC prediction,
run/level AC coding and four planes (Y, Cb, Cr and, for the keyed layouts, alpha).

A payload is a first byte carrying the quality, an eight-byte wrapper, one row chunk per
macroblock row, and four trailer bytes. The wrapper carries width, height and layout, but
a decoder is expected to be told the geometry and layout by its caller, so the API takes
them as arguments.

## Supported layouts

| FourCC | Chroma sampling | Alpha | Blocks per macroblock |
|--------|-----------------|-------|-----------------------|
| `SHQ0` | 4:2:0 | no | 6 |
| `SHQ2` | 4:2:2 | no | 8 |
| `SHQ4` | 4:4:4 | no | 12 |
| `SHQ7` | 4:2:2 | yes | 12 |
| `SHQ9` | 4:4:4 | yes | 16 |

All five layouts decode and encode to 8-bit planes. Pictures up to 8192 samples per side
and 8192 × 4320 samples in total are accepted.

## Independent implementation

This crate is an independent implementation of the SHQ intra picture format, written from
observed bitstreams and from the published format description. It contains no code from any
other implementation, and the format's code tables are the format's own assignments. See
[`NOTICE`](NOTICE). The crate is not affiliated with, or endorsed by, the format's authors.

## Usage

```rust
use shq::{Field, Layout, decode, encode, picture_from_rgba};

// A caller-supplied geometry and FourCC; the payload's wrapper copies are informational.
let source = picture_from_rgba(width, height, Layout::Shq2, &rgba)?;
let payload = encode(&source, 98)?;
let picture = decode(&payload, Layout::Shq2, width, height, Field::Progressive)?;

assert_eq!(picture.width, width);
```

`decode` returns a `Picture` of four `Plane`s in Y, Cb, Cr, A order; a layout without
alpha leaves the fourth plane empty. Rows are independent, so a picture large enough to
pay for it is decoded and encoded on several bands; the result is identical whichever
scheduler runs them.

`picture_to_rgba` is the colour path back from planes to packed RGBA. It is the CPU
kernel and the default. It supports the limited-range BT.709 matrix of the format
(§2.2) and a full-range matrix, upsamples chroma by sample replication, and copies alpha
straight through.

```rust
use shq::{ColorRange, picture_to_rgba};

let rgba = picture_to_rgba(&picture, ColorRange::Limited)?;
assert_eq!(rgba.len(), (picture.width * picture.height * 4) as usize);
```

## Feature flags

| Feature | What it adds |
|---|---|
| `rayon` (default) | The measured-faster band scheduler; without it the crate uses `std::thread::scope` per picture and depends on `thiserror` alone. |
| `wgpu` | `gpu::GpuColorConverter`, a WGSL compute kernel that evaluates the same integer colour matrix as `picture_to_rgba`, plus `gpu::ColorConverter` (GPU with a CPU fallback). Every result is checked byte for byte against the CPU kernel in `tests/gpu.rs`. |

```sh
cargo build                      # CPU, Rayon scheduler
cargo build --no-default-features # CPU, thiserror only, scoped scheduler
cargo build --features wgpu      # optional GPU colour path
```

The GPU path is optional and the CPU path remains the default. On the measuring host the
1080p GPU conversion is slower end to end than the 24-thread CPU conversion because it
includes the upload and the synchronous readback; see [`BENCHMARK.md`](BENCHMARK.md) for
the table and the exact-equality evidence.

## Tests and benchmarks

```sh
cargo test
cargo test --all-features       # the GPU equality tests, when an adapter exists
cargo bench --bench codec -- --warm-up-time 1 --measurement-time 1 --sample-size 10
cargo run --release --example simd_report -- 1920 1080 80
cargo run --release --example gpu_bench --features wgpu -- 1920 1080 80
```

Criterion requires at least ten samples, so `--sample-size` values below 10 are rejected by
criterion itself. `cargo bench` measures three groups on a deterministic gradient — the
RGBA-to-plane conversion (`codec/picture`), encoding (`codec/encode`) and decoding
(`codec/decode`) — at 1920 × 1080 for quality 70 and 98, and at 1280 × 720 for quality 70.
`examples/simd_report.rs` prints the live kernel table (AVX2 versus scalar, per entry
point) and times the public CPU work, including planes-to-RGBA;
`examples/gpu_bench.rs` times CPU versus GPU for every layout and checks their bytes.

### Measured performance

Median of 800 samples per cell on one Windows x86-64 machine (Intel Core Ultra 9 285HX,
Rust 1.99, release profile; default Rayon scheduler), interleaved with the pre-change
build. [`BENCHMARK.md`](BENCHMARK.md) has the method, the p10–p90 ranges, the
scope-versus-Rayon comparison, the GPU table and the equality evidence.

| Case | RGBA → planes | encode | decode | planes → RGBA |
|------|---------------|--------|--------|----------------|
| 1920 × 1080, Q70 | 1.22 ms | 1.18 ms | 1.41 ms | 0.37 ms |
| 1920 × 1080, Q98 | 1.22 ms | 4.50 ms | 3.16 ms | 0.37 ms |
| 1280 × 720, Q70 | 0.98 ms | 0.53 ms | 0.85 ms | 0.15 ms |

Against the previous commit's scoped-thread scheduler, 1080p improves by 39% for the
RGBA-to-plane conversion, 22% for Q70 encode, 10% for Q98 encode and 23%/9% for Q70/Q98
decode. The 720p gains are larger because the per-picture thread hand-off was a bigger
share of the call.

## Limitations

- The legacy bitstream variant (first payload byte 50–99) is not decoded:
  `decode_legacy` returns `Error::Unsupported`.
- Changed-region (`IDNR`) payloads are not decoded: `decode_regions` returns
  `Error::Unsupported`.
- Reconstruction is 8-bit only. The wrapper's high-precision flag is accepted and does not
  change the bitstream, but precision-mode output is not produced.

## Requirements

- Rust 1.97 (edition 2024).
- The default and `--no-default-features` builds have no native libraries and no FFI.
  SIMD kernels use `std::arch` with run-time AVX2 detection; every other target runs the
  scalar definitions.
- The optional `wgpu` feature adds `wgpu`, `bytemuck` and `pollster`, and therefore the
  platform graphics stack the `wgpu` backend uses (DX12, Vulkan, Metal or GL). It is not
  part of the default build.

## License

Licensed under either of

- Apache License, Version 2.0 ([`LICENSE-APACHE`](LICENSE-APACHE))
- MIT license ([`LICENSE-MIT`](LICENSE-MIT))

at your option, unless you explicitly state otherwise. See [`NOTICE`](NOTICE) for the
provenance statement.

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
pay for it is decoded and encoded on several scoped threads, and the result is identical
either way.

## Tests and benchmarks

```sh
cargo test
cargo bench --bench codec -- --warm-up-time 1 --measurement-time 1 --sample-size 10
```

Criterion requires at least ten samples, so `--sample-size` values below 10 are rejected by
criterion itself. `cargo bench` measures three groups on a deterministic gradient — the
RGBA-to-plane conversion (`codec/picture`), encoding (`codec/encode`) and decoding
(`codec/decode`) — at 1920 × 1080 for quality 70 and 98, and at 1280 × 720 for quality 70.

### Measured performance

Mean estimate of a short run on one Windows x86-64 machine (Rust 1.99, `cargo bench`
release profile, 1 s warm-up, 1 s measurement, 10 samples). These are indicative numbers
from a short run, not a rigorous comparison.

| Case | RGBA → planes | encode | decode |
|------|---------------|--------|--------|
| 1920 × 1080, Q70 | 1.78 ms | 1.56 ms | 1.18 ms |
| 1920 × 1080, Q98 | 1.78 ms | 4.50 ms | 3.06 ms |
| 1280 × 720, Q70 | 1.85 ms | 1.00 ms | 0.85 ms |

Throughput is reported against the RGBA frame, so the groups share one scale: 4.3 GiB/s
for the 1080p conversion, 5.0 GiB/s encoding and 6.5 GiB/s decoding at Q70, and 1.7 GiB/s
encoding and 2.5 GiB/s decoding at Q98.

## Limitations

- The legacy bitstream variant (first payload byte 50–99) is not decoded:
  `decode_legacy` returns `Error::Unsupported`.
- Changed-region (`IDNR`) payloads are not decoded: `decode_regions` returns
  `Error::Unsupported`.
- Reconstruction is 8-bit only. The wrapper's high-precision flag is accepted and does not
  change the bitstream, but precision-mode output is not produced.

## Requirements

- Rust 1.97 (edition 2024).
- No native libraries and no FFI. SIMD kernels use `std::arch` with run-time AVX2
  detection; every other target runs the scalar definitions.

## License

Licensed under either of

- Apache License, Version 2.0 ([`LICENSE-APACHE`](LICENSE-APACHE))
- MIT license ([`LICENSE-MIT`](LICENSE-MIT))

at your option, unless you explicitly state otherwise. See [`NOTICE`](NOTICE) for the
provenance statement.

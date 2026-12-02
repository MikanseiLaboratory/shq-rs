# Benchmark

Measured numbers for the CPU scheduler change, the new planes-to-RGBA colour path, and
the optional `wgpu` compute path. Every GPU number is paired with the byte-equality check
that produced it; see [Correctness](#correctness).

## Environment

| Item | Value |
|---|---|
| CPU | Intel Core Ultra 9 285HX, 8 performance + 16 efficiency cores, 24 logical processors |
| GPU | NVIDIA GeForce RTX 5060, driver 32.0.16.1714 (DX12) |
| OS | Windows 11 Pro 10.0.26200 |
| Rust | rustc 1.99.1 (2026-10-13) |
| Profile | `cargo run --release` (`opt-level = 3`, thin LTO, one codegen unit) |
| Baseline | commit `5b121a6` (`init/crate` before this work) |

This is a shared desktop host, not a dedicated benchmark machine, so the tables give the
median over all collected samples and the 10th–90th percentile range. A single process is
often bimodal (Windows parks cores between runs), which is why one run is not enough to
order two paths.

## Method

`examples/simd_report.rs` times complete public-API calls on a deterministic 1920×1080
gradient in SHQ2:

- `picture_from_rgba` — RGBA frame to the four planes (the sender's colour conversion);
- `encode` at Q70 and Q98;
- `decode` of the matching payload;
- `picture_to_rgba` — the new planes-to-RGBA CPU kernel, with one reused output buffer.

Each process does a warm-up of `iters / 5` calls (at least two), then records 80 samples
and prints the median. For 1080p the baseline, the current `std::thread::scope` build
(`--no-default-features`) and the current Rayon build (default features) were run
**interleaved** ten times each, so 800 samples per cell; the table value is the median of
all 800. The 720p table is three interleaved runs each, 240 samples per cell.

The GPU numbers come from `examples/gpu_bench.rs`: the same 1080p size, one layout at a
time, 80 samples per process after a warm-up, three processes. Its CPU column is the
current Rayon CPU kernel (`rgba_into`, 8-worker colour pool), and its GPU column includes
everything a caller must do to obtain the bytes: plane upload, dispatch, copy to the
readback buffer, and the blocking map. The two paths write into the same reused output
buffer, so neither timing includes the output allocation.

## CPU: before and after

1920×1080, SHQ2, milliseconds per call, median of 800 samples (p10–p90).

| Path | Before `5b121a6` | After (default: Rayon) | Change |
|---|---:|---:|---:|
| `picture_from_rgba` (RGBA → planes) | 1.999 (1.70–2.22) | **1.216 (1.18–1.69)** | −39% |
| `encode` Q70 | 1.525 (1.43–1.57) | **1.183 (1.14–1.22)** | −22% |
| `encode` Q98 | 4.996 (4.90–6.11) | **4.500 (4.34–4.64)** | −10% |
| `decode` Q70 | 1.824 (1.29–2.06) | **1.405 (1.12–1.67)** | −23% |
| `decode` Q98 | 3.450 (2.88–4.71) | **3.155 (2.74–3.25)** | −9% |
| `picture_to_rgba` (planes → RGBA) | — | **0.371 (0.34–0.50)** | new |

1280×720, SHQ2, median of 240 samples.

| Path | Before | After (Rayon) | Change |
|---|---:|---:|---:|
| `picture_from_rgba` | 1.311 | **0.979** | −25% |
| `encode` Q70 | 0.870 | **0.531** | −39% |
| `encode` Q98 | 2.359 | **1.605** | −32% |
| `decode` Q70 | 1.299 | **0.849** | −35% |
| `decode` Q98 | 2.104 | **1.438** | −32% |
| `picture_to_rgba` | — | **0.147** | new |

For the codec paths the 1080p gain is smaller than the 720p gain because the extra workers
are competing for the same frame bandwidth: at 720p the per-picture thread hand-off was a
larger fraction of the call than the rows it shared. The colour conversion scales the other
way because its 1080p frame has enough independent rows to keep the smaller colour pool
busy, while the 720p frame is shorter.

### Why Rayon

`decode_bands` and `encode_bands` now submit one Rayon task per band to one fixed
process-wide pool. The `std::thread::scope` scheduler remains compiled in (and is the
whole scheduler with `--no-default-features`); `SHQ_PARALLEL=scope` selects it in a Rayon
build, which is how the two columns below were measured from the same binary behaviour.

1920×1080, current code, 800 samples per cell.

| Path | Scope | Rayon | Speed-up |
|---|---:|---:|---:|
| `picture_from_rgba` | 1.999 (1.76–2.49) | **1.216 (1.18–1.69)** | 1.64× |
| `encode` Q70 | 1.511 (1.48–1.63) | **1.183 (1.14–1.22)** | 1.28× |
| `encode` Q98 | 4.878 (4.74–5.94) | **4.500 (4.34–4.64)** | 1.08× |
| `decode` Q70 | 1.898 (1.48–1.94) | **1.405 (1.12–1.67)** | 1.35× |
| `decode` Q98 | 3.536 (2.89–3.96) | **3.155 (2.74–3.25)** | 1.12× |

Two details matter:

- **The colour conversion uses a smaller pool.** `picture_from_rgba` is memory-bound.
  Sending its 16 bands to all 24 Rayon workers measured *slower* (2.05 ms) than eight
  workers (1.22 ms) on this host, because more workers only add cache pressure to the
  same eight megabytes of source. `parallel::color_pool` therefore builds an
  `available_parallelism().min(8)`-worker pool just for that conversion; the codec itself
  keeps the full-width pool. `SHQ_COLOR_THREADS=<n>` overrides it.
- **Encoder bit writes were merged.** At Q98 the writer used to append a code word and its
  payload field separately; it now appends `code.bits | field << code.length` in one
  reservoir update. That is the same bit sequence by construction (verified below) and is
  where part of the Q98 gain comes from. The writer also reserves the row's estimated
  output up front.

## Colour conversion: CPU versus GPU

`examples/gpu_bench.rs`, 1920×1080, 80 samples, median of three processes. "exact" means
`assert_eq!` over the whole RGBA buffer for both limited and full range before timing.

| Layout | CPU (Rayon, 24 cores) | GPU total (upload + dispatch + copy + map) | CPU / GPU | Exact |
|---|---:|---:|---:|---|
| SHQ0 4:2:0 | 1.374 ms | 1.718 ms | 0.80× | yes |
| SHQ2 4:2:2 | 1.374 ms | 1.757 ms | 0.78× | yes |
| SHQ4 4:4:4 | 1.442 ms | 1.902 ms | 0.76× | yes |
| SHQ7 4:2:2 + alpha | 1.292 ms | 1.947 ms | 0.66× | yes |
| SHQ9 4:4:4 + alpha | 1.460 ms | 2.078 ms | 0.70× | yes |

On this host the GPU path is **slower** than the CPU path at 1080p. That is the measured
result, not a failure to run: the CPU conversion is already spread over 24 cores, and the
GPU sample has to upload 3.1 MB, dispatch, copy 8.3 MB back and wait for a synchronous
map. The GPU path exists for hosts where the frame already lives on the device, where the
CPU cannot use 24 cores, or where the result can stay on the GPU; the same position
`vmx-rs` documents for its own wgpu table. It is not merely close to the CPU: it is
byte-identical over every layout, both ranges and odd sizes (`tests/gpu.rs`).

## Correctness

### GPU equals CPU, byte for byte

`tests/gpu.rs` runs the CPU kernel and `GpuColorConverter::convert` and compares the
buffers with `assert_eq!`:

- all five layouts: SHQ0 (4:2:0), SHQ2 (4:2:2), SHQ4 (4:4:4), SHQ7 (4:2:2 + alpha),
  SHQ9 (4:4:4 + alpha);
- both matrices: limited range and full range;
- sizes 1×1, 3×2, 17×9, 31×17, 63×47, 64×48, 127×65 — odd widths and heights included —
  plus one 1920×1080 frame per layout;
- pictures produced by the real `encode`/`decode` round trip as well as synthetic planes;
- planes padded to whole macroblocks (`picture_from_rgba` output), so the reported stride is
  larger than the visible width;
- repeated same-size frames, a grow-then-shrink sequence, and `convert_into` leaving the
  bytes past the frame untouched.

Adapter enumeration on the measuring host, exactly as the test printed it:

```text
NVIDIA GeForce RTX 5060 [Vulkan DiscreteGpu] driver=NVIDIA
NVIDIA GeForce RTX 5060 [Dx12 DiscreteGpu] driver=32.0.16.1714
NVIDIA GeForce RTX 5060 [Dx12 DiscreteGpu] driver=32.0.16.1714
Microsoft Basic Render Driver [Dx12 Cpu] driver=10.0.26100.9711
NVIDIA GeForce RTX 5060/PCIe/SSE2 [Gl Other]
```

`GpuColorConverter::new` selected `NVIDIA GeForce RTX 5060 [Dx12 DiscreteGpu]
driver=32.0.16.1714`.

The tests skip with the printed enumeration on a host without an adapter; set
`SHQ_REQUIRE_GPU=1` to make that a failure. `a_gpu_adapter_is_available` is `#[ignore]`d
for the explicit check:

```sh
cargo test --all-features -- --ignored
```

### The bitstream did not change

An FNV-1a digest of every payload was compared between baseline `5b121a6` and this
branch for 30 cases: five layouts × sizes 1920×1080, 127×65 and 33×17 × Q70 and Q98. All
30 lengths and digests are identical. The encoder's merged bit writes and reserved buffer
are therefore byte-for-byte the same syntax; the existing decode-side tests and the
captured fixture continue to pass.

## Reproducing

```sh
# CPU kernels and timings (default features = Rayon)
cargo run --release --example simd_report -- 1920 1080 80

# Same binary, forced back to the scoped scheduler
SHQ_PARALLEL=scope cargo run --release --example simd_report --features rayon -- 1920 1080 80

# Minimal CPU-only build: thiserror only, scoped scheduler
cargo run --release --example simd_report --no-default-features -- 1920 1080 80

# GPU colour path: CPU vs GPU per layout, with the equality check
cargo run --release --example gpu_bench --features wgpu -- 1920 1080 80
```

`SHQ_THREADS=<n>` fixes the codec's Rayon pool (default `available_parallelism`);
`SHQ_COLOR_THREADS=<n>` fixes the colour pool (default `min(available_parallelism, 8)`).
Set either before the first call in the process.

## Checks

```text
cargo test --all-features                    ok: 93 lib + 7 GPU + 1 roundtrip + 1 fixture
cargo test --all-features -- --ignored       ok: 1 (a_gpu_adapter_is_available)
cargo build --no-default-features            ok
cargo test --no-default-features             ok: 93 lib + 1 roundtrip + 1 fixture
cargo clippy --all-targets --all-features -- -D warnings   clean
cargo clippy --all-targets --no-default-features -- -D warnings   clean
cargo fmt --check                            clean
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features      clean
```

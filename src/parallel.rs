//! Process-wide CPU parallelism.
//!
//! With the `rayon` feature, band work is normally handed to one fixed Rayon pool instead
//! of one `std::thread::scope` per picture. A 1080p picture is decoded or encoded in a dozen
//! or so bands, so the scope version pays the thread spawn and teardown cost on every
//! frame; the pool pays it once. [`BENCHMARK.md`](../BENCHMARK.md) has the measured
//! comparison.
//!
//! Two environment variables make the comparison repeatable from one binary:
//!
//! - `SHQ_PARALLEL=scope` selects the `std::thread::scope` scheduler even when the `rayon`
//!   feature is compiled in (anything else, or no value, uses Rayon).
//! - `SHQ_THREADS=<n>` fixes the Rayon pool size instead of `available_parallelism`.
//!
//! The pool is Rayon's global one, so the rest of the process shares it. A codec that owned
//! a private pool would leave its workers idle between pictures, and the work inside one
//! picture is already one Rayon task per band.

#[cfg(feature = "rayon")]
use std::sync::OnceLock;

/// Initialises the global Rayon pool with one worker per logical CPU, once.
///
/// `build_global` fails when Rayon has already been initialised by another crate in the
/// process; that is not an error here, because the pool that exists is still the fixed
/// pool this module wants. A failure therefore leaves the existing pool in place.
#[cfg(feature = "rayon")]
pub(crate) fn init() {
    static INIT: OnceLock<()> = OnceLock::new();

    INIT.get_or_init(|| {
        let threads = std::env::var("SHQ_THREADS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|&count| count > 0)
            .unwrap_or_else(|| {
                std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get)
            });

        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|index| format!("shq-{index}"))
            .build_global();
    });
}

/// The smaller pool the RGBA-to-plane conversion uses.
///
/// The conversion is memory-bound and measured slower on the full-width pool: at 1080p,
/// eight workers beat 24 by about a third on this host, because more workers only add
/// cache pressure to the same eight megabytes of source. The pool is capped at eight and
/// at the machine's width; `SHQ_COLOR_THREADS=<n>` overrides it.
#[cfg(feature = "rayon")]
pub(crate) fn color_pool() -> Option<&'static rayon::ThreadPool> {
    use rayon::ThreadPoolBuilder;
    use std::sync::OnceLock;

    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();

    POOL.get_or_init(|| {
        let available = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        let threads = std::env::var("SHQ_COLOR_THREADS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|&count| count > 0)
            .unwrap_or_else(|| available.min(8));

        ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|index| format!("shq-color-{index}"))
            .build()
            .ok()
    })
    .as_ref()
}

/// Whether this run should schedule bands on Rayon instead of `std::thread::scope`.
///
/// Without the feature this is always `false`, so the scope scheduler is the CPU-only
/// default. With the feature, `SHQ_PARALLEL=scope` forces the scope scheduler for a
/// side-by-side measurement in the same binary.
pub(crate) fn use_rayon() -> bool {
    #[cfg(not(feature = "rayon"))]
    {
        false
    }

    #[cfg(feature = "rayon")]
    {
        static CHOICE: OnceLock<bool> = OnceLock::new();

        *CHOICE.get_or_init(|| !matches!(std::env::var("SHQ_PARALLEL").as_deref(), Ok("scope"),))
    }
}

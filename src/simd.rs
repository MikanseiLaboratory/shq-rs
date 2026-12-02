//! Run-time detection of the vector kernels this crate can use.
//!
//! Only AVX2 is dispatched on: the inverse DCT of [`crate::block`] and the forward
//! transforms and colour conversions of [`crate::encode`] each have an AVX2 kernel.
//! Every other target, and every CPU that does not report AVX2, runs the scalar
//! definition instead.

/// Whether this CPU reports AVX2.
///
/// The probe runs once per process. The function, like the kernels that call it, only
/// exists on x86-64; every other target takes the scalar path unconditionally.
#[cfg(target_arch = "x86_64")]
pub(crate) fn avx2_available() -> bool {
    use std::sync::OnceLock;

    static AVX2: OnceLock<bool> = OnceLock::new();

    *AVX2.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

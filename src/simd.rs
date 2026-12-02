//! Run-time detection of the vector kernels this crate can use, and a report of which
//! kernel each entry point resolves to on this CPU.
//!
//! Only AVX2 is dispatched on: the inverse DCT of the block module, the forward
//! transform and quantisation of the encoder, the RGBA-to-plane conversions of
//! [`crate::picture_from_rgba`], and (when it has one) the planes-to-RGBA conversion of
//! [`crate::picture_to_rgba`] each have an AVX2 kernel. Every other target, and every CPU
//! that does not report AVX2, runs the scalar definition instead.
//!
//! [`active_kernels`] is the honest answer to "what is live on this machine": it probes
//! the CPU once, exactly as the kernels do, and reports each entry point's path.
//! `examples/simd_report.rs` prints the table and times the public work.

#[cfg(target_arch = "x86_64")]
use std::sync::OnceLock;

/// The implementation of one kernel entry point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelPath {
    /// The scalar definition, which every target builds.
    Scalar,
    /// The AVX2 kernel, selected at run time when the CPU reports AVX2.
    Avx2,
}

impl KernelPath {
    /// The path's name, as `examples/simd_report.rs` prints it.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Avx2 => "avx2",
        }
    }
}

/// One kernel entry point and the implementation this process will run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelStatus {
    /// The function or group of functions, named as the source names it.
    pub name: &'static str,

    /// The implementation selected at run time.
    pub path: KernelPath,
}

/// Whether this CPU reports AVX2.
///
/// The probe runs once per process. The function, like the kernels that call it, only
/// exists on x86-64; every other target takes the scalar path unconditionally and this
/// returns `false`.
#[cfg(target_arch = "x86_64")]
pub fn avx2_available() -> bool {
    static AVX2: OnceLock<bool> = OnceLock::new();

    *AVX2.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

/// Whether this CPU reports AVX2; always `false` off x86-64.
#[cfg(not(target_arch = "x86_64"))]
pub const fn avx2_available() -> bool {
    false
}

/// Reports every kernel entry point and the path this process will take for it.
///
/// On x86-64 with AVX2 the transforms, the quantiser and the three RGBA-to-plane
/// conversions report [`KernelPath::Avx2`]; the planes-to-RGBA conversion is scalar until
/// it grows a vector kernel. On every other CPU or target all six report
/// [`KernelPath::Scalar`].
pub fn active_kernels() -> [KernelStatus; 6] {
    let path = if avx2_available() {
        KernelPath::Avx2
    } else {
        KernelPath::Scalar
    };

    [
        KernelStatus {
            name: "inverse_dct",
            path,
        },
        KernelStatus {
            name: "quantise",
            path,
        },
        KernelStatus {
            name: "luma_from_rgba",
            path,
        },
        KernelStatus {
            name: "alpha_from_rgba",
            path,
        },
        KernelStatus {
            name: "chroma_from_rgba",
            path,
        },
        KernelStatus {
            name: "rgba_from_planes",
            path: KernelPath::Scalar,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_report_names_every_kernel() {
        let kernels = active_kernels();

        for status in kernels {
            assert!(!status.name.is_empty());

            if !avx2_available() {
                assert_eq!(status.path, KernelPath::Scalar);
            }
        }

        // The planes-to-RGBA conversion is scalar in this build, whatever the CPU.
        assert_eq!(kernels[5].path, KernelPath::Scalar);
    }
}

//! Compute kernels. The path is fixed at compile time by `target_feature`: AVX-512 (`avx512bw`),
//! else AVX2, else scalar. Every path wraps on overflow exactly as the scalar code does, so all of
//! them produce bit-identical results.

// With a SIMD path compiled in, the scalar kernels remain as the reference that tests compare to.
#[cfg_attr(all(target_arch = "x86_64", target_feature = "avx2"), allow(dead_code))]
pub(crate) mod scalar;

// In AVX-512 builds the AVX2 kernels are compiled for tests only.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[cfg_attr(target_feature = "avx512bw", allow(dead_code))]
pub(crate) mod avx2;
#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
pub(crate) mod avx512;

#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
pub(crate) use avx512::{apply, screlu_dot};

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    not(target_feature = "avx512bw")
))]
pub(crate) use avx2::{apply, screlu_dot};

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
pub(crate) use scalar::{apply, screlu_dot};

/// The name of the compiled path, for diagnostics.
#[must_use]
pub(crate) const fn path() -> &'static str {
    if cfg!(all(target_arch = "x86_64", target_feature = "avx512bw")) {
        "avx512"
    } else if cfg!(all(target_arch = "x86_64", target_feature = "avx2")) {
        "avx2"
    } else {
        "scalar"
    }
}

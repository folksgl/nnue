//! AVX2 kernels (x86-64-v3).

use core::arch::x86_64::*;

use crate::{HIDDEN, QA};

const LANES: usize = 16;
const _: () = assert!(HIDDEN.is_multiple_of(LANES));

/// See [`super::scalar::apply`].
#[inline]
pub(crate) fn apply<'r>(
    dst: &mut [i16; HIDDEN],
    src: &[i16; HIDDEN],
    add: impl AsRef<[&'r [i16; HIDDEN]]>,
    sub: impl AsRef<[&'r [i16; HIDDEN]]>,
) {
    let (add, sub) = (add.as_ref(), sub.as_ref());
    for i in (0..HIDDEN).step_by(LANES) {
        // SAFETY: AVX2 is enabled at compile time (this module is cfg-gated on it), and
        // `i + LANES <= HIDDEN`, so every 32-byte load and store stays inside its array.
        unsafe {
            let mut v = _mm256_loadu_si256(src.as_ptr().add(i).cast());
            for a in add {
                v = _mm256_add_epi16(v, _mm256_loadu_si256(a.as_ptr().add(i).cast()));
            }
            for s in sub {
                v = _mm256_sub_epi16(v, _mm256_loadu_si256(s.as_ptr().add(i).cast()));
            }
            _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast(), v);
        }
    }
}

/// See [`super::scalar::screlu_dot`].
#[inline]
pub(crate) fn screlu_dot(acc: &[i16; HIDDEN], weights: &[i16; HIDDEN]) -> i32 {
    // SAFETY: as in `apply`; loads cover `i..i + LANES` with `i + LANES <= HIDDEN`.
    unsafe {
        let zero = _mm256_setzero_si256();
        let qa = _mm256_set1_epi16(QA as i16);
        let mut sum = _mm256_setzero_si256();
        for i in (0..HIDDEN).step_by(LANES) {
            let v = _mm256_loadu_si256(acc.as_ptr().add(i).cast());
            let w = _mm256_loadu_si256(weights.as_ptr().add(i).cast());
            let c = _mm256_min_epi16(_mm256_max_epi16(v, zero), qa);
            let cw = _mm256_mullo_epi16(c, w);
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(c, cw));
        }
        let s = _mm_add_epi32(
            _mm256_castsi256_si128(sum),
            _mm256_extracti128_si256::<1>(sum),
        );
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b01_00_11_10>(s));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b10_11_00_01>(s));
        _mm_cvtsi128_si32(s)
    }
}

//! Portable kernels. They define the exact semantics the SIMD paths must reproduce.

use crate::{HIDDEN, QA};

/// `dst = src + Σ add - Σ sub`, lane by lane, wrapping in i16.
///
/// The rows come as a slice, or as an array when their count is fixed at compile time: then
/// every path's inner loops unroll and each row's pointer stays in a register.
#[inline]
pub(crate) fn apply<'r>(
    dst: &mut [i16; HIDDEN],
    src: &[i16; HIDDEN],
    add: impl AsRef<[&'r [i16; HIDDEN]]>,
    sub: impl AsRef<[&'r [i16; HIDDEN]]>,
) {
    let (add, sub) = (add.as_ref(), sub.as_ref());
    for i in 0..HIDDEN {
        let mut v = src[i];
        for a in add {
            v = v.wrapping_add(a[i]);
        }
        for s in sub {
            v = v.wrapping_sub(s[i]);
        }
        dst[i] = v;
    }
}

/// `Σ c · (c·w)` with `c = clamp(acc, 0, QA)`. The inner product `c·w` wraps in i16 and the
/// outer sum wraps in i32, mirroring `mullo_epi16` followed by `madd_epi16`.
#[inline]
pub(crate) fn screlu_dot(acc: &[i16; HIDDEN], weights: &[i16; HIDDEN]) -> i32 {
    let mut sum = 0i32;
    for (&v, &w) in acc.iter().zip(weights) {
        let c = v.clamp(0, QA as i16);
        let cw = c.wrapping_mul(w);
        sum = sum.wrapping_add(i32::from(c) * i32::from(cw));
    }
    sum
}

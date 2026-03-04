//! SIMD-optimized color difference using archmage.
//!
//! Replaces the platform-specific `#[cfg]` blocks in pal.rs with archmage
//! token-based dispatch. No `unsafe` in this module.

use crate::pal::f_pixel;
use archmage::{ScalarToken, arcane, incant};

// These imports are used on their respective architectures only.
#[cfg(target_arch = "x86_64")]
use archmage::Sse2Token;
#[cfg(target_arch = "aarch64")]
use archmage::NeonToken;
#[cfg(target_arch = "wasm32")]
use archmage::Wasm128Token;

/// Dispatch to the best available SIMD implementation.
#[inline(always)]
pub fn diff(a: &f_pixel, b: &f_pixel) -> f32 {
    incant!(diff_impl(a, b), [v1, neon, wasm128])
}

// ── x86_64: SSE (baseline, always available) ──────────────────────────

#[arcane]
fn diff_impl_v1(_token: Sse2Token, a: &f_pixel, b: &f_pixel) -> f32 {
    use core::arch::x86_64::*;

    let a_data = [a.0.a, a.0.r, a.0.g, a.0.b];
    let b_data = [b.0.a, b.0.r, b.0.g, b.0.b];

    let px = safe_unaligned_simd::x86_64::_mm_loadu_ps(&a_data);
    let py = safe_unaligned_simd::x86_64::_mm_loadu_ps(&b_data);

    // y.a - x.a, then broadcast lane 0 to all four
    let mut alphas = _mm_sub_ss(py, px);
    alphas = _mm_shuffle_ps::<0>(alphas, alphas);

    let mut onblack = _mm_sub_ps(px, py);
    let mut onwhite = _mm_add_ps(onblack, alphas);

    onblack = _mm_mul_ps(onblack, onblack);
    onwhite = _mm_mul_ps(onwhite, onwhite);
    let max = _mm_max_ps(onwhite, onblack);

    let mut tmp = [0.0f32; 4];
    safe_unaligned_simd::x86_64::_mm_storeu_ps(&mut tmp, max);

    tmp[1] + tmp[2] + tmp[3]
}

// ── aarch64: NEON (baseline, always available) ────────────────────────

#[arcane]
fn diff_impl_neon(_token: NeonToken, a: &f_pixel, b: &f_pixel) -> f32 {
    use core::arch::aarch64::*;

    let a_data = [a.0.a, a.0.r, a.0.g, a.0.b];
    let b_data = [b.0.a, b.0.r, b.0.g, b.0.b];

    let px = safe_unaligned_simd::aarch64::vld1q_f32(&a_data);
    let py = safe_unaligned_simd::aarch64::vld1q_f32(&b_data);

    // y.a - x.a, then broadcast lane 0 to all four
    let mut alphas = vsubq_f32(py, px);
    alphas = vdupq_laneq_f32(alphas, 0);

    let mut onblack = vsubq_f32(px, py);
    let mut onwhite = vaddq_f32(onblack, alphas);

    onblack = vmulq_f32(onblack, onblack);
    onwhite = vmulq_f32(onwhite, onwhite);

    let max = vmaxq_f32(onwhite, onblack);

    let mut max_r = [0.0f32; 4];
    safe_unaligned_simd::aarch64::vst1q_f32(&mut max_r, max);

    let mut max_gb = [0.0f32; 4];
    safe_unaligned_simd::aarch64::vst1q_f32(&mut max_gb, vpaddq_f32(max, max));

    max_r[1] + max_gb[1]
}

// ── wasm32: SIMD128 ──────────────────────────────────────────────────

#[arcane]
fn diff_impl_wasm128(_token: Wasm128Token, a: &f_pixel, b: &f_pixel) -> f32 {
    use core::arch::wasm32::*;

    let px = f32x4(a.0.a, a.0.r, a.0.g, a.0.b);
    let py = f32x4(b.0.a, b.0.r, b.0.g, b.0.b);

    // y.a - x.a, then broadcast lane 0 to all four
    let alpha_diff = f32x4_sub(py, px);
    let alphas = f32x4_splat(f32x4_extract_lane::<0>(alpha_diff));

    let mut onblack = f32x4_sub(px, py);
    let mut onwhite = f32x4_add(onblack, alphas);

    onblack = f32x4_mul(onblack, onblack);
    onwhite = f32x4_mul(onwhite, onwhite);
    let max = f32x4_max(onwhite, onblack);

    f32x4_extract_lane::<1>(max)
        + f32x4_extract_lane::<2>(max)
        + f32x4_extract_lane::<3>(max)
}

// ── Scalar fallback ──────────────────────────────────────────────────

fn diff_impl_scalar(_token: ScalarToken, a: &f_pixel, b: &f_pixel) -> f32 {
    let alphas = b.0.a - a.0.a;
    let black_r = a.0.r - b.0.r;
    let black_g = a.0.g - b.0.g;
    let black_b = a.0.b - b.0.b;
    let white_r = black_r + alphas;
    let white_g = black_g + alphas;
    let white_b = black_b + alphas;

    (black_r * black_r).max(white_r * white_r)
        + (black_g * black_g).max(white_g * white_g)
        + (black_b * black_b).max(white_b * white_b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pal::ARGBF;

    fn make_pixel(a: f32, r: f32, g: f32, b: f32) -> f_pixel {
        f_pixel(ARGBF { a, r, g, b })
    }

    #[test]
    fn diff_matches_scalar() {
        let cases = [
            (make_pixel(0.5, 0.2, 0.3, 0.4), make_pixel(0.6, 0.3, 0.4, 0.5)),
            (make_pixel(0.0, 0.0, 0.0, 0.0), make_pixel(1.0, 1.0, 1.0, 1.0)),
            (make_pixel(1.0, 0.5, 0.5, 0.5), make_pixel(0.5, 0.5, 0.5, 0.5)),
        ];

        for (a, b) in &cases {
            let scalar = diff_impl_scalar(ScalarToken, a, b);
            let dispatched = diff(a, b);
            assert!(
                (scalar - dispatched).abs() < 1e-5,
                "Mismatch: scalar={scalar}, dispatched={dispatched}"
            );
        }
    }
}

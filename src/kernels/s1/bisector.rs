use super::layout::{Lane16, Lane8};
use crate::kernels::phase::U16_HALF_TURN;

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline(always)]
pub(super) unsafe fn transpose_8x8_u16(
    rows: [std::arch::aarch64::uint16x8_t; 8],
) -> [std::arch::aarch64::uint16x8_t; 8] {
    use std::arch::aarch64::*;
    let t0 = vtrn1q_u16(rows[0], rows[1]);
    let t1 = vtrn2q_u16(rows[0], rows[1]);
    let t2 = vtrn1q_u16(rows[2], rows[3]);
    let t3 = vtrn2q_u16(rows[2], rows[3]);
    let t4 = vtrn1q_u16(rows[4], rows[5]);
    let t5 = vtrn2q_u16(rows[4], rows[5]);
    let t6 = vtrn1q_u16(rows[6], rows[7]);
    let t7 = vtrn2q_u16(rows[6], rows[7]);

    let u0 = vreinterpretq_u64_u32(vtrn1q_u32(
        vreinterpretq_u32_u16(t0),
        vreinterpretq_u32_u16(t2),
    ));
    let u2 = vreinterpretq_u64_u32(vtrn2q_u32(
        vreinterpretq_u32_u16(t0),
        vreinterpretq_u32_u16(t2),
    ));
    let u1 = vreinterpretq_u64_u32(vtrn1q_u32(
        vreinterpretq_u32_u16(t1),
        vreinterpretq_u32_u16(t3),
    ));
    let u3 = vreinterpretq_u64_u32(vtrn2q_u32(
        vreinterpretq_u32_u16(t1),
        vreinterpretq_u32_u16(t3),
    ));
    let u4 = vreinterpretq_u64_u32(vtrn1q_u32(
        vreinterpretq_u32_u16(t4),
        vreinterpretq_u32_u16(t6),
    ));
    let u6 = vreinterpretq_u64_u32(vtrn2q_u32(
        vreinterpretq_u32_u16(t4),
        vreinterpretq_u32_u16(t6),
    ));
    let u5 = vreinterpretq_u64_u32(vtrn1q_u32(
        vreinterpretq_u32_u16(t5),
        vreinterpretq_u32_u16(t7),
    ));
    let u7 = vreinterpretq_u64_u32(vtrn2q_u32(
        vreinterpretq_u32_u16(t5),
        vreinterpretq_u32_u16(t7),
    ));

    [
        vreinterpretq_u16_u64(vtrn1q_u64(u0, u4)),
        vreinterpretq_u16_u64(vtrn1q_u64(u1, u5)),
        vreinterpretq_u16_u64(vtrn1q_u64(u2, u6)),
        vreinterpretq_u16_u64(vtrn1q_u64(u3, u7)),
        vreinterpretq_u16_u64(vtrn2q_u64(u0, u4)),
        vreinterpretq_u16_u64(vtrn2q_u64(u1, u5)),
        vreinterpretq_u16_u64(vtrn2q_u64(u2, u6)),
        vreinterpretq_u16_u64(vtrn2q_u64(u3, u7)),
    ]
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(super) fn bisector64_best_w8_neon(phases: &[Lane8], edges: &[(u32, u32, i32)]) -> ([i64; 8], [u16; 8]) {
    use std::arch::aarch64::*;
    const EDGE_CHUNK: usize = 1 << 20;
    let mut cut0_total = [0i64; 8];
    let mut diff_total = [[0i64; 64]; 8];

    for chunk in edges.chunks(EDGE_CHUNK) {
        let mut diff_chunk = [[0i32; 64]; 8];
        let mut cut0_chunk = [0i32; 8];
        debug_assert!(chunk
            .iter()
            .all(|&(u, v, _)| (u as usize) < phases.len() && (v as usize) < phases.len()));
        unsafe {
            let v_3f = vdupq_n_u16(0x003F);
            let mut cut0_lo = vdupq_n_s32(0);
            let mut cut0_hi = vdupq_n_s32(0);

            for &(u, v, w) in chunk {
                let pu = vld1q_u16(phases[u as usize].0.as_ptr());
                let pv = vld1q_u16(phases[v as usize].0.as_ptr());

                let xor = veorq_u16(pu, pv);
                let s = vshrq_n_s16(vreinterpretq_s16_u16(xor), 15);
                let w_vec = vdupq_n_s16(w as i16);
                let w_cut0 = vandq_s16(w_vec, s);
                cut0_lo = vaddw_s16(cut0_lo, vget_low_s16(w_cut0));
                cut0_hi = vaddw_high_s16(cut0_hi, w_cut0);

                let delta = vsubq_s16(veorq_s16(w_vec, s), s);

                let bu = vandq_u16(vshrq_n_u16(pu, 9), v_3f);
                let bv = vandq_u16(vshrq_n_u16(pv, 9), v_3f);
                let lo = vmovn_u16(vminq_u16(bu, bv));
                let hi = vmovn_u16(vmaxq_u16(bu, bv));

                let lo_u64 = vget_lane_u64(vreinterpret_u64_u8(lo), 0);
                let hi_u64 = vget_lane_u64(vreinterpret_u64_u8(hi), 0);
                let d0123 = vgetq_lane_u64(vreinterpretq_u64_s16(delta), 0);
                let d4567 = vgetq_lane_u64(vreinterpretq_u64_s16(delta), 1);

                let d0 = (d0123 as i16) as i32;
                let d1 = ((d0123 >> 16) as i16) as i32;
                let d2 = ((d0123 >> 32) as i16) as i32;
                let d3 = ((d0123 >> 48) as i16) as i32;
                let d4 = (d4567 as i16) as i32;
                let d5 = ((d4567 >> 16) as i16) as i32;
                let d6 = ((d4567 >> 32) as i16) as i32;
                let d7 = ((d4567 >> 48) as i16) as i32;

                diff_chunk[0][(lo_u64 & 63) as usize] += d0;
                diff_chunk[1][((lo_u64 >> 8) & 63) as usize] += d1;
                diff_chunk[2][((lo_u64 >> 16) & 63) as usize] += d2;
                diff_chunk[3][((lo_u64 >> 24) & 63) as usize] += d3;
                diff_chunk[4][((lo_u64 >> 32) & 63) as usize] += d4;
                diff_chunk[5][((lo_u64 >> 40) & 63) as usize] += d5;
                diff_chunk[6][((lo_u64 >> 48) & 63) as usize] += d6;
                diff_chunk[7][((lo_u64 >> 56) & 63) as usize] += d7;

                diff_chunk[0][(hi_u64 & 63) as usize] -= d0;
                diff_chunk[1][((hi_u64 >> 8) & 63) as usize] -= d1;
                diff_chunk[2][((hi_u64 >> 16) & 63) as usize] -= d2;
                diff_chunk[3][((hi_u64 >> 24) & 63) as usize] -= d3;
                diff_chunk[4][((hi_u64 >> 32) & 63) as usize] -= d4;
                diff_chunk[5][((hi_u64 >> 40) & 63) as usize] -= d5;
                diff_chunk[6][((hi_u64 >> 48) & 63) as usize] -= d6;
                diff_chunk[7][((hi_u64 >> 56) & 63) as usize] -= d7;
            }

            vst1q_s32(cut0_chunk.as_mut_ptr(), cut0_lo);
            vst1q_s32(cut0_chunk.as_mut_ptr().add(4), cut0_hi);
        }

        for lane in 0..8 {
            cut0_total[lane] += cut0_chunk[lane] as i64;
            for b in 0..64 {
                diff_total[lane][b] += diff_chunk[lane][b] as i64;
            }
        }
    }

    scan_bisector64_histograms(&cut0_total, &diff_total)
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(super) fn rotate_unpack_binarize_w8_neon(
    phases: &[Lane8],
    best_thetas: [u16; 8],
    dst_phases: &mut [&mut [u16]; 8],
    dst_bits: &mut [&mut [u64]; 8],
) {
    rotate_unpack_binarize_w8_neon_inner::<true>(phases, best_thetas, dst_phases, dst_bits);
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(super) fn rotate_binarize_w8_neon(
    phases: &[Lane8],
    best_thetas: [u16; 8],
    dst_bits: &mut [&mut [u64]; 8],
) {
    let mut empty: [&mut [u16]; 8] = Default::default();
    rotate_unpack_binarize_w8_neon_inner::<false>(phases, best_thetas, &mut empty, dst_bits);
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(super) fn rotate_unpack_binarize_w8_neon_inner<const WRITE_PHASES: bool>(
    phases: &[Lane8],
    best_thetas: [u16; 8],
    dst_phases: &mut [&mut [u16]; 8],
    dst_bits: &mut [&mut [u64]; 8],
) {
    use std::arch::aarch64::*;
    let n = phases.len();
    let full_words = n / 64;
    assert!(full_words * 64 <= n);
    if WRITE_PHASES {
        assert!(dst_phases.iter().all(|p| p.len() == n));
    }
    assert!(dst_bits.iter().all(|b| b.len() >= n.div_ceil(64)));

    unsafe {
        let v_theta = vld1q_u16(best_thetas.as_ptr());
        const BIT_WEIGHTS: [u16; 8] = [1, 2, 4, 8, 16, 32, 64, 128];
        let v_bit_weights = vld1q_u16(BIT_WEIGHTS.as_ptr());
        let src_base = phases.as_ptr() as *const u16;

        for w in 0..full_words {
            let mut words = [0u64; 8];
            let word_base = w * 64;
            for blk in 0..8 {
                let base = word_base + blk * 8;
                let shift = blk * 8;
                let p_ptr = src_base.add(base * 8);
                let cols = transpose_8x8_u16([
                    vsubq_u16(vld1q_u16(p_ptr), v_theta),
                    vsubq_u16(vld1q_u16(p_ptr.add(8)), v_theta),
                    vsubq_u16(vld1q_u16(p_ptr.add(16)), v_theta),
                    vsubq_u16(vld1q_u16(p_ptr.add(24)), v_theta),
                    vsubq_u16(vld1q_u16(p_ptr.add(32)), v_theta),
                    vsubq_u16(vld1q_u16(p_ptr.add(40)), v_theta),
                    vsubq_u16(vld1q_u16(p_ptr.add(48)), v_theta),
                    vsubq_u16(vld1q_u16(p_ptr.add(56)), v_theta),
                ]);
                for (lane, &col) in cols.iter().enumerate() {
                    if WRITE_PHASES {
                        vst1q_u16(dst_phases[lane].as_mut_ptr().add(base), col);
                    }
                    let mask = vcgezq_s16(vreinterpretq_s16_u16(col));
                    let byte = vaddvq_u16(vandq_u16(mask, v_bit_weights)) as u64;
                    words[lane] |= byte << shift;
                }
            }
            for (dst, &word) in dst_bits.iter_mut().zip(words.iter()) {
                dst[w] = word;
            }
        }
    }

    let tail_start = full_words * 64;
    for bits in dst_bits.iter_mut() {
        for word in &mut bits[full_words..] {
            *word = 0;
        }
    }
    if tail_start < n {
        for (i, lane_vec) in phases.iter().enumerate().skip(tail_start) {
            let word_idx = i >> 6;
            let bit_mask = 1u64 << (i & 63);
            for (lane, bits) in dst_bits.iter_mut().enumerate() {
                let p = lane_vec.0[lane].wrapping_sub(best_thetas[lane]);
                if WRITE_PHASES {
                    dst_phases[lane][i] = p;
                }
                if p < U16_HALF_TURN {
                    bits[word_idx] |= bit_mask;
                }
            }
        }
    }
}

pub(super) fn bisector64_best_w8_portable(phases: &[Lane8], edges: &[(u32, u32, i32)]) -> ([i64; 8], [u16; 8]) {
    let mut cut0_total = [0i64; 8];
    let mut diff_total = [[0i64; 64]; 8];

    for &(u, v, w) in edges {
        let pu = phases[u as usize].0;
        let pv = phases[v as usize].0;
        let w64 = w as i64;
        let mut lo_arr = [0usize; 8];
        let mut hi_arr = [0usize; 8];
        let mut delta_arr = [0i64; 8];
        for lane in 0..8 {
            let s = (((pu[lane] ^ pv[lane]) as i16) >> 15) as i64;
            cut0_total[lane] += w64 & s;
            delta_arr[lane] = (w64 ^ s).wrapping_sub(s);
            let bu = ((pu[lane] & 0x7FFF) >> 9) as usize;
            let bv = ((pv[lane] & 0x7FFF) >> 9) as usize;
            lo_arr[lane] = bu.min(bv);
            hi_arr[lane] = bu.max(bv);
        }
        for lane in 0..8 {
            diff_total[lane][lo_arr[lane]] += delta_arr[lane];
        }
        for lane in 0..8 {
            diff_total[lane][hi_arr[lane]] -= delta_arr[lane];
        }
    }

    scan_bisector64_histograms(&cut0_total, &diff_total)
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_endian = "little"))))]
pub(super) fn rotate_unpack_binarize_w8_portable(
    phases: &[Lane8],
    best_thetas: [u16; 8],
    dst_phases: &mut [&mut [u16]; 8],
    dst_bits: &mut [&mut [u64]; 8],
) {
    rotate_unpack_binarize_w8_portable_inner::<true>(phases, best_thetas, dst_phases, dst_bits);
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_endian = "little"))))]
pub(super) fn rotate_binarize_w8_portable(
    phases: &[Lane8],
    best_thetas: [u16; 8],
    dst_bits: &mut [&mut [u64]; 8],
) {
    let mut empty: [&mut [u16]; 8] = Default::default();
    rotate_unpack_binarize_w8_portable_inner::<false>(phases, best_thetas, &mut empty, dst_bits);
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_endian = "little"))))]
pub(super) fn rotate_unpack_binarize_w8_portable_inner<const WRITE_PHASES: bool>(
    phases: &[Lane8],
    best_thetas: [u16; 8],
    dst_phases: &mut [&mut [u16]; 8],
    dst_bits: &mut [&mut [u64]; 8],
) {
    for bits in dst_bits.iter_mut() {
        bits.fill(0);
    }
    for (i, lane_vec) in phases.iter().enumerate() {
        let word_idx = i >> 6;
        let bit_mask = 1u64 << (i & 63);
        for (lane, bits) in dst_bits.iter_mut().enumerate() {
            let p = lane_vec.0[lane].wrapping_sub(best_thetas[lane]);
            if WRITE_PHASES {
                dst_phases[lane][i] = p;
            }
            if p < U16_HALF_TURN {
                bits[word_idx] |= bit_mask;
            }
        }
    }
}

#[inline]
pub(super) fn scan_bisector64_histograms(
    cut0_total: &[i64; 8],
    diff_total: &[[i64; 64]; 8],
) -> ([i64; 8], [u16; 8]) {
    let mut best_cuts = [0i64; 8];
    let mut best_thetas = [0u16; 8];
    for lane in 0..8 {
        let mut cur = cut0_total[lane];
        let mut best = cur;
        let mut best_k = 0usize;
        for (idx, &d) in diff_total[lane].iter().take(63).enumerate() {
            cur += d;
            if cur > best {
                best = cur;
                best_k = idx + 1;
            }
        }
        best_cuts[lane] = best;
        best_thetas[lane] = (best_k as u16) << 9;
    }
    (best_cuts, best_thetas)
}

#[inline]
pub(super) fn scan_bisector64_histograms_w16(
    cut0_total: &[i64; 16],
    diff_total: &[[i64; 64]; 16],
) -> ([i64; 16], [u16; 16]) {
    let mut best_cuts = [0i64; 16];
    let mut best_thetas = [0u16; 16];
    for lane in 0..16 {
        let mut cur = cut0_total[lane];
        let mut best = cur;
        let mut best_k = 0usize;
        for (idx, &d) in diff_total[lane].iter().take(63).enumerate() {
            cur += d;
            if cur > best {
                best = cur;
                best_k = idx + 1;
            }
        }
        best_cuts[lane] = best;
        best_thetas[lane] = (best_k as u16) << 9;
    }
    (best_cuts, best_thetas)
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(super) fn bisector64_best_w16_neon(
    phases: &[Lane16],
    edges: &[(u32, u32, i32)],
) -> ([i64; 16], [u16; 16]) {
    use std::arch::aarch64::*;
    const EDGE_CHUNK: usize = 1 << 20;
    let mut cut0_total = [0i64; 16];
    let mut diff_total = [[0i64; 64]; 16];

    for chunk in edges.chunks(EDGE_CHUNK) {
        let mut diff_chunk = [[0i32; 64]; 16];
        let mut cut0_chunk = [0i32; 16];
        debug_assert!(chunk
            .iter()
            .all(|&(u, v, _)| (u as usize) < phases.len() && (v as usize) < phases.len()));
        unsafe {
            let v_3f = vdupq_n_u16(0x003F);
            let mut cut0_0 = vdupq_n_s32(0);
            let mut cut0_1 = vdupq_n_s32(0);
            let mut cut0_2 = vdupq_n_s32(0);
            let mut cut0_3 = vdupq_n_s32(0);

            for &(u, v, w) in chunk {
                let pu_ptr = phases[u as usize].0.as_ptr();
                let pv_ptr = phases[v as usize].0.as_ptr();
                let w_vec = vdupq_n_s16(w as i16);

                let pu_lo = vld1q_u16(pu_ptr);
                let pv_lo = vld1q_u16(pv_ptr);
                let xor_lo = veorq_u16(pu_lo, pv_lo);
                let s_lo = vshrq_n_s16(vreinterpretq_s16_u16(xor_lo), 15);
                let w_cut0_lo = vandq_s16(w_vec, s_lo);
                cut0_0 = vaddw_s16(cut0_0, vget_low_s16(w_cut0_lo));
                cut0_1 = vaddw_high_s16(cut0_1, w_cut0_lo);
                let delta_lo = vsubq_s16(veorq_s16(w_vec, s_lo), s_lo);

                let bu_lo = vandq_u16(vshrq_n_u16(pu_lo, 9), v_3f);
                let bv_lo = vandq_u16(vshrq_n_u16(pv_lo, 9), v_3f);
                let lo0_u64 = vget_lane_u64(
                    vreinterpret_u64_u8(vmovn_u16(vminq_u16(bu_lo, bv_lo))),
                    0,
                );
                let hi0_u64 = vget_lane_u64(
                    vreinterpret_u64_u8(vmovn_u16(vmaxq_u16(bu_lo, bv_lo))),
                    0,
                );
                let d0123 = vgetq_lane_u64(vreinterpretq_u64_s16(delta_lo), 0);
                let d4567 = vgetq_lane_u64(vreinterpretq_u64_s16(delta_lo), 1);

                let d0 = (d0123 as i16) as i32;
                let d1 = ((d0123 >> 16) as i16) as i32;
                let d2 = ((d0123 >> 32) as i16) as i32;
                let d3 = ((d0123 >> 48) as i16) as i32;
                let d4 = (d4567 as i16) as i32;
                let d5 = ((d4567 >> 16) as i16) as i32;
                let d6 = ((d4567 >> 32) as i16) as i32;
                let d7 = ((d4567 >> 48) as i16) as i32;

                diff_chunk[0][(lo0_u64 & 63) as usize] += d0;
                diff_chunk[1][((lo0_u64 >> 8) & 63) as usize] += d1;
                diff_chunk[2][((lo0_u64 >> 16) & 63) as usize] += d2;
                diff_chunk[3][((lo0_u64 >> 24) & 63) as usize] += d3;
                diff_chunk[4][((lo0_u64 >> 32) & 63) as usize] += d4;
                diff_chunk[5][((lo0_u64 >> 40) & 63) as usize] += d5;
                diff_chunk[6][((lo0_u64 >> 48) & 63) as usize] += d6;
                diff_chunk[7][((lo0_u64 >> 56) & 63) as usize] += d7;

                diff_chunk[0][(hi0_u64 & 63) as usize] -= d0;
                diff_chunk[1][((hi0_u64 >> 8) & 63) as usize] -= d1;
                diff_chunk[2][((hi0_u64 >> 16) & 63) as usize] -= d2;
                diff_chunk[3][((hi0_u64 >> 24) & 63) as usize] -= d3;
                diff_chunk[4][((hi0_u64 >> 32) & 63) as usize] -= d4;
                diff_chunk[5][((hi0_u64 >> 40) & 63) as usize] -= d5;
                diff_chunk[6][((hi0_u64 >> 48) & 63) as usize] -= d6;
                diff_chunk[7][((hi0_u64 >> 56) & 63) as usize] -= d7;

                let pu_hi = vld1q_u16(pu_ptr.add(8));
                let pv_hi = vld1q_u16(pv_ptr.add(8));
                let xor_hi = veorq_u16(pu_hi, pv_hi);
                let s_hi = vshrq_n_s16(vreinterpretq_s16_u16(xor_hi), 15);
                let w_cut0_hi = vandq_s16(w_vec, s_hi);
                cut0_2 = vaddw_s16(cut0_2, vget_low_s16(w_cut0_hi));
                cut0_3 = vaddw_high_s16(cut0_3, w_cut0_hi);
                let delta_hi = vsubq_s16(veorq_s16(w_vec, s_hi), s_hi);

                let bu_hi = vandq_u16(vshrq_n_u16(pu_hi, 9), v_3f);
                let bv_hi = vandq_u16(vshrq_n_u16(pv_hi, 9), v_3f);
                let lo1_u64 = vget_lane_u64(
                    vreinterpret_u64_u8(vmovn_u16(vminq_u16(bu_hi, bv_hi))),
                    0,
                );
                let hi1_u64 = vget_lane_u64(
                    vreinterpret_u64_u8(vmovn_u16(vmaxq_u16(bu_hi, bv_hi))),
                    0,
                );
                let d89ab = vgetq_lane_u64(vreinterpretq_u64_s16(delta_hi), 0);
                let dcdef = vgetq_lane_u64(vreinterpretq_u64_s16(delta_hi), 1);

                let d8 = (d89ab as i16) as i32;
                let d9 = ((d89ab >> 16) as i16) as i32;
                let da = ((d89ab >> 32) as i16) as i32;
                let db = ((d89ab >> 48) as i16) as i32;
                let dc = (dcdef as i16) as i32;
                let dd = ((dcdef >> 16) as i16) as i32;
                let de = ((dcdef >> 32) as i16) as i32;
                let df = ((dcdef >> 48) as i16) as i32;

                diff_chunk[8][(lo1_u64 & 63) as usize] += d8;
                diff_chunk[9][((lo1_u64 >> 8) & 63) as usize] += d9;
                diff_chunk[10][((lo1_u64 >> 16) & 63) as usize] += da;
                diff_chunk[11][((lo1_u64 >> 24) & 63) as usize] += db;
                diff_chunk[12][((lo1_u64 >> 32) & 63) as usize] += dc;
                diff_chunk[13][((lo1_u64 >> 40) & 63) as usize] += dd;
                diff_chunk[14][((lo1_u64 >> 48) & 63) as usize] += de;
                diff_chunk[15][((lo1_u64 >> 56) & 63) as usize] += df;

                diff_chunk[8][(hi1_u64 & 63) as usize] -= d8;
                diff_chunk[9][((hi1_u64 >> 8) & 63) as usize] -= d9;
                diff_chunk[10][((hi1_u64 >> 16) & 63) as usize] -= da;
                diff_chunk[11][((hi1_u64 >> 24) & 63) as usize] -= db;
                diff_chunk[12][((hi1_u64 >> 32) & 63) as usize] -= dc;
                diff_chunk[13][((hi1_u64 >> 40) & 63) as usize] -= dd;
                diff_chunk[14][((hi1_u64 >> 48) & 63) as usize] -= de;
                diff_chunk[15][((hi1_u64 >> 56) & 63) as usize] -= df;
            }

            vst1q_s32(cut0_chunk.as_mut_ptr(), cut0_0);
            vst1q_s32(cut0_chunk.as_mut_ptr().add(4), cut0_1);
            vst1q_s32(cut0_chunk.as_mut_ptr().add(8), cut0_2);
            vst1q_s32(cut0_chunk.as_mut_ptr().add(12), cut0_3);
        }

        for lane in 0..16 {
            cut0_total[lane] += cut0_chunk[lane] as i64;
            for b in 0..64 {
                diff_total[lane][b] += diff_chunk[lane][b] as i64;
            }
        }
    }

    scan_bisector64_histograms_w16(&cut0_total, &diff_total)
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(super) fn rotate_unpack_binarize_w16_neon(
    phases: &[Lane16],
    best_thetas: [u16; 16],
    dst_phases: &mut [&mut [u16]; 16],
    dst_bits: &mut [&mut [u64]; 16],
) {
    rotate_unpack_binarize_w16_neon_inner::<true>(phases, best_thetas, dst_phases, dst_bits);
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(super) fn rotate_binarize_w16_neon(
    phases: &[Lane16],
    best_thetas: [u16; 16],
    dst_bits: &mut [&mut [u64]; 16],
) {
    let mut empty: [&mut [u16]; 16] = Default::default();
    rotate_unpack_binarize_w16_neon_inner::<false>(phases, best_thetas, &mut empty, dst_bits);
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(super) fn rotate_unpack_binarize_w16_neon_inner<const WRITE_PHASES: bool>(
    phases: &[Lane16],
    best_thetas: [u16; 16],
    dst_phases: &mut [&mut [u16]; 16],
    dst_bits: &mut [&mut [u64]; 16],
) {
    use std::arch::aarch64::*;
    let n = phases.len();
    let full_words = n / 64;
    assert!(full_words * 64 <= n);
    if WRITE_PHASES {
        assert!(dst_phases.iter().all(|p| p.len() == n));
    }
    assert!(dst_bits.iter().all(|b| b.len() >= n.div_ceil(64)));

    unsafe {
        let v_theta_lo = vld1q_u16(best_thetas.as_ptr());
        let v_theta_hi = vld1q_u16(best_thetas.as_ptr().add(8));
        const BIT_WEIGHTS: [u16; 8] = [1, 2, 4, 8, 16, 32, 64, 128];
        let v_bit_weights = vld1q_u16(BIT_WEIGHTS.as_ptr());
        let src_base = phases.as_ptr() as *const u16;

        for w in 0..full_words {
            let mut words = [0u64; 16];
            let word_base = w * 64;
            for blk in 0..8 {
                let base = word_base + blk * 8;
                let shift = blk * 8;
                let p_ptr = src_base.add(base * 16);
                let cols_lo = transpose_8x8_u16([
                    vsubq_u16(vld1q_u16(p_ptr), v_theta_lo),
                    vsubq_u16(vld1q_u16(p_ptr.add(16)), v_theta_lo),
                    vsubq_u16(vld1q_u16(p_ptr.add(32)), v_theta_lo),
                    vsubq_u16(vld1q_u16(p_ptr.add(48)), v_theta_lo),
                    vsubq_u16(vld1q_u16(p_ptr.add(64)), v_theta_lo),
                    vsubq_u16(vld1q_u16(p_ptr.add(80)), v_theta_lo),
                    vsubq_u16(vld1q_u16(p_ptr.add(96)), v_theta_lo),
                    vsubq_u16(vld1q_u16(p_ptr.add(112)), v_theta_lo),
                ]);
                for (lane, &col) in cols_lo.iter().enumerate() {
                    if WRITE_PHASES {
                        vst1q_u16(dst_phases[lane].as_mut_ptr().add(base), col);
                    }
                    let mask = vcgezq_s16(vreinterpretq_s16_u16(col));
                    let byte = vaddvq_u16(vandq_u16(mask, v_bit_weights)) as u64;
                    words[lane] |= byte << shift;
                }
                let cols_hi = transpose_8x8_u16([
                    vsubq_u16(vld1q_u16(p_ptr.add(8)), v_theta_hi),
                    vsubq_u16(vld1q_u16(p_ptr.add(24)), v_theta_hi),
                    vsubq_u16(vld1q_u16(p_ptr.add(40)), v_theta_hi),
                    vsubq_u16(vld1q_u16(p_ptr.add(56)), v_theta_hi),
                    vsubq_u16(vld1q_u16(p_ptr.add(72)), v_theta_hi),
                    vsubq_u16(vld1q_u16(p_ptr.add(88)), v_theta_hi),
                    vsubq_u16(vld1q_u16(p_ptr.add(104)), v_theta_hi),
                    vsubq_u16(vld1q_u16(p_ptr.add(120)), v_theta_hi),
                ]);
                for (lane, &col) in cols_hi.iter().enumerate() {
                    if WRITE_PHASES {
                        vst1q_u16(dst_phases[lane + 8].as_mut_ptr().add(base), col);
                    }
                    let mask = vcgezq_s16(vreinterpretq_s16_u16(col));
                    let byte = vaddvq_u16(vandq_u16(mask, v_bit_weights)) as u64;
                    words[lane + 8] |= byte << shift;
                }
            }
            for (dst, &word) in dst_bits.iter_mut().zip(words.iter()) {
                dst[w] = word;
            }
        }
    }

    let tail_start = full_words * 64;
    for bits in dst_bits.iter_mut() {
        for word in &mut bits[full_words..] {
            *word = 0;
        }
    }
    if tail_start < n {
        for (i, lane_vec) in phases.iter().enumerate().skip(tail_start) {
            let word_idx = i >> 6;
            let bit_mask = 1u64 << (i & 63);
            for (lane, bits) in dst_bits.iter_mut().enumerate() {
                let p = lane_vec.0[lane].wrapping_sub(best_thetas[lane]);
                if WRITE_PHASES {
                    dst_phases[lane][i] = p;
                }
                if p < U16_HALF_TURN {
                    bits[word_idx] |= bit_mask;
                }
            }
        }
    }
}

pub(super) fn bisector64_best_w16_portable(
    phases: &[Lane16],
    edges: &[(u32, u32, i32)],
) -> ([i64; 16], [u16; 16]) {
    let mut cut0_total = [0i64; 16];
    let mut diff_total = [[0i64; 64]; 16];

    for &(u, v, w) in edges {
        let pu = phases[u as usize].0;
        let pv = phases[v as usize].0;
        let w64 = w as i64;
        let mut lo_arr = [0usize; 16];
        let mut hi_arr = [0usize; 16];
        let mut delta_arr = [0i64; 16];
        for lane in 0..16 {
            let s = (((pu[lane] ^ pv[lane]) as i16) >> 15) as i64;
            cut0_total[lane] += w64 & s;
            delta_arr[lane] = (w64 ^ s).wrapping_sub(s);
            let bu = ((pu[lane] & 0x7FFF) >> 9) as usize;
            let bv = ((pv[lane] & 0x7FFF) >> 9) as usize;
            lo_arr[lane] = bu.min(bv);
            hi_arr[lane] = bu.max(bv);
        }
        for lane in 0..16 {
            diff_total[lane][lo_arr[lane]] += delta_arr[lane];
        }
        for lane in 0..16 {
            diff_total[lane][hi_arr[lane]] -= delta_arr[lane];
        }
    }

    scan_bisector64_histograms_w16(&cut0_total, &diff_total)
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_endian = "little"))))]
pub(super) fn rotate_unpack_binarize_w16_portable(
    phases: &[Lane16],
    best_thetas: [u16; 16],
    dst_phases: &mut [&mut [u16]; 16],
    dst_bits: &mut [&mut [u64]; 16],
) {
    rotate_unpack_binarize_w16_portable_inner::<true>(phases, best_thetas, dst_phases, dst_bits);
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_endian = "little"))))]
pub(super) fn rotate_binarize_w16_portable(
    phases: &[Lane16],
    best_thetas: [u16; 16],
    dst_bits: &mut [&mut [u64]; 16],
) {
    let mut empty: [&mut [u16]; 16] = Default::default();
    rotate_unpack_binarize_w16_portable_inner::<false>(phases, best_thetas, &mut empty, dst_bits);
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_endian = "little"))))]
pub(super) fn rotate_unpack_binarize_w16_portable_inner<const WRITE_PHASES: bool>(
    phases: &[Lane16],
    best_thetas: [u16; 16],
    dst_phases: &mut [&mut [u16]; 16],
    dst_bits: &mut [&mut [u64]; 16],
) {
    for bits in dst_bits.iter_mut() {
        bits.fill(0);
    }
    for (i, lane_vec) in phases.iter().enumerate() {
        let word_idx = i >> 6;
        let bit_mask = 1u64 << (i & 63);
        for (lane, bits) in dst_bits.iter_mut().enumerate() {
            let p = lane_vec.0[lane].wrapping_sub(best_thetas[lane]);
            if WRITE_PHASES {
                dst_phases[lane][i] = p;
            }
            if p < U16_HALF_TURN {
                bits[word_idx] |= bit_mask;
            }
        }
    }
}

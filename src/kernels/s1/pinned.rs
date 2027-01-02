#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
use super::bisector::transpose_8x8_u16;
use super::layout::{Lane16, Lane8};
use crate::graph::Graph;
use crate::kernels::phase::s1_pinned_bit_is_pos;
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
use crate::kernels::phase::U16_QUARTER_TURN;

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(super) fn unpack_binarize_pinned_w8_neon(
    phases: &[Lane8],
    dst_phases: &mut [&mut [u16]; 8],
    dst_bits: &mut [&mut [u64]; 8],
) {
    unpack_binarize_pinned_w8_neon_inner::<true>(phases, dst_phases, dst_bits);
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(super) fn binarize_pinned_w8_neon(phases: &[Lane8], dst_bits: &mut [&mut [u64]; 8]) {
    let mut empty: [&mut [u16]; 8] = Default::default();
    unpack_binarize_pinned_w8_neon_inner::<false>(phases, &mut empty, dst_bits);
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(super) fn unpack_binarize_pinned_w8_neon_inner<const WRITE_PHASES: bool>(
    phases: &[Lane8],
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
        let v_qturn = vdupq_n_u16(U16_QUARTER_TURN);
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
                    vld1q_u16(p_ptr),
                    vld1q_u16(p_ptr.add(8)),
                    vld1q_u16(p_ptr.add(16)),
                    vld1q_u16(p_ptr.add(24)),
                    vld1q_u16(p_ptr.add(32)),
                    vld1q_u16(p_ptr.add(40)),
                    vld1q_u16(p_ptr.add(48)),
                    vld1q_u16(p_ptr.add(56)),
                ]);
                for (lane, &col) in cols.iter().enumerate() {
                    if WRITE_PHASES {
                        vst1q_u16(dst_phases[lane].as_mut_ptr().add(base), col);
                    }
                    let shifted = vaddq_u16(col, v_qturn);
                    let mask = vcgezq_s16(vreinterpretq_s16_u16(shifted));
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
                let p = lane_vec.0[lane];
                if WRITE_PHASES {
                    dst_phases[lane][i] = p;
                }
                if s1_pinned_bit_is_pos(p) {
                    bits[word_idx] |= bit_mask;
                }
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(super) fn unpack_binarize_pinned_w16_neon(
    phases: &[Lane16],
    dst_phases: &mut [&mut [u16]; 16],
    dst_bits: &mut [&mut [u64]; 16],
) {
    unpack_binarize_pinned_w16_neon_inner::<true>(phases, dst_phases, dst_bits);
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(super) fn binarize_pinned_w16_neon(phases: &[Lane16], dst_bits: &mut [&mut [u64]; 16]) {
    let mut empty: [&mut [u16]; 16] = Default::default();
    unpack_binarize_pinned_w16_neon_inner::<false>(phases, &mut empty, dst_bits);
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(super) fn unpack_binarize_pinned_w16_neon_inner<const WRITE_PHASES: bool>(
    phases: &[Lane16],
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
        let v_qturn = vdupq_n_u16(U16_QUARTER_TURN);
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
                    vld1q_u16(p_ptr),
                    vld1q_u16(p_ptr.add(16)),
                    vld1q_u16(p_ptr.add(32)),
                    vld1q_u16(p_ptr.add(48)),
                    vld1q_u16(p_ptr.add(64)),
                    vld1q_u16(p_ptr.add(80)),
                    vld1q_u16(p_ptr.add(96)),
                    vld1q_u16(p_ptr.add(112)),
                ]);
                for (lane, &col) in cols_lo.iter().enumerate() {
                    if WRITE_PHASES {
                        vst1q_u16(dst_phases[lane].as_mut_ptr().add(base), col);
                    }
                    let shifted = vaddq_u16(col, v_qturn);
                    let mask = vcgezq_s16(vreinterpretq_s16_u16(shifted));
                    let byte = vaddvq_u16(vandq_u16(mask, v_bit_weights)) as u64;
                    words[lane] |= byte << shift;
                }
                let cols_hi = transpose_8x8_u16([
                    vld1q_u16(p_ptr.add(8)),
                    vld1q_u16(p_ptr.add(24)),
                    vld1q_u16(p_ptr.add(40)),
                    vld1q_u16(p_ptr.add(56)),
                    vld1q_u16(p_ptr.add(72)),
                    vld1q_u16(p_ptr.add(88)),
                    vld1q_u16(p_ptr.add(104)),
                    vld1q_u16(p_ptr.add(120)),
                ]);
                for (lane, &col) in cols_hi.iter().enumerate() {
                    if WRITE_PHASES {
                        vst1q_u16(dst_phases[lane + 8].as_mut_ptr().add(base), col);
                    }
                    let shifted = vaddq_u16(col, v_qturn);
                    let mask = vcgezq_s16(vreinterpretq_s16_u16(shifted));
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
                let p = lane_vec.0[lane];
                if WRITE_PHASES {
                    dst_phases[lane][i] = p;
                }
                if s1_pinned_bit_is_pos(p) {
                    bits[word_idx] |= bit_mask;
                }
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(super) fn pinned_axis_obj_w8_neon(phases: &[Lane8], graph: &Graph) -> [i64; 8] {
    use std::arch::aarch64::*;
    let edges = graph.edges();
    let fields = graph.fields();
    let max_abs_w = graph
        .weight_min()
        .unsigned_abs()
        .max(graph.weight_max().unsigned_abs());
    let mut pair_cut = [0i64; 8];

    if !edges.is_empty() && max_abs_w > 0 {
        if max_abs_w <= u32::from(i16::MAX as u16) {
            let chunk_edges = ((i32::MAX as u32) / max_abs_w).clamp(1, 1 << 20) as usize;
            let base = phases.as_ptr() as *const u16;
            for chunk in edges.chunks(chunk_edges) {
                let mut acc_buf = [0i32; 8];
                debug_assert!(chunk
                    .iter()
                    .all(|&(u, v, _)| (u as usize) < phases.len() && (v as usize) < phases.len()));
                unsafe {
                    let v_qturn = vdupq_n_u16(U16_QUARTER_TURN);
                    let mut acc0 = vdupq_n_s32(0);
                    let mut acc1 = vdupq_n_s32(0);
                    for &(u, v, w) in chunk {
                        let pu = vld1q_u16(base.add((u as usize) * 8));
                        let pv = vld1q_u16(base.add((v as usize) * 8));
                        let xor = veorq_u16(vaddq_u16(pu, v_qturn), vaddq_u16(pv, v_qturn));
                        let m16 = vreinterpretq_s16_u16(vcltzq_s16(vreinterpretq_s16_u16(xor)));
                        let w_cut = vandq_s16(vdupq_n_s16(w as i16), m16);
                        acc0 = vaddw_s16(acc0, vget_low_s16(w_cut));
                        acc1 = vaddw_high_s16(acc1, w_cut);
                    }
                    vst1q_s32(acc_buf.as_mut_ptr(), acc0);
                    vst1q_s32(acc_buf.as_mut_ptr().add(4), acc1);
                }
                for lane in 0..8 {
                    pair_cut[lane] += i64::from(acc_buf[lane]);
                }
            }
        } else if max_abs_w <= (i32::MAX as u32) / 64 {
            let chunk_edges = ((i32::MAX as u32) / max_abs_w).clamp(1, 1 << 20) as usize;
            let base = phases.as_ptr() as *const u16;
            for chunk in edges.chunks(chunk_edges) {
                let mut acc_buf = [0i32; 8];
                debug_assert!(chunk
                    .iter()
                    .all(|&(u, v, _)| (u as usize) < phases.len() && (v as usize) < phases.len()));
                unsafe {
                    let v_qturn = vdupq_n_u16(U16_QUARTER_TURN);
                    let mut acc0 = vdupq_n_s32(0);
                    let mut acc1 = vdupq_n_s32(0);
                    for &(u, v, w) in chunk {
                        let pu = vld1q_u16(base.add((u as usize) * 8));
                        let pv = vld1q_u16(base.add((v as usize) * 8));
                        let xor = veorq_u16(vaddq_u16(pu, v_qturn), vaddq_u16(pv, v_qturn));
                        let m16 = vreinterpretq_s16_u16(vcltzq_s16(vreinterpretq_s16_u16(xor)));
                        let m0 = vmovl_s16(vget_low_s16(m16));
                        let m1 = vmovl_high_s16(m16);
                        let w_vec = vdupq_n_s32(w);
                        acc0 = vaddq_s32(acc0, vandq_s32(w_vec, m0));
                        acc1 = vaddq_s32(acc1, vandq_s32(w_vec, m1));
                    }
                    vst1q_s32(acc_buf.as_mut_ptr(), acc0);
                    vst1q_s32(acc_buf.as_mut_ptr().add(4), acc1);
                }
                for lane in 0..8 {
                    pair_cut[lane] += i64::from(acc_buf[lane]);
                }
            }
        } else {
            for &(u, v, w) in edges {
                let pu = phases[u as usize].0;
                let pv = phases[v as usize].0;
                let w64 = i64::from(w);
                for lane in 0..8 {
                    if s1_pinned_bit_is_pos(pu[lane]) != s1_pinned_bit_is_pos(pv[lane]) {
                        pair_cut[lane] += w64;
                    }
                }
            }
        }
    }

    if fields.is_empty() {
        return pair_cut;
    }

    let mut objs = [0i64; 8];
    for lane in 0..8 {
        objs[lane] = pair_cut[lane] << 1;
    }
    let max_abs_h = graph
        .field_min()
        .unsigned_abs()
        .max(graph.field_max().unsigned_abs());
    if max_abs_h == 0 {
        return objs;
    }

    if max_abs_h <= (i32::MAX as u32) / 64 {
        let chunk_nodes = ((i32::MAX as u32) / max_abs_h).clamp(1, 1 << 20) as usize;
        let base = phases.as_ptr() as *const u16;
        let mut node_start = 0usize;
        for chunk in fields.chunks(chunk_nodes) {
            let mut f_buf = [0i32; 8];
            unsafe {
                let v_qturn = vdupq_n_u16(U16_QUARTER_TURN);
                let mut f0 = vdupq_n_s32(0);
                let mut f1 = vdupq_n_s32(0);
                for (off, &h) in chunk.iter().enumerate() {
                    if h == 0 {
                        continue;
                    }
                    let i = node_start + off;
                    let p = vld1q_u16(base.add(i * 8));
                    let shifted = vaddq_u16(p, v_qturn);
                    let is_neg = vreinterpretq_s16_u16(vcltzq_s16(vreinterpretq_s16_u16(shifted)));
                    let m0 = vreinterpretq_u32_s32(vmovl_s16(vget_low_s16(is_neg)));
                    let m1 = vreinterpretq_u32_s32(vmovl_high_s16(is_neg));
                    let h_pos = vdupq_n_s32(h);
                    let h_neg = vnegq_s32(h_pos);
                    f0 = vaddq_s32(f0, vbslq_s32(m0, h_pos, h_neg));
                    f1 = vaddq_s32(f1, vbslq_s32(m1, h_pos, h_neg));
                }
                vst1q_s32(f_buf.as_mut_ptr(), f0);
                vst1q_s32(f_buf.as_mut_ptr().add(4), f1);
            }
            for lane in 0..8 {
                objs[lane] += i64::from(f_buf[lane]);
            }
            node_start += chunk.len();
        }
    } else {
        for (i, &h) in fields.iter().enumerate() {
            if h == 0 {
                continue;
            }
            let h64 = i64::from(h);
            let pi = phases[i].0;
            for lane in 0..8 {
                objs[lane] += if s1_pinned_bit_is_pos(pi[lane]) {
                    -h64
                } else {
                    h64
                };
            }
        }
    }
    objs
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(super) fn pinned_axis_obj_w16_neon(phases: &[Lane16], graph: &Graph) -> [i64; 16] {
    use std::arch::aarch64::*;
    let edges = graph.edges();
    let fields = graph.fields();
    let max_abs_w = graph
        .weight_min()
        .unsigned_abs()
        .max(graph.weight_max().unsigned_abs());
    let mut pair_cut = [0i64; 16];

    if !edges.is_empty() && max_abs_w > 0 {
        if max_abs_w <= u32::from(i16::MAX as u16) {
            let chunk_edges = ((i32::MAX as u32) / max_abs_w).clamp(1, 1 << 20) as usize;
            let base = phases.as_ptr() as *const u16;
            for chunk in edges.chunks(chunk_edges) {
                let mut acc_buf = [0i32; 16];
                debug_assert!(chunk
                    .iter()
                    .all(|&(u, v, _)| (u as usize) < phases.len() && (v as usize) < phases.len()));
                unsafe {
                    let v_qturn = vdupq_n_u16(U16_QUARTER_TURN);
                    let mut acc0 = vdupq_n_s32(0);
                    let mut acc1 = vdupq_n_s32(0);
                    let mut acc2 = vdupq_n_s32(0);
                    let mut acc3 = vdupq_n_s32(0);
                    for &(u, v, w) in chunk {
                        let pu_ptr = base.add((u as usize) * 16);
                        let pv_ptr = base.add((v as usize) * 16);
                        let w_vec = vdupq_n_s16(w as i16);

                        let pu_lo = vld1q_u16(pu_ptr);
                        let pv_lo = vld1q_u16(pv_ptr);
                        let xor_lo = veorq_u16(vaddq_u16(pu_lo, v_qturn), vaddq_u16(pv_lo, v_qturn));
                        let m16_lo =
                            vreinterpretq_s16_u16(vcltzq_s16(vreinterpretq_s16_u16(xor_lo)));
                        let w_cut_lo = vandq_s16(w_vec, m16_lo);
                        acc0 = vaddw_s16(acc0, vget_low_s16(w_cut_lo));
                        acc1 = vaddw_high_s16(acc1, w_cut_lo);

                        let pu_hi = vld1q_u16(pu_ptr.add(8));
                        let pv_hi = vld1q_u16(pv_ptr.add(8));
                        let xor_hi = veorq_u16(vaddq_u16(pu_hi, v_qturn), vaddq_u16(pv_hi, v_qturn));
                        let m16_hi =
                            vreinterpretq_s16_u16(vcltzq_s16(vreinterpretq_s16_u16(xor_hi)));
                        let w_cut_hi = vandq_s16(w_vec, m16_hi);
                        acc2 = vaddw_s16(acc2, vget_low_s16(w_cut_hi));
                        acc3 = vaddw_high_s16(acc3, w_cut_hi);
                    }
                    vst1q_s32(acc_buf.as_mut_ptr(), acc0);
                    vst1q_s32(acc_buf.as_mut_ptr().add(4), acc1);
                    vst1q_s32(acc_buf.as_mut_ptr().add(8), acc2);
                    vst1q_s32(acc_buf.as_mut_ptr().add(12), acc3);
                }
                for lane in 0..16 {
                    pair_cut[lane] += i64::from(acc_buf[lane]);
                }
            }
        } else if max_abs_w <= (i32::MAX as u32) / 64 {
            let chunk_edges = ((i32::MAX as u32) / max_abs_w).clamp(1, 1 << 20) as usize;
            let base = phases.as_ptr() as *const u16;
            for chunk in edges.chunks(chunk_edges) {
                let mut acc_buf = [0i32; 16];
                debug_assert!(chunk
                    .iter()
                    .all(|&(u, v, _)| (u as usize) < phases.len() && (v as usize) < phases.len()));
                unsafe {
                    let v_qturn = vdupq_n_u16(U16_QUARTER_TURN);
                    let mut acc0 = vdupq_n_s32(0);
                    let mut acc1 = vdupq_n_s32(0);
                    let mut acc2 = vdupq_n_s32(0);
                    let mut acc3 = vdupq_n_s32(0);
                    for &(u, v, w) in chunk {
                        let pu_ptr = base.add((u as usize) * 16);
                        let pv_ptr = base.add((v as usize) * 16);
                        let w_vec = vdupq_n_s32(w);

                        let pu_lo = vld1q_u16(pu_ptr);
                        let pv_lo = vld1q_u16(pv_ptr);
                        let xor_lo = veorq_u16(vaddq_u16(pu_lo, v_qturn), vaddq_u16(pv_lo, v_qturn));
                        let m16_lo =
                            vreinterpretq_s16_u16(vcltzq_s16(vreinterpretq_s16_u16(xor_lo)));
                        acc0 = vaddq_s32(acc0, vandq_s32(w_vec, vmovl_s16(vget_low_s16(m16_lo))));
                        acc1 = vaddq_s32(acc1, vandq_s32(w_vec, vmovl_high_s16(m16_lo)));

                        let pu_hi = vld1q_u16(pu_ptr.add(8));
                        let pv_hi = vld1q_u16(pv_ptr.add(8));
                        let xor_hi = veorq_u16(vaddq_u16(pu_hi, v_qturn), vaddq_u16(pv_hi, v_qturn));
                        let m16_hi =
                            vreinterpretq_s16_u16(vcltzq_s16(vreinterpretq_s16_u16(xor_hi)));
                        acc2 = vaddq_s32(acc2, vandq_s32(w_vec, vmovl_s16(vget_low_s16(m16_hi))));
                        acc3 = vaddq_s32(acc3, vandq_s32(w_vec, vmovl_high_s16(m16_hi)));
                    }
                    vst1q_s32(acc_buf.as_mut_ptr(), acc0);
                    vst1q_s32(acc_buf.as_mut_ptr().add(4), acc1);
                    vst1q_s32(acc_buf.as_mut_ptr().add(8), acc2);
                    vst1q_s32(acc_buf.as_mut_ptr().add(12), acc3);
                }
                for lane in 0..16 {
                    pair_cut[lane] += i64::from(acc_buf[lane]);
                }
            }
        } else {
            for &(u, v, w) in edges {
                let pu = phases[u as usize].0;
                let pv = phases[v as usize].0;
                let w64 = i64::from(w);
                for lane in 0..16 {
                    if s1_pinned_bit_is_pos(pu[lane]) != s1_pinned_bit_is_pos(pv[lane]) {
                        pair_cut[lane] += w64;
                    }
                }
            }
        }
    }

    if fields.is_empty() {
        return pair_cut;
    }

    let mut objs = [0i64; 16];
    for lane in 0..16 {
        objs[lane] = pair_cut[lane] << 1;
    }
    let max_abs_h = graph
        .field_min()
        .unsigned_abs()
        .max(graph.field_max().unsigned_abs());
    if max_abs_h == 0 {
        return objs;
    }

    if max_abs_h <= (i32::MAX as u32) / 64 {
        let chunk_nodes = ((i32::MAX as u32) / max_abs_h).clamp(1, 1 << 20) as usize;
        let base = phases.as_ptr() as *const u16;
        let mut node_start = 0usize;
        for chunk in fields.chunks(chunk_nodes) {
            let mut f_buf = [0i32; 16];
            unsafe {
                let v_qturn = vdupq_n_u16(U16_QUARTER_TURN);
                let mut f0 = vdupq_n_s32(0);
                let mut f1 = vdupq_n_s32(0);
                let mut f2 = vdupq_n_s32(0);
                let mut f3 = vdupq_n_s32(0);
                for (off, &h) in chunk.iter().enumerate() {
                    if h == 0 {
                        continue;
                    }
                    let i = node_start + off;
                    let p_ptr = base.add(i * 16);
                    let h_pos = vdupq_n_s32(h);
                    let h_neg = vnegq_s32(h_pos);

                    let p_lo = vld1q_u16(p_ptr);
                    let is_neg_lo = vreinterpretq_s16_u16(vcltzq_s16(vreinterpretq_s16_u16(
                        vaddq_u16(p_lo, v_qturn),
                    )));
                    let m0 = vreinterpretq_u32_s32(vmovl_s16(vget_low_s16(is_neg_lo)));
                    let m1 = vreinterpretq_u32_s32(vmovl_high_s16(is_neg_lo));
                    f0 = vaddq_s32(f0, vbslq_s32(m0, h_pos, h_neg));
                    f1 = vaddq_s32(f1, vbslq_s32(m1, h_pos, h_neg));

                    let p_hi = vld1q_u16(p_ptr.add(8));
                    let is_neg_hi = vreinterpretq_s16_u16(vcltzq_s16(vreinterpretq_s16_u16(
                        vaddq_u16(p_hi, v_qturn),
                    )));
                    let m2 = vreinterpretq_u32_s32(vmovl_s16(vget_low_s16(is_neg_hi)));
                    let m3 = vreinterpretq_u32_s32(vmovl_high_s16(is_neg_hi));
                    f2 = vaddq_s32(f2, vbslq_s32(m2, h_pos, h_neg));
                    f3 = vaddq_s32(f3, vbslq_s32(m3, h_pos, h_neg));
                }
                vst1q_s32(f_buf.as_mut_ptr(), f0);
                vst1q_s32(f_buf.as_mut_ptr().add(4), f1);
                vst1q_s32(f_buf.as_mut_ptr().add(8), f2);
                vst1q_s32(f_buf.as_mut_ptr().add(12), f3);
            }
            for lane in 0..16 {
                objs[lane] += i64::from(f_buf[lane]);
            }
            node_start += chunk.len();
        }
    } else {
        for (i, &h) in fields.iter().enumerate() {
            if h == 0 {
                continue;
            }
            let h64 = i64::from(h);
            let pi = phases[i].0;
            for lane in 0..16 {
                objs[lane] += if s1_pinned_bit_is_pos(pi[lane]) {
                    -h64
                } else {
                    h64
                };
            }
        }
    }
    objs
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_endian = "little"))))]
pub(super) fn unpack_binarize_pinned_w8_portable(
    phases: &[Lane8],
    dst_phases: &mut [&mut [u16]; 8],
    dst_bits: &mut [&mut [u64]; 8],
) {
    unpack_binarize_pinned_w8_portable_inner::<true>(phases, dst_phases, dst_bits);
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_endian = "little"))))]
pub(super) fn binarize_pinned_w8_portable(phases: &[Lane8], dst_bits: &mut [&mut [u64]; 8]) {
    let mut empty: [&mut [u16]; 8] = Default::default();
    unpack_binarize_pinned_w8_portable_inner::<false>(phases, &mut empty, dst_bits);
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_endian = "little"))))]
pub(super) fn unpack_binarize_pinned_w8_portable_inner<const WRITE_PHASES: bool>(
    phases: &[Lane8],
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
            let p = lane_vec.0[lane];
            if WRITE_PHASES {
                dst_phases[lane][i] = p;
            }
            if s1_pinned_bit_is_pos(p) {
                bits[word_idx] |= bit_mask;
            }
        }
    }
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_endian = "little"))))]
pub(super) fn unpack_binarize_pinned_w16_portable(
    phases: &[Lane16],
    dst_phases: &mut [&mut [u16]; 16],
    dst_bits: &mut [&mut [u64]; 16],
) {
    unpack_binarize_pinned_w16_portable_inner::<true>(phases, dst_phases, dst_bits);
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_endian = "little"))))]
pub(super) fn binarize_pinned_w16_portable(phases: &[Lane16], dst_bits: &mut [&mut [u64]; 16]) {
    let mut empty: [&mut [u16]; 16] = Default::default();
    unpack_binarize_pinned_w16_portable_inner::<false>(phases, &mut empty, dst_bits);
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_endian = "little"))))]
pub(super) fn unpack_binarize_pinned_w16_portable_inner<const WRITE_PHASES: bool>(
    phases: &[Lane16],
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
            let p = lane_vec.0[lane];
            if WRITE_PHASES {
                dst_phases[lane][i] = p;
            }
            if s1_pinned_bit_is_pos(p) {
                bits[word_idx] |= bit_mask;
            }
        }
    }
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_endian = "little"))))]
pub(super) fn pinned_axis_obj_w8_portable(phases: &[Lane8], graph: &Graph) -> [i64; 8] {
    let mut pair_cut = [0i64; 8];
    for &(u, v, w) in graph.edges() {
        let pu = phases[u as usize].0;
        let pv = phases[v as usize].0;
        let w64 = i64::from(w);
        for lane in 0..8 {
            if s1_pinned_bit_is_pos(pu[lane]) != s1_pinned_bit_is_pos(pv[lane]) {
                pair_cut[lane] += w64;
            }
        }
    }
    let fields = graph.fields();
    if fields.is_empty() {
        return pair_cut;
    }
    let mut objs = [0i64; 8];
    for lane in 0..8 {
        objs[lane] = pair_cut[lane] << 1;
    }
    for (i, &h) in fields.iter().enumerate() {
        if h == 0 {
            continue;
        }
        let h64 = i64::from(h);
        let pi = phases[i].0;
        for lane in 0..8 {
            objs[lane] += if s1_pinned_bit_is_pos(pi[lane]) {
                -h64
            } else {
                h64
            };
        }
    }
    objs
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_endian = "little"))))]
pub(super) fn pinned_axis_obj_w16_portable(phases: &[Lane16], graph: &Graph) -> [i64; 16] {
    let mut pair_cut = [0i64; 16];
    for &(u, v, w) in graph.edges() {
        let pu = phases[u as usize].0;
        let pv = phases[v as usize].0;
        let w64 = i64::from(w);
        for lane in 0..16 {
            if s1_pinned_bit_is_pos(pu[lane]) != s1_pinned_bit_is_pos(pv[lane]) {
                pair_cut[lane] += w64;
            }
        }
    }
    let fields = graph.fields();
    if fields.is_empty() {
        return pair_cut;
    }
    let mut objs = [0i64; 16];
    for lane in 0..16 {
        objs[lane] = pair_cut[lane] << 1;
    }
    for (i, &h) in fields.iter().enumerate() {
        if h == 0 {
            continue;
        }
        let h64 = i64::from(h);
        let pi = phases[i].0;
        for lane in 0..16 {
            objs[lane] += if s1_pinned_bit_is_pos(pi[lane]) {
                -h64
            } else {
                h64
            };
        }
    }
    objs
}

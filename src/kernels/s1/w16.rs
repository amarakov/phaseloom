use super::layout::{for_class_idx, Lane16, Node4U16, Node4U32, Node6U16, Node6U32};
#[cfg(target_arch = "aarch64")]
use super::w8::scale_i32x4_pair_f64_to_u16x8;
use crate::graph::{ColorClassRef, INDEX_MASK_U32};
#[cfg(not(target_arch = "aarch64"))]
use crate::graph::SIGN_BIT_U32;

#[inline(always)]
pub(super) fn color_step_deg4_u16_w16(
    phases: &mut [Lane16],
    indices: &[u16],
    nodes: &[Node4U16],
    pos_delta: u16,
) {
    assert_eq!(indices.len(), nodes.len());
    #[cfg(target_arch = "aarch64")]
    {
        debug_assert!(indices.iter().all(|&i| (i as usize) < phases.len()));
        debug_assert!(nodes
            .iter()
            .all(|nd| nd.nbr.iter().all(|&j| (j as usize) < phases.len())));
        unsafe {
            use std::arch::aarch64::*;
            let v_neg2step = vdupq_n_u16(pos_delta.wrapping_neg().wrapping_shl(1));
            let v_neg4step = vdupq_n_u16(pos_delta.wrapping_neg().wrapping_shl(2));
            let base = phases.as_mut_ptr() as *mut u16;
            for (&idx_u16, node) in indices.iter().zip(nodes.iter()) {
                let pi_ptr = base.add((idx_u16 as usize) * 16);
                let pi_lo = vld1q_u16(pi_ptr);
                let pi_hi = vld1q_u16(pi_ptr.add(8));
                let signs = vld1_u16(node.sign.as_ptr());

                let s0 = vdupq_lane_u16::<0>(signs);
                let s1 = vdupq_lane_u16::<1>(signs);
                let s2 = vdupq_lane_u16::<2>(signs);
                let s3 = vdupq_lane_u16::<3>(signs);

                let n0 = base.add((node.nbr[0] as usize) * 16);
                let n1 = base.add((node.nbr[1] as usize) * 16);
                let n2 = base.add((node.nbr[2] as usize) * 16);
                let n3 = base.add((node.nbr[3] as usize) * 16);

                let m0_lo = veorq_u16(
                    vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n0), pi_lo))),
                    s0,
                );
                let m1_lo = veorq_u16(
                    vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n1), pi_lo))),
                    s1,
                );
                let m2_lo = veorq_u16(
                    vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n2), pi_lo))),
                    s2,
                );
                let m3_lo = veorq_u16(
                    vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n3), pi_lo))),
                    s3,
                );

                let m0_hi = veorq_u16(
                    vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
                        vld1q_u16(n0.add(8)),
                        pi_hi,
                    ))),
                    s0,
                );
                let m1_hi = veorq_u16(
                    vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
                        vld1q_u16(n1.add(8)),
                        pi_hi,
                    ))),
                    s1,
                );
                let m2_hi = veorq_u16(
                    vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
                        vld1q_u16(n2.add(8)),
                        pi_hi,
                    ))),
                    s2,
                );
                let m3_hi = veorq_u16(
                    vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
                        vld1q_u16(n3.add(8)),
                        pi_hi,
                    ))),
                    s3,
                );

                let c_lo = vaddq_u16(vaddq_u16(m0_lo, m1_lo), vaddq_u16(m2_lo, m3_lo));
                let c_hi = vaddq_u16(vaddq_u16(m0_hi, m1_hi), vaddq_u16(m2_hi, m3_hi));
                let net_lo = vmlaq_u16(v_neg4step, c_lo, v_neg2step);
                let net_hi = vmlaq_u16(v_neg4step, c_hi, v_neg2step);
                vst1q_u16(pi_ptr, vaddq_u16(pi_lo, net_lo));
                vst1q_u16(pi_ptr.add(8), vaddq_u16(pi_hi, net_hi));
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let neg_delta = pos_delta.wrapping_neg();
        for (&idx_u16, node) in indices.iter().zip(nodes.iter()) {
            let i = idx_u16 as usize;
            let pi = phases[i].0;
            let mut out = pi;
            for k in 0..4 {
                let pj = phases[node.nbr[k] as usize].0;
                let neg_w = node.sign[k] != 0;
                for lane in 0..16 {
                    let diff = pj[lane].wrapping_sub(pi[lane]);
                    let take_pos = ((diff as i16) < 0) ^ neg_w;
                    out[lane] =
                        out[lane].wrapping_add(if take_pos { pos_delta } else { neg_delta });
                }
            }
            phases[i].0 = out;
        }
    }
}

#[inline(always)]
pub(super) fn color_step_deg4_u32_w16(
    phases: &mut [Lane16],
    indices: &[u32],
    nodes: &[Node4U32],
    pos_delta: u16,
) {
    assert_eq!(indices.len(), nodes.len());
    #[cfg(target_arch = "aarch64")]
    {
        debug_assert!(indices.iter().all(|&i| (i as usize) < phases.len()));
        debug_assert!(nodes
            .iter()
            .all(|nd| nd.nbr.iter().all(|&j| (j as usize) < phases.len())));
        unsafe {
            use std::arch::aarch64::*;
            let v_neg2step = vdupq_n_u16(pos_delta.wrapping_neg().wrapping_shl(1));
            let v_neg4step = vdupq_n_u16(pos_delta.wrapping_neg().wrapping_shl(2));
            let base = phases.as_mut_ptr() as *mut u16;
            for (&idx_u32, node) in indices.iter().zip(nodes.iter()) {
                let pi_ptr = base.add((idx_u32 as usize) * 16);
                let pi_lo = vld1q_u16(pi_ptr);
                let pi_hi = vld1q_u16(pi_ptr.add(8));
                let signs = vld1_u16(node.sign.as_ptr());

                let s0 = vdupq_lane_u16::<0>(signs);
                let s1 = vdupq_lane_u16::<1>(signs);
                let s2 = vdupq_lane_u16::<2>(signs);
                let s3 = vdupq_lane_u16::<3>(signs);

                let n0 = base.add((node.nbr[0] as usize) * 16);
                let n1 = base.add((node.nbr[1] as usize) * 16);
                let n2 = base.add((node.nbr[2] as usize) * 16);
                let n3 = base.add((node.nbr[3] as usize) * 16);

                let m0_lo = veorq_u16(
                    vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n0), pi_lo))),
                    s0,
                );
                let m1_lo = veorq_u16(
                    vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n1), pi_lo))),
                    s1,
                );
                let m2_lo = veorq_u16(
                    vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n2), pi_lo))),
                    s2,
                );
                let m3_lo = veorq_u16(
                    vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n3), pi_lo))),
                    s3,
                );

                let m0_hi = veorq_u16(
                    vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
                        vld1q_u16(n0.add(8)),
                        pi_hi,
                    ))),
                    s0,
                );
                let m1_hi = veorq_u16(
                    vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
                        vld1q_u16(n1.add(8)),
                        pi_hi,
                    ))),
                    s1,
                );
                let m2_hi = veorq_u16(
                    vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
                        vld1q_u16(n2.add(8)),
                        pi_hi,
                    ))),
                    s2,
                );
                let m3_hi = veorq_u16(
                    vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
                        vld1q_u16(n3.add(8)),
                        pi_hi,
                    ))),
                    s3,
                );

                let c_lo = vaddq_u16(vaddq_u16(m0_lo, m1_lo), vaddq_u16(m2_lo, m3_lo));
                let c_hi = vaddq_u16(vaddq_u16(m0_hi, m1_hi), vaddq_u16(m2_hi, m3_hi));
                let net_lo = vmlaq_u16(v_neg4step, c_lo, v_neg2step);
                let net_hi = vmlaq_u16(v_neg4step, c_hi, v_neg2step);
                vst1q_u16(pi_ptr, vaddq_u16(pi_lo, net_lo));
                vst1q_u16(pi_ptr.add(8), vaddq_u16(pi_hi, net_hi));
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let neg_delta = pos_delta.wrapping_neg();
        for (&idx_u32, node) in indices.iter().zip(nodes.iter()) {
            let i = idx_u32 as usize;
            let pi = phases[i].0;
            let mut out = pi;
            for k in 0..4 {
                let pj = phases[node.nbr[k] as usize].0;
                let neg_w = node.sign[k] != 0;
                for lane in 0..16 {
                    let diff = pj[lane].wrapping_sub(pi[lane]);
                    let take_pos = ((diff as i16) < 0) ^ neg_w;
                    out[lane] =
                        out[lane].wrapping_add(if take_pos { pos_delta } else { neg_delta });
                }
            }
            phases[i].0 = out;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn deg4_ref_step_node_w16(
    base: *mut u16,
    ui: usize,
    row: &[u32; 4],
    v_neg2step: std::arch::aarch64::uint16x8_t,
    v_neg4step: std::arch::aarch64::uint16x8_t,
) {
    use std::arch::aarch64::*;
    let pi_ptr = base.add(ui * 16);
    let pi_lo = vld1q_u16(pi_ptr);
    let pi_hi = vld1q_u16(pi_ptr.add(8));
    let raw_v = vld1q_u32(row.as_ptr());
    let signs = vmovn_u32(vreinterpretq_u32_s32(vshrq_n_s32::<31>(
        vreinterpretq_s32_u32(raw_v),
    )));

    let s0 = vdupq_lane_u16::<0>(signs);
    let s1 = vdupq_lane_u16::<1>(signs);
    let s2 = vdupq_lane_u16::<2>(signs);
    let s3 = vdupq_lane_u16::<3>(signs);

    let n0 = base.add(((row[0] & INDEX_MASK_U32) as usize) * 16);
    let n1 = base.add(((row[1] & INDEX_MASK_U32) as usize) * 16);
    let n2 = base.add(((row[2] & INDEX_MASK_U32) as usize) * 16);
    let n3 = base.add(((row[3] & INDEX_MASK_U32) as usize) * 16);

    let m0_lo = veorq_u16(
        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n0), pi_lo))),
        s0,
    );
    let m1_lo = veorq_u16(
        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n1), pi_lo))),
        s1,
    );
    let m2_lo = veorq_u16(
        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n2), pi_lo))),
        s2,
    );
    let m3_lo = veorq_u16(
        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n3), pi_lo))),
        s3,
    );

    let m0_hi = veorq_u16(
        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
            vld1q_u16(n0.add(8)),
            pi_hi,
        ))),
        s0,
    );
    let m1_hi = veorq_u16(
        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
            vld1q_u16(n1.add(8)),
            pi_hi,
        ))),
        s1,
    );
    let m2_hi = veorq_u16(
        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
            vld1q_u16(n2.add(8)),
            pi_hi,
        ))),
        s2,
    );
    let m3_hi = veorq_u16(
        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
            vld1q_u16(n3.add(8)),
            pi_hi,
        ))),
        s3,
    );

    let c_lo = vaddq_u16(vaddq_u16(m0_lo, m1_lo), vaddq_u16(m2_lo, m3_lo));
    let c_hi = vaddq_u16(vaddq_u16(m0_hi, m1_hi), vaddq_u16(m2_hi, m3_hi));
    let net_lo = vmlaq_u16(v_neg4step, c_lo, v_neg2step);
    let net_hi = vmlaq_u16(v_neg4step, c_hi, v_neg2step);
    vst1q_u16(pi_ptr, vaddq_u16(pi_lo, net_lo));
    vst1q_u16(pi_ptr.add(8), vaddq_u16(pi_hi, net_hi));
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn deg4_ref_step_node_w16_scalar(
    phases: &mut [Lane16],
    ui: usize,
    row: &[u32; 4],
    pos_delta: u16,
    neg_delta: u16,
) {
    let pi = phases[ui].0;
    let mut out = pi;
    for &entry in row {
        let pj = phases[(entry & INDEX_MASK_U32) as usize].0;
        let neg_w = (entry & SIGN_BIT_U32) != 0;
        for lane in 0..16 {
            let diff = pj[lane].wrapping_sub(pi[lane]);
            let take_pos = ((diff as i16) < 0) ^ neg_w;
            out[lane] = out[lane].wrapping_add(if take_pos { pos_delta } else { neg_delta });
        }
    }
    phases[ui].0 = out;
}

#[inline(always)]
pub(super) fn color_step_deg4_ref_w16(
    phases: &mut [Lane16],
    class: ColorClassRef<'_>,
    adj4: &[[u32; 4]],
    pos_delta: u16,
) {
    assert_eq!(adj4.len(), phases.len());
    #[cfg(target_arch = "aarch64")]
    {
        #[cfg(debug_assertions)]
        class.for_each_usize(|ui| {
            debug_assert!(ui < phases.len());
            debug_assert!(adj4[ui]
                .iter()
                .all(|&e| ((e & INDEX_MASK_U32) as usize) < phases.len()));
        });
        unsafe {
            use std::arch::aarch64::*;
            let v_neg2step = vdupq_n_u16(pos_delta.wrapping_neg().wrapping_shl(1));
            let v_neg4step = vdupq_n_u16(pos_delta.wrapping_neg().wrapping_shl(2));
            let base = phases.as_mut_ptr() as *mut u16;
            match class {
                ColorClassRef::Range { start, len } => {
                    let s = start as usize;
                    let e = s + len as usize;
                    for (off, row) in adj4[s..e].iter().enumerate() {
                        deg4_ref_step_node_w16(base, s + off, row, v_neg2step, v_neg4step);
                    }
                }
                ColorClassRef::Slice(verts) => {
                    for &u in verts {
                        let ui = u as usize;
                        deg4_ref_step_node_w16(base, ui, &adj4[ui], v_neg2step, v_neg4step);
                    }
                }
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let neg_delta = pos_delta.wrapping_neg();
        match class {
            ColorClassRef::Range { start, len } => {
                let s = start as usize;
                let e = s + len as usize;
                for (off, row) in adj4[s..e].iter().enumerate() {
                    deg4_ref_step_node_w16_scalar(phases, s + off, row, pos_delta, neg_delta);
                }
            }
            ColorClassRef::Slice(verts) => {
                for &u in verts {
                    let ui = u as usize;
                    deg4_ref_step_node_w16_scalar(phases, ui, &adj4[ui], pos_delta, neg_delta);
                }
            }
        }
    }
}

#[inline(always)]
pub(super) fn color_step_deg6_u16_w16(
    phases: &mut [Lane16],
    indices: &[u16],
    nodes: &[Node6U16],
    pos_delta: u16,
    uniform_deg6: bool,
) {
    assert_eq!(indices.len(), nodes.len());
    #[cfg(target_arch = "aarch64")]
    {
        debug_assert!(indices.iter().all(|&i| (i as usize) < phases.len()));
        debug_assert!(nodes
            .iter()
            .all(|nd| nd.nbr.iter().all(|&j| (j as usize) < phases.len())));
        unsafe {
            use std::arch::aarch64::*;
            let v_pos = vdupq_n_u16(pos_delta);
            let v_neg2step = vdupq_n_u16(pos_delta.wrapping_neg().wrapping_shl(1));
            let v_neg6step = vdupq_n_u16(pos_delta.wrapping_neg().wrapping_mul(6));
            let base = phases.as_mut_ptr() as *mut u16;
            if uniform_deg6 {
                for (&idx_u16, node) in indices.iter().zip(nodes.iter()) {
                    let pi_ptr = base.add((idx_u16 as usize) * 16);
                    let pi_lo = vld1q_u16(pi_ptr);
                    let pi_hi = vld1q_u16(pi_ptr.add(8));
                    let signs = vld1q_u16(node.sign.as_ptr());

                    let s0 = vdupq_laneq_u16::<0>(signs);
                    let s1 = vdupq_laneq_u16::<1>(signs);
                    let s2 = vdupq_laneq_u16::<2>(signs);
                    let s3 = vdupq_laneq_u16::<3>(signs);
                    let s4 = vdupq_laneq_u16::<4>(signs);
                    let s5 = vdupq_laneq_u16::<5>(signs);

                    let n0 = base.add((node.nbr[0] as usize) * 16);
                    let n1 = base.add((node.nbr[1] as usize) * 16);
                    let n2 = base.add((node.nbr[2] as usize) * 16);
                    let n3 = base.add((node.nbr[3] as usize) * 16);
                    let n4 = base.add((node.nbr[4] as usize) * 16);
                    let n5 = base.add((node.nbr[5] as usize) * 16);

                    let m0_lo = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n0), pi_lo))),
                        s0,
                    );
                    let m1_lo = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n1), pi_lo))),
                        s1,
                    );
                    let m2_lo = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n2), pi_lo))),
                        s2,
                    );
                    let m3_lo = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n3), pi_lo))),
                        s3,
                    );
                    let m4_lo = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n4), pi_lo))),
                        s4,
                    );
                    let m5_lo = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n5), pi_lo))),
                        s5,
                    );

                    let m0_hi = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
                            vld1q_u16(n0.add(8)),
                            pi_hi,
                        ))),
                        s0,
                    );
                    let m1_hi = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
                            vld1q_u16(n1.add(8)),
                            pi_hi,
                        ))),
                        s1,
                    );
                    let m2_hi = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
                            vld1q_u16(n2.add(8)),
                            pi_hi,
                        ))),
                        s2,
                    );
                    let m3_hi = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
                            vld1q_u16(n3.add(8)),
                            pi_hi,
                        ))),
                        s3,
                    );
                    let m4_hi = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
                            vld1q_u16(n4.add(8)),
                            pi_hi,
                        ))),
                        s4,
                    );
                    let m5_hi = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
                            vld1q_u16(n5.add(8)),
                            pi_hi,
                        ))),
                        s5,
                    );

                    let c_lo = vaddq_u16(
                        vaddq_u16(vaddq_u16(m0_lo, m1_lo), vaddq_u16(m2_lo, m3_lo)),
                        vaddq_u16(m4_lo, m5_lo),
                    );
                    let c_hi = vaddq_u16(
                        vaddq_u16(vaddq_u16(m0_hi, m1_hi), vaddq_u16(m2_hi, m3_hi)),
                        vaddq_u16(m4_hi, m5_hi),
                    );
                    let net_lo = vmlaq_u16(v_neg6step, c_lo, v_neg2step);
                    let net_hi = vmlaq_u16(v_neg6step, c_hi, v_neg2step);
                    vst1q_u16(pi_ptr, vaddq_u16(pi_lo, net_lo));
                    vst1q_u16(pi_ptr.add(8), vaddq_u16(pi_hi, net_hi));
                }
            } else {
                for (&idx_u16, node) in indices.iter().zip(nodes.iter()) {
                    let pi_ptr = base.add((idx_u16 as usize) * 16);
                    let pi_lo = vld1q_u16(pi_ptr);
                    let pi_hi = vld1q_u16(pi_ptr.add(8));
                    let signs = vld1q_u16(node.sign.as_ptr());

                    let s0 = vdupq_laneq_u16::<0>(signs);
                    let s1 = vdupq_laneq_u16::<1>(signs);
                    let s2 = vdupq_laneq_u16::<2>(signs);
                    let s3 = vdupq_laneq_u16::<3>(signs);
                    let s4 = vdupq_laneq_u16::<4>(signs);
                    let s5 = vdupq_laneq_u16::<5>(signs);

                    let n0 = base.add((node.nbr[0] as usize) * 16);
                    let n1 = base.add((node.nbr[1] as usize) * 16);
                    let n2 = base.add((node.nbr[2] as usize) * 16);
                    let n3 = base.add((node.nbr[3] as usize) * 16);
                    let n4 = base.add((node.nbr[4] as usize) * 16);
                    let n5 = base.add((node.nbr[5] as usize) * 16);

                    let m0_lo = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n0), pi_lo))),
                        s0,
                    );
                    let m1_lo = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n1), pi_lo))),
                        s1,
                    );
                    let m2_lo = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n2), pi_lo))),
                        s2,
                    );
                    let m3_lo = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n3), pi_lo))),
                        s3,
                    );
                    let m4_lo = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n4), pi_lo))),
                        s4,
                    );
                    let m5_lo = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n5), pi_lo))),
                        s5,
                    );

                    let m0_hi = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
                            vld1q_u16(n0.add(8)),
                            pi_hi,
                        ))),
                        s0,
                    );
                    let m1_hi = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
                            vld1q_u16(n1.add(8)),
                            pi_hi,
                        ))),
                        s1,
                    );
                    let m2_hi = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
                            vld1q_u16(n2.add(8)),
                            pi_hi,
                        ))),
                        s2,
                    );
                    let m3_hi = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
                            vld1q_u16(n3.add(8)),
                            pi_hi,
                        ))),
                        s3,
                    );
                    let m4_hi = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
                            vld1q_u16(n4.add(8)),
                            pi_hi,
                        ))),
                        s4,
                    );
                    let m5_hi = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
                            vld1q_u16(n5.add(8)),
                            pi_hi,
                        ))),
                        s5,
                    );

                    let c_lo = vaddq_u16(
                        vaddq_u16(vaddq_u16(m0_lo, m1_lo), vaddq_u16(m2_lo, m3_lo)),
                        vaddq_u16(m4_lo, m5_lo),
                    );
                    let c_hi = vaddq_u16(
                        vaddq_u16(vaddq_u16(m0_hi, m1_hi), vaddq_u16(m2_hi, m3_hi)),
                        vaddq_u16(m4_hi, m5_hi),
                    );
                    let v_neg_d = vmulq_u16(vdupq_laneq_u16::<6>(signs), v_pos);
                    let net_lo = vmlaq_u16(v_neg_d, c_lo, v_neg2step);
                    let net_hi = vmlaq_u16(v_neg_d, c_hi, v_neg2step);
                    vst1q_u16(pi_ptr, vaddq_u16(pi_lo, net_lo));
                    vst1q_u16(pi_ptr.add(8), vaddq_u16(pi_hi, net_hi));
                }
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = uniform_deg6;
        let neg_delta = pos_delta.wrapping_neg();
        for (&idx_u16, node) in indices.iter().zip(nodes.iter()) {
            let i = idx_u16 as usize;
            let pi = phases[i].0;
            let mut out = pi;
            let deg = node.sign[7] as usize;
            for k in 0..deg {
                let pj = phases[node.nbr[k] as usize].0;
                let neg_w = node.sign[k] != 0;
                for lane in 0..16 {
                    let diff = pj[lane].wrapping_sub(pi[lane]);
                    let take_pos = ((diff as i16) < 0) ^ neg_w;
                    out[lane] =
                        out[lane].wrapping_add(if take_pos { pos_delta } else { neg_delta });
                }
            }
            phases[i].0 = out;
        }
    }
}

#[inline(always)]
pub(super) fn color_step_deg6_u32_w16(
    phases: &mut [Lane16],
    indices: &[u32],
    nodes: &[Node6U32],
    pos_delta: u16,
    uniform_deg6: bool,
) {
    assert_eq!(indices.len(), nodes.len());
    #[cfg(target_arch = "aarch64")]
    {
        debug_assert!(indices.iter().all(|&i| (i as usize) < phases.len()));
        debug_assert!(nodes
            .iter()
            .all(|nd| nd.nbr.iter().all(|&j| (j as usize) < phases.len())));
        unsafe {
            use std::arch::aarch64::*;
            let v_pos = vdupq_n_u16(pos_delta);
            let v_neg2step = vdupq_n_u16(pos_delta.wrapping_neg().wrapping_shl(1));
            let v_neg6step = vdupq_n_u16(pos_delta.wrapping_neg().wrapping_mul(6));
            let base = phases.as_mut_ptr() as *mut u16;
            if uniform_deg6 {
                for (&idx_u32, node) in indices.iter().zip(nodes.iter()) {
                    let pi_ptr = base.add((idx_u32 as usize) * 16);
                    let pi_lo = vld1q_u16(pi_ptr);
                    let pi_hi = vld1q_u16(pi_ptr.add(8));
                    let signs = vld1q_u16(node.sign.as_ptr());

                    let s0 = vdupq_laneq_u16::<0>(signs);
                    let s1 = vdupq_laneq_u16::<1>(signs);
                    let s2 = vdupq_laneq_u16::<2>(signs);
                    let s3 = vdupq_laneq_u16::<3>(signs);
                    let s4 = vdupq_laneq_u16::<4>(signs);
                    let s5 = vdupq_laneq_u16::<5>(signs);

                    let n0 = base.add((node.nbr[0] as usize) * 16);
                    let n1 = base.add((node.nbr[1] as usize) * 16);
                    let n2 = base.add((node.nbr[2] as usize) * 16);
                    let n3 = base.add((node.nbr[3] as usize) * 16);
                    let n4 = base.add((node.nbr[4] as usize) * 16);
                    let n5 = base.add((node.nbr[5] as usize) * 16);

                    let m0_lo = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n0), pi_lo))),
                        s0,
                    );
                    let m1_lo = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n1), pi_lo))),
                        s1,
                    );
                    let m2_lo = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n2), pi_lo))),
                        s2,
                    );
                    let m3_lo = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n3), pi_lo))),
                        s3,
                    );
                    let m4_lo = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n4), pi_lo))),
                        s4,
                    );
                    let m5_lo = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n5), pi_lo))),
                        s5,
                    );

                    let m0_hi = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
                            vld1q_u16(n0.add(8)),
                            pi_hi,
                        ))),
                        s0,
                    );
                    let m1_hi = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
                            vld1q_u16(n1.add(8)),
                            pi_hi,
                        ))),
                        s1,
                    );
                    let m2_hi = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
                            vld1q_u16(n2.add(8)),
                            pi_hi,
                        ))),
                        s2,
                    );
                    let m3_hi = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
                            vld1q_u16(n3.add(8)),
                            pi_hi,
                        ))),
                        s3,
                    );
                    let m4_hi = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
                            vld1q_u16(n4.add(8)),
                            pi_hi,
                        ))),
                        s4,
                    );
                    let m5_hi = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
                            vld1q_u16(n5.add(8)),
                            pi_hi,
                        ))),
                        s5,
                    );

                    let c_lo = vaddq_u16(
                        vaddq_u16(vaddq_u16(m0_lo, m1_lo), vaddq_u16(m2_lo, m3_lo)),
                        vaddq_u16(m4_lo, m5_lo),
                    );
                    let c_hi = vaddq_u16(
                        vaddq_u16(vaddq_u16(m0_hi, m1_hi), vaddq_u16(m2_hi, m3_hi)),
                        vaddq_u16(m4_hi, m5_hi),
                    );
                    let net_lo = vmlaq_u16(v_neg6step, c_lo, v_neg2step);
                    let net_hi = vmlaq_u16(v_neg6step, c_hi, v_neg2step);
                    vst1q_u16(pi_ptr, vaddq_u16(pi_lo, net_lo));
                    vst1q_u16(pi_ptr.add(8), vaddq_u16(pi_hi, net_hi));
                }
            } else {
                for (&idx_u32, node) in indices.iter().zip(nodes.iter()) {
                    let pi_ptr = base.add((idx_u32 as usize) * 16);
                    let pi_lo = vld1q_u16(pi_ptr);
                    let pi_hi = vld1q_u16(pi_ptr.add(8));
                    let signs = vld1q_u16(node.sign.as_ptr());

                    let s0 = vdupq_laneq_u16::<0>(signs);
                    let s1 = vdupq_laneq_u16::<1>(signs);
                    let s2 = vdupq_laneq_u16::<2>(signs);
                    let s3 = vdupq_laneq_u16::<3>(signs);
                    let s4 = vdupq_laneq_u16::<4>(signs);
                    let s5 = vdupq_laneq_u16::<5>(signs);

                    let n0 = base.add((node.nbr[0] as usize) * 16);
                    let n1 = base.add((node.nbr[1] as usize) * 16);
                    let n2 = base.add((node.nbr[2] as usize) * 16);
                    let n3 = base.add((node.nbr[3] as usize) * 16);
                    let n4 = base.add((node.nbr[4] as usize) * 16);
                    let n5 = base.add((node.nbr[5] as usize) * 16);

                    let m0_lo = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n0), pi_lo))),
                        s0,
                    );
                    let m1_lo = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n1), pi_lo))),
                        s1,
                    );
                    let m2_lo = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n2), pi_lo))),
                        s2,
                    );
                    let m3_lo = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n3), pi_lo))),
                        s3,
                    );
                    let m4_lo = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n4), pi_lo))),
                        s4,
                    );
                    let m5_lo = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(n5), pi_lo))),
                        s5,
                    );

                    let m0_hi = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
                            vld1q_u16(n0.add(8)),
                            pi_hi,
                        ))),
                        s0,
                    );
                    let m1_hi = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
                            vld1q_u16(n1.add(8)),
                            pi_hi,
                        ))),
                        s1,
                    );
                    let m2_hi = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
                            vld1q_u16(n2.add(8)),
                            pi_hi,
                        ))),
                        s2,
                    );
                    let m3_hi = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
                            vld1q_u16(n3.add(8)),
                            pi_hi,
                        ))),
                        s3,
                    );
                    let m4_hi = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
                            vld1q_u16(n4.add(8)),
                            pi_hi,
                        ))),
                        s4,
                    );
                    let m5_hi = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
                            vld1q_u16(n5.add(8)),
                            pi_hi,
                        ))),
                        s5,
                    );

                    let c_lo = vaddq_u16(
                        vaddq_u16(vaddq_u16(m0_lo, m1_lo), vaddq_u16(m2_lo, m3_lo)),
                        vaddq_u16(m4_lo, m5_lo),
                    );
                    let c_hi = vaddq_u16(
                        vaddq_u16(vaddq_u16(m0_hi, m1_hi), vaddq_u16(m2_hi, m3_hi)),
                        vaddq_u16(m4_hi, m5_hi),
                    );
                    let v_neg_d = vmulq_u16(vdupq_laneq_u16::<6>(signs), v_pos);
                    let net_lo = vmlaq_u16(v_neg_d, c_lo, v_neg2step);
                    let net_hi = vmlaq_u16(v_neg_d, c_hi, v_neg2step);
                    vst1q_u16(pi_ptr, vaddq_u16(pi_lo, net_lo));
                    vst1q_u16(pi_ptr.add(8), vaddq_u16(pi_hi, net_hi));
                }
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = uniform_deg6;
        let neg_delta = pos_delta.wrapping_neg();
        for (&idx_u32, node) in indices.iter().zip(nodes.iter()) {
            let i = idx_u32 as usize;
            let pi = phases[i].0;
            let mut out = pi;
            let deg = node.sign[7] as usize;
            for k in 0..deg {
                let pj = phases[node.nbr[k] as usize].0;
                let neg_w = node.sign[k] != 0;
                for lane in 0..16 {
                    let diff = pj[lane].wrapping_sub(pi[lane]);
                    let take_pos = ((diff as i16) < 0) ^ neg_w;
                    out[lane] =
                        out[lane].wrapping_add(if take_pos { pos_delta } else { neg_delta });
                }
            }
            phases[i].0 = out;
        }
    }
}

#[inline(always)]
pub(super) fn color_step_csr_w16(
    phases: &mut [Lane16],
    indices: ColorClassRef<'_>,
    offsets: &[u32],
    nbr_idx: &[u32],
    nbr_w: &[i8],
    step_u16: u16,
) {
    assert!(offsets.len() > phases.len() || phases.is_empty());
    assert_eq!(nbr_idx.len(), nbr_w.len());
    #[cfg(target_arch = "aarch64")]
    {
        #[cfg(debug_assertions)]
        indices.for_each_usize(|i| debug_assert!(i < phases.len()));
        debug_assert!(nbr_idx.iter().all(|&j| (j as usize) < phases.len()));
        unsafe {
            use std::arch::aarch64::*;
            let v_step = vdupq_n_u16(step_u16);
            let base = phases.as_mut_ptr() as *mut u16;
            for_class_idx!(indices, i, {
                let pi_ptr = base.add(i * 16);
                let pi_lo = vld1q_u16(pi_ptr);
                let pi_hi = vld1q_u16(pi_ptr.add(8));
                let mut acc_lo = vdupq_n_u16(0);
                let mut acc_hi = vdupq_n_u16(0);
                let mut w_sum = 0u16;
                let lo = *offsets.get_unchecked(i) as usize;
                let hi = *offsets.get_unchecked(i + 1) as usize;
                for e in lo..hi {
                    let j = *nbr_idx.get_unchecked(e) as usize;
                    let w_u16 = (*nbr_w.get_unchecked(e) as i16) as u16;
                    w_sum = w_sum.wrapping_add(w_u16);
                    let v_w = vdupq_n_u16(w_u16);
                    let pj_ptr = base.add(j * 16);
                    let pj_lo = vld1q_u16(pj_ptr);
                    let pj_hi = vld1q_u16(pj_ptr.add(8));
                    let mask_lo = vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(pj_lo, pi_lo)));
                    let mask_hi = vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(pj_hi, pi_hi)));
                    acc_lo = vaddq_u16(acc_lo, vandq_u16(v_w, mask_lo));
                    acc_hi = vaddq_u16(acc_hi, vandq_u16(v_w, mask_hi));
                }
                let v_wsum = vdupq_n_u16(w_sum);
                let net_lo = vmulq_u16(vsubq_u16(vshlq_n_u16::<1>(acc_lo), v_wsum), v_step);
                let net_hi = vmulq_u16(vsubq_u16(vshlq_n_u16::<1>(acc_hi), v_wsum), v_step);
                vst1q_u16(pi_ptr, vaddq_u16(pi_lo, net_lo));
                vst1q_u16(pi_ptr.add(8), vaddq_u16(pi_hi, net_hi));
            });
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for_class_idx!(indices, i, {
            let pi = phases[i].0;
            let mut acc = [0u16; 16];
            let mut w_sum = 0u16;
            let lo = offsets[i] as usize;
            let hi = offsets[i + 1] as usize;
            for e in lo..hi {
                let j = nbr_idx[e] as usize;
                let w_u16 = (nbr_w[e] as i16) as u16;
                w_sum = w_sum.wrapping_add(w_u16);
                let pj = phases[j].0;
                for lane in 0..16 {
                    let diff = pj[lane].wrapping_sub(pi[lane]);
                    let mask = ((diff as i16) >> 15) as u16;
                    acc[lane] = acc[lane].wrapping_add(w_u16 & mask);
                }
            }
            let mut out = pi;
            for lane in 0..16 {
                let force = acc[lane].wrapping_shl(1).wrapping_sub(w_sum);
                out[lane] = out[lane].wrapping_add(force.wrapping_mul(step_u16));
            }
            phases[i].0 = out;
        });
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn color_step_csr_field_i32_w16(
    phases: &mut [Lane16],
    indices: ColorClassRef<'_>,
    offsets: &[u32],
    nbr_idx: &[u32],
    nbr_w: &[i32],
    fields: &[i32],
    step_u16: u16,
    step_f64: f64,
    use_exact_u16: bool,
    weights_fit_i16: bool,
    force_fits_i32: bool,
    max_abs_force: u64,
) {
    assert!(offsets.len() > phases.len() || phases.is_empty());
    assert_eq!(nbr_idx.len(), nbr_w.len());
    assert!(fields.is_empty() || fields.len() == phases.len());
    let has_fields = !fields.is_empty();
    #[cfg(target_arch = "aarch64")]
    {
        let can_use_neon_i32 = force_fits_i32
            && (use_exact_u16
                || (step_f64.is_finite()
                    && (max_abs_force as f64) * step_f64.abs() < ((1i64 << 62) as f64)));
        if can_use_neon_i32 {
            #[cfg(debug_assertions)]
            indices.for_each_usize(|i| debug_assert!(i < phases.len()));
            debug_assert!(nbr_idx.iter().all(|&j| (j as usize) < phases.len()));
            let use_i16_widen = weights_fit_i16 && max_abs_force <= (i32::MAX as u64) / 2;
            unsafe {
                use std::arch::aarch64::*;
                let base = phases.as_mut_ptr() as *mut u16;
                let v_zero_u16 = vdupq_n_u16(0);
                if use_exact_u16 {
                    let v_step_u16 = vdupq_n_u16(step_u16);
                    for_class_idx!(indices, i, {
                        let pi_ptr = base.add(i * 16);
                        let pi_lo = vld1q_u16(pi_ptr);
                        let pi_hi = vld1q_u16(pi_ptr.add(8));
                        let mut acc_lo = vdupq_n_u16(0);
                        let mut acc_hi = vdupq_n_u16(0);
                        let mut w_sum = 0u16;
                        let lo = *offsets.get_unchecked(i) as usize;
                        let hi = *offsets.get_unchecked(i + 1) as usize;
                        for e in lo..hi {
                            let j = *nbr_idx.get_unchecked(e) as usize;
                            let w_u16 = *nbr_w.get_unchecked(e) as u16;
                            w_sum = w_sum.wrapping_add(w_u16);
                            let v_w = vdupq_n_u16(w_u16);
                            let pj_ptr = base.add(j * 16);
                            let pj_lo = vld1q_u16(pj_ptr);
                            let pj_hi = vld1q_u16(pj_ptr.add(8));
                            let mask_lo =
                                vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(pj_lo, pi_lo)));
                            let mask_hi =
                                vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(pj_hi, pi_hi)));
                            acc_lo = vaddq_u16(acc_lo, vandq_u16(v_w, mask_lo));
                            acc_hi = vaddq_u16(acc_hi, vandq_u16(v_w, mask_hi));
                        }
                        if has_fields {
                            let h = *fields.get_unchecked(i);
                            if h != 0 {
                                let h_u16 = h as u16;
                                w_sum = w_sum.wrapping_add(h_u16);
                                let v_h = vdupq_n_u16(h_u16);
                                let mask_lo = vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
                                    v_zero_u16, pi_lo,
                                )));
                                let mask_hi = vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(
                                    v_zero_u16, pi_hi,
                                )));
                                acc_lo = vaddq_u16(acc_lo, vandq_u16(v_h, mask_lo));
                                acc_hi = vaddq_u16(acc_hi, vandq_u16(v_h, mask_hi));
                            }
                        }
                        let v_wsum = vdupq_n_u16(w_sum);
                        let d_lo =
                            vmulq_u16(vsubq_u16(vshlq_n_u16::<1>(acc_lo), v_wsum), v_step_u16);
                        let d_hi =
                            vmulq_u16(vsubq_u16(vshlq_n_u16::<1>(acc_hi), v_wsum), v_step_u16);
                        vst1q_u16(pi_ptr, vaddq_u16(pi_lo, d_lo));
                        vst1q_u16(pi_ptr.add(8), vaddq_u16(pi_hi, d_hi));
                    });
                } else if use_i16_widen {
                    let v_step_f64 = vdupq_n_f64(step_f64);
                    for_class_idx!(indices, i, {
                        let pi_ptr = base.add(i * 16);
                        let pi_lo = vld1q_u16(pi_ptr);
                        let pi_hi = vld1q_u16(pi_ptr.add(8));
                        let mut f0 = vdupq_n_s32(0);
                        let mut f1 = vdupq_n_s32(0);
                        let mut f2 = vdupq_n_s32(0);
                        let mut f3 = vdupq_n_s32(0);
                        let mut w_sum = 0i32;
                        let lo = *offsets.get_unchecked(i) as usize;
                        let hi = *offsets.get_unchecked(i + 1) as usize;
                        for e in lo..hi {
                            let j = *nbr_idx.get_unchecked(e) as usize;
                            let w = *nbr_w.get_unchecked(e);
                            w_sum += w;
                            let pj_ptr = base.add(j * 16);
                            let pj_lo = vld1q_u16(pj_ptr);
                            let pj_hi = vld1q_u16(pj_ptr.add(8));
                            let w16 = vdupq_n_s16(w as i16);

                            let lt_lo = vreinterpretq_s16_u16(vcltzq_s16(vreinterpretq_s16_u16(
                                vsubq_u16(pj_lo, pi_lo),
                            )));
                            let term_lo = vandq_s16(w16, lt_lo);
                            f0 = vaddw_s16(f0, vget_low_s16(term_lo));
                            f1 = vaddw_high_s16(f1, term_lo);

                            let lt_hi = vreinterpretq_s16_u16(vcltzq_s16(vreinterpretq_s16_u16(
                                vsubq_u16(pj_hi, pi_hi),
                            )));
                            let term_hi = vandq_s16(w16, lt_hi);
                            f2 = vaddw_s16(f2, vget_low_s16(term_hi));
                            f3 = vaddw_high_s16(f3, term_hi);
                        }
                        let v_wsum = vdupq_n_s32(w_sum);
                        f0 = vsubq_s32(vshlq_n_s32::<1>(f0), v_wsum);
                        f1 = vsubq_s32(vshlq_n_s32::<1>(f1), v_wsum);
                        f2 = vsubq_s32(vshlq_n_s32::<1>(f2), v_wsum);
                        f3 = vsubq_s32(vshlq_n_s32::<1>(f3), v_wsum);
                        if has_fields {
                            let h = *fields.get_unchecked(i);
                            if h != 0 {
                                let h_pos = vdupq_n_s32(h);
                                let h_neg = vnegq_s32(h_pos);

                                let lt_lo = vreinterpretq_s16_u16(vcltzq_s16(
                                    vreinterpretq_s16_u16(vsubq_u16(v_zero_u16, pi_lo)),
                                ));
                                let m0 = vreinterpretq_u32_s32(vmovl_s16(vget_low_s16(lt_lo)));
                                let m1 = vreinterpretq_u32_s32(vmovl_high_s16(lt_lo));
                                f0 = vaddq_s32(f0, vbslq_s32(m0, h_pos, h_neg));
                                f1 = vaddq_s32(f1, vbslq_s32(m1, h_pos, h_neg));

                                let lt_hi = vreinterpretq_s16_u16(vcltzq_s16(
                                    vreinterpretq_s16_u16(vsubq_u16(v_zero_u16, pi_hi)),
                                ));
                                let m2 = vreinterpretq_u32_s32(vmovl_s16(vget_low_s16(lt_hi)));
                                let m3 = vreinterpretq_u32_s32(vmovl_high_s16(lt_hi));
                                f2 = vaddq_s32(f2, vbslq_s32(m2, h_pos, h_neg));
                                f3 = vaddq_s32(f3, vbslq_s32(m3, h_pos, h_neg));
                            }
                        }
                        let d_lo = scale_i32x4_pair_f64_to_u16x8(f0, f1, v_step_f64);
                        let d_hi = scale_i32x4_pair_f64_to_u16x8(f2, f3, v_step_f64);
                        vst1q_u16(pi_ptr, vaddq_u16(pi_lo, d_lo));
                        vst1q_u16(pi_ptr.add(8), vaddq_u16(pi_hi, d_hi));
                    });
                } else {
                    let v_step_f64 = vdupq_n_f64(step_f64);
                    for_class_idx!(indices, i, {
                        let pi_ptr = base.add(i * 16);
                        let pi_lo = vld1q_u16(pi_ptr);
                        let pi_hi = vld1q_u16(pi_ptr.add(8));
                        let mut f0 = vdupq_n_s32(0);
                        let mut f1 = vdupq_n_s32(0);
                        let mut f2 = vdupq_n_s32(0);
                        let mut f3 = vdupq_n_s32(0);
                        let lo = *offsets.get_unchecked(i) as usize;
                        let hi = *offsets.get_unchecked(i + 1) as usize;
                        for e in lo..hi {
                            let j = *nbr_idx.get_unchecked(e) as usize;
                            let w = *nbr_w.get_unchecked(e);
                            let pj_ptr = base.add(j * 16);
                            let pj_lo = vld1q_u16(pj_ptr);
                            let pj_hi = vld1q_u16(pj_ptr.add(8));
                            let w_pos = vdupq_n_s32(w);
                            let w_neg = vnegq_s32(w_pos);

                            let lt_lo = vreinterpretq_s16_u16(vcltzq_s16(vreinterpretq_s16_u16(
                                vsubq_u16(pj_lo, pi_lo),
                            )));
                            let m0 = vreinterpretq_u32_s32(vmovl_s16(vget_low_s16(lt_lo)));
                            let m1 = vreinterpretq_u32_s32(vmovl_high_s16(lt_lo));
                            f0 = vaddq_s32(f0, vbslq_s32(m0, w_pos, w_neg));
                            f1 = vaddq_s32(f1, vbslq_s32(m1, w_pos, w_neg));

                            let lt_hi = vreinterpretq_s16_u16(vcltzq_s16(vreinterpretq_s16_u16(
                                vsubq_u16(pj_hi, pi_hi),
                            )));
                            let m2 = vreinterpretq_u32_s32(vmovl_s16(vget_low_s16(lt_hi)));
                            let m3 = vreinterpretq_u32_s32(vmovl_high_s16(lt_hi));
                            f2 = vaddq_s32(f2, vbslq_s32(m2, w_pos, w_neg));
                            f3 = vaddq_s32(f3, vbslq_s32(m3, w_pos, w_neg));
                        }
                        if has_fields {
                            let h = *fields.get_unchecked(i);
                            if h != 0 {
                                let h_pos = vdupq_n_s32(h);
                                let h_neg = vnegq_s32(h_pos);

                                let lt_lo = vreinterpretq_s16_u16(vcltzq_s16(
                                    vreinterpretq_s16_u16(vsubq_u16(v_zero_u16, pi_lo)),
                                ));
                                let m0 = vreinterpretq_u32_s32(vmovl_s16(vget_low_s16(lt_lo)));
                                let m1 = vreinterpretq_u32_s32(vmovl_high_s16(lt_lo));
                                f0 = vaddq_s32(f0, vbslq_s32(m0, h_pos, h_neg));
                                f1 = vaddq_s32(f1, vbslq_s32(m1, h_pos, h_neg));

                                let lt_hi = vreinterpretq_s16_u16(vcltzq_s16(
                                    vreinterpretq_s16_u16(vsubq_u16(v_zero_u16, pi_hi)),
                                ));
                                let m2 = vreinterpretq_u32_s32(vmovl_s16(vget_low_s16(lt_hi)));
                                let m3 = vreinterpretq_u32_s32(vmovl_high_s16(lt_hi));
                                f2 = vaddq_s32(f2, vbslq_s32(m2, h_pos, h_neg));
                                f3 = vaddq_s32(f3, vbslq_s32(m3, h_pos, h_neg));
                            }
                        }
                        let d_lo = scale_i32x4_pair_f64_to_u16x8(f0, f1, v_step_f64);
                        let d_hi = scale_i32x4_pair_f64_to_u16x8(f2, f3, v_step_f64);
                        vst1q_u16(pi_ptr, vaddq_u16(pi_lo, d_lo));
                        vst1q_u16(pi_ptr.add(8), vaddq_u16(pi_hi, d_hi));
                    });
                }
            }
            return;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (weights_fit_i16, force_fits_i32, max_abs_force);
    }

    let step_i64 = step_u16 as i64;
    for_class_idx!(indices, i, {
        let pi = phases[i].0;
        let mut force = [0i64; 16];
        let lo = offsets[i] as usize;
        let hi = offsets[i + 1] as usize;
        for e in lo..hi {
            let j = nbr_idx[e] as usize;
            let w = i64::from(nbr_w[e]);
            let pj = phases[j].0;
            for lane in 0..16 {
                let diff = pj[lane].wrapping_sub(pi[lane]);
                force[lane] += if (diff as i16) < 0 { w } else { -w };
            }
        }
        if has_fields {
            let h = i64::from(fields[i]);
            if h != 0 {
                for lane in 0..16 {
                    let diff = 0u16.wrapping_sub(pi[lane]);
                    force[lane] += if (diff as i16) < 0 { h } else { -h };
                }
            }
        }
        let mut out = pi;
        if use_exact_u16 {
            for lane in 0..16 {
                let delta = force[lane].wrapping_mul(step_i64) as u16;
                out[lane] = out[lane].wrapping_add(delta);
            }
        } else {
            for lane in 0..16 {
                let delta = ((force[lane] as f64) * step_f64).round() as i64 as u16;
                out[lane] = out[lane].wrapping_add(delta);
            }
        }
        phases[i].0 = out;
    });
}

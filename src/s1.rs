use crate::graph::{Adjacency, Graph, VertexColoring, INDEX_MASK_U32, SIGN_BIT_U32};
use rand::distr::{Distribution, Uniform};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

pub const U16_TURN: u32 = 65536;
pub const U16_HALF_TURN: u16 = 1u16 << 15;
pub const U16_QUARTER_TURN: u16 = 1u16 << 14;
const RAD_TO_U16: f64 = (U16_TURN as f64) / (2.0 * std::f64::consts::PI);

#[inline(always)]
pub fn rad_to_u16(rad: f64) -> u16 {
    (rad * RAD_TO_U16).round() as i64 as u16
}

#[inline(always)]
pub fn s1_pinned_bit_is_pos(phase: u16) -> bool {
    phase.wrapping_add(U16_QUARTER_TURN) < U16_HALF_TURN
}

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy)]
struct Node4U16 {
    nbr: [u16; 4],
    sign: [u16; 4],
}

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy)]
struct Node4U32 {
    nbr: [u32; 4],
    sign: [u16; 4],
}

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy)]
struct Lane8([u16; 8]);

#[derive(Debug, Clone)]
enum S1ColorStorage {
    Deg4U16 {
        colors: Vec<(Vec<u16>, Vec<Node4U16>)>,
    },
    Deg4U32 {
        colors: Vec<(Vec<u32>, Vec<Node4U32>)>,
    },
    CsrI8 {
        colors: Vec<Vec<u32>>,
        offsets: Vec<u32>,
        nbr_idx: Vec<u32>,
        nbr_w: Vec<i8>,
    },
    CsrFieldI32 {
        colors: Vec<Vec<u32>>,
        offsets: Vec<u32>,
        nbr_idx: Vec<u32>,
        nbr_w: Vec<i32>,
        fields: Vec<i32>,
        small_coeffs: bool,
    },
}

#[derive(Debug, Clone)]
pub struct S1ColorGraph {
    num_nodes: usize,
    is_bipartite: bool,
    storage: S1ColorStorage,
}

impl S1ColorGraph {
    pub fn from_graph(graph: &Graph, coloring: &VertexColoring) -> Self {
        Self::from_graph_inner(graph, coloring, false)
    }

    pub fn from_graph_force_u32(graph: &Graph, coloring: &VertexColoring) -> Self {
        Self::from_graph_inner(graph, coloring, true)
    }

    fn from_graph_inner(graph: &Graph, coloring: &VertexColoring, force_u32: bool) -> Self {
        let n = graph.num_nodes();
        let storage = match graph.adj() {
            Adjacency::UnitDeg4(adj4) => {
                if !force_u32 && n <= (u16::MAX as usize) + 1 {
                    let mut colors = Vec::with_capacity(coloring.num_colors());
                    for verts in coloring.colors() {
                        let mut idxs = Vec::with_capacity(verts.len());
                        let mut nodes = Vec::with_capacity(verts.len());
                        for &u in verts {
                            let ui = u as usize;
                            assert!(ui < n);
                            let raw = adj4[ui];
                            let mut nbr = [0u16; 4];
                            let mut sign = [0u16; 4];
                            for k in 0..4 {
                                let v = (raw[k] & INDEX_MASK_U32) as usize;
                                assert!(v < n);
                                nbr[k] = v as u16;
                                sign[k] = if (raw[k] & SIGN_BIT_U32) != 0 {
                                    0xFFFF
                                } else {
                                    0x0000
                                };
                            }
                            idxs.push(ui as u16);
                            nodes.push(Node4U16 { nbr, sign });
                        }
                        colors.push((idxs, nodes));
                    }
                    S1ColorStorage::Deg4U16 { colors }
                } else {
                    let mut colors = Vec::with_capacity(coloring.num_colors());
                    for verts in coloring.colors() {
                        let mut idxs = Vec::with_capacity(verts.len());
                        let mut nodes = Vec::with_capacity(verts.len());
                        for &u in verts {
                            let ui = u as usize;
                            assert!(ui < n);
                            let raw = adj4[ui];
                            let mut nbr = [0u32; 4];
                            let mut sign = [0u16; 4];
                            for k in 0..4 {
                                let v = raw[k] & INDEX_MASK_U32;
                                assert!((v as usize) < n);
                                nbr[k] = v;
                                sign[k] = if (raw[k] & SIGN_BIT_U32) != 0 {
                                    0xFFFF
                                } else {
                                    0x0000
                                };
                            }
                            idxs.push(u);
                            nodes.push(Node4U32 { nbr, sign });
                        }
                        colors.push((idxs, nodes));
                    }
                    S1ColorStorage::Deg4U32 { colors }
                }
            }
            Adjacency::Csr {
                offsets,
                nbr_idx,
                nbr_w,
            } => {
                assert_eq!(offsets.len(), n + 1);
                assert_eq!(nbr_idx.len(), nbr_w.len());
                for &v in nbr_idx {
                    assert!((v as usize) < n);
                }
                for verts in coloring.colors() {
                    for &u in verts {
                        assert!((u as usize) < n);
                    }
                }
                if !graph.has_fields() && graph.weights_fit_i8() {
                    let nbr_w_i8: Vec<i8> = nbr_w.iter().map(|&w| w as i8).collect();
                    S1ColorStorage::CsrI8 {
                        colors: coloring.colors().to_vec(),
                        offsets: offsets.clone(),
                        nbr_idx: nbr_idx.clone(),
                        nbr_w: nbr_w_i8,
                    }
                } else {
                    let max_abs_field = graph
                        .field_min()
                        .unsigned_abs()
                        .max(graph.field_max().unsigned_abs());
                    let small_coeffs = graph.weights_fit_i8() && max_abs_field <= 127;
                    S1ColorStorage::CsrFieldI32 {
                        colors: coloring.colors().to_vec(),
                        offsets: offsets.clone(),
                        nbr_idx: nbr_idx.clone(),
                        nbr_w: nbr_w.clone(),
                        fields: graph.fields().to_vec(),
                        small_coeffs,
                    }
                }
            }
        };

        Self {
            num_nodes: n,
            is_bipartite: coloring.is_bipartite(),
            storage,
        }
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    #[inline]
    pub fn is_bipartite(&self) -> bool {
        self.is_bipartite
    }

    #[inline]
    pub fn num_colors(&self) -> usize {
        match &self.storage {
            S1ColorStorage::Deg4U16 { colors } => colors.len(),
            S1ColorStorage::Deg4U32 { colors } => colors.len(),
            S1ColorStorage::CsrI8 { colors, .. } => colors.len(),
            S1ColorStorage::CsrFieldI32 { colors, .. } => colors.len(),
        }
    }
}

#[inline(always)]
fn color_step_deg4_u16_w8(
    phases: &mut [Lane8],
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
                let pi_ptr = base.add((idx_u16 as usize) * 8);
                let pi = vld1q_u16(pi_ptr);
                let signs = vld1_u16(node.sign.as_ptr());

                let p0 = vld1q_u16(base.add((node.nbr[0] as usize) * 8));
                let p1 = vld1q_u16(base.add((node.nbr[1] as usize) * 8));
                let p2 = vld1q_u16(base.add((node.nbr[2] as usize) * 8));
                let p3 = vld1q_u16(base.add((node.nbr[3] as usize) * 8));

                let m0 = veorq_u16(
                    vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(p0, pi))),
                    vdupq_lane_u16::<0>(signs),
                );
                let m1 = veorq_u16(
                    vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(p1, pi))),
                    vdupq_lane_u16::<1>(signs),
                );
                let m2 = veorq_u16(
                    vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(p2, pi))),
                    vdupq_lane_u16::<2>(signs),
                );
                let m3 = veorq_u16(
                    vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(p3, pi))),
                    vdupq_lane_u16::<3>(signs),
                );

                let c = vaddq_u16(vaddq_u16(m0, m1), vaddq_u16(m2, m3));
                let net_delta = vmlaq_u16(v_neg4step, c, v_neg2step);
                vst1q_u16(pi_ptr, vaddq_u16(pi, net_delta));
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
                for lane in 0..8 {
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
fn color_step_deg4_u32_w8(
    phases: &mut [Lane8],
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
                let pi_ptr = base.add((idx_u32 as usize) * 8);
                let pi = vld1q_u16(pi_ptr);
                let signs = vld1_u16(node.sign.as_ptr());

                let p0 = vld1q_u16(base.add((node.nbr[0] as usize) * 8));
                let p1 = vld1q_u16(base.add((node.nbr[1] as usize) * 8));
                let p2 = vld1q_u16(base.add((node.nbr[2] as usize) * 8));
                let p3 = vld1q_u16(base.add((node.nbr[3] as usize) * 8));

                let m0 = veorq_u16(
                    vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(p0, pi))),
                    vdupq_lane_u16::<0>(signs),
                );
                let m1 = veorq_u16(
                    vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(p1, pi))),
                    vdupq_lane_u16::<1>(signs),
                );
                let m2 = veorq_u16(
                    vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(p2, pi))),
                    vdupq_lane_u16::<2>(signs),
                );
                let m3 = veorq_u16(
                    vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(p3, pi))),
                    vdupq_lane_u16::<3>(signs),
                );

                let c = vaddq_u16(vaddq_u16(m0, m1), vaddq_u16(m2, m3));
                let net_delta = vmlaq_u16(v_neg4step, c, v_neg2step);
                vst1q_u16(pi_ptr, vaddq_u16(pi, net_delta));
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
                for lane in 0..8 {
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
fn color_step_csr_w8(
    phases: &mut [Lane8],
    indices: &[u32],
    offsets: &[u32],
    nbr_idx: &[u32],
    nbr_w: &[i8],
    step_u16: u16,
) {
    let pos_delta = step_u16;
    let neg_delta = step_u16.wrapping_neg();
    assert!(offsets.len() > phases.len() || phases.is_empty());
    assert_eq!(nbr_idx.len(), nbr_w.len());
    #[cfg(target_arch = "aarch64")]
    {
        debug_assert!(indices.iter().all(|&i| (i as usize) < phases.len()));
        debug_assert!(nbr_idx.iter().all(|&j| (j as usize) < phases.len()));
        unsafe {
            use std::arch::aarch64::*;
            let v_pos = vdupq_n_u16(pos_delta);
            let v_neg = vdupq_n_u16(neg_delta);
            let base = phases.as_mut_ptr() as *mut u16;
            for &idx_u32 in indices {
                let i = idx_u32 as usize;
                let pi_ptr = base.add(i * 8);
                let pi = vld1q_u16(pi_ptr);
                let mut net = vdupq_n_u16(0);
                let lo = *offsets.get_unchecked(i) as usize;
                let hi = *offsets.get_unchecked(i + 1) as usize;
                for e in lo..hi {
                    let j = *nbr_idx.get_unchecked(e) as usize;
                    let w = *nbr_w.get_unchecked(e);
                    let pj = vld1q_u16(base.add(j * 8));
                    let mask = vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(pj, pi)));
                    let delta = if w == 1 {
                        vbslq_u16(mask, v_pos, v_neg)
                    } else if w == -1 {
                        vbslq_u16(mask, v_neg, v_pos)
                    } else {
                        let mag = step_u16.wrapping_mul(w.unsigned_abs() as u16);
                        let wp = if w < 0 { mag.wrapping_neg() } else { mag };
                        let wn = wp.wrapping_neg();
                        vbslq_u16(mask, vdupq_n_u16(wp), vdupq_n_u16(wn))
                    };
                    net = vaddq_u16(net, delta);
                }
                vst1q_u16(pi_ptr, vaddq_u16(pi, net));
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for &idx_u32 in indices {
            let i = idx_u32 as usize;
            let pi = phases[i].0;
            let mut out = pi;
            let lo = offsets[i] as usize;
            let hi = offsets[i + 1] as usize;
            for e in lo..hi {
                let j = nbr_idx[e] as usize;
                let w = nbr_w[e];
                let pj = phases[j].0;
                let (wp, wn) = if w == 1 {
                    (pos_delta, neg_delta)
                } else if w == -1 {
                    (neg_delta, pos_delta)
                } else {
                    let mag = step_u16.wrapping_mul(w.unsigned_abs() as u16);
                    let wp = if w < 0 { mag.wrapping_neg() } else { mag };
                    (wp, wp.wrapping_neg())
                };
                for lane in 0..8 {
                    let diff = pj[lane].wrapping_sub(pi[lane]);
                    out[lane] = out[lane].wrapping_add(if (diff as i16) < 0 { wp } else { wn });
                }
            }
            phases[i].0 = out;
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn color_step_csr_field_i32_w8(
    phases: &mut [Lane8],
    indices: &[u32],
    offsets: &[u32],
    nbr_idx: &[u32],
    nbr_w: &[i32],
    fields: &[i32],
    step_u16: u16,
    step_f64: f64,
    use_exact_u16: bool,
) {
    assert!(offsets.len() > phases.len() || phases.is_empty());
    assert_eq!(nbr_idx.len(), nbr_w.len());
    assert!(fields.is_empty() || fields.len() == phases.len());
    let has_fields = !fields.is_empty();
    let step_i64 = step_u16 as i64;

    for &idx_u32 in indices {
        let i = idx_u32 as usize;
        let pi = phases[i].0;
        let mut force = [0i64; 8];
        let lo = offsets[i] as usize;
        let hi = offsets[i + 1] as usize;
        for e in lo..hi {
            let j = nbr_idx[e] as usize;
            let w = i64::from(nbr_w[e]);
            let pj = phases[j].0;
            for lane in 0..8 {
                let diff = pj[lane].wrapping_sub(pi[lane]);
                force[lane] += if (diff as i16) < 0 { w } else { -w };
            }
        }
        if has_fields {
            let h = i64::from(fields[i]);
            if h != 0 {
                for lane in 0..8 {
                    let diff = 0u16.wrapping_sub(pi[lane]);
                    force[lane] += if (diff as i16) < 0 { h } else { -h };
                }
            }
        }
        let mut out = pi;
        if use_exact_u16 {
            for lane in 0..8 {
                let delta = force[lane].wrapping_mul(step_i64) as u16;
                out[lane] = out[lane].wrapping_add(delta);
            }
        } else {
            for lane in 0..8 {
                let delta = ((force[lane] as f64) * step_f64).round() as i64 as u16;
                out[lane] = out[lane].wrapping_add(delta);
            }
        }
        phases[i].0 = out;
    }
}

pub struct S1StateW8 {
    phases: Vec<Lane8>,
}

impl S1StateW8 {
    pub fn new(num_nodes: usize, seeds: &[u64; 8]) -> Self {
        let dist = Uniform::new(0.0_f64, 2.0 * std::f64::consts::PI).expect("valid uniform range");
        let mut phases = vec![Lane8([0u16; 8]); num_nodes];
        for (lane, &seed) in seeds.iter().enumerate() {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            for slot in phases.iter_mut() {
                slot.0[lane] = rad_to_u16(dist.sample(&mut rng));
            }
        }
        Self { phases }
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.phases.len()
    }

    pub fn step_sweeps(&mut self, graph: &S1ColorGraph, num_sweeps: usize, alpha_rad: f64) {
        assert_eq!(self.phases.len(), graph.num_nodes);
        if num_sweeps == 0 || alpha_rad == 0.0 {
            return;
        }
        let step_u16 = rad_to_u16(alpha_rad);
        let step_f64 = alpha_rad * RAD_TO_U16;
        match &graph.storage {
            S1ColorStorage::Deg4U16 { colors } => {
                if step_u16 == 0 {
                    return;
                }
                for _ in 0..num_sweeps {
                    for (idxs, nodes) in colors {
                        color_step_deg4_u16_w8(&mut self.phases, idxs, nodes, step_u16);
                    }
                }
            }
            S1ColorStorage::Deg4U32 { colors } => {
                if step_u16 == 0 {
                    return;
                }
                for _ in 0..num_sweeps {
                    for (idxs, nodes) in colors {
                        color_step_deg4_u32_w8(&mut self.phases, idxs, nodes, step_u16);
                    }
                }
            }
            S1ColorStorage::CsrI8 {
                colors,
                offsets,
                nbr_idx,
                nbr_w,
            } => {
                if step_u16 == 0 {
                    return;
                }
                for _ in 0..num_sweeps {
                    for idxs in colors {
                        color_step_csr_w8(
                            &mut self.phases,
                            idxs,
                            offsets,
                            nbr_idx,
                            nbr_w,
                            step_u16,
                        );
                    }
                }
            }
            S1ColorStorage::CsrFieldI32 {
                colors,
                offsets,
                nbr_idx,
                nbr_w,
                fields,
                small_coeffs,
            } => {
                let use_exact_u16 = *small_coeffs && step_u16 > 0;
                for _ in 0..num_sweeps {
                    for idxs in colors {
                        color_step_csr_field_i32_w8(
                            &mut self.phases,
                            idxs,
                            offsets,
                            nbr_idx,
                            nbr_w,
                            fields,
                            step_u16,
                            step_f64,
                            use_exact_u16,
                        );
                    }
                }
            }
        }
    }

    pub fn unpack_into(&self, dst: &mut [&mut [u16]]) {
        let count = dst.len().min(8);
        let n = self.phases.len();
        for slice in dst.iter().take(count) {
            assert_eq!(slice.len(), n);
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if count == 8 {
            use std::arch::aarch64::*;
            let blocks = n / 8;
            let tail_start = blocks * 8;
            assert!(blocks * 8 <= self.phases.len());
            assert!(dst.iter().take(8).all(|s| s.len() >= blocks * 8));
            unsafe {
                let src_base = self.phases.as_ptr() as *const u16;
                for blk in 0..blocks {
                    let node = blk * 8;
                    let p_ptr = src_base.add(node * 8);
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
                        vst1q_u16(dst[lane].as_mut_ptr().add(node), col);
                    }
                }
            }
            for (node, lanes) in self.phases.iter().enumerate().skip(tail_start) {
                for (lane, slice) in dst.iter_mut().take(8).enumerate() {
                    slice[node] = lanes.0[lane];
                }
            }
            return;
        }
        for (node, lanes) in self.phases.iter().enumerate() {
            for (lane, slice) in dst.iter_mut().take(count).enumerate() {
                slice[node] = lanes.0[lane];
            }
        }
    }

    pub fn pack_from(&mut self, src: &[&[u16]]) {
        let count = src.len().min(8);
        let n = self.phases.len();
        for slice in src.iter().take(count) {
            assert_eq!(slice.len(), n);
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if count == 8 {
            use std::arch::aarch64::*;
            let blocks = n / 8;
            let tail_start = blocks * 8;
            assert!(blocks * 8 <= self.phases.len());
            assert!(src.iter().take(8).all(|s| s.len() >= blocks * 8));
            unsafe {
                let dst_base = self.phases.as_mut_ptr() as *mut u16;
                for blk in 0..blocks {
                    let node = blk * 8;
                    let rows = transpose_8x8_u16([
                        vld1q_u16(src[0].as_ptr().add(node)),
                        vld1q_u16(src[1].as_ptr().add(node)),
                        vld1q_u16(src[2].as_ptr().add(node)),
                        vld1q_u16(src[3].as_ptr().add(node)),
                        vld1q_u16(src[4].as_ptr().add(node)),
                        vld1q_u16(src[5].as_ptr().add(node)),
                        vld1q_u16(src[6].as_ptr().add(node)),
                        vld1q_u16(src[7].as_ptr().add(node)),
                    ]);
                    let p_ptr = dst_base.add(node * 8);
                    vst1q_u16(p_ptr, rows[0]);
                    vst1q_u16(p_ptr.add(8), rows[1]);
                    vst1q_u16(p_ptr.add(16), rows[2]);
                    vst1q_u16(p_ptr.add(24), rows[3]);
                    vst1q_u16(p_ptr.add(32), rows[4]);
                    vst1q_u16(p_ptr.add(40), rows[5]);
                    vst1q_u16(p_ptr.add(48), rows[6]);
                    vst1q_u16(p_ptr.add(56), rows[7]);
                }
            }
            for (node, lanes) in self.phases.iter_mut().enumerate().skip(tail_start) {
                for (lane, slice) in src.iter().take(8).enumerate() {
                    lanes.0[lane] = slice[node];
                }
            }
            return;
        }
        for (node, lanes) in self.phases.iter_mut().enumerate() {
            for (lane, slice) in src.iter().take(count).enumerate() {
                lanes.0[lane] = slice[node];
            }
        }
    }

    pub fn align_and_binarize_bisector64(
        &self,
        graph: &Graph,
        dst_phases: &mut [&mut [u16]; 8],
        dst_bits: &mut [&mut [u64]; 8],
    ) -> [i64; 8] {
        assert!(!graph.has_fields());
        let n = self.phases.len();
        assert_eq!(n, graph.num_nodes());
        let num_words = n.div_ceil(64);
        for lane in 0..8 {
            assert_eq!(dst_phases[lane].len(), n);
            assert!(dst_bits[lane].len() >= num_words);
        }
        let edges = graph.edges();
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            let (best_cuts, best_thetas) = if graph.weights_fit_i8() {
                bisector64_best_w8_neon(&self.phases, edges)
            } else {
                bisector64_best_w8_portable(&self.phases, edges)
            };
            rotate_unpack_binarize_w8_neon(&self.phases, best_thetas, dst_phases, dst_bits);
            best_cuts
        }
        #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
        {
            let (best_cuts, best_thetas) = bisector64_best_w8_portable(&self.phases, edges);
            rotate_unpack_binarize_w8_portable(&self.phases, best_thetas, dst_phases, dst_bits);
            best_cuts
        }
    }

    pub fn unpack_and_binarize_pinned_axis(
        &self,
        graph: &Graph,
        dst_phases: &mut [&mut [u16]; 8],
        dst_bits: &mut [&mut [u64]; 8],
    ) -> [i64; 8] {
        let n = self.phases.len();
        assert_eq!(n, graph.num_nodes());
        let num_words = graph.num_words();
        for lane in 0..8 {
            assert_eq!(dst_phases[lane].len(), n);
            assert!(dst_bits[lane].len() >= num_words);
        }
        self.unpack_into(dst_phases);
        let mut objs = [0i64; 8];
        for lane in 0..8 {
            dst_bits[lane][..num_words].fill(0);
            for (i, &p) in dst_phases[lane].iter().enumerate() {
                if s1_pinned_bit_is_pos(p) {
                    dst_bits[lane][i >> 6] |= 1u64 << (i & 63);
                }
            }
            objs[lane] = graph.calculate_cut_bits(dst_bits[lane]);
        }
        objs
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline(always)]
unsafe fn transpose_8x8_u16(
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
fn bisector64_best_w8_neon(phases: &[Lane8], edges: &[(u32, u32, i32)]) -> ([i64; 8], [u16; 8]) {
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
fn rotate_unpack_binarize_w8_neon(
    phases: &[Lane8],
    best_thetas: [u16; 8],
    dst_phases: &mut [&mut [u16]; 8],
    dst_bits: &mut [&mut [u64]; 8],
) {
    use std::arch::aarch64::*;
    let n = phases.len();
    let full_words = n / 64;
    assert!(full_words * 64 <= n);
    assert!(dst_phases.iter().all(|p| p.len() == n));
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
                    vst1q_u16(dst_phases[lane].as_mut_ptr().add(base), col);
                    let mask = vcgezq_s16(vreinterpretq_s16_u16(col));
                    let byte = vaddvq_u16(vandq_u16(mask, v_bit_weights)) as u64;
                    words[lane] |= byte << shift;
                }
            }
            for lane in 0..8 {
                dst_bits[lane][w] = words[lane];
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
            for lane in 0..8 {
                let p = lane_vec.0[lane].wrapping_sub(best_thetas[lane]);
                dst_phases[lane][i] = p;
                if p < U16_HALF_TURN {
                    dst_bits[lane][word_idx] |= bit_mask;
                }
            }
        }
    }
}

fn bisector64_best_w8_portable(phases: &[Lane8], edges: &[(u32, u32, i32)]) -> ([i64; 8], [u16; 8]) {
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
fn rotate_unpack_binarize_w8_portable(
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
        for lane in 0..8 {
            let p = lane_vec.0[lane].wrapping_sub(best_thetas[lane]);
            dst_phases[lane][i] = p;
            if p < U16_HALF_TURN {
                dst_bits[lane][word_idx] |= bit_mask;
            }
        }
    }
}

#[inline]
fn scan_bisector64_histograms(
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{generate_torus_edges, TorusDim};

    #[test]
    fn deg4_u16_u32_and_csr_are_bit_identical() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 8, 77).unwrap();
        let g_deg4 = Graph::from_edges(n, edges.clone()).unwrap();
        let g_csr = Graph::from_edges_csr(n, edges).unwrap();
        let vc_deg4 = VertexColoring::compute(&g_deg4);
        let vc_csr = VertexColoring::compute(&g_csr);

        let s1_u16 = S1ColorGraph::from_graph(&g_deg4, &vc_deg4);
        let s1_u32 = S1ColorGraph::from_graph_force_u32(&g_deg4, &vc_deg4);
        let s1_csr = S1ColorGraph::from_graph(&g_csr, &vc_csr);

        let seeds = [1, 2, 3, 4, 5, 6, 7, 8];
        let mut st_u16 = S1StateW8::new(n, &seeds);
        let mut st_u32 = S1StateW8::new(n, &seeds);
        let mut st_csr = S1StateW8::new(n, &seeds);

        let alpha = 3.5_f64.to_radians();
        st_u16.step_sweeps(&s1_u16, 32, alpha);
        st_u32.step_sweeps(&s1_u32, 32, alpha);
        st_csr.step_sweeps(&s1_csr, 32, alpha);

        for i in 0..n {
            assert_eq!(st_u16.phases[i].0, st_u32.phases[i].0);
            assert_eq!(st_u16.phases[i].0, st_csr.phases[i].0);
        }
    }

    #[test]
    fn u32_index_path_handles_n_65537() {
        let n = 65_537usize;
        let mut edges = Vec::with_capacity(2 * n);
        for i in 0..n {
            let j1 = (i + 1) % n;
            let j2 = (i + 257) % n;
            let u = i as u32;
            let v1 = j1 as u32;
            let v2 = j2 as u32;
            edges.push(if u < v1 { (u, v1, 1) } else { (v1, u, 1) });
            edges.push(if u < v2 { (u, v2, -1) } else { (v2, u, -1) });
        }
        let g = Graph::from_edges(n, edges).unwrap();
        let vc = VertexColoring::compute(&g);
        let s1g = S1ColorGraph::from_graph(&g, &vc);
        assert!(matches!(s1g.storage, S1ColorStorage::Deg4U32 { .. }));

        let seeds = [10, 11, 12, 13, 14, 15, 16, 17];
        let mut state = S1StateW8::new(n, &seeds);
        state.step_sweeps(&s1g, 2, 1.5_f64.to_radians());

        let mut p_bufs: Vec<Vec<u16>> = (0..8).map(|_| vec![0u16; n]).collect();
        let mut b_bufs: Vec<Vec<u64>> = (0..8).map(|_| vec![0u64; g.num_words()]).collect();
        let mut p_arr: [&mut [u16]; 8] = p_bufs
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut b_arr: [&mut [u64]; 8] = b_bufs
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let cuts = state.align_and_binarize_bisector64(&g, &mut p_arr, &mut b_arr);
        for lane in 0..8 {
            assert_eq!(cuts[lane], g.calculate_cut_bits(&b_bufs[lane]));
        }
    }

    #[test]
    fn bisector64_fused_matches_portable_and_brute_force() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 9, 99).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        let vc = VertexColoring::compute(&g);
        let s1g = S1ColorGraph::from_graph(&g, &vc);
        let seeds = [101, 102, 103, 104, 105, 106, 107, 108];
        let mut state = S1StateW8::new(n, &seeds);
        state.step_sweeps(&s1g, 16, 2.5_f64.to_radians());

        let mut p_fused: Vec<Vec<u16>> = (0..8).map(|_| vec![0u16; n]).collect();
        let mut b_fused: Vec<Vec<u64>> = (0..8).map(|_| vec![0u64; g.num_words()]).collect();
        let mut pf_arr: [&mut [u16]; 8] = p_fused
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut bf_arr: [&mut [u64]; 8] = b_fused
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let cuts_fused = state.align_and_binarize_bisector64(&g, &mut pf_arr, &mut bf_arr);

        let (cuts_port, thetas_port) = bisector64_best_w8_portable(&state.phases, g.edges());
        let mut p_port: Vec<Vec<u16>> = (0..8).map(|_| vec![0u16; n]).collect();
        let mut b_port: Vec<Vec<u64>> = (0..8).map(|_| vec![0u64; g.num_words()]).collect();
        let mut pp_arr: [&mut [u16]; 8] = p_port
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut bp_arr: [&mut [u64]; 8] = b_port
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        rotate_unpack_binarize_w8_portable(&state.phases, thetas_port, &mut pp_arr, &mut bp_arr);

        assert_eq!(cuts_fused, cuts_port);
        assert_eq!(p_fused, p_port);
        assert_eq!(b_fused, b_port);

        for lane in 0..8 {
            let mut brute_best = i64::MIN;
            for k in 0..64u16 {
                let theta = k << 9;
                let mut cut = 0i64;
                for &(u, v, w) in g.edges() {
                    let su = state.phases[u as usize].0[lane].wrapping_sub(theta) < U16_HALF_TURN;
                    let sv = state.phases[v as usize].0[lane].wrapping_sub(theta) < U16_HALF_TURN;
                    if su != sv {
                        cut += i64::from(w);
                    }
                }
                if cut > brute_best {
                    brute_best = cut;
                }
            }
            assert_eq!(cuts_fused[lane], brute_best);
            assert_eq!(cuts_fused[lane], g.calculate_cut_bits(&b_fused[lane]));
        }
    }

    #[test]
    fn pack_unpack_roundtrip_preserves_all_lanes() {
        let n = 131usize;
        let seeds = [20, 21, 22, 23, 24, 25, 26, 27];
        let state = S1StateW8::new(n, &seeds);
        let mut bufs: Vec<Vec<u16>> = (0..8).map(|_| vec![0u16; n]).collect();
        {
            let mut slices: Vec<&mut [u16]> = bufs.iter_mut().map(|v| v.as_mut_slice()).collect();
            state.unpack_into(&mut slices);
        }
        let mut reloaded = S1StateW8::new(n, &[0; 8]);
        let refs: Vec<&[u16]> = bufs.iter().map(|v| v.as_slice()).collect();
        reloaded.pack_from(&refs);
        for i in 0..n {
            assert_eq!(state.phases[i].0, reloaded.phases[i].0);
        }
    }

    #[test]
    fn s1_linear_field_attracts_pinned_poles_and_balances_exact_tie() {
        let g_pos = Graph::from_edges_and_fields(1, vec![], vec![1]).unwrap();
        let g_neg = Graph::from_edges_and_fields(1, vec![], vec![-1]).unwrap();
        let s1_pos = S1ColorGraph::from_graph(&g_pos, &VertexColoring::compute(&g_pos));
        let s1_neg = S1ColorGraph::from_graph(&g_neg, &VertexColoring::compute(&g_neg));

        let init = [10_000u16];
        let mut st_pos = S1StateW8::new(1, &[1; 8]);
        let mut st_neg = S1StateW8::new(1, &[1; 8]);
        st_pos.pack_from(&[&init[..]; 8]);
        st_neg.pack_from(&[&init[..]; 8]);

        let alpha = 2.0_f64.to_radians();
        st_pos.step_sweeps(&s1_pos, 20, alpha);
        st_neg.step_sweeps(&s1_neg, 20, alpha);

        let mut p_pos = vec![vec![0u16; 1]; 8];
        let mut b_pos = vec![vec![0u64; 1]; 8];
        let mut pp_arr: [&mut [u16]; 8] = p_pos
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut bp_arr: [&mut [u64]; 8] = b_pos
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let obj_pos = st_pos.unpack_and_binarize_pinned_axis(&g_pos, &mut pp_arr, &mut bp_arr);
        assert_eq!(obj_pos, [1; 8]);
        assert_eq!(g_pos.ising_energy_from_objective(obj_pos[0]), -1);
        assert!(!s1_pinned_bit_is_pos(p_pos[0][0]));

        let mut p_neg = vec![vec![0u16; 1]; 8];
        let mut b_neg = vec![vec![0u64; 1]; 8];
        let mut pn_arr: [&mut [u16]; 8] = p_neg
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut bn_arr: [&mut [u64]; 8] = b_neg
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let obj_neg = st_neg.unpack_and_binarize_pinned_axis(&g_neg, &mut pn_arr, &mut bn_arr);
        assert_eq!(obj_neg, [1; 8]);
        assert_eq!(g_neg.ising_energy_from_objective(obj_neg[0]), -1);
        assert!(s1_pinned_bit_is_pos(p_neg[0][0]));

        let g_tie = Graph::from_edges_and_fields(2, vec![(0, 1, 1)], vec![-1, 0]).unwrap();
        assert_eq!(g_tie.ising_energy_from_objective(g_tie.calculate_cut_bits(&[0b11])), 0);
        assert_eq!(g_tie.ising_energy_from_objective(g_tie.calculate_cut_bits(&[0b10])), 0);
        let s1_tie = S1ColorGraph::from_graph(&g_tie, &VertexColoring::compute(&g_tie));
        for p0_init in [5_000u16, 60_000u16] {
            let init_tie = [p0_init, 0u16];
            let mut st_tie = S1StateW8::new(2, &[1; 8]);
            st_tie.pack_from(&[&init_tie[..]; 8]);
            let before = st_tie.phases[0].0;
            let step_u16 = rad_to_u16(alpha);
            if let S1ColorStorage::CsrFieldI32 {
                offsets,
                nbr_idx,
                nbr_w,
                fields,
                ..
            } = &s1_tie.storage
            {
                color_step_csr_field_i32_w8(
                    &mut st_tie.phases,
                    &[0],
                    offsets,
                    nbr_idx,
                    nbr_w,
                    fields,
                    step_u16,
                    alpha * RAD_TO_U16,
                    true,
                );
            } else {
                panic!("expected CsrFieldI32 storage for field graph");
            }
            assert_eq!(st_tie.phases[0].0, before);
        }
    }

    #[test]
    fn bisector64_handles_large_i32_zero_field_weights_exactly() {
        let (n, raw_edges) = generate_torus_edges(TorusDim::D2, 6, 88).unwrap();
        let edges: Vec<(u32, u32, i32)> = raw_edges
            .into_iter()
            .enumerate()
            .map(|(k, (u, v, w))| (u, v, w * (1000 + (k as i32) * 17)))
            .collect();
        let g = Graph::from_edges(n, edges).unwrap();
        assert!(!g.weights_fit_i8());
        assert!(!g.has_fields());
        let vc = VertexColoring::compute(&g);
        let s1g = S1ColorGraph::from_graph(&g, &vc);
        let mut state = S1StateW8::new(n, &[1, 2, 3, 4, 5, 6, 7, 8]);
        state.step_sweeps(&s1g, 8, 0.001_f64.to_radians());

        let mut p_bufs: Vec<Vec<u16>> = (0..8).map(|_| vec![0u16; n]).collect();
        let mut b_bufs: Vec<Vec<u64>> = (0..8).map(|_| vec![0u64; g.num_words()]).collect();
        let mut p_arr: [&mut [u16]; 8] = p_bufs
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut b_arr: [&mut [u64]; 8] = b_bufs
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let cuts = state.align_and_binarize_bisector64(&g, &mut p_arr, &mut b_arr);
        for (lane, &cut) in cuts.iter().enumerate() {
            assert_eq!(cut, g.calculate_cut_bits(&b_bufs[lane]));
            let mut brute = i64::MIN;
            for k in 0..64u16 {
                let theta = k << 9;
                let mut c = 0i64;
                for &(u, v, w) in g.edges() {
                    let su = state.phases[u as usize].0[lane].wrapping_sub(theta) < U16_HALF_TURN;
                    let sv = state.phases[v as usize].0[lane].wrapping_sub(theta) < U16_HALF_TURN;
                    if su != sv {
                        c += i64::from(w);
                    }
                }
                brute = brute.max(c);
            }
            assert_eq!(cut, brute);
        }
    }
}

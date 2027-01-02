use crate::graph::{
    Adjacency, ColorClassRef, Graph, VertexColoring, INDEX_MASK_U32, SIGN_BIT_U32,
};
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

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Node4U32 {
    nbr: [u32; 4],
    sign: [u16; 4],
}

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy)]
struct Node6U16 {
    nbr: [u16; 6],
    _pad: [u16; 2],
    sign: [u16; 8],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Node6U32 {
    sign: [u16; 8],
    nbr: [u32; 6],
}

const _: () = assert!(std::mem::size_of::<Node4U32>() == 24);
const _: () = assert!(std::mem::size_of::<Node6U32>() == 40);

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy)]
struct Lane8([u16; 8]);

#[repr(C, align(32))]
#[derive(Debug, Clone, Copy)]
struct Lane16([u16; 16]);

#[derive(Debug, Clone)]
enum S1ColorStorage {
    Deg4U16 {
        colors: Vec<(Vec<u16>, Vec<Node4U16>)>,
    },
    Deg4U32 {
        colors: Vec<(Vec<u32>, Vec<Node4U32>)>,
    },
    Deg4Ref {
        num_colors: usize,
    },
    Deg6U16 {
        colors: Vec<(Vec<u16>, Vec<Node6U16>)>,
        uniform_deg6: bool,
    },
    Deg6U32 {
        colors: Vec<(Vec<u32>, Vec<Node6U32>)>,
        uniform_deg6: bool,
    },
    CsrI8 {
        colors: Vec<Vec<u32>>,
        offsets: Vec<u32>,
        nbr_idx: Vec<u32>,
        nbr_w: Vec<i8>,
    },
    CsrI8Ref {
        num_colors: usize,
        nbr_w: Vec<i8>,
    },
    CsrFieldI32 {
        colors: Vec<Vec<u32>>,
        offsets: Vec<u32>,
        nbr_idx: Vec<u32>,
        nbr_w: Vec<i32>,
        fields: Vec<i32>,
        small_coeffs: bool,
        weights_fit_i16: bool,
        force_fits_i32: bool,
        max_abs_force: u64,
    },
    CsrFieldI32Ref {
        num_colors: usize,
        num_half_edges: usize,
        has_fields: bool,
        small_coeffs: bool,
        weights_fit_i16: bool,
        force_fits_i32: bool,
        max_abs_force: u64,
    },
}

#[derive(Debug, Clone)]
pub struct S1ColorGraph {
    graph_id: u64,
    num_nodes: usize,
    is_bipartite: bool,
    storage: S1ColorStorage,
}

impl S1ColorGraph {
    pub fn from_graph(graph: &Graph, coloring: &VertexColoring) -> Self {
        Self::from_graph_inner(graph, coloring, false, false, false, false)
    }

    pub fn from_graph_ref(graph: &Graph, coloring: &VertexColoring) -> Self {
        Self::from_graph_inner(graph, coloring, false, false, false, true)
    }

    pub fn from_graph_force_u32(graph: &Graph, coloring: &VertexColoring) -> Self {
        Self::from_graph_inner(graph, coloring, true, false, false, false)
    }

    pub fn from_graph_force_csr(graph: &Graph, coloring: &VertexColoring) -> Self {
        Self::from_graph_inner(graph, coloring, false, true, false, false)
    }

    pub fn from_graph_force_i64_fallback(graph: &Graph, coloring: &VertexColoring) -> Self {
        Self::from_graph_inner(graph, coloring, false, true, true, false)
    }

    fn from_graph_inner(
        graph: &Graph,
        coloring: &VertexColoring,
        force_u32: bool,
        force_csr: bool,
        force_i64_fallback: bool,
        borrow_graph: bool,
    ) -> Self {
        let n = graph.num_nodes();
        assert_eq!(coloring.graph_id(), graph.graph_id());
        assert_eq!(coloring.num_nodes(), n);
        let storage = match graph.adj() {
            Adjacency::UnitDeg4(adj4) if !force_csr => {
                assert_eq!(adj4.len(), n);
                if borrow_graph {
                    for row in adj4 {
                        for &entry in row {
                            assert!(((entry & INDEX_MASK_U32) as usize) < n);
                        }
                    }
                    for c in 0..coloring.num_colors() {
                        coloring.color_class(c).for_each_usize(|ui| assert!(ui < n));
                    }
                    S1ColorStorage::Deg4Ref {
                        num_colors: coloring.num_colors(),
                    }
                } else if !force_u32 && n <= (u16::MAX as usize) + 1 {
                    let mut colors = Vec::with_capacity(coloring.num_colors());
                    for c in 0..coloring.num_colors() {
                        let cls = coloring.color_class(c);
                        let mut idxs = Vec::with_capacity(cls.len());
                        let mut nodes = Vec::with_capacity(cls.len());
                        cls.for_each_usize(|ui| {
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
                        });
                        colors.push((idxs, nodes));
                    }
                    S1ColorStorage::Deg4U16 { colors }
                } else {
                    let mut colors = Vec::with_capacity(coloring.num_colors());
                    for c in 0..coloring.num_colors() {
                        let cls = coloring.color_class(c);
                        let mut idxs = Vec::with_capacity(cls.len());
                        let mut nodes = Vec::with_capacity(cls.len());
                        cls.for_each_usize(|ui| {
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
                            idxs.push(ui as u32);
                            nodes.push(Node4U32 { nbr, sign });
                        });
                        colors.push((idxs, nodes));
                    }
                    S1ColorStorage::Deg4U32 { colors }
                }
            }
            Adjacency::UnitDeg4(adj4) => {
                let mut offsets = Vec::with_capacity(n + 1);
                let mut nbr_idx = Vec::with_capacity(4 * n);
                let mut nbr_w = Vec::with_capacity(4 * n);
                offsets.push(0u32);
                for row in adj4 {
                    for &entry in row {
                        let v = entry & INDEX_MASK_U32;
                        assert!((v as usize) < n);
                        nbr_idx.push(v);
                        nbr_w.push(if (entry & SIGN_BIT_U32) != 0 { -1i32 } else { 1i32 });
                    }
                    offsets.push(nbr_idx.len() as u32);
                }
                for c in 0..coloring.num_colors() {
                    coloring.color_class(c).for_each_usize(|ui| assert!(ui < n));
                }
                if !force_i64_fallback {
                    let nbr_w_i8: Vec<i8> = nbr_w.iter().map(|&w| w as i8).collect();
                    S1ColorStorage::CsrI8 {
                        colors: coloring.colors_to_vec(),
                        offsets,
                        nbr_idx,
                        nbr_w: nbr_w_i8,
                    }
                } else {
                    S1ColorStorage::CsrFieldI32 {
                        colors: coloring.colors_to_vec(),
                        offsets,
                        nbr_idx,
                        nbr_w,
                        fields: Vec::new(),
                        small_coeffs: true,
                        weights_fit_i16: true,
                        force_fits_i32: false,
                        max_abs_force: 4,
                    }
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
                for c in 0..coloring.num_colors() {
                    coloring.color_class(c).for_each_usize(|ui| assert!(ui < n));
                }
                if !force_csr
                    && !force_i64_fallback
                    && !graph.has_fields()
                    && graph.unit_weights()
                    && graph.max_degree() <= 6
                    && n > 0
                {
                    let uniform_deg6 = graph.min_degree() == 6 && graph.max_degree() == 6;
                    if !force_u32 && n <= (u16::MAX as usize) + 1 {
                        let mut colors = Vec::with_capacity(coloring.num_colors());
                        for c in 0..coloring.num_colors() {
                            let cls = coloring.color_class(c);
                            let mut idxs = Vec::with_capacity(cls.len());
                            let mut nodes = Vec::with_capacity(cls.len());
                            cls.for_each_usize(|ui| {
                                let lo = offsets[ui] as usize;
                                let hi = offsets[ui + 1] as usize;
                                let deg = hi - lo;
                                assert!(deg <= 6);
                                let mut nbr = [ui as u16; 6];
                                let mut sign = [0u16; 8];
                                for k in 0..deg {
                                    let v = nbr_idx[lo + k] as usize;
                                    nbr[k] = v as u16;
                                    sign[k] = if nbr_w[lo + k] < 0 { 0xFFFF } else { 0x0000 };
                                }
                                sign[6] = (deg as u16).wrapping_neg();
                                sign[7] = deg as u16;
                                idxs.push(ui as u16);
                                nodes.push(Node6U16 {
                                    nbr,
                                    _pad: [0u16; 2],
                                    sign,
                                });
                            });
                            colors.push((idxs, nodes));
                        }
                        S1ColorStorage::Deg6U16 {
                            colors,
                            uniform_deg6,
                        }
                    } else {
                        let mut colors = Vec::with_capacity(coloring.num_colors());
                        for c in 0..coloring.num_colors() {
                            let cls = coloring.color_class(c);
                            let mut idxs = Vec::with_capacity(cls.len());
                            let mut nodes = Vec::with_capacity(cls.len());
                            cls.for_each_usize(|ui| {
                                let lo = offsets[ui] as usize;
                                let hi = offsets[ui + 1] as usize;
                                let deg = hi - lo;
                                assert!(deg <= 6);
                                let mut nbr = [ui as u32; 6];
                                let mut sign = [0u16; 8];
                                for k in 0..deg {
                                    nbr[k] = nbr_idx[lo + k];
                                    sign[k] = if nbr_w[lo + k] < 0 { 0xFFFF } else { 0x0000 };
                                }
                                sign[6] = (deg as u16).wrapping_neg();
                                sign[7] = deg as u16;
                                idxs.push(ui as u32);
                                nodes.push(Node6U32 { nbr, sign });
                            });
                            colors.push((idxs, nodes));
                        }
                        S1ColorStorage::Deg6U32 {
                            colors,
                            uniform_deg6,
                        }
                    }
                } else if !force_i64_fallback && !graph.has_fields() && graph.weights_fit_i8() {
                    let nbr_w_i8: Vec<i8> = nbr_w.iter().map(|&w| w as i8).collect();
                    if borrow_graph {
                        S1ColorStorage::CsrI8Ref {
                            num_colors: coloring.num_colors(),
                            nbr_w: nbr_w_i8,
                        }
                    } else {
                        S1ColorStorage::CsrI8 {
                            colors: coloring.colors_to_vec(),
                            offsets: offsets.clone(),
                            nbr_idx: nbr_idx.clone(),
                            nbr_w: nbr_w_i8,
                        }
                    }
                } else {
                    let max_abs_field = graph
                        .field_min()
                        .unsigned_abs()
                        .max(graph.field_max().unsigned_abs());
                    let small_coeffs = graph.weights_fit_i8() && max_abs_field <= 127;
                    let fields_slice = graph.fields();
                    let mut max_abs_force: u128 = 0;
                    for i in 0..n {
                        let lo = offsets[i] as usize;
                        let hi = offsets[i + 1] as usize;
                        let mut bound: u128 = if fields_slice.is_empty() {
                            0
                        } else {
                            u128::from(fields_slice[i].unsigned_abs())
                        };
                        for &w in &nbr_w[lo..hi] {
                            bound += u128::from(w.unsigned_abs());
                        }
                        if bound > max_abs_force {
                            max_abs_force = bound;
                        }
                    }
                    let weights_fit_i16 = graph.weight_min() >= i32::from(i16::MIN)
                        && graph.weight_max() <= i32::from(i16::MAX);
                    let force_fits_i32 =
                        !force_i64_fallback && max_abs_force <= u128::from(i32::MAX as u32);
                    let max_abs_force_u64 = max_abs_force.min(u128::from(u64::MAX)) as u64;
                    if borrow_graph {
                        S1ColorStorage::CsrFieldI32Ref {
                            num_colors: coloring.num_colors(),
                            num_half_edges: nbr_idx.len(),
                            has_fields: !fields_slice.is_empty(),
                            small_coeffs,
                            weights_fit_i16,
                            force_fits_i32,
                            max_abs_force: max_abs_force_u64,
                        }
                    } else {
                        S1ColorStorage::CsrFieldI32 {
                            colors: coloring.colors_to_vec(),
                            offsets: offsets.clone(),
                            nbr_idx: nbr_idx.clone(),
                            nbr_w: nbr_w.clone(),
                            fields: fields_slice.to_vec(),
                            small_coeffs,
                            weights_fit_i16,
                            force_fits_i32,
                            max_abs_force: max_abs_force_u64,
                        }
                    }
                }
            }
        };

        Self {
            graph_id: graph.graph_id(),
            num_nodes: n,
            is_bipartite: coloring.is_bipartite(),
            storage,
        }
    }

    #[inline]
    pub fn graph_id(&self) -> u64 {
        self.graph_id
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
    pub fn is_deg6_storage(&self) -> bool {
        matches!(
            self.storage,
            S1ColorStorage::Deg6U16 { .. } | S1ColorStorage::Deg6U32 { .. }
        )
    }

    #[inline]
    pub fn is_csr_field_i32_fast(&self) -> bool {
        matches!(
            self.storage,
            S1ColorStorage::CsrFieldI32 {
                force_fits_i32: true,
                ..
            } | S1ColorStorage::CsrFieldI32Ref {
                force_fits_i32: true,
                ..
            }
        )
    }

    #[inline]
    pub fn is_borrowed(&self) -> bool {
        matches!(
            self.storage,
            S1ColorStorage::Deg4Ref { .. }
                | S1ColorStorage::CsrI8Ref { .. }
                | S1ColorStorage::CsrFieldI32Ref { .. }
        )
    }

    #[inline]
    pub fn is_borrowed_csr(&self) -> bool {
        matches!(
            self.storage,
            S1ColorStorage::CsrI8Ref { .. } | S1ColorStorage::CsrFieldI32Ref { .. }
        )
    }

    pub fn heap_bytes(&self) -> usize {
        match &self.storage {
            S1ColorStorage::Deg4U16 { colors } => colors
                .iter()
                .map(|(i, n)| {
                    i.len() * std::mem::size_of::<u16>()
                        + n.len() * std::mem::size_of::<Node4U16>()
                })
                .sum(),
            S1ColorStorage::Deg4U32 { colors } => colors
                .iter()
                .map(|(i, n)| {
                    i.len() * std::mem::size_of::<u32>()
                        + n.len() * std::mem::size_of::<Node4U32>()
                })
                .sum(),
            S1ColorStorage::Deg4Ref { .. } => 0,
            S1ColorStorage::Deg6U16 { colors, .. } => colors
                .iter()
                .map(|(i, n)| {
                    i.len() * std::mem::size_of::<u16>()
                        + n.len() * std::mem::size_of::<Node6U16>()
                })
                .sum(),
            S1ColorStorage::Deg6U32 { colors, .. } => colors
                .iter()
                .map(|(i, n)| {
                    i.len() * std::mem::size_of::<u32>()
                        + n.len() * std::mem::size_of::<Node6U32>()
                })
                .sum(),
            S1ColorStorage::CsrI8 {
                colors,
                offsets,
                nbr_idx,
                nbr_w,
            } => {
                colors.iter().map(|v| v.len() * 4).sum::<usize>()
                    + offsets.len() * 4
                    + nbr_idx.len() * 4
                    + nbr_w.len()
            }
            S1ColorStorage::CsrI8Ref { nbr_w, .. } => nbr_w.len(),
            S1ColorStorage::CsrFieldI32 {
                colors,
                offsets,
                nbr_idx,
                nbr_w,
                fields,
                ..
            } => {
                colors.iter().map(|v| v.len() * 4).sum::<usize>()
                    + offsets.len() * 4
                    + nbr_idx.len() * 4
                    + nbr_w.len() * 4
                    + fields.len() * 4
            }
            S1ColorStorage::CsrFieldI32Ref { .. } => 0,
        }
    }

    #[inline]
    pub fn num_colors(&self) -> usize {
        match &self.storage {
            S1ColorStorage::Deg4U16 { colors } => colors.len(),
            S1ColorStorage::Deg4U32 { colors } => colors.len(),
            S1ColorStorage::Deg4Ref { num_colors } => *num_colors,
            S1ColorStorage::Deg6U16 { colors, .. } => colors.len(),
            S1ColorStorage::Deg6U32 { colors, .. } => colors.len(),
            S1ColorStorage::CsrI8 { colors, .. } => colors.len(),
            S1ColorStorage::CsrI8Ref { num_colors, .. } => *num_colors,
            S1ColorStorage::CsrFieldI32 { colors, .. } => colors.len(),
            S1ColorStorage::CsrFieldI32Ref { num_colors, .. } => *num_colors,
        }
    }
}

macro_rules! for_class_idx {
    ($cls:expr, $i:ident, $body:block) => {
        match $cls {
            ColorClassRef::Range { start, len } => {
                let s = start as usize;
                let e = s + len as usize;
                for $i in s..e $body
            }
            ColorClassRef::Slice(verts) => {
                for &u in verts {
                    let $i = u as usize;
                    $body
                }
            }
        }
    };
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

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn deg4_ref_step_node_w8(
    base: *mut u16,
    ui: usize,
    row: &[u32; 4],
    v_neg2step: std::arch::aarch64::uint16x8_t,
    v_neg4step: std::arch::aarch64::uint16x8_t,
) {
    use std::arch::aarch64::*;
    let pi_ptr = base.add(ui * 8);
    let pi = vld1q_u16(pi_ptr);
    let raw_v = vld1q_u32(row.as_ptr());
    let signs = vmovn_u32(vreinterpretq_u32_s32(vshrq_n_s32::<31>(
        vreinterpretq_s32_u32(raw_v),
    )));

    let p0 = vld1q_u16(base.add(((row[0] & INDEX_MASK_U32) as usize) * 8));
    let p1 = vld1q_u16(base.add(((row[1] & INDEX_MASK_U32) as usize) * 8));
    let p2 = vld1q_u16(base.add(((row[2] & INDEX_MASK_U32) as usize) * 8));
    let p3 = vld1q_u16(base.add(((row[3] & INDEX_MASK_U32) as usize) * 8));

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

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn deg4_ref_step_node_w8_scalar(
    phases: &mut [Lane8],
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
        for lane in 0..8 {
            let diff = pj[lane].wrapping_sub(pi[lane]);
            let take_pos = ((diff as i16) < 0) ^ neg_w;
            out[lane] = out[lane].wrapping_add(if take_pos { pos_delta } else { neg_delta });
        }
    }
    phases[ui].0 = out;
}

#[inline(always)]
fn color_step_deg4_ref_w8(
    phases: &mut [Lane8],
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
                        deg4_ref_step_node_w8(base, s + off, row, v_neg2step, v_neg4step);
                    }
                }
                ColorClassRef::Slice(verts) => {
                    for &u in verts {
                        let ui = u as usize;
                        deg4_ref_step_node_w8(base, ui, &adj4[ui], v_neg2step, v_neg4step);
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
                    deg4_ref_step_node_w8_scalar(phases, s + off, row, pos_delta, neg_delta);
                }
            }
            ColorClassRef::Slice(verts) => {
                for &u in verts {
                    let ui = u as usize;
                    deg4_ref_step_node_w8_scalar(phases, ui, &adj4[ui], pos_delta, neg_delta);
                }
            }
        }
    }
}

#[inline(always)]
fn color_step_deg6_u16_w8(
    phases: &mut [Lane8],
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
                    let pi_ptr = base.add((idx_u16 as usize) * 8);
                    let pi = vld1q_u16(pi_ptr);
                    let signs = vld1q_u16(node.sign.as_ptr());

                    let p0 = vld1q_u16(base.add((node.nbr[0] as usize) * 8));
                    let p1 = vld1q_u16(base.add((node.nbr[1] as usize) * 8));
                    let p2 = vld1q_u16(base.add((node.nbr[2] as usize) * 8));
                    let p3 = vld1q_u16(base.add((node.nbr[3] as usize) * 8));
                    let p4 = vld1q_u16(base.add((node.nbr[4] as usize) * 8));
                    let p5 = vld1q_u16(base.add((node.nbr[5] as usize) * 8));

                    let m0 = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(p0, pi))),
                        vdupq_laneq_u16::<0>(signs),
                    );
                    let m1 = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(p1, pi))),
                        vdupq_laneq_u16::<1>(signs),
                    );
                    let m2 = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(p2, pi))),
                        vdupq_laneq_u16::<2>(signs),
                    );
                    let m3 = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(p3, pi))),
                        vdupq_laneq_u16::<3>(signs),
                    );
                    let m4 = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(p4, pi))),
                        vdupq_laneq_u16::<4>(signs),
                    );
                    let m5 = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(p5, pi))),
                        vdupq_laneq_u16::<5>(signs),
                    );

                    let c = vaddq_u16(
                        vaddq_u16(vaddq_u16(m0, m1), vaddq_u16(m2, m3)),
                        vaddq_u16(m4, m5),
                    );
                    let net_delta = vmlaq_u16(v_neg6step, c, v_neg2step);
                    vst1q_u16(pi_ptr, vaddq_u16(pi, net_delta));
                }
            } else {
                for (&idx_u16, node) in indices.iter().zip(nodes.iter()) {
                    let pi_ptr = base.add((idx_u16 as usize) * 8);
                    let pi = vld1q_u16(pi_ptr);
                    let signs = vld1q_u16(node.sign.as_ptr());

                    let p0 = vld1q_u16(base.add((node.nbr[0] as usize) * 8));
                    let p1 = vld1q_u16(base.add((node.nbr[1] as usize) * 8));
                    let p2 = vld1q_u16(base.add((node.nbr[2] as usize) * 8));
                    let p3 = vld1q_u16(base.add((node.nbr[3] as usize) * 8));
                    let p4 = vld1q_u16(base.add((node.nbr[4] as usize) * 8));
                    let p5 = vld1q_u16(base.add((node.nbr[5] as usize) * 8));

                    let m0 = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(p0, pi))),
                        vdupq_laneq_u16::<0>(signs),
                    );
                    let m1 = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(p1, pi))),
                        vdupq_laneq_u16::<1>(signs),
                    );
                    let m2 = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(p2, pi))),
                        vdupq_laneq_u16::<2>(signs),
                    );
                    let m3 = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(p3, pi))),
                        vdupq_laneq_u16::<3>(signs),
                    );
                    let m4 = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(p4, pi))),
                        vdupq_laneq_u16::<4>(signs),
                    );
                    let m5 = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(p5, pi))),
                        vdupq_laneq_u16::<5>(signs),
                    );

                    let c = vaddq_u16(
                        vaddq_u16(vaddq_u16(m0, m1), vaddq_u16(m2, m3)),
                        vaddq_u16(m4, m5),
                    );
                    let v_neg_d = vmulq_u16(vdupq_laneq_u16::<6>(signs), v_pos);
                    let net_delta = vmlaq_u16(v_neg_d, c, v_neg2step);
                    vst1q_u16(pi_ptr, vaddq_u16(pi, net_delta));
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
fn color_step_deg6_u32_w8(
    phases: &mut [Lane8],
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
                    let pi_ptr = base.add((idx_u32 as usize) * 8);
                    let pi = vld1q_u16(pi_ptr);
                    let signs = vld1q_u16(node.sign.as_ptr());

                    let p0 = vld1q_u16(base.add((node.nbr[0] as usize) * 8));
                    let p1 = vld1q_u16(base.add((node.nbr[1] as usize) * 8));
                    let p2 = vld1q_u16(base.add((node.nbr[2] as usize) * 8));
                    let p3 = vld1q_u16(base.add((node.nbr[3] as usize) * 8));
                    let p4 = vld1q_u16(base.add((node.nbr[4] as usize) * 8));
                    let p5 = vld1q_u16(base.add((node.nbr[5] as usize) * 8));

                    let m0 = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(p0, pi))),
                        vdupq_laneq_u16::<0>(signs),
                    );
                    let m1 = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(p1, pi))),
                        vdupq_laneq_u16::<1>(signs),
                    );
                    let m2 = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(p2, pi))),
                        vdupq_laneq_u16::<2>(signs),
                    );
                    let m3 = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(p3, pi))),
                        vdupq_laneq_u16::<3>(signs),
                    );
                    let m4 = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(p4, pi))),
                        vdupq_laneq_u16::<4>(signs),
                    );
                    let m5 = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(p5, pi))),
                        vdupq_laneq_u16::<5>(signs),
                    );

                    let c = vaddq_u16(
                        vaddq_u16(vaddq_u16(m0, m1), vaddq_u16(m2, m3)),
                        vaddq_u16(m4, m5),
                    );
                    let net_delta = vmlaq_u16(v_neg6step, c, v_neg2step);
                    vst1q_u16(pi_ptr, vaddq_u16(pi, net_delta));
                }
            } else {
                for (&idx_u32, node) in indices.iter().zip(nodes.iter()) {
                    let pi_ptr = base.add((idx_u32 as usize) * 8);
                    let pi = vld1q_u16(pi_ptr);
                    let signs = vld1q_u16(node.sign.as_ptr());

                    let p0 = vld1q_u16(base.add((node.nbr[0] as usize) * 8));
                    let p1 = vld1q_u16(base.add((node.nbr[1] as usize) * 8));
                    let p2 = vld1q_u16(base.add((node.nbr[2] as usize) * 8));
                    let p3 = vld1q_u16(base.add((node.nbr[3] as usize) * 8));
                    let p4 = vld1q_u16(base.add((node.nbr[4] as usize) * 8));
                    let p5 = vld1q_u16(base.add((node.nbr[5] as usize) * 8));

                    let m0 = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(p0, pi))),
                        vdupq_laneq_u16::<0>(signs),
                    );
                    let m1 = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(p1, pi))),
                        vdupq_laneq_u16::<1>(signs),
                    );
                    let m2 = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(p2, pi))),
                        vdupq_laneq_u16::<2>(signs),
                    );
                    let m3 = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(p3, pi))),
                        vdupq_laneq_u16::<3>(signs),
                    );
                    let m4 = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(p4, pi))),
                        vdupq_laneq_u16::<4>(signs),
                    );
                    let m5 = veorq_u16(
                        vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(p5, pi))),
                        vdupq_laneq_u16::<5>(signs),
                    );

                    let c = vaddq_u16(
                        vaddq_u16(vaddq_u16(m0, m1), vaddq_u16(m2, m3)),
                        vaddq_u16(m4, m5),
                    );
                    let v_neg_d = vmulq_u16(vdupq_laneq_u16::<6>(signs), v_pos);
                    let net_delta = vmlaq_u16(v_neg_d, c, v_neg2step);
                    vst1q_u16(pi_ptr, vaddq_u16(pi, net_delta));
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
                let pi_ptr = base.add(i * 8);
                let pi = vld1q_u16(pi_ptr);
                let mut acc = vdupq_n_u16(0);
                let mut w_sum = 0u16;
                let lo = *offsets.get_unchecked(i) as usize;
                let hi = *offsets.get_unchecked(i + 1) as usize;
                for e in lo..hi {
                    let j = *nbr_idx.get_unchecked(e) as usize;
                    let w_u16 = (*nbr_w.get_unchecked(e) as i16) as u16;
                    w_sum = w_sum.wrapping_add(w_u16);
                    let pj = vld1q_u16(base.add(j * 8));
                    let mask = vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(pj, pi)));
                    acc = vaddq_u16(acc, vandq_u16(vdupq_n_u16(w_u16), mask));
                }
                let force = vsubq_u16(vshlq_n_u16::<1>(acc), vdupq_n_u16(w_sum));
                let net = vmulq_u16(force, v_step);
                vst1q_u16(pi_ptr, vaddq_u16(pi, net));
            });
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for_class_idx!(indices, i, {
            let pi = phases[i].0;
            let mut acc = [0u16; 8];
            let mut w_sum = 0u16;
            let lo = offsets[i] as usize;
            let hi = offsets[i + 1] as usize;
            for e in lo..hi {
                let j = nbr_idx[e] as usize;
                let w_u16 = (nbr_w[e] as i16) as u16;
                w_sum = w_sum.wrapping_add(w_u16);
                let pj = phases[j].0;
                for lane in 0..8 {
                    let diff = pj[lane].wrapping_sub(pi[lane]);
                    let mask = ((diff as i16) >> 15) as u16;
                    acc[lane] = acc[lane].wrapping_add(w_u16 & mask);
                }
            }
            let mut out = pi;
            for lane in 0..8 {
                let force = acc[lane].wrapping_shl(1).wrapping_sub(w_sum);
                out[lane] = out[lane].wrapping_add(force.wrapping_mul(step_u16));
            }
            phases[i].0 = out;
        });
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn scale_i32x4_pair_f64_to_u16x8(
    f0: std::arch::aarch64::int32x4_t,
    f1: std::arch::aarch64::int32x4_t,
    v_step_f64: std::arch::aarch64::float64x2_t,
) -> std::arch::aarch64::uint16x8_t {
    use std::arch::aarch64::*;
    let d01 = vcvtaq_s64_f64(vmulq_f64(
        vcvtq_f64_s64(vmovl_s32(vget_low_s32(f0))),
        v_step_f64,
    ));
    let d23 = vcvtaq_s64_f64(vmulq_f64(vcvtq_f64_s64(vmovl_high_s32(f0)), v_step_f64));
    let d45 = vcvtaq_s64_f64(vmulq_f64(
        vcvtq_f64_s64(vmovl_s32(vget_low_s32(f1))),
        v_step_f64,
    ));
    let d67 = vcvtaq_s64_f64(vmulq_f64(vcvtq_f64_s64(vmovl_high_s32(f1)), v_step_f64));
    let u0123 = vcombine_u32(
        vmovn_u64(vreinterpretq_u64_s64(d01)),
        vmovn_u64(vreinterpretq_u64_s64(d23)),
    );
    let u4567 = vcombine_u32(
        vmovn_u64(vreinterpretq_u64_s64(d45)),
        vmovn_u64(vreinterpretq_u64_s64(d67)),
    );
    vcombine_u16(vmovn_u32(u0123), vmovn_u32(u4567))
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn color_step_csr_field_i32_w8(
    phases: &mut [Lane8],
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
                        let pi_ptr = base.add(i * 8);
                        let pi = vld1q_u16(pi_ptr);
                        let mut acc = vdupq_n_u16(0);
                        let mut w_sum = 0u16;
                        let lo = *offsets.get_unchecked(i) as usize;
                        let hi = *offsets.get_unchecked(i + 1) as usize;
                        for e in lo..hi {
                            let j = *nbr_idx.get_unchecked(e) as usize;
                            let w_u16 = *nbr_w.get_unchecked(e) as u16;
                            w_sum = w_sum.wrapping_add(w_u16);
                            let pj = vld1q_u16(base.add(j * 8));
                            let mask = vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(pj, pi)));
                            acc = vaddq_u16(acc, vandq_u16(vdupq_n_u16(w_u16), mask));
                        }
                        if has_fields {
                            let h = *fields.get_unchecked(i);
                            if h != 0 {
                                let h_u16 = h as u16;
                                w_sum = w_sum.wrapping_add(h_u16);
                                let mask =
                                    vcltzq_s16(vreinterpretq_s16_u16(vsubq_u16(v_zero_u16, pi)));
                                acc = vaddq_u16(acc, vandq_u16(vdupq_n_u16(h_u16), mask));
                            }
                        }
                        let force = vsubq_u16(vshlq_n_u16::<1>(acc), vdupq_n_u16(w_sum));
                        let delta = vmulq_u16(force, v_step_u16);
                        vst1q_u16(pi_ptr, vaddq_u16(pi, delta));
                    });
                } else if use_i16_widen {
                    let v_step_f64 = vdupq_n_f64(step_f64);
                    for_class_idx!(indices, i, {
                        let pi_ptr = base.add(i * 8);
                        let pi = vld1q_u16(pi_ptr);
                        let mut f0 = vdupq_n_s32(0);
                        let mut f1 = vdupq_n_s32(0);
                        let mut w_sum = 0i32;
                        let lo = *offsets.get_unchecked(i) as usize;
                        let hi = *offsets.get_unchecked(i + 1) as usize;
                        for e in lo..hi {
                            let j = *nbr_idx.get_unchecked(e) as usize;
                            let w = *nbr_w.get_unchecked(e);
                            w_sum += w;
                            let pj = vld1q_u16(base.add(j * 8));
                            let lt = vreinterpretq_s16_u16(vcltzq_s16(vreinterpretq_s16_u16(
                                vsubq_u16(pj, pi),
                            )));
                            let term = vandq_s16(vdupq_n_s16(w as i16), lt);
                            f0 = vaddw_s16(f0, vget_low_s16(term));
                            f1 = vaddw_high_s16(f1, term);
                        }
                        let v_wsum = vdupq_n_s32(w_sum);
                        f0 = vsubq_s32(vshlq_n_s32::<1>(f0), v_wsum);
                        f1 = vsubq_s32(vshlq_n_s32::<1>(f1), v_wsum);
                        if has_fields {
                            let h = *fields.get_unchecked(i);
                            if h != 0 {
                                let h_pos = vdupq_n_s32(h);
                                let h_neg = vnegq_s32(h_pos);
                                let lt = vreinterpretq_s16_u16(vcltzq_s16(vreinterpretq_s16_u16(
                                    vsubq_u16(v_zero_u16, pi),
                                )));
                                let m0 = vreinterpretq_u32_s32(vmovl_s16(vget_low_s16(lt)));
                                let m1 = vreinterpretq_u32_s32(vmovl_high_s16(lt));
                                f0 = vaddq_s32(f0, vbslq_s32(m0, h_pos, h_neg));
                                f1 = vaddq_s32(f1, vbslq_s32(m1, h_pos, h_neg));
                            }
                        }
                        let delta = scale_i32x4_pair_f64_to_u16x8(f0, f1, v_step_f64);
                        vst1q_u16(pi_ptr, vaddq_u16(pi, delta));
                    });
                } else {
                    let v_step_f64 = vdupq_n_f64(step_f64);
                    for_class_idx!(indices, i, {
                        let pi_ptr = base.add(i * 8);
                        let pi = vld1q_u16(pi_ptr);
                        let mut f0 = vdupq_n_s32(0);
                        let mut f1 = vdupq_n_s32(0);
                        let lo = *offsets.get_unchecked(i) as usize;
                        let hi = *offsets.get_unchecked(i + 1) as usize;
                        for e in lo..hi {
                            let j = *nbr_idx.get_unchecked(e) as usize;
                            let w = *nbr_w.get_unchecked(e);
                            let pj = vld1q_u16(base.add(j * 8));
                            let w_pos = vdupq_n_s32(w);
                            let w_neg = vnegq_s32(w_pos);
                            let lt = vreinterpretq_s16_u16(vcltzq_s16(vreinterpretq_s16_u16(
                                vsubq_u16(pj, pi),
                            )));
                            let m0 = vreinterpretq_u32_s32(vmovl_s16(vget_low_s16(lt)));
                            let m1 = vreinterpretq_u32_s32(vmovl_high_s16(lt));
                            f0 = vaddq_s32(f0, vbslq_s32(m0, w_pos, w_neg));
                            f1 = vaddq_s32(f1, vbslq_s32(m1, w_pos, w_neg));
                        }
                        if has_fields {
                            let h = *fields.get_unchecked(i);
                            if h != 0 {
                                let h_pos = vdupq_n_s32(h);
                                let h_neg = vnegq_s32(h_pos);
                                let lt = vreinterpretq_s16_u16(vcltzq_s16(vreinterpretq_s16_u16(
                                    vsubq_u16(v_zero_u16, pi),
                                )));
                                let m0 = vreinterpretq_u32_s32(vmovl_s16(vget_low_s16(lt)));
                                let m1 = vreinterpretq_u32_s32(vmovl_high_s16(lt));
                                f0 = vaddq_s32(f0, vbslq_s32(m0, h_pos, h_neg));
                                f1 = vaddq_s32(f1, vbslq_s32(m1, h_pos, h_neg));
                            }
                        }
                        let delta = scale_i32x4_pair_f64_to_u16x8(f0, f1, v_step_f64);
                        vst1q_u16(pi_ptr, vaddq_u16(pi, delta));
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
    });
}

#[inline(always)]
fn color_step_deg4_u16_w16(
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
fn color_step_deg4_u32_w16(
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
fn color_step_deg4_ref_w16(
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
fn color_step_deg6_u16_w16(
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
fn color_step_deg6_u32_w16(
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
fn color_step_csr_w16(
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
fn color_step_csr_field_i32_w16(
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

pub struct S1StateW8 {
    phases: Vec<Lane8>,
}

impl S1StateW8 {
    pub fn new(num_nodes: usize, seeds: &[u64; 8]) -> Self {
        let dist = Uniform::new(0.0_f64, 2.0 * std::f64::consts::PI).expect("valid uniform range");
        let mut rngs: [ChaCha8Rng; 8] =
            std::array::from_fn(|lane| ChaCha8Rng::seed_from_u64(seeds[lane]));
        let mut phases = Vec::with_capacity(num_nodes);
        for _ in 0..num_nodes {
            let mut row = [0u16; 8];
            for (slot, rng) in row.iter_mut().zip(rngs.iter_mut()) {
                *slot = rad_to_u16(dist.sample(rng));
            }
            phases.push(Lane8(row));
        }
        Self { phases }
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.phases.len()
    }

    pub fn step_sweeps(&mut self, graph: &S1ColorGraph, num_sweeps: usize, alpha_rad: f64) {
        self.step_sweeps_inner(graph, None, num_sweeps, alpha_rad);
    }

    pub fn step_sweeps_with_graph(
        &mut self,
        s1_graph: &S1ColorGraph,
        graph: &Graph,
        coloring: &VertexColoring,
        num_sweeps: usize,
        alpha_rad: f64,
    ) {
        self.step_sweeps_inner(s1_graph, Some((graph, coloring)), num_sweeps, alpha_rad);
    }

    fn step_sweeps_inner(
        &mut self,
        graph: &S1ColorGraph,
        ext: Option<(&Graph, &VertexColoring)>,
        num_sweeps: usize,
        alpha_rad: f64,
    ) {
        assert_eq!(self.phases.len(), graph.num_nodes);
        if let Some((ext_graph, _)) = ext {
            assert_eq!(ext_graph.graph_id(), graph.graph_id);
        }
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
            S1ColorStorage::Deg4Ref { num_colors } => {
                let (ext_graph, ext_coloring) =
                    ext.expect("borrowed S1ColorGraph requires step_sweeps_with_graph");
                assert_eq!(ext_coloring.graph_id(), ext_graph.graph_id());
                let n = graph.num_nodes;
                assert_eq!(ext_graph.num_nodes(), n);
                assert_eq!(ext_coloring.num_nodes(), n);
                assert_eq!(ext_coloring.num_colors(), *num_colors);
                if step_u16 == 0 {
                    return;
                }
                let Adjacency::UnitDeg4(adj4) = ext_graph.adj() else {
                    panic!("borrowed S1 Deg4Ref requires Adjacency::UnitDeg4");
                };
                assert_eq!(adj4.len(), n);
                for _ in 0..num_sweeps {
                    for c in 0..ext_coloring.num_colors() {
                        color_step_deg4_ref_w8(
                            &mut self.phases,
                            ext_coloring.color_class(c),
                            adj4,
                            step_u16,
                        );
                    }
                }
            }
            S1ColorStorage::Deg6U16 {
                colors,
                uniform_deg6,
            } => {
                if step_u16 == 0 {
                    return;
                }
                for _ in 0..num_sweeps {
                    for (idxs, nodes) in colors {
                        color_step_deg6_u16_w8(
                            &mut self.phases,
                            idxs,
                            nodes,
                            step_u16,
                            *uniform_deg6,
                        );
                    }
                }
            }
            S1ColorStorage::Deg6U32 {
                colors,
                uniform_deg6,
            } => {
                if step_u16 == 0 {
                    return;
                }
                for _ in 0..num_sweeps {
                    for (idxs, nodes) in colors {
                        color_step_deg6_u32_w8(
                            &mut self.phases,
                            idxs,
                            nodes,
                            step_u16,
                            *uniform_deg6,
                        );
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
                            ColorClassRef::Slice(idxs),
                            offsets,
                            nbr_idx,
                            nbr_w,
                            step_u16,
                        );
                    }
                }
            }
            S1ColorStorage::CsrI8Ref { num_colors, nbr_w } => {
                let (ext_graph, ext_coloring) =
                    ext.expect("borrowed S1ColorGraph requires step_sweeps_with_graph");
                assert_eq!(ext_coloring.graph_id(), ext_graph.graph_id());
                let n = graph.num_nodes;
                assert_eq!(ext_graph.num_nodes(), n);
                assert_eq!(ext_coloring.num_nodes(), n);
                assert_eq!(ext_coloring.num_colors(), *num_colors);
                if step_u16 == 0 {
                    return;
                }
                let Adjacency::Csr {
                    offsets, nbr_idx, ..
                } = ext_graph.adj()
                else {
                    panic!("borrowed S1 CsrI8Ref requires Adjacency::Csr");
                };
                assert_eq!(offsets.len(), n + 1);
                assert_eq!(nbr_idx.len(), nbr_w.len());
                assert_eq!(offsets[n] as usize, nbr_idx.len());
                for _ in 0..num_sweeps {
                    for c in 0..ext_coloring.num_colors() {
                        color_step_csr_w8(
                            &mut self.phases,
                            ext_coloring.color_class(c),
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
                weights_fit_i16,
                force_fits_i32,
                max_abs_force,
            } => {
                let use_exact_u16 = *small_coeffs && step_u16 > 0;
                for _ in 0..num_sweeps {
                    for idxs in colors {
                        color_step_csr_field_i32_w8(
                            &mut self.phases,
                            ColorClassRef::Slice(idxs),
                            offsets,
                            nbr_idx,
                            nbr_w,
                            fields,
                            step_u16,
                            step_f64,
                            use_exact_u16,
                            *weights_fit_i16,
                            *force_fits_i32,
                            *max_abs_force,
                        );
                    }
                }
            }
            S1ColorStorage::CsrFieldI32Ref {
                num_colors,
                num_half_edges,
                has_fields,
                small_coeffs,
                weights_fit_i16,
                force_fits_i32,
                max_abs_force,
            } => {
                let (ext_graph, ext_coloring) =
                    ext.expect("borrowed S1ColorGraph requires step_sweeps_with_graph");
                assert_eq!(ext_coloring.graph_id(), ext_graph.graph_id());
                let n = graph.num_nodes;
                assert_eq!(ext_graph.num_nodes(), n);
                assert_eq!(ext_coloring.num_nodes(), n);
                assert_eq!(ext_coloring.num_colors(), *num_colors);
                let Adjacency::Csr {
                    offsets,
                    nbr_idx,
                    nbr_w,
                } = ext_graph.adj()
                else {
                    panic!("borrowed S1 CsrFieldI32Ref requires Adjacency::Csr");
                };
                let fields = ext_graph.fields();
                assert_eq!(offsets.len(), n + 1);
                assert_eq!(nbr_idx.len(), *num_half_edges);
                assert_eq!(nbr_idx.len(), nbr_w.len());
                assert_eq!(offsets[n] as usize, nbr_idx.len());
                assert_eq!(!fields.is_empty(), *has_fields);
                assert!(fields.is_empty() || fields.len() == n);
                let use_exact_u16 = *small_coeffs && step_u16 > 0;
                for _ in 0..num_sweeps {
                    for c in 0..ext_coloring.num_colors() {
                        color_step_csr_field_i32_w8(
                            &mut self.phases,
                            ext_coloring.color_class(c),
                            offsets,
                            nbr_idx,
                            nbr_w,
                            fields,
                            step_u16,
                            step_f64,
                            use_exact_u16,
                            *weights_fit_i16,
                            *force_fits_i32,
                            *max_abs_force,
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

    pub fn fill_lane(&mut self, lane: usize, mut f: impl FnMut(usize) -> u16) {
        assert!(lane < 8);
        for (i, node) in self.phases.iter_mut().enumerate() {
            node.0[lane] = f(i);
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

    pub fn align_and_binarize_bisector64_bits_only(
        &self,
        graph: &Graph,
        dst_bits: &mut [&mut [u64]; 8],
    ) -> [i64; 8] {
        assert!(!graph.has_fields());
        let n = self.phases.len();
        assert_eq!(n, graph.num_nodes());
        let num_words = n.div_ceil(64);
        for bits in dst_bits.iter() {
            assert!(bits.len() >= num_words);
        }
        let edges = graph.edges();
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            let (best_cuts, best_thetas) = if graph.weights_fit_i8() {
                bisector64_best_w8_neon(&self.phases, edges)
            } else {
                bisector64_best_w8_portable(&self.phases, edges)
            };
            rotate_binarize_w8_neon(&self.phases, best_thetas, dst_bits);
            best_cuts
        }
        #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
        {
            let (best_cuts, best_thetas) = bisector64_best_w8_portable(&self.phases, edges);
            rotate_binarize_w8_portable(&self.phases, best_thetas, dst_bits);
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
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            unpack_binarize_pinned_w8_neon(&self.phases, dst_phases, dst_bits);
            pinned_axis_obj_w8_neon(&self.phases, graph)
        }
        #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
        {
            unpack_binarize_pinned_w8_portable(&self.phases, dst_phases, dst_bits);
            pinned_axis_obj_w8_portable(&self.phases, graph)
        }
    }

    pub fn binarize_pinned_axis_bits_only(
        &self,
        graph: &Graph,
        dst_bits: &mut [&mut [u64]; 8],
    ) -> [i64; 8] {
        let n = self.phases.len();
        assert_eq!(n, graph.num_nodes());
        let num_words = graph.num_words();
        for bits in dst_bits.iter() {
            assert!(bits.len() >= num_words);
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            binarize_pinned_w8_neon(&self.phases, dst_bits);
            pinned_axis_obj_w8_neon(&self.phases, graph)
        }
        #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
        {
            binarize_pinned_w8_portable(&self.phases, dst_bits);
            pinned_axis_obj_w8_portable(&self.phases, graph)
        }
    }
}

pub struct S1StateW16 {
    phases: Vec<Lane16>,
}

impl S1StateW16 {
    pub fn new(num_nodes: usize, seeds: &[u64; 16]) -> Self {
        let dist = Uniform::new(0.0_f64, 2.0 * std::f64::consts::PI).expect("valid uniform range");
        let mut rngs: [ChaCha8Rng; 16] =
            std::array::from_fn(|lane| ChaCha8Rng::seed_from_u64(seeds[lane]));
        let mut phases = Vec::with_capacity(num_nodes);
        for _ in 0..num_nodes {
            let mut row = [0u16; 16];
            for (slot, rng) in row.iter_mut().zip(rngs.iter_mut()) {
                *slot = rad_to_u16(dist.sample(rng));
            }
            phases.push(Lane16(row));
        }
        Self { phases }
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.phases.len()
    }

    pub fn step_sweeps(&mut self, graph: &S1ColorGraph, num_sweeps: usize, alpha_rad: f64) {
        self.step_sweeps_inner(graph, None, num_sweeps, alpha_rad);
    }

    pub fn step_sweeps_with_graph(
        &mut self,
        s1_graph: &S1ColorGraph,
        graph: &Graph,
        coloring: &VertexColoring,
        num_sweeps: usize,
        alpha_rad: f64,
    ) {
        self.step_sweeps_inner(s1_graph, Some((graph, coloring)), num_sweeps, alpha_rad);
    }

    fn step_sweeps_inner(
        &mut self,
        graph: &S1ColorGraph,
        ext: Option<(&Graph, &VertexColoring)>,
        num_sweeps: usize,
        alpha_rad: f64,
    ) {
        assert_eq!(self.phases.len(), graph.num_nodes);
        if let Some((ext_graph, _)) = ext {
            assert_eq!(ext_graph.graph_id(), graph.graph_id);
        }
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
                        color_step_deg4_u16_w16(&mut self.phases, idxs, nodes, step_u16);
                    }
                }
            }
            S1ColorStorage::Deg4U32 { colors } => {
                if step_u16 == 0 {
                    return;
                }
                for _ in 0..num_sweeps {
                    for (idxs, nodes) in colors {
                        color_step_deg4_u32_w16(&mut self.phases, idxs, nodes, step_u16);
                    }
                }
            }
            S1ColorStorage::Deg4Ref { num_colors } => {
                let (ext_graph, ext_coloring) =
                    ext.expect("borrowed S1ColorGraph requires step_sweeps_with_graph");
                assert_eq!(ext_coloring.graph_id(), ext_graph.graph_id());
                let n = graph.num_nodes;
                assert_eq!(ext_graph.num_nodes(), n);
                assert_eq!(ext_coloring.num_nodes(), n);
                assert_eq!(ext_coloring.num_colors(), *num_colors);
                if step_u16 == 0 {
                    return;
                }
                let Adjacency::UnitDeg4(adj4) = ext_graph.adj() else {
                    panic!("borrowed S1 Deg4Ref requires Adjacency::UnitDeg4");
                };
                assert_eq!(adj4.len(), n);
                for _ in 0..num_sweeps {
                    for c in 0..ext_coloring.num_colors() {
                        color_step_deg4_ref_w16(
                            &mut self.phases,
                            ext_coloring.color_class(c),
                            adj4,
                            step_u16,
                        );
                    }
                }
            }
            S1ColorStorage::Deg6U16 {
                colors,
                uniform_deg6,
            } => {
                if step_u16 == 0 {
                    return;
                }
                for _ in 0..num_sweeps {
                    for (idxs, nodes) in colors {
                        color_step_deg6_u16_w16(
                            &mut self.phases,
                            idxs,
                            nodes,
                            step_u16,
                            *uniform_deg6,
                        );
                    }
                }
            }
            S1ColorStorage::Deg6U32 {
                colors,
                uniform_deg6,
            } => {
                if step_u16 == 0 {
                    return;
                }
                for _ in 0..num_sweeps {
                    for (idxs, nodes) in colors {
                        color_step_deg6_u32_w16(
                            &mut self.phases,
                            idxs,
                            nodes,
                            step_u16,
                            *uniform_deg6,
                        );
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
                        color_step_csr_w16(
                            &mut self.phases,
                            ColorClassRef::Slice(idxs),
                            offsets,
                            nbr_idx,
                            nbr_w,
                            step_u16,
                        );
                    }
                }
            }
            S1ColorStorage::CsrI8Ref { num_colors, nbr_w } => {
                let (ext_graph, ext_coloring) =
                    ext.expect("borrowed S1ColorGraph requires step_sweeps_with_graph");
                assert_eq!(ext_coloring.graph_id(), ext_graph.graph_id());
                let n = graph.num_nodes;
                assert_eq!(ext_graph.num_nodes(), n);
                assert_eq!(ext_coloring.num_nodes(), n);
                assert_eq!(ext_coloring.num_colors(), *num_colors);
                if step_u16 == 0 {
                    return;
                }
                let Adjacency::Csr {
                    offsets, nbr_idx, ..
                } = ext_graph.adj()
                else {
                    panic!("borrowed S1 CsrI8Ref requires Adjacency::Csr");
                };
                assert_eq!(offsets.len(), n + 1);
                assert_eq!(nbr_idx.len(), nbr_w.len());
                assert_eq!(offsets[n] as usize, nbr_idx.len());
                for _ in 0..num_sweeps {
                    for c in 0..ext_coloring.num_colors() {
                        color_step_csr_w16(
                            &mut self.phases,
                            ext_coloring.color_class(c),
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
                weights_fit_i16,
                force_fits_i32,
                max_abs_force,
            } => {
                let use_exact_u16 = *small_coeffs && step_u16 > 0;
                for _ in 0..num_sweeps {
                    for idxs in colors {
                        color_step_csr_field_i32_w16(
                            &mut self.phases,
                            ColorClassRef::Slice(idxs),
                            offsets,
                            nbr_idx,
                            nbr_w,
                            fields,
                            step_u16,
                            step_f64,
                            use_exact_u16,
                            *weights_fit_i16,
                            *force_fits_i32,
                            *max_abs_force,
                        );
                    }
                }
            }
            S1ColorStorage::CsrFieldI32Ref {
                num_colors,
                num_half_edges,
                has_fields,
                small_coeffs,
                weights_fit_i16,
                force_fits_i32,
                max_abs_force,
            } => {
                let (ext_graph, ext_coloring) =
                    ext.expect("borrowed S1ColorGraph requires step_sweeps_with_graph");
                assert_eq!(ext_coloring.graph_id(), ext_graph.graph_id());
                let n = graph.num_nodes;
                assert_eq!(ext_graph.num_nodes(), n);
                assert_eq!(ext_coloring.num_nodes(), n);
                assert_eq!(ext_coloring.num_colors(), *num_colors);
                let Adjacency::Csr {
                    offsets,
                    nbr_idx,
                    nbr_w,
                } = ext_graph.adj()
                else {
                    panic!("borrowed S1 CsrFieldI32Ref requires Adjacency::Csr");
                };
                let fields = ext_graph.fields();
                assert_eq!(offsets.len(), n + 1);
                assert_eq!(nbr_idx.len(), *num_half_edges);
                assert_eq!(nbr_idx.len(), nbr_w.len());
                assert_eq!(offsets[n] as usize, nbr_idx.len());
                assert_eq!(!fields.is_empty(), *has_fields);
                assert!(fields.is_empty() || fields.len() == n);
                let use_exact_u16 = *small_coeffs && step_u16 > 0;
                for _ in 0..num_sweeps {
                    for c in 0..ext_coloring.num_colors() {
                        color_step_csr_field_i32_w16(
                            &mut self.phases,
                            ext_coloring.color_class(c),
                            offsets,
                            nbr_idx,
                            nbr_w,
                            fields,
                            step_u16,
                            step_f64,
                            use_exact_u16,
                            *weights_fit_i16,
                            *force_fits_i32,
                            *max_abs_force,
                        );
                    }
                }
            }
        }
    }

    pub fn unpack_into(&self, dst: &mut [&mut [u16]]) {
        let count = dst.len().min(16);
        let n = self.phases.len();
        for slice in dst.iter().take(count) {
            assert_eq!(slice.len(), n);
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if count == 16 {
            use std::arch::aarch64::*;
            let blocks = n / 8;
            let tail_start = blocks * 8;
            assert!(blocks * 8 <= self.phases.len());
            assert!(dst.iter().take(16).all(|s| s.len() >= blocks * 8));
            unsafe {
                let src_base = self.phases.as_ptr() as *const u16;
                for blk in 0..blocks {
                    let node = blk * 8;
                    let p_ptr = src_base.add(node * 16);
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
                        vst1q_u16(dst[lane].as_mut_ptr().add(node), col);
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
                        vst1q_u16(dst[lane + 8].as_mut_ptr().add(node), col);
                    }
                }
            }
            for (node, lanes) in self.phases.iter().enumerate().skip(tail_start) {
                for (lane, slice) in dst.iter_mut().take(16).enumerate() {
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
        let count = src.len().min(16);
        let n = self.phases.len();
        for slice in src.iter().take(count) {
            assert_eq!(slice.len(), n);
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if count == 16 {
            use std::arch::aarch64::*;
            let blocks = n / 8;
            let tail_start = blocks * 8;
            assert!(blocks * 8 <= self.phases.len());
            assert!(src.iter().take(16).all(|s| s.len() >= blocks * 8));
            unsafe {
                let dst_base = self.phases.as_mut_ptr() as *mut u16;
                for blk in 0..blocks {
                    let node = blk * 8;
                    let rows_lo = transpose_8x8_u16([
                        vld1q_u16(src[0].as_ptr().add(node)),
                        vld1q_u16(src[1].as_ptr().add(node)),
                        vld1q_u16(src[2].as_ptr().add(node)),
                        vld1q_u16(src[3].as_ptr().add(node)),
                        vld1q_u16(src[4].as_ptr().add(node)),
                        vld1q_u16(src[5].as_ptr().add(node)),
                        vld1q_u16(src[6].as_ptr().add(node)),
                        vld1q_u16(src[7].as_ptr().add(node)),
                    ]);
                    let rows_hi = transpose_8x8_u16([
                        vld1q_u16(src[8].as_ptr().add(node)),
                        vld1q_u16(src[9].as_ptr().add(node)),
                        vld1q_u16(src[10].as_ptr().add(node)),
                        vld1q_u16(src[11].as_ptr().add(node)),
                        vld1q_u16(src[12].as_ptr().add(node)),
                        vld1q_u16(src[13].as_ptr().add(node)),
                        vld1q_u16(src[14].as_ptr().add(node)),
                        vld1q_u16(src[15].as_ptr().add(node)),
                    ]);
                    let p_ptr = dst_base.add(node * 16);
                    for k in 0..8 {
                        vst1q_u16(p_ptr.add(k * 16), rows_lo[k]);
                        vst1q_u16(p_ptr.add(k * 16 + 8), rows_hi[k]);
                    }
                }
            }
            for (node, lanes) in self.phases.iter_mut().enumerate().skip(tail_start) {
                for (lane, slice) in src.iter().take(16).enumerate() {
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

    pub fn fill_lane(&mut self, lane: usize, mut f: impl FnMut(usize) -> u16) {
        assert!(lane < 16);
        for (i, node) in self.phases.iter_mut().enumerate() {
            node.0[lane] = f(i);
        }
    }

    pub fn align_and_binarize_bisector64(
        &self,
        graph: &Graph,
        dst_phases: &mut [&mut [u16]; 16],
        dst_bits: &mut [&mut [u64]; 16],
    ) -> [i64; 16] {
        assert!(!graph.has_fields());
        let n = self.phases.len();
        assert_eq!(n, graph.num_nodes());
        let num_words = n.div_ceil(64);
        for lane in 0..16 {
            assert_eq!(dst_phases[lane].len(), n);
            assert!(dst_bits[lane].len() >= num_words);
        }
        let edges = graph.edges();
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            let (best_cuts, best_thetas) = if graph.weights_fit_i8() {
                bisector64_best_w16_neon(&self.phases, edges)
            } else {
                bisector64_best_w16_portable(&self.phases, edges)
            };
            rotate_unpack_binarize_w16_neon(&self.phases, best_thetas, dst_phases, dst_bits);
            best_cuts
        }
        #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
        {
            let (best_cuts, best_thetas) = bisector64_best_w16_portable(&self.phases, edges);
            rotate_unpack_binarize_w16_portable(&self.phases, best_thetas, dst_phases, dst_bits);
            best_cuts
        }
    }

    pub fn align_and_binarize_bisector64_bits_only(
        &self,
        graph: &Graph,
        dst_bits: &mut [&mut [u64]; 16],
    ) -> [i64; 16] {
        assert!(!graph.has_fields());
        let n = self.phases.len();
        assert_eq!(n, graph.num_nodes());
        let num_words = n.div_ceil(64);
        for bits in dst_bits.iter() {
            assert!(bits.len() >= num_words);
        }
        let edges = graph.edges();
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            let (best_cuts, best_thetas) = if graph.weights_fit_i8() {
                bisector64_best_w16_neon(&self.phases, edges)
            } else {
                bisector64_best_w16_portable(&self.phases, edges)
            };
            rotate_binarize_w16_neon(&self.phases, best_thetas, dst_bits);
            best_cuts
        }
        #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
        {
            let (best_cuts, best_thetas) = bisector64_best_w16_portable(&self.phases, edges);
            rotate_binarize_w16_portable(&self.phases, best_thetas, dst_bits);
            best_cuts
        }
    }

    pub fn unpack_and_binarize_pinned_axis(
        &self,
        graph: &Graph,
        dst_phases: &mut [&mut [u16]; 16],
        dst_bits: &mut [&mut [u64]; 16],
    ) -> [i64; 16] {
        let n = self.phases.len();
        assert_eq!(n, graph.num_nodes());
        let num_words = graph.num_words();
        for lane in 0..16 {
            assert_eq!(dst_phases[lane].len(), n);
            assert!(dst_bits[lane].len() >= num_words);
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            unpack_binarize_pinned_w16_neon(&self.phases, dst_phases, dst_bits);
            pinned_axis_obj_w16_neon(&self.phases, graph)
        }
        #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
        {
            unpack_binarize_pinned_w16_portable(&self.phases, dst_phases, dst_bits);
            pinned_axis_obj_w16_portable(&self.phases, graph)
        }
    }

    pub fn binarize_pinned_axis_bits_only(
        &self,
        graph: &Graph,
        dst_bits: &mut [&mut [u64]; 16],
    ) -> [i64; 16] {
        let n = self.phases.len();
        assert_eq!(n, graph.num_nodes());
        let num_words = graph.num_words();
        for bits in dst_bits.iter() {
            assert!(bits.len() >= num_words);
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            binarize_pinned_w16_neon(&self.phases, dst_bits);
            pinned_axis_obj_w16_neon(&self.phases, graph)
        }
        #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
        {
            binarize_pinned_w16_portable(&self.phases, dst_bits);
            pinned_axis_obj_w16_portable(&self.phases, graph)
        }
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
    rotate_unpack_binarize_w8_neon_inner::<true>(phases, best_thetas, dst_phases, dst_bits);
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
fn rotate_binarize_w8_neon(
    phases: &[Lane8],
    best_thetas: [u16; 8],
    dst_bits: &mut [&mut [u64]; 8],
) {
    let mut empty: [&mut [u16]; 8] = Default::default();
    rotate_unpack_binarize_w8_neon_inner::<false>(phases, best_thetas, &mut empty, dst_bits);
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
fn rotate_unpack_binarize_w8_neon_inner<const WRITE_PHASES: bool>(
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
    rotate_unpack_binarize_w8_portable_inner::<true>(phases, best_thetas, dst_phases, dst_bits);
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_endian = "little"))))]
fn rotate_binarize_w8_portable(
    phases: &[Lane8],
    best_thetas: [u16; 8],
    dst_bits: &mut [&mut [u64]; 8],
) {
    let mut empty: [&mut [u16]; 8] = Default::default();
    rotate_unpack_binarize_w8_portable_inner::<false>(phases, best_thetas, &mut empty, dst_bits);
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_endian = "little"))))]
fn rotate_unpack_binarize_w8_portable_inner<const WRITE_PHASES: bool>(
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

#[inline]
fn scan_bisector64_histograms_w16(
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
fn bisector64_best_w16_neon(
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
fn rotate_unpack_binarize_w16_neon(
    phases: &[Lane16],
    best_thetas: [u16; 16],
    dst_phases: &mut [&mut [u16]; 16],
    dst_bits: &mut [&mut [u64]; 16],
) {
    rotate_unpack_binarize_w16_neon_inner::<true>(phases, best_thetas, dst_phases, dst_bits);
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
fn rotate_binarize_w16_neon(
    phases: &[Lane16],
    best_thetas: [u16; 16],
    dst_bits: &mut [&mut [u64]; 16],
) {
    let mut empty: [&mut [u16]; 16] = Default::default();
    rotate_unpack_binarize_w16_neon_inner::<false>(phases, best_thetas, &mut empty, dst_bits);
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
fn rotate_unpack_binarize_w16_neon_inner<const WRITE_PHASES: bool>(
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

fn bisector64_best_w16_portable(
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
fn rotate_unpack_binarize_w16_portable(
    phases: &[Lane16],
    best_thetas: [u16; 16],
    dst_phases: &mut [&mut [u16]; 16],
    dst_bits: &mut [&mut [u64]; 16],
) {
    rotate_unpack_binarize_w16_portable_inner::<true>(phases, best_thetas, dst_phases, dst_bits);
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_endian = "little"))))]
fn rotate_binarize_w16_portable(
    phases: &[Lane16],
    best_thetas: [u16; 16],
    dst_bits: &mut [&mut [u64]; 16],
) {
    let mut empty: [&mut [u16]; 16] = Default::default();
    rotate_unpack_binarize_w16_portable_inner::<false>(phases, best_thetas, &mut empty, dst_bits);
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_endian = "little"))))]
fn rotate_unpack_binarize_w16_portable_inner<const WRITE_PHASES: bool>(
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

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
fn unpack_binarize_pinned_w8_neon(
    phases: &[Lane8],
    dst_phases: &mut [&mut [u16]; 8],
    dst_bits: &mut [&mut [u64]; 8],
) {
    unpack_binarize_pinned_w8_neon_inner::<true>(phases, dst_phases, dst_bits);
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
fn binarize_pinned_w8_neon(phases: &[Lane8], dst_bits: &mut [&mut [u64]; 8]) {
    let mut empty: [&mut [u16]; 8] = Default::default();
    unpack_binarize_pinned_w8_neon_inner::<false>(phases, &mut empty, dst_bits);
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
fn unpack_binarize_pinned_w8_neon_inner<const WRITE_PHASES: bool>(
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
fn unpack_binarize_pinned_w16_neon(
    phases: &[Lane16],
    dst_phases: &mut [&mut [u16]; 16],
    dst_bits: &mut [&mut [u64]; 16],
) {
    unpack_binarize_pinned_w16_neon_inner::<true>(phases, dst_phases, dst_bits);
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
fn binarize_pinned_w16_neon(phases: &[Lane16], dst_bits: &mut [&mut [u64]; 16]) {
    let mut empty: [&mut [u16]; 16] = Default::default();
    unpack_binarize_pinned_w16_neon_inner::<false>(phases, &mut empty, dst_bits);
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
fn unpack_binarize_pinned_w16_neon_inner<const WRITE_PHASES: bool>(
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
fn pinned_axis_obj_w8_neon(phases: &[Lane8], graph: &Graph) -> [i64; 8] {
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
fn pinned_axis_obj_w16_neon(phases: &[Lane16], graph: &Graph) -> [i64; 16] {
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
fn unpack_binarize_pinned_w8_portable(
    phases: &[Lane8],
    dst_phases: &mut [&mut [u16]; 8],
    dst_bits: &mut [&mut [u64]; 8],
) {
    unpack_binarize_pinned_w8_portable_inner::<true>(phases, dst_phases, dst_bits);
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_endian = "little"))))]
fn binarize_pinned_w8_portable(phases: &[Lane8], dst_bits: &mut [&mut [u64]; 8]) {
    let mut empty: [&mut [u16]; 8] = Default::default();
    unpack_binarize_pinned_w8_portable_inner::<false>(phases, &mut empty, dst_bits);
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_endian = "little"))))]
fn unpack_binarize_pinned_w8_portable_inner<const WRITE_PHASES: bool>(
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
fn unpack_binarize_pinned_w16_portable(
    phases: &[Lane16],
    dst_phases: &mut [&mut [u16]; 16],
    dst_bits: &mut [&mut [u64]; 16],
) {
    unpack_binarize_pinned_w16_portable_inner::<true>(phases, dst_phases, dst_bits);
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_endian = "little"))))]
fn binarize_pinned_w16_portable(phases: &[Lane16], dst_bits: &mut [&mut [u64]; 16]) {
    let mut empty: [&mut [u16]; 16] = Default::default();
    unpack_binarize_pinned_w16_portable_inner::<false>(phases, &mut empty, dst_bits);
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_endian = "little"))))]
fn unpack_binarize_pinned_w16_portable_inner<const WRITE_PHASES: bool>(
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
fn pinned_axis_obj_w8_portable(phases: &[Lane8], graph: &Graph) -> [i64; 8] {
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
fn pinned_axis_obj_w16_portable(phases: &[Lane16], graph: &Graph) -> [i64; 16] {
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
                weights_fit_i16,
                force_fits_i32,
                max_abs_force,
                ..
            } = &s1_tie.storage
            {
                color_step_csr_field_i32_w8(
                    &mut st_tie.phases,
                    ColorClassRef::Slice(&[0]),
                    offsets,
                    nbr_idx,
                    nbr_w,
                    fields,
                    step_u16,
                    alpha * RAD_TO_U16,
                    true,
                    *weights_fit_i16,
                    *force_fits_i32,
                    *max_abs_force,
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

    #[test]
    fn w16_bisector64_and_pinned_axis_match_portable_and_scalar_cut() {
        let (n, raw_edges) = generate_torus_edges(TorusDim::D2, 9, 123).unwrap();
        let g0 = Graph::from_edges(n, raw_edges.clone()).unwrap();
        let vc0 = VertexColoring::compute(&g0);
        let s1g0 = S1ColorGraph::from_graph(&g0, &vc0);
        let seeds16: [u64; 16] = std::array::from_fn(|k| 300 + k as u64);
        let mut st16 = S1StateW16::new(n, &seeds16);
        st16.step_sweeps(&s1g0, 12, 2.25_f64.to_radians());

        let mut p_fused: Vec<Vec<u16>> = (0..16).map(|_| vec![0u16; n]).collect();
        let mut b_fused: Vec<Vec<u64>> = (0..16).map(|_| vec![0u64; g0.num_words()]).collect();
        let mut pf_arr: [&mut [u16]; 16] = p_fused
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut bf_arr: [&mut [u64]; 16] = b_fused
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let cuts_fused = st16.align_and_binarize_bisector64(&g0, &mut pf_arr, &mut bf_arr);

        let (cuts_port, thetas_port) = bisector64_best_w16_portable(&st16.phases, g0.edges());
        let mut p_port: Vec<Vec<u16>> = (0..16).map(|_| vec![0u16; n]).collect();
        let mut b_port: Vec<Vec<u64>> = (0..16).map(|_| vec![0u64; g0.num_words()]).collect();
        let mut pp_arr: [&mut [u16]; 16] = p_port
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut bp_arr: [&mut [u64]; 16] = b_port
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        rotate_unpack_binarize_w16_portable(&st16.phases, thetas_port, &mut pp_arr, &mut bp_arr);

        assert_eq!(cuts_fused, cuts_port);
        assert_eq!(p_fused, p_port);
        assert_eq!(b_fused, b_port);
        for lane in 0..16 {
            assert_eq!(cuts_fused[lane], g0.calculate_cut_bits(&b_fused[lane]));
        }

        let scales = [1i32, 500i32, 100_000i32, 50_000_000i32];
        for &scale in &scales {
            let edges_s: Vec<(u32, u32, i32)> = raw_edges
                .iter()
                .enumerate()
                .map(|(k, &(u, v, w))| (u, v, w.saturating_mul(scale.saturating_add((k as i32) % 7))))
                .collect();
            let fields_s: Vec<i32> = (0..n)
                .map(|i| match i % 4 {
                    0 => scale,
                    1 => -scale,
                    2 => scale / 2,
                    _ => 0,
                })
                .collect();
            let gf = Graph::from_edges_and_fields(n, edges_s, fields_s).unwrap();

            let st8 = S1StateW8::new(n, &[11, 12, 13, 14, 15, 16, 17, 18]);
            let mut p8_a: Vec<Vec<u16>> = (0..8).map(|_| vec![0u16; n]).collect();
            let mut b8_a: Vec<Vec<u64>> = (0..8).map(|_| vec![0u64; gf.num_words()]).collect();
            let mut p8_a_arr: [&mut [u16]; 8] = p8_a
                .iter_mut()
                .map(|v| v.as_mut_slice())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            let mut b8_a_arr: [&mut [u64]; 8] = b8_a
                .iter_mut()
                .map(|v| v.as_mut_slice())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            let obj8_neon = st8.unpack_and_binarize_pinned_axis(&gf, &mut p8_a_arr, &mut b8_a_arr);

            let mut p8_b: Vec<Vec<u16>> = (0..8).map(|_| vec![0u16; n]).collect();
            let mut b8_b: Vec<Vec<u64>> = (0..8).map(|_| vec![0u64; gf.num_words()]).collect();
            let mut p8_b_arr: [&mut [u16]; 8] = p8_b
                .iter_mut()
                .map(|v| v.as_mut_slice())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            let mut b8_b_arr: [&mut [u64]; 8] = b8_b
                .iter_mut()
                .map(|v| v.as_mut_slice())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            unpack_binarize_pinned_w8_portable(&st8.phases, &mut p8_b_arr, &mut b8_b_arr);
            let obj8_port = pinned_axis_obj_w8_portable(&st8.phases, &gf);
            assert_eq!(obj8_neon, obj8_port);
            assert_eq!(p8_a, p8_b);
            assert_eq!(b8_a, b8_b);
            for lane in 0..8 {
                assert_eq!(obj8_neon[lane], gf.calculate_cut_bits(&b8_a[lane]));
            }

            let mut p16_a: Vec<Vec<u16>> = (0..16).map(|_| vec![0u16; n]).collect();
            let mut b16_a: Vec<Vec<u64>> = (0..16).map(|_| vec![0u64; gf.num_words()]).collect();
            let mut p16_a_arr: [&mut [u16]; 16] = p16_a
                .iter_mut()
                .map(|v| v.as_mut_slice())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            let mut b16_a_arr: [&mut [u64]; 16] = b16_a
                .iter_mut()
                .map(|v| v.as_mut_slice())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            let obj16_neon =
                st16.unpack_and_binarize_pinned_axis(&gf, &mut p16_a_arr, &mut b16_a_arr);

            let mut p16_b: Vec<Vec<u16>> = (0..16).map(|_| vec![0u16; n]).collect();
            let mut b16_b: Vec<Vec<u64>> = (0..16).map(|_| vec![0u64; gf.num_words()]).collect();
            let mut p16_b_arr: [&mut [u16]; 16] = p16_b
                .iter_mut()
                .map(|v| v.as_mut_slice())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            let mut b16_b_arr: [&mut [u64]; 16] = b16_b
                .iter_mut()
                .map(|v| v.as_mut_slice())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            unpack_binarize_pinned_w16_portable(&st16.phases, &mut p16_b_arr, &mut b16_b_arr);
            let obj16_port = pinned_axis_obj_w16_portable(&st16.phases, &gf);
            assert_eq!(obj16_neon, obj16_port);
            assert_eq!(p16_a, p16_b);
            assert_eq!(b16_a, b16_b);
            for lane in 0..16 {
                assert_eq!(obj16_neon[lane], gf.calculate_cut_bits(&b16_a[lane]));
            }
        }
    }

    #[test]
    fn node_layouts_and_deg6_u32_match_u16_and_csr() {
        assert_eq!(std::mem::size_of::<Node4U32>(), 24);
        assert_eq!(std::mem::size_of::<Node6U32>(), 40);
        assert_eq!(std::mem::align_of::<Node4U32>(), 4);
        assert_eq!(std::mem::align_of::<Node6U32>(), 4);

        let (n3d, e3d) = generate_torus_edges(TorusDim::D3, 4, 61).unwrap();
        let g_uniform = Graph::from_edges_csr(n3d, e3d.clone()).unwrap();
        let g_irreg = Graph::from_edges_csr(n3d, e3d[..(e3d.len() - 10)].to_vec()).unwrap();

        for g in [g_uniform, g_irreg] {
            let vc = VertexColoring::compute(&g);
            let s1_u16 = S1ColorGraph::from_graph(&g, &vc);
            let s1_u32 = S1ColorGraph::from_graph_force_u32(&g, &vc);
            let s1_csr = S1ColorGraph::from_graph_force_csr(&g, &vc);
            assert!(matches!(s1_u16.storage, S1ColorStorage::Deg6U16 { .. }));
            assert!(matches!(s1_u32.storage, S1ColorStorage::Deg6U32 { .. }));

            let seeds8: [u64; 8] = std::array::from_fn(|k| 500 + k as u64);
            let mut w8_u16 = S1StateW8::new(g.num_nodes(), &seeds8);
            let mut w8_u32 = S1StateW8::new(g.num_nodes(), &seeds8);
            let mut w8_csr = S1StateW8::new(g.num_nodes(), &seeds8);
            w8_u16.step_sweeps(&s1_u16, 15, 2.75_f64.to_radians());
            w8_u32.step_sweeps(&s1_u32, 15, 2.75_f64.to_radians());
            w8_csr.step_sweeps(&s1_csr, 15, 2.75_f64.to_radians());
            for i in 0..g.num_nodes() {
                assert_eq!(w8_u16.phases[i].0, w8_u32.phases[i].0);
                assert_eq!(w8_u16.phases[i].0, w8_csr.phases[i].0);
            }

            let seeds16: [u64; 16] = std::array::from_fn(|k| 600 + k as u64);
            let mut w16_u16 = S1StateW16::new(g.num_nodes(), &seeds16);
            let mut w16_u32 = S1StateW16::new(g.num_nodes(), &seeds16);
            let mut w16_csr = S1StateW16::new(g.num_nodes(), &seeds16);
            w16_u16.step_sweeps(&s1_u16, 15, 2.75_f64.to_radians());
            w16_u32.step_sweeps(&s1_u32, 15, 2.75_f64.to_radians());
            w16_csr.step_sweeps(&s1_csr, 15, 2.75_f64.to_radians());
            for i in 0..g.num_nodes() {
                assert_eq!(w16_u16.phases[i].0, w16_u32.phases[i].0);
                assert_eq!(w16_u16.phases[i].0, w16_csr.phases[i].0);
            }
        }
    }

    #[test]
    fn node_outer_s1_state_init_matches_per_lane_rng_streams() {
        let n = 257usize;
        let dist = Uniform::new(0.0_f64, 2.0 * std::f64::consts::PI).unwrap();

        let seeds8: [u64; 8] = std::array::from_fn(|k| 0xA5A5_0000 + k as u64 * 17);
        let st8 = S1StateW8::new(n, &seeds8);
        for (lane, &seed) in seeds8.iter().enumerate() {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            for phase in &st8.phases[..n] {
                assert_eq!(phase.0[lane], rad_to_u16(dist.sample(&mut rng)));
            }
        }

        let seeds16: [u64; 16] = std::array::from_fn(|k| 0x5A5A_0000 + k as u64 * 31);
        let st16 = S1StateW16::new(n, &seeds16);
        for (lane, &seed) in seeds16.iter().enumerate() {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            for phase in &st16.phases[..n] {
                assert_eq!(phase.0[lane], rad_to_u16(dist.sample(&mut rng)));
            }
        }
    }

    #[test]
    fn branchless_csr_ring_accumulation_matches_scalar_with_wraparound_and_i8_extremes() {
        let n = 600usize;
        let mut edges: Vec<(u32, u32, i32)> = Vec::new();
        let weight_palette = [i8::MIN, -127, -53, -1, 0, 1, 7, 64, i8::MAX];
        for v in 1..n {
            if v == n - 1 {
                continue;
            }
            let w = i32::from(weight_palette[v % weight_palette.len()]);
            edges.push((0u32, v as u32, w));
        }
        for u in 1..(n - 2) {
            let v = u + 1;
            let w = i32::from(weight_palette[(u * 3) % weight_palette.len()]);
            edges.push((u as u32, v as u32, w));
        }

        let g = Graph::from_edges_csr(n, edges.clone()).unwrap();
        let vc = VertexColoring::compute(&g);
        let s1_csr = S1ColorGraph::from_graph(&g, &vc);
        assert!(matches!(s1_csr.storage, S1ColorStorage::CsrI8 { .. }));

        let S1ColorStorage::CsrI8 {
            colors,
            offsets,
            nbr_idx,
            nbr_w,
        } = &s1_csr.storage
        else {
            unreachable!()
        };

        let seeds16: [u64; 16] = std::array::from_fn(|k| 9000 + k as u64);
        let seeds8: [u64; 8] = std::array::from_fn(|k| seeds16[k]);

        for step_u16 in [1u16, 257, 13_579, 32_768, 65_535] {
            let mut st8 = S1StateW8::new(n, &seeds8);
            let mut ref8: Vec<[u16; 8]> = st8.phases.iter().map(|p| p.0).collect();
            let mut st16 = S1StateW16::new(n, &seeds16);
            let mut ref16: Vec<[u16; 16]> = st16.phases.iter().map(|p| p.0).collect();

            for idxs in colors {
                color_step_csr_w8(
                    &mut st8.phases,
                    ColorClassRef::Slice(idxs),
                    offsets,
                    nbr_idx,
                    nbr_w,
                    step_u16,
                );
                color_step_csr_w16(
                    &mut st16.phases,
                    ColorClassRef::Slice(idxs),
                    offsets,
                    nbr_idx,
                    nbr_w,
                    step_u16,
                );

                for &u in idxs {
                    let i = u as usize;
                    let lo = offsets[i] as usize;
                    let hi = offsets[i + 1] as usize;
                    let pi8 = ref8[i];
                    let mut out8 = pi8;
                    for e in lo..hi {
                        let j = nbr_idx[e] as usize;
                        let w = nbr_w[e];
                        let mag = step_u16.wrapping_mul(w.unsigned_abs() as u16);
                        let wp = if w < 0 { mag.wrapping_neg() } else { mag };
                        let wn = wp.wrapping_neg();
                        let pj = ref8[j];
                        for lane in 0..8 {
                            let diff = pj[lane].wrapping_sub(pi8[lane]);
                            out8[lane] =
                                out8[lane].wrapping_add(if (diff as i16) < 0 { wp } else { wn });
                        }
                    }
                    ref8[i] = out8;

                    let pi16 = ref16[i];
                    let mut out16 = pi16;
                    for e in lo..hi {
                        let j = nbr_idx[e] as usize;
                        let w = nbr_w[e];
                        let mag = step_u16.wrapping_mul(w.unsigned_abs() as u16);
                        let wp = if w < 0 { mag.wrapping_neg() } else { mag };
                        let wn = wp.wrapping_neg();
                        let pj = ref16[j];
                        for lane in 0..16 {
                            let diff = pj[lane].wrapping_sub(pi16[lane]);
                            out16[lane] =
                                out16[lane].wrapping_add(if (diff as i16) < 0 { wp } else { wn });
                        }
                    }
                    ref16[i] = out16;
                }
            }

            for i in 0..n {
                assert_eq!(st8.phases[i].0, ref8[i]);
                assert_eq!(st16.phases[i].0, ref16[i]);
                assert_eq!(st8.phases[i].0, st16.phases[i].0[..8]);
            }
        }

        let fields: Vec<i32> = (0..n)
            .map(|i| match i % 5 {
                0 => 127,
                1 => -127,
                2 => 0,
                3 => 37,
                _ => -19,
            })
            .collect();
        let gf = Graph::from_edges_and_fields(n, edges, fields).unwrap();
        let vcf = VertexColoring::compute(&gf);
        let s1_fast = S1ColorGraph::from_graph(&gf, &vcf);
        let s1_ref = S1ColorGraph::from_graph_force_i64_fallback(&gf, &vcf);
        assert!(s1_fast.is_csr_field_i32_fast());
        assert!(!s1_ref.is_csr_field_i32_fast());

        let mut f8_fast = S1StateW8::new(n, &seeds8);
        let mut f8_ref = S1StateW8::new(n, &seeds8);
        let mut f16_fast = S1StateW16::new(n, &seeds16);
        let mut f16_ref = S1StateW16::new(n, &seeds16);
        f8_fast.step_sweeps(&s1_fast, 5, 11.25_f64.to_radians());
        f8_ref.step_sweeps(&s1_ref, 5, 11.25_f64.to_radians());
        f16_fast.step_sweeps(&s1_fast, 5, 11.25_f64.to_radians());
        f16_ref.step_sweeps(&s1_ref, 5, 11.25_f64.to_radians());
        for i in 0..n {
            assert_eq!(f8_fast.phases[i].0, f8_ref.phases[i].0);
            assert_eq!(f16_fast.phases[i].0, f16_ref.phases[i].0);
            assert_eq!(f8_fast.phases[i].0, f16_fast.phases[i].0[..8]);
        }
    }

    #[test]
    fn bits_only_alignment_and_fill_lane_match_full_unpack_w8_and_w16() {
        let (n, raw_edges) = generate_torus_edges(TorusDim::D2, 9, 41).unwrap();
        assert_ne!(n % 64, 0);
        let g = Graph::from_edges(n, raw_edges.clone()).unwrap();
        let vc = VertexColoring::compute(&g);
        let s1g = S1ColorGraph::from_graph(&g, &vc);

        let fields: Vec<i32> = (0..n).map(|i| ((i % 7) as i32) - 3).collect();
        let gf = Graph::from_edges_and_fields(n, raw_edges, fields).unwrap();

        let seeds8: [u64; 8] = std::array::from_fn(|k| 1200 + k as u64);
        let mut st8 = S1StateW8::new(n, &seeds8);
        let mut st8_ref = S1StateW8::new(n, &seeds8);
        let lane_vals: Vec<u16> = (0..n).map(|i| ((i * 257) & 0xFFFF) as u16).collect();
        st8.fill_lane(3, |i| lane_vals[i]);
        let mut tmp8: Vec<Vec<u16>> = (0..8).map(|_| vec![0u16; n]).collect();
        {
            let mut dst: Vec<&mut [u16]> = tmp8.iter_mut().map(|v| v.as_mut_slice()).collect();
            st8_ref.unpack_into(&mut dst);
        }
        tmp8[3].copy_from_slice(&lane_vals);
        let refs8: Vec<&[u16]> = tmp8.iter().map(|v| v.as_slice()).collect();
        st8_ref.pack_from(&refs8);
        for i in 0..n {
            assert_eq!(st8.phases[i].0, st8_ref.phases[i].0);
        }

        st8.step_sweeps(&s1g, 10, 2.5_f64.to_radians());

        let mut p8: Vec<Vec<u16>> = (0..8).map(|_| vec![0u16; n]).collect();
        let mut b8_full: Vec<Vec<u64>> = (0..8).map(|_| vec![0u64; g.num_words()]).collect();
        let mut b8_ro: Vec<Vec<u64>> = (0..8).map(|_| vec![0u64; g.num_words()]).collect();
        let mut b8_port: Vec<Vec<u64>> = (0..8).map(|_| vec![0u64; g.num_words()]).collect();
        let mut p8_arr: [&mut [u16]; 8] = p8
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut b8f_arr: [&mut [u64]; 8] = b8_full
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut b8r_arr: [&mut [u64]; 8] = b8_ro
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut b8p_arr: [&mut [u64]; 8] = b8_port
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();

        let cuts8_full = st8.align_and_binarize_bisector64(&g, &mut p8_arr, &mut b8f_arr);
        for bits in b8r_arr.iter_mut() {
            bits.fill(u64::MAX);
        }
        for bits in b8p_arr.iter_mut() {
            bits.fill(u64::MAX);
        }
        let cuts8_ro = st8.align_and_binarize_bisector64_bits_only(&g, &mut b8r_arr);
        let (cuts8_port, thetas8_port) = bisector64_best_w8_portable(&st8.phases, g.edges());
        rotate_binarize_w8_portable(&st8.phases, thetas8_port, &mut b8p_arr);
        assert_eq!(cuts8_full, cuts8_ro);
        assert_eq!(cuts8_full, cuts8_port);
        assert_eq!(b8f_arr, b8r_arr);
        assert_eq!(b8f_arr, b8p_arr);

        let obj8_full = st8.unpack_and_binarize_pinned_axis(&gf, &mut p8_arr, &mut b8f_arr);
        for bits in b8r_arr.iter_mut() {
            bits.fill(u64::MAX);
        }
        for bits in b8p_arr.iter_mut() {
            bits.fill(u64::MAX);
        }
        let obj8_ro = st8.binarize_pinned_axis_bits_only(&gf, &mut b8r_arr);
        binarize_pinned_w8_portable(&st8.phases, &mut b8p_arr);
        let obj8_port = pinned_axis_obj_w8_portable(&st8.phases, &gf);
        assert_eq!(obj8_full, obj8_ro);
        assert_eq!(obj8_full, obj8_port);
        assert_eq!(b8_full, b8_ro);
        assert_eq!(b8_full, b8_port);

        let seeds16: [u64; 16] = std::array::from_fn(|k| 1400 + k as u64);
        let mut st16 = S1StateW16::new(n, &seeds16);
        let mut st16_ref = S1StateW16::new(n, &seeds16);
        st16.fill_lane(11, |i| lane_vals[i]);
        let mut tmp16: Vec<Vec<u16>> = (0..16).map(|_| vec![0u16; n]).collect();
        {
            let mut dst: Vec<&mut [u16]> = tmp16.iter_mut().map(|v| v.as_mut_slice()).collect();
            st16_ref.unpack_into(&mut dst);
        }
        tmp16[11].copy_from_slice(&lane_vals);
        let refs16: Vec<&[u16]> = tmp16.iter().map(|v| v.as_slice()).collect();
        st16_ref.pack_from(&refs16);
        for i in 0..n {
            assert_eq!(st16.phases[i].0, st16_ref.phases[i].0);
        }

        st16.step_sweeps(&s1g, 10, 2.5_f64.to_radians());

        let mut p16: Vec<Vec<u16>> = (0..16).map(|_| vec![0u16; n]).collect();
        let mut b16_full: Vec<Vec<u64>> = (0..16).map(|_| vec![0u64; g.num_words()]).collect();
        let mut b16_ro: Vec<Vec<u64>> = (0..16).map(|_| vec![0u64; g.num_words()]).collect();
        let mut b16_port: Vec<Vec<u64>> = (0..16).map(|_| vec![0u64; g.num_words()]).collect();
        let mut p16_arr: [&mut [u16]; 16] = p16
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut b16f_arr: [&mut [u64]; 16] = b16_full
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut b16r_arr: [&mut [u64]; 16] = b16_ro
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut b16p_arr: [&mut [u64]; 16] = b16_port
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();

        let cuts16_full = st16.align_and_binarize_bisector64(&g, &mut p16_arr, &mut b16f_arr);
        for bits in b16r_arr.iter_mut() {
            bits.fill(u64::MAX);
        }
        for bits in b16p_arr.iter_mut() {
            bits.fill(u64::MAX);
        }
        let cuts16_ro = st16.align_and_binarize_bisector64_bits_only(&g, &mut b16r_arr);
        let (cuts16_port, thetas16_port) = bisector64_best_w16_portable(&st16.phases, g.edges());
        rotate_binarize_w16_portable(&st16.phases, thetas16_port, &mut b16p_arr);
        assert_eq!(cuts16_full, cuts16_ro);
        assert_eq!(cuts16_full, cuts16_port);
        assert_eq!(b16f_arr, b16r_arr);
        assert_eq!(b16f_arr, b16p_arr);

        let obj16_full = st16.unpack_and_binarize_pinned_axis(&gf, &mut p16_arr, &mut b16f_arr);
        for bits in b16r_arr.iter_mut() {
            bits.fill(u64::MAX);
        }
        for bits in b16p_arr.iter_mut() {
            bits.fill(u64::MAX);
        }
        let obj16_ro = st16.binarize_pinned_axis_bits_only(&gf, &mut b16r_arr);
        binarize_pinned_w16_portable(&st16.phases, &mut b16p_arr);
        let obj16_port = pinned_axis_obj_w16_portable(&st16.phases, &gf);
        assert_eq!(obj16_full, obj16_ro);
        assert_eq!(obj16_full, obj16_port);
        assert_eq!(b16_full, b16_ro);
        assert_eq!(b16_full, b16_port);

        let n_small = 33usize;
        let e_small: Vec<(u32, u32, i32)> = (0..n_small)
            .map(|i| (i as u32, ((i + 1) % n_small) as u32, if i % 2 == 0 { 1 } else { -1 }))
            .collect();
        let g_small = Graph::from_edges_csr(n_small, e_small.clone()).unwrap();
        let gf_small = Graph::from_edges_and_fields(
            n_small,
            e_small,
            (0..n_small).map(|i| (i % 3) as i32 - 1).collect(),
        )
        .unwrap();
        let st8_sm = S1StateW8::new(n_small, &seeds8);
        let mut ps8: Vec<Vec<u16>> = (0..8).map(|_| vec![0u16; n_small]).collect();
        let mut bs8f: Vec<Vec<u64>> = (0..8).map(|_| vec![0u64; 1]).collect();
        let mut bs8r: Vec<Vec<u64>> = (0..8).map(|_| vec![u64::MAX; 1]).collect();
        let mut ps8_arr: [&mut [u16]; 8] = ps8
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut bs8f_arr: [&mut [u64]; 8] = bs8f
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut bs8r_arr: [&mut [u64]; 8] = bs8r
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        assert_eq!(
            st8_sm.align_and_binarize_bisector64(&g_small, &mut ps8_arr, &mut bs8f_arr),
            st8_sm.align_and_binarize_bisector64_bits_only(&g_small, &mut bs8r_arr)
        );
        assert_eq!(bs8f_arr, bs8r_arr);
        for bits in bs8r_arr.iter_mut() {
            bits.fill(u64::MAX);
        }
        assert_eq!(
            st8_sm.unpack_and_binarize_pinned_axis(&gf_small, &mut ps8_arr, &mut bs8f_arr),
            st8_sm.binarize_pinned_axis_bits_only(&gf_small, &mut bs8r_arr)
        );
        assert_eq!(bs8f_arr, bs8r_arr);

        let st16_sm = S1StateW16::new(n_small, &seeds16);
        let mut ps16: Vec<Vec<u16>> = (0..16).map(|_| vec![0u16; n_small]).collect();
        let mut bs16f: Vec<Vec<u64>> = (0..16).map(|_| vec![0u64; 1]).collect();
        let mut bs16r: Vec<Vec<u64>> = (0..16).map(|_| vec![u64::MAX; 1]).collect();
        let mut ps16_arr: [&mut [u16]; 16] = ps16
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut bs16f_arr: [&mut [u64]; 16] = bs16f
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut bs16r_arr: [&mut [u64]; 16] = bs16r
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        assert_eq!(
            st16_sm.align_and_binarize_bisector64(&g_small, &mut ps16_arr, &mut bs16f_arr),
            st16_sm.align_and_binarize_bisector64_bits_only(&g_small, &mut bs16r_arr)
        );
        assert_eq!(bs16f_arr, bs16r_arr);
        for bits in bs16r_arr.iter_mut() {
            bits.fill(u64::MAX);
        }
        assert_eq!(
            st16_sm.unpack_and_binarize_pinned_axis(&gf_small, &mut ps16_arr, &mut bs16f_arr),
            st16_sm.binarize_pinned_axis_bits_only(&gf_small, &mut bs16r_arr)
        );
        assert_eq!(bs16f_arr, bs16r_arr);
    }

    #[test]
    fn deg4_ref_matches_owned_u16_and_u32_for_indexed_and_contiguous_colorings() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 16, 404).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        assert!(matches!(g.adj(), Adjacency::UnitDeg4(_)));
        let vc = VertexColoring::compute(&g);
        let (g_rcm, _map) = g.clone().into_reordered_color_contiguous_rcm_guarded(&vc);
        let vc_rcm_indexed = VertexColoring::compute(&g_rcm);
        let vc_rcm_ranges = vc.to_rcm_contiguous_ranges(g_rcm.graph_id());
        assert!(vc_rcm_ranges.is_stored_contiguous());
        assert!(vc_rcm_ranges.heap_bytes() < vc_rcm_indexed.heap_bytes());

        let seeds8: [u64; 8] = std::array::from_fn(|k| 100 + k as u64);
        let seeds16: [u64; 16] = std::array::from_fn(|k| 200 + k as u64);
        let alpha = 2.5_f64.to_radians();

        for (graph, vc_idx, vc_rng) in [
            (&g_rcm, &vc_rcm_indexed, &vc_rcm_ranges),
            (&g, &vc, &vc),
        ] {
            let owned_u16 = S1ColorGraph::from_graph(graph, vc_idx);
            let owned_u32 = S1ColorGraph::from_graph_force_u32(graph, vc_idx);
            let borrowed = S1ColorGraph::from_graph_ref(graph, vc_rng);
            assert!(borrowed.is_borrowed());
            assert!(!borrowed.is_borrowed_csr());
            assert_eq!(borrowed.heap_bytes(), 0);
            assert!(owned_u16.heap_bytes() > 0);
            assert!(owned_u32.heap_bytes() > 0);
            assert_eq!(borrowed.num_colors(), owned_u16.num_colors());

            let nn = graph.num_nodes();
            let mut a8 = S1StateW8::new(nn, &seeds8);
            let mut b8 = S1StateW8::new(nn, &seeds8);
            let mut c8 = S1StateW8::new(nn, &seeds8);
            let mut d8 = S1StateW8::new(nn, &seeds8);
            a8.step_sweeps(&owned_u16, 20, alpha);
            b8.step_sweeps(&owned_u32, 20, alpha);
            c8.step_sweeps_with_graph(&borrowed, graph, vc_idx, 20, alpha);
            d8.step_sweeps_with_graph(&borrowed, graph, vc_rng, 20, alpha);
            let p_a: Vec<[u16; 8]> = a8.phases.iter().map(|p| p.0).collect();
            let p_b: Vec<[u16; 8]> = b8.phases.iter().map(|p| p.0).collect();
            let p_c: Vec<[u16; 8]> = c8.phases.iter().map(|p| p.0).collect();
            let p_d: Vec<[u16; 8]> = d8.phases.iter().map(|p| p.0).collect();
            assert_eq!(p_a, p_b);
            assert_eq!(p_a, p_c);
            assert_eq!(p_a, p_d);

            let mut a16 = S1StateW16::new(nn, &seeds16);
            let mut b16 = S1StateW16::new(nn, &seeds16);
            let mut c16 = S1StateW16::new(nn, &seeds16);
            let mut d16 = S1StateW16::new(nn, &seeds16);
            a16.step_sweeps(&owned_u16, 20, alpha);
            b16.step_sweeps(&owned_u32, 20, alpha);
            c16.step_sweeps_with_graph(&borrowed, graph, vc_idx, 20, alpha);
            d16.step_sweeps_with_graph(&borrowed, graph, vc_rng, 20, alpha);
            let q_a: Vec<[u16; 16]> = a16.phases.iter().map(|p| p.0).collect();
            let q_b: Vec<[u16; 16]> = b16.phases.iter().map(|p| p.0).collect();
            let q_c: Vec<[u16; 16]> = c16.phases.iter().map(|p| p.0).collect();
            let q_d: Vec<[u16; 16]> = d16.phases.iter().map(|p| p.0).collect();
            assert_eq!(q_a, q_b);
            assert_eq!(q_a, q_c);
            assert_eq!(q_a, q_d);
        }
    }

    #[test]
    fn deg4_ref_edge_cases_empty_and_non_mult4_and_empty_class() {
        let g_empty = Graph::from_edges(0, Vec::new()).unwrap();
        let vc_empty = VertexColoring::from_contiguous_ranges(g_empty.graph_id(), 0, true, vec![]);
        let s1_empty = S1ColorGraph::from_graph_ref(&g_empty, &vc_empty);
        assert!(s1_empty.is_borrowed());
        assert_eq!(s1_empty.heap_bytes(), 0);
        let mut st8_e = S1StateW8::new(0, &[1; 8]);
        st8_e.step_sweeps_with_graph(&s1_empty, &g_empty, &vc_empty, 4, 0.1);

        let (n6, e6) = generate_torus_edges(TorusDim::D2, 6, 808).unwrap();
        let g6 = Graph::from_edges(n6, e6).unwrap();
        let (g6_rcm, _) = g6.reorder_color_contiguous_rcm();
        let vc6_idx = VertexColoring::compute(&g6_rcm);
        let vc6_empty_mid = VertexColoring::from_contiguous_ranges(
            g6_rcm.graph_id(),
            n6,
            true,
            vec![(0, 18), (18, 0), (18, 18)],
        );
        let owned = S1ColorGraph::from_graph(&g6_rcm, &vc6_idx);
        let borrowed = S1ColorGraph::from_graph_ref(&g6_rcm, &vc6_empty_mid);
        let mut a8 = S1StateW8::new(n6, &[7; 8]);
        let mut b8 = S1StateW8::new(n6, &[7; 8]);
        a8.step_sweeps(&owned, 8, 2.0_f64.to_radians());
        b8.step_sweeps_with_graph(&borrowed, &g6_rcm, &vc6_empty_mid, 8, 2.0_f64.to_radians());
        let pa: Vec<[u16; 8]> = a8.phases.iter().map(|p| p.0).collect();
        let pb: Vec<[u16; 8]> = b8.phases.iter().map(|p| p.0).collect();
        assert_eq!(pa, pb);
    }

    #[test]
    #[should_panic(expected = "step_sweeps_with_graph")]
    fn deg4_ref_step_sweeps_without_graph_panics() {
        let (n, e) = generate_torus_edges(TorusDim::D2, 6, 809).unwrap();
        let g = Graph::from_edges(n, e).unwrap();
        let vc = VertexColoring::compute(&g);
        let s1_ref = S1ColorGraph::from_graph_ref(&g, &vc);
        let mut st8 = S1StateW8::new(n, &[1; 8]);
        st8.step_sweeps(&s1_ref, 1, 0.1);
    }
}

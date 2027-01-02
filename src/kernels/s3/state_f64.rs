use super::layout::{random_unit_4d, S3ColorGraph, S3ColorStorage, S3ExtRef};
use crate::graph::{Adjacency, ColorClassRef, Graph, VertexColoring, INDEX_MASK_U32, SIGN_BIT_U32};
use crate::kernels::simd::{F64x2, F64x4, VecF64};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

#[inline(always)]
fn dot4<V: VecF64>(a: &[V; 4], b: &[V; 4]) -> V {
    let mut acc = a[0].mul(b[0]);
    acc = acc.fma(a[1], b[1]);
    acc = acc.fma(a[2], b[2]);
    acc.fma(a[3], b[3])
}

#[inline(always)]
fn accumulate_unit_tangent<V: VecF64>(
    acc: &mut [V; 4],
    pi: &[V; 4],
    pj: &[V; 4],
    coeff: V,
    one: V,
    zero: V,
    eps_sq: V,
) {
    let d = dot4(pi, pj);
    let norm_sq = one.fms(d, d);
    let safe_nsq = V::select_gt(norm_sq, eps_sq, norm_sq, one);
    let scale = V::select_gt(norm_sq, eps_sq, coeff.div(safe_nsq.sqrt()), zero);
    let t0 = pj[0].fms(d, pi[0]);
    let t1 = pj[1].fms(d, pi[1]);
    let t2 = pj[2].fms(d, pi[2]);
    let t3 = pj[3].fms(d, pi[3]);
    acc[0] = acc[0].fma(t0, scale);
    acc[1] = acc[1].fma(t1, scale);
    acc[2] = acc[2].fma(t2, scale);
    acc[3] = acc[3].fma(t3, scale);
}

#[inline(always)]
fn exp_map_s3<V: VecF64>(pi: [V; 4], vel: [V; 4], alpha_v: V, one: V, eps_sq: V) -> [V; 4] {
    let vp = dot4(&vel, &pi);
    let t0 = vel[0].fms(vp, pi[0]);
    let t1 = vel[1].fms(vp, pi[1]);
    let t2 = vel[2].fms(vp, pi[2]);
    let t3 = vel[3].fms(vp, pi[3]);
    let t = [t0, t1, t2, t3];
    let norm_sq = dot4(&t, &t);
    let safe_nsq = V::select_gt(norm_sq, eps_sq, norm_sq, one);
    let norm = safe_nsq.sqrt();
    let theta = alpha_v.mul(norm);
    let (sin_t, cos_t) = theta.sin_cos();
    let scale = sin_t.div(norm);
    let c0 = pi[0].mul(cos_t).fma(t0, scale);
    let c1 = pi[1].mul(cos_t).fma(t1, scale);
    let c2 = pi[2].mul(cos_t).fma(t2, scale);
    let c3 = pi[3].mul(cos_t).fma(t3, scale);
    [
        V::select_gt(norm_sq, eps_sq, c0, pi[0]),
        V::select_gt(norm_sq, eps_sq, c1, pi[1]),
        V::select_gt(norm_sq, eps_sq, c2, pi[2]),
        V::select_gt(norm_sq, eps_sq, c3, pi[3]),
    ]
}

fn normalize_all<V: VecF64>(phases: &mut [[V; 4]]) {
    let one = V::splat(1.0);
    let eps = V::splat(1e-24);
    for p in phases.iter_mut() {
        let nsq = dot4(p, p);
        let safe = V::select_gt(nsq, eps, nsq, one);
        let inv = one.div(safe.sqrt());
        p[0] = p[0].mul(inv);
        p[1] = p[1].mul(inv);
        p[2] = p[2].mul(inv);
        p[3] = p[3].mul(inv);
    }
}

pub struct S3State<V: VecF64> {
    pub(super) phases: Vec<[V; 4]>,
    sweep_idx: usize,
}

pub type S3StateF64 = S3State<F64x2>;
pub type S3StateF64W4 = S3State<F64x4>;

impl<V: VecF64> S3State<V> {
    pub fn new(num_nodes: usize, seeds: &[u64]) -> Self {
        assert_eq!(seeds.len(), V::LANES);
        let mut rngs: Vec<ChaCha8Rng> = seeds
            .iter()
            .map(|&seed| ChaCha8Rng::seed_from_u64(seed))
            .collect();

        let mut phases = Vec::with_capacity(num_nodes);
        for _ in 0..num_nodes {
            let mut c0 = V::LaneArray::default();
            let mut c1 = V::LaneArray::default();
            let mut c2 = V::LaneArray::default();
            let mut c3 = V::LaneArray::default();
            {
                let s0 = c0.as_mut();
                let s1 = c1.as_mut();
                let s2 = c2.as_mut();
                let s3 = c3.as_mut();
                for (l, rng) in rngs.iter_mut().enumerate() {
                    let v = random_unit_4d(rng);
                    s0[l] = v[0];
                    s1[l] = v[1];
                    s2[l] = v[2];
                    s3[l] = v[3];
                }
            }
            phases.push([
                V::load_array(&c0),
                V::load_array(&c1),
                V::load_array(&c2),
                V::load_array(&c3),
            ]);
        }
        Self {
            phases,
            sweep_idx: 0,
        }
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.phases.len()
    }

    pub fn step_sweeps(&mut self, graph: &S3ColorGraph, num_sweeps: usize, alpha_rad: f64) {
        self.step_sweeps_inner(graph, None, num_sweeps, alpha_rad);
    }

    pub fn step_sweeps_with_graph(
        &mut self,
        s3_graph: &S3ColorGraph,
        graph: &Graph,
        coloring: &VertexColoring,
        num_sweeps: usize,
        alpha_rad: f64,
    ) {
        self.step_sweeps_inner(s3_graph, Some((graph, coloring)), num_sweeps, alpha_rad);
    }

    fn step_sweeps_inner(
        &mut self,
        graph: &S3ColorGraph,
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
        const NORMALIZE_PERIOD: usize = 10;
        let one = V::splat(1.0);
        let neg_one = V::splat(-1.0);
        let zero = V::splat(0.0);
        let eps_sq = V::splat(1e-24);
        let alpha_v = V::splat(alpha_rad);

        let ext_ref = match &graph.storage {
            S3ColorStorage::UnitDeg4Ref { num_colors } => {
                let (ext_graph, ext_coloring) =
                    ext.expect("borrowed S3ColorGraph requires step_sweeps_with_graph");
                assert_eq!(ext_coloring.graph_id(), ext_graph.graph_id());
                let n = graph.num_nodes;
                assert_eq!(ext_graph.num_nodes(), n);
                assert_eq!(ext_coloring.num_nodes(), n);
                assert_eq!(ext_coloring.num_colors(), *num_colors);
                let Adjacency::UnitDeg4(adj4) = ext_graph.adj() else {
                    panic!("borrowed S3 UnitDeg4Ref requires Adjacency::UnitDeg4");
                };
                assert_eq!(adj4.len(), n);
                S3ExtRef::UnitDeg4 {
                    coloring: ext_coloring,
                    adj4: adj4.as_slice(),
                }
            }
            S3ColorStorage::CsrRef {
                num_colors,
                num_half_edges,
            } => {
                let (ext_graph, ext_coloring) =
                    ext.expect("borrowed S3ColorGraph requires step_sweeps_with_graph");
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
                    panic!("borrowed S3 CsrRef requires Adjacency::Csr");
                };
                let fields = ext_graph.fields();
                assert_eq!(offsets.len(), n + 1);
                assert_eq!(nbr_idx.len(), *num_half_edges);
                assert_eq!(nbr_idx.len(), nbr_w.len());
                assert_eq!(offsets[n] as usize, nbr_idx.len());
                assert!(fields.is_empty() || fields.len() == n);
                S3ExtRef::Csr {
                    coloring: ext_coloring,
                    offsets: offsets.as_slice(),
                    nbr_idx: nbr_idx.as_slice(),
                    nbr_w: nbr_w.as_slice(),
                    fields,
                }
            }
            _ => S3ExtRef::None,
        };

        for step_pos in 0..num_sweeps {
            match &graph.storage {
                S3ColorStorage::UnitDeg4 { colors } => {
                    for (idxs, nbrs) in colors {
                        assert_eq!(idxs.len(), nbrs.len());
                        for (&u, &row) in idxs.iter().zip(nbrs.iter()) {
                            let ui = u as usize;
                            let pi = self.phases[ui];
                            let mut vel = [zero; 4];
                            for entry in row {
                                let j = (entry & INDEX_MASK_U32) as usize;
                                let pj = self.phases[j];
                                let coeff = if (entry & SIGN_BIT_U32) != 0 {
                                    one
                                } else {
                                    neg_one
                                };
                                accumulate_unit_tangent(
                                    &mut vel, &pi, &pj, coeff, one, zero, eps_sq,
                                );
                            }
                            self.phases[ui] = exp_map_s3(pi, vel, alpha_v, one, eps_sq);
                        }
                    }
                }
                S3ColorStorage::UnitDeg4Ref { .. } => {
                    let S3ExtRef::UnitDeg4 { coloring, adj4 } = ext_ref else {
                        unreachable!("validated ext_ref");
                    };
                    for c in 0..coloring.num_colors() {
                        match coloring.color_class(c) {
                            ColorClassRef::Range { start, len } => {
                                let s = start as usize;
                                let e = s + len as usize;
                                for (off, &row) in adj4[s..e].iter().enumerate() {
                                    let ui = s + off;
                                    let pi = self.phases[ui];
                                    let mut vel = [zero; 4];
                                    for entry in row {
                                        let j = (entry & INDEX_MASK_U32) as usize;
                                        let pj = self.phases[j];
                                        let coeff = if (entry & SIGN_BIT_U32) != 0 {
                                            one
                                        } else {
                                            neg_one
                                        };
                                        accumulate_unit_tangent(
                                            &mut vel, &pi, &pj, coeff, one, zero, eps_sq,
                                        );
                                    }
                                    self.phases[ui] = exp_map_s3(pi, vel, alpha_v, one, eps_sq);
                                }
                            }
                            ColorClassRef::Slice(idxs) => {
                                for &u in idxs {
                                    let ui = u as usize;
                                    let row = adj4[ui];
                                    let pi = self.phases[ui];
                                    let mut vel = [zero; 4];
                                    for entry in row {
                                        let j = (entry & INDEX_MASK_U32) as usize;
                                        let pj = self.phases[j];
                                        let coeff = if (entry & SIGN_BIT_U32) != 0 {
                                            one
                                        } else {
                                            neg_one
                                        };
                                        accumulate_unit_tangent(
                                            &mut vel, &pi, &pj, coeff, one, zero, eps_sq,
                                        );
                                    }
                                    self.phases[ui] = exp_map_s3(pi, vel, alpha_v, one, eps_sq);
                                }
                            }
                        }
                    }
                }
                S3ColorStorage::Csr {
                    colors,
                    offsets,
                    nbr_idx,
                    nbr_w,
                    fields,
                } => {
                    for idxs in colors {
                        Self::step_csr_class(
                            &mut self.phases,
                            ColorClassRef::Slice(idxs),
                            offsets,
                            nbr_idx,
                            nbr_w,
                            fields,
                            alpha_v,
                            one,
                            neg_one,
                            zero,
                            eps_sq,
                        );
                    }
                }
                S3ColorStorage::CsrRef { .. } => {
                    let S3ExtRef::Csr {
                        coloring,
                        offsets,
                        nbr_idx,
                        nbr_w,
                        fields,
                    } = ext_ref
                    else {
                        unreachable!("validated ext_ref");
                    };
                    for c in 0..coloring.num_colors() {
                        Self::step_csr_class(
                            &mut self.phases,
                            coloring.color_class(c),
                            offsets,
                            nbr_idx,
                            nbr_w,
                            fields,
                            alpha_v,
                            one,
                            neg_one,
                            zero,
                            eps_sq,
                        );
                    }
                }
            }

            let is_last = step_pos + 1 == num_sweeps;
            if self.sweep_idx % NORMALIZE_PERIOD == 0 || is_last {
                normalize_all(&mut self.phases);
            }
            self.sweep_idx += 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_csr_class(
        phases: &mut [[V; 4]],
        class: ColorClassRef<'_>,
        offsets: &[u32],
        nbr_idx: &[u32],
        nbr_w: &[i32],
        fields: &[i32],
        alpha_v: V,
        one: V,
        neg_one: V,
        zero: V,
        eps_sq: V,
    ) {
        let has_fields = !fields.is_empty();
        let e0 = [one, zero, zero, zero];
        class.for_each_usize(|ui| {
            let pi = phases[ui];
            let mut vel = [zero; 4];
            let lo = offsets[ui] as usize;
            let hi = offsets[ui + 1] as usize;
            for e in lo..hi {
                let j = nbr_idx[e] as usize;
                let w = nbr_w[e];
                let pj = phases[j];
                let coeff = if w == 1 {
                    neg_one
                } else if w == -1 {
                    one
                } else {
                    V::splat(-(w as f64))
                };
                accumulate_unit_tangent(&mut vel, &pi, &pj, coeff, one, zero, eps_sq);
            }
            if has_fields {
                let h = fields[ui];
                if h != 0 {
                    let f_coeff = V::splat(-(h as f64));
                    accumulate_unit_tangent(&mut vel, &pi, &e0, f_coeff, one, zero, eps_sq);
                }
            }
            phases[ui] = exp_map_s3(pi, vel, alpha_v, one, eps_sq);
        });
    }

    pub fn fill_lane(&mut self, lane: usize, mut f: impl FnMut(usize) -> [f64; 4]) {
        assert!(lane < V::LANES);
        for (i, node) in self.phases.iter_mut().enumerate() {
            let v = f(i);
            let mut a0 = V::LaneArray::default();
            let mut a1 = V::LaneArray::default();
            let mut a2 = V::LaneArray::default();
            let mut a3 = V::LaneArray::default();
            node[0].store_array(&mut a0);
            node[1].store_array(&mut a1);
            node[2].store_array(&mut a2);
            node[3].store_array(&mut a3);
            a0.as_mut()[lane] = v[0];
            a1.as_mut()[lane] = v[1];
            a2.as_mut()[lane] = v[2];
            a3.as_mut()[lane] = v[3];
            *node = [
                V::load_array(&a0),
                V::load_array(&a1),
                V::load_array(&a2),
                V::load_array(&a3),
            ];
        }
    }

    pub fn unpack_into(&self, dst: &mut [&mut [[f64; 4]]]) {
        let count = dst.len().min(V::LANES);
        let n = self.phases.len();
        for slice in dst.iter().take(count) {
            assert_eq!(slice.len(), n);
        }
        if count == 0 || n == 0 {
            return;
        }
        const BLOCK: usize = 32;
        const MAX_TILED_LANES: usize = 4;
        if count <= MAX_TILED_LANES {
            let mut tile = [[[0.0_f64; 4]; BLOCK]; MAX_TILED_LANES];
            let mut base = 0usize;
            while base < n {
                let len = (n - base).min(BLOCK);
                for (k, node) in self.phases[base..base + len].iter().enumerate() {
                    let mut a0 = V::LaneArray::default();
                    let mut a1 = V::LaneArray::default();
                    let mut a2 = V::LaneArray::default();
                    let mut a3 = V::LaneArray::default();
                    node[0].store_array(&mut a0);
                    node[1].store_array(&mut a1);
                    node[2].store_array(&mut a2);
                    node[3].store_array(&mut a3);
                    let s0 = a0.as_ref();
                    let s1 = a1.as_ref();
                    let s2 = a2.as_ref();
                    let s3 = a3.as_ref();
                    for (l, lane_tile) in tile.iter_mut().take(count).enumerate() {
                        lane_tile[k] = [s0[l], s1[l], s2[l], s3[l]];
                    }
                }
                for (dst_lane, lane_tile) in dst.iter_mut().take(count).zip(tile.iter()) {
                    dst_lane[base..base + len].copy_from_slice(&lane_tile[..len]);
                }
                base += len;
            }
            return;
        }
        for (i, node) in self.phases.iter().enumerate() {
            let mut a0 = V::LaneArray::default();
            let mut a1 = V::LaneArray::default();
            let mut a2 = V::LaneArray::default();
            let mut a3 = V::LaneArray::default();
            node[0].store_array(&mut a0);
            node[1].store_array(&mut a1);
            node[2].store_array(&mut a2);
            node[3].store_array(&mut a3);
            let s0 = a0.as_ref();
            let s1 = a1.as_ref();
            let s2 = a2.as_ref();
            let s3 = a3.as_ref();
            for (l, slice) in dst.iter_mut().take(count).enumerate() {
                slice[i] = [s0[l], s1[l], s2[l], s3[l]];
            }
        }
    }

    pub fn pack_from(&mut self, src: &[&[[f64; 4]]]) {
        let count = src.len().min(V::LANES);
        assert!(count > 0);
        let n = self.phases.len();
        for slice in src.iter().take(count) {
            assert_eq!(slice.len(), n);
        }
        if n == 0 {
            return;
        }
        const BLOCK: usize = 32;
        const MAX_TILED_LANES: usize = 4;
        if count <= MAX_TILED_LANES {
            let mut tile = [[[0.0_f64; 4]; BLOCK]; MAX_TILED_LANES];
            let mut base = 0usize;
            while base < n {
                let len = (n - base).min(BLOCK);
                for (src_lane, lane_tile) in src.iter().take(count).zip(tile.iter_mut()) {
                    lane_tile[..len].copy_from_slice(&src_lane[base..base + len]);
                }
                for (k, node) in self.phases[base..base + len].iter_mut().enumerate() {
                    let mut a0 = V::LaneArray::default();
                    let mut a1 = V::LaneArray::default();
                    let mut a2 = V::LaneArray::default();
                    let mut a3 = V::LaneArray::default();
                    {
                        let s0 = a0.as_mut();
                        let s1 = a1.as_mut();
                        let s2 = a2.as_mut();
                        let s3 = a3.as_mut();
                        for (l, lane_tile) in tile.iter().take(count).enumerate() {
                            let v = lane_tile[k];
                            s0[l] = v[0];
                            s1[l] = v[1];
                            s2[l] = v[2];
                            s3[l] = v[3];
                        }
                        let v0 = tile[0][k];
                        for l in count..V::LANES {
                            s0[l] = v0[0];
                            s1[l] = v0[1];
                            s2[l] = v0[2];
                            s3[l] = v0[3];
                        }
                    }
                    *node = [
                        V::load_array(&a0),
                        V::load_array(&a1),
                        V::load_array(&a2),
                        V::load_array(&a3),
                    ];
                }
                base += len;
            }
            return;
        }
        for (i, node) in self.phases.iter_mut().enumerate() {
            let mut a0 = V::LaneArray::default();
            let mut a1 = V::LaneArray::default();
            let mut a2 = V::LaneArray::default();
            let mut a3 = V::LaneArray::default();
            {
                let s0 = a0.as_mut();
                let s1 = a1.as_mut();
                let s2 = a2.as_mut();
                let s3 = a3.as_mut();
                for (l, src_lane) in src.iter().take(count).enumerate() {
                    let v = src_lane[i];
                    s0[l] = v[0];
                    s1[l] = v[1];
                    s2[l] = v[2];
                    s3[l] = v[3];
                }
                let v0 = src[0][i];
                for l in count..V::LANES {
                    s0[l] = v0[0];
                    s1[l] = v0[1];
                    s2[l] = v0[2];
                    s3[l] = v0[3];
                }
            }
            *node = [
                V::load_array(&a0),
                V::load_array(&a1),
                V::load_array(&a2),
                V::load_array(&a3),
            ];
        }
    }
}


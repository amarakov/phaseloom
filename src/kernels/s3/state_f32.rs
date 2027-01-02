use super::layout::{random_unit_4d, S3ColorGraph, S3ColorStorage, S3ExtRef, S3RetractionMode};
use crate::graph::{Adjacency, ColorClassRef, Graph, VertexColoring, INDEX_MASK_U32, SIGN_BIT_U32};
use crate::kernels::simd::{F32x1, F32x2, F32x4, F32x8, VecF32};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

#[inline(always)]
fn dot4_f32<V: VecF32>(a: &[V; 4], b: &[V; 4]) -> V {
    let mut acc = a[0].mul(b[0]);
    acc = acc.fma(a[1], b[1]);
    acc = acc.fma(a[2], b[2]);
    acc.fma(a[3], b[3])
}

#[inline(always)]
fn accumulate_unit_tangent_f32<V: VecF32>(
    acc: &mut [V; 4],
    pi: &[V; 4],
    pj: &[V; 4],
    coeff: V,
    one: V,
    zero: V,
    eps_sq: V,
) {
    let d = dot4_f32(pi, pj);
    let norm_sq = one.fms(d, d);
    let safe_nsq = V::select_gt(norm_sq, eps_sq, norm_sq, one);
    let scale = V::select_gt(norm_sq, eps_sq, coeff.mul(safe_nsq.rsqrt_nr1()), zero);
    let t0 = pj[0].fms(d, pi[0]);
    acc[0] = acc[0].fma(t0, scale);
    let t1 = pj[1].fms(d, pi[1]);
    acc[1] = acc[1].fma(t1, scale);
    let t2 = pj[2].fms(d, pi[2]);
    acc[2] = acc[2].fma(t2, scale);
    let t3 = pj[3].fms(d, pi[3]);
    acc[3] = acc[3].fma(t3, scale);
}

#[inline(always)]
fn retract_s3_f32<V: VecF32, const PROJECTIVE: bool>(
    pi: [V; 4],
    vel: [V; 4],
    alpha_v: V,
    quarter_alpha_sq: V,
    one: V,
    eps_sq: V,
) -> [V; 4] {
    let vp = dot4_f32(&vel, &pi);
    let t0 = vel[0].fms(vp, pi[0]);
    let t1 = vel[1].fms(vp, pi[1]);
    let t2 = vel[2].fms(vp, pi[2]);
    let t3 = vel[3].fms(vp, pi[3]);
    let t = [t0, t1, t2, t3];
    let t_nsq = dot4_f32(&t, &t);
    let (w0, w1, w2, w3) = if PROJECTIVE {
        (
            pi[0].fma(alpha_v, t0),
            pi[1].fma(alpha_v, t1),
            pi[2].fma(alpha_v, t2),
            pi[3].fma(alpha_v, t3),
        )
    } else {
        let s = quarter_alpha_sq.mul(t_nsq);
        let one_minus_s = one.sub(s);
        (
            pi[0].mul(one_minus_s).fma(alpha_v, t0),
            pi[1].mul(one_minus_s).fma(alpha_v, t1),
            pi[2].mul(one_minus_s).fma(alpha_v, t2),
            pi[3].mul(one_minus_s).fma(alpha_v, t3),
        )
    };
    let w = [w0, w1, w2, w3];
    let w_nsq = dot4_f32(&w, &w);
    let safe_w_nsq = V::select_gt(w_nsq, eps_sq, w_nsq, one);
    let inv = safe_w_nsq.rsqrt_nr1();
    let c0 = w0.mul(inv);
    let c1 = w1.mul(inv);
    let c2 = w2.mul(inv);
    let c3 = w3.mul(inv);
    [
        V::select_gt(t_nsq, eps_sq, c0, pi[0]),
        V::select_gt(t_nsq, eps_sq, c1, pi[1]),
        V::select_gt(t_nsq, eps_sq, c2, pi[2]),
        V::select_gt(t_nsq, eps_sq, c3, pi[3]),
    ]
}

fn normalize_all_f32<V: VecF32>(phases: &mut [[V; 4]]) {
    let one = V::splat(1.0);
    let eps = V::splat(1e-12);
    for p in phases.iter_mut() {
        let nsq = dot4_f32(p, p);
        let safe = V::select_gt(nsq, eps, nsq, one);
        let inv = safe.rsqrt_nr2();
        p[0] = p[0].mul(inv);
        p[1] = p[1].mul(inv);
        p[2] = p[2].mul(inv);
        p[3] = p[3].mul(inv);
    }
}

pub struct S3StateF32<V: VecF32> {
    pub(super) phases: Vec<[V; 4]>,
    sweep_idx: usize,
}

pub type S3StateF32W1 = S3StateF32<F32x1>;
pub type S3StateF32W2 = S3StateF32<F32x2>;
pub type S3StateF32W4 = S3StateF32<F32x4>;
pub type S3StateF32W8 = S3StateF32<F32x8>;

impl<V: VecF32> S3StateF32<V> {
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
                    let x0 = v[0] as f32;
                    let x1 = v[1] as f32;
                    let x2 = v[2] as f32;
                    let x3 = v[3] as f32;
                    let inv = 1.0_f32 / (x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3).sqrt();
                    s0[l] = x0 * inv;
                    s1[l] = x1 * inv;
                    s2[l] = x2 * inv;
                    s3[l] = x3 * inv;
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
        self.step_sweeps_with_mode(graph, num_sweeps, alpha_rad, S3RetractionMode::Cayley);
    }

    pub fn step_sweeps_with_mode(
        &mut self,
        graph: &S3ColorGraph,
        num_sweeps: usize,
        alpha_rad: f64,
        mode: S3RetractionMode,
    ) {
        match mode {
            S3RetractionMode::Cayley => {
                self.step_sweeps_inner::<false>(graph, None, num_sweeps, alpha_rad)
            }
            S3RetractionMode::Projective => {
                self.step_sweeps_inner::<true>(graph, None, num_sweeps, alpha_rad)
            }
        }
    }

    pub fn step_sweeps_with_mode_and_graph(
        &mut self,
        s3_graph: &S3ColorGraph,
        graph: &Graph,
        coloring: &VertexColoring,
        num_sweeps: usize,
        alpha_rad: f64,
        mode: S3RetractionMode,
    ) {
        match mode {
            S3RetractionMode::Cayley => self.step_sweeps_inner::<false>(
                s3_graph,
                Some((graph, coloring)),
                num_sweeps,
                alpha_rad,
            ),
            S3RetractionMode::Projective => self.step_sweeps_inner::<true>(
                s3_graph,
                Some((graph, coloring)),
                num_sweeps,
                alpha_rad,
            ),
        }
    }

    fn step_sweeps_inner<const PROJECTIVE: bool>(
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
        let eps_sq = V::splat(1e-8);
        let alpha_f32 = alpha_rad as f32;
        let alpha_v = V::splat(alpha_f32);
        let quarter_alpha_sq = V::splat(0.25_f32 * alpha_f32 * alpha_f32);

        let ext_ref = match &graph.storage {
            S3ColorStorage::UnitDeg4Ref { num_colors } => {
                let (ext_graph, ext_coloring) =
                    ext.expect("borrowed S3ColorGraph requires step_sweeps_with_mode_and_graph");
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
                    ext.expect("borrowed S3ColorGraph requires step_sweeps_with_mode_and_graph");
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
                                accumulate_unit_tangent_f32(
                                    &mut vel, &pi, &pj, coeff, one, zero, eps_sq,
                                );
                            }
                            self.phases[ui] = retract_s3_f32::<V, PROJECTIVE>(
                                pi,
                                vel,
                                alpha_v,
                                quarter_alpha_sq,
                                one,
                                eps_sq,
                            );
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
                                        accumulate_unit_tangent_f32(
                                            &mut vel, &pi, &pj, coeff, one, zero, eps_sq,
                                        );
                                    }
                                    self.phases[ui] = retract_s3_f32::<V, PROJECTIVE>(
                                        pi,
                                        vel,
                                        alpha_v,
                                        quarter_alpha_sq,
                                        one,
                                        eps_sq,
                                    );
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
                                        accumulate_unit_tangent_f32(
                                            &mut vel, &pi, &pj, coeff, one, zero, eps_sq,
                                        );
                                    }
                                    self.phases[ui] = retract_s3_f32::<V, PROJECTIVE>(
                                        pi,
                                        vel,
                                        alpha_v,
                                        quarter_alpha_sq,
                                        one,
                                        eps_sq,
                                    );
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
                        Self::step_csr_class::<PROJECTIVE>(
                            &mut self.phases,
                            ColorClassRef::Slice(idxs),
                            offsets,
                            nbr_idx,
                            nbr_w,
                            fields,
                            alpha_v,
                            quarter_alpha_sq,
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
                        Self::step_csr_class::<PROJECTIVE>(
                            &mut self.phases,
                            coloring.color_class(c),
                            offsets,
                            nbr_idx,
                            nbr_w,
                            fields,
                            alpha_v,
                            quarter_alpha_sq,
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
                normalize_all_f32(&mut self.phases);
            }
            self.sweep_idx += 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_csr_class<const PROJECTIVE: bool>(
        phases: &mut [[V; 4]],
        class: ColorClassRef<'_>,
        offsets: &[u32],
        nbr_idx: &[u32],
        nbr_w: &[i32],
        fields: &[i32],
        alpha_v: V,
        quarter_alpha_sq: V,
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
                    V::splat(-(w as f32))
                };
                accumulate_unit_tangent_f32(&mut vel, &pi, &pj, coeff, one, zero, eps_sq);
            }
            if has_fields {
                let h = fields[ui];
                if h != 0 {
                    let f_coeff = V::splat(-(h as f32));
                    accumulate_unit_tangent_f32(&mut vel, &pi, &e0, f_coeff, one, zero, eps_sq);
                }
            }
            phases[ui] = retract_s3_f32::<V, PROJECTIVE>(
                pi,
                vel,
                alpha_v,
                quarter_alpha_sq,
                one,
                eps_sq,
            );
        });
    }

    pub fn fill_lane_f32(&mut self, lane: usize, mut f: impl FnMut(usize) -> [f32; 4]) {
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
        const BLOCK: usize = 16;
        const MAX_TILED_LANES: usize = 8;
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
                        lane_tile[k] = [
                            f64::from(s0[l]),
                            f64::from(s1[l]),
                            f64::from(s2[l]),
                            f64::from(s3[l]),
                        ];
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
                slice[i] = [
                    f64::from(s0[l]),
                    f64::from(s1[l]),
                    f64::from(s2[l]),
                    f64::from(s3[l]),
                ];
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
        const BLOCK: usize = 16;
        const MAX_TILED_LANES: usize = 8;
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
                            s0[l] = v[0] as f32;
                            s1[l] = v[1] as f32;
                            s2[l] = v[2] as f32;
                            s3[l] = v[3] as f32;
                        }
                        let v0 = tile[0][k];
                        for l in count..V::LANES {
                            s0[l] = v0[0] as f32;
                            s1[l] = v0[1] as f32;
                            s2[l] = v0[2] as f32;
                            s3[l] = v0[3] as f32;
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
                    s0[l] = v[0] as f32;
                    s1[l] = v[1] as f32;
                    s2[l] = v[2] as f32;
                    s3[l] = v[3] as f32;
                }
                let v0 = src[0][i];
                for l in count..V::LANES {
                    s0[l] = v0[0] as f32;
                    s1[l] = v0[1] as f32;
                    s2[l] = v0[2] as f32;
                    s3[l] = v0[3] as f32;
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

    pub fn unpack_into_f32(&self, dst: &mut [&mut [[f32; 4]]]) {
        let count = dst.len().min(V::LANES);
        let n = self.phases.len();
        for slice in dst.iter().take(count) {
            assert_eq!(slice.len(), n);
        }
        if count == 0 || n == 0 {
            return;
        }
        const BLOCK: usize = 32;
        const MAX_TILED_LANES: usize = 8;
        if count <= MAX_TILED_LANES {
            let mut tile = [[[0.0_f32; 4]; BLOCK]; MAX_TILED_LANES];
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

    pub fn pack_from_f32(&mut self, src: &[&[[f32; 4]]]) {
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
        const MAX_TILED_LANES: usize = 8;
        if count <= MAX_TILED_LANES {
            let mut tile = [[[0.0_f32; 4]; BLOCK]; MAX_TILED_LANES];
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


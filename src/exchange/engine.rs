use super::schedule::{build_butterfly_rounds, fill_all_pairs_round, PairSchedule};
use super::workspace::{rgcx_cluster_cap, RgcxWorkspace, ScratchPool};
use crate::graph::{Adjacency, Graph, INDEX_MASK_U32};
use crate::kernels::phase::U16_HALF_TURN;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::marker::PhantomData;

pub trait ContinuousReplica: Send {
    fn global_flip(&mut self);
    fn swap_cluster(&mut self, other: &mut Self, verts: &[u32], flip_on_swap: bool);
}

impl ContinuousReplica for () {
    #[inline(always)]
    fn global_flip(&mut self) {}

    #[inline(always)]
    fn swap_cluster(&mut self, _other: &mut Self, _verts: &[u32], _flip_on_swap: bool) {}
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct S1Replica(pub Vec<u16>);

impl ContinuousReplica for S1Replica {
    #[inline]
    fn global_flip(&mut self) {
        for p in &mut self.0 {
            *p ^= U16_HALF_TURN;
        }
    }

    #[inline]
    fn swap_cluster(&mut self, other: &mut Self, verts: &[u32], flip_on_swap: bool) {
        let len = self.0.len();
        assert_eq!(len, other.0.len());
        let a_slice = &mut self.0[..len];
        let b_slice = &mut other.0[..len];
        if !flip_on_swap {
            for &v in verts {
                let idx = v as usize;
                std::mem::swap(&mut a_slice[idx], &mut b_slice[idx]);
            }
        } else {
            for &v in verts {
                let idx = v as usize;
                let a = a_slice[idx] ^ U16_HALF_TURN;
                let b = b_slice[idx] ^ U16_HALF_TURN;
                a_slice[idx] = b;
                b_slice[idx] = a;
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct S3ReplicaF64(pub Vec<[f64; 4]>);

impl ContinuousReplica for S3ReplicaF64 {
    #[inline]
    fn global_flip(&mut self) {
        for v in &mut self.0 {
            v[0] = -v[0];
            v[1] = -v[1];
            v[2] = -v[2];
            v[3] = -v[3];
        }
    }

    #[inline]
    fn swap_cluster(&mut self, other: &mut Self, verts: &[u32], flip_on_swap: bool) {
        let len = self.0.len();
        assert_eq!(len, other.0.len());
        let a_slice = &mut self.0[..len];
        let b_slice = &mut other.0[..len];
        if !flip_on_swap {
            for &v in verts {
                let idx = v as usize;
                std::mem::swap(&mut a_slice[idx], &mut b_slice[idx]);
            }
        } else {
            for &v in verts {
                let idx = v as usize;
                let a = a_slice[idx];
                let b = b_slice[idx];
                a_slice[idx] = [-b[0], -b[1], -b[2], -b[3]];
                b_slice[idx] = [-a[0], -a[1], -a[2], -a[3]];
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct S3ReplicaF32(pub Vec<[f32; 4]>);

impl ContinuousReplica for S3ReplicaF32 {
    #[inline]
    fn global_flip(&mut self) {
        for v in &mut self.0 {
            v[0] = -v[0];
            v[1] = -v[1];
            v[2] = -v[2];
            v[3] = -v[3];
        }
    }

    #[inline]
    fn swap_cluster(&mut self, other: &mut Self, verts: &[u32], flip_on_swap: bool) {
        let len = self.0.len();
        assert_eq!(len, other.0.len());
        let a_slice = &mut self.0[..len];
        let b_slice = &mut other.0[..len];
        if !flip_on_swap {
            for &v in verts {
                let idx = v as usize;
                std::mem::swap(&mut a_slice[idx], &mut b_slice[idx]);
            }
        } else {
            for &v in verts {
                let idx = v as usize;
                let a = a_slice[idx];
                let b = b_slice[idx];
                a_slice[idx] = [-b[0], -b[1], -b[2], -b[3]];
                b_slice[idx] = [-a[0], -a[1], -a[2], -a[3]];
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReplicaEffect {
    #[default]
    Unchanged,
    GlobalFlip,
    ClusterExchange,
}

impl ReplicaEffect {
    #[inline]
    pub const fn is_modified(self) -> bool {
        !matches!(self, Self::Unchanged)
    }

    #[inline]
    pub const fn needs_repack(self) -> bool {
        matches!(self, Self::ClusterExchange)
    }

    #[inline]
    pub const fn record_global_flip(&mut self) {
        *self = match *self {
            Self::Unchanged => Self::GlobalFlip,
            Self::GlobalFlip => Self::Unchanged,
            Self::ClusterExchange => Self::ClusterExchange,
        };
    }

    #[inline]
    pub const fn record_cluster_exchange(&mut self) {
        *self = Self::ClusterExchange;
    }
}

#[derive(Debug, Clone)]
pub struct RgcxReplica<C: ContinuousReplica> {
    pub(super) bits: Vec<u64>,
    pub(super) cut: i64,
    pub(super) cont_flipped: bool,
    pub(super) cont: C,
}

impl<C: ContinuousReplica> RgcxReplica<C> {
    pub fn new(bits: Vec<u64>, cut: i64, cont: C) -> Self {
        Self {
            bits,
            cut,
            cont_flipped: false,
            cont,
        }
    }

    pub fn new_for_graph(graph: &Graph, mut bits: Vec<u64>, cut: i64, cont: C) -> Self {
        assert_eq!(bits.len(), graph.num_words());
        if let Some(last) = bits.last_mut() {
            *last &= graph.last_word_mask();
        }
        Self {
            bits,
            cut,
            cont_flipped: false,
            cont,
        }
    }

    #[inline]
    pub fn bits(&self) -> &[u64] {
        &self.bits
    }

    #[inline]
    pub fn cut(&self) -> i64 {
        self.cut
    }

    #[inline]
    pub fn state(&self) -> &C {
        &self.cont
    }

    #[inline]
    pub fn state_mut(&mut self) -> &mut C {
        &mut self.cont
    }

    #[inline]
    pub fn cont_flipped(&self) -> bool {
        self.cont_flipped
    }

    #[inline]
    pub fn into_bits(self) -> Vec<u64> {
        self.bits
    }

    #[inline]
    pub fn into_parts(self) -> (Vec<u64>, i64, C) {
        (self.bits, self.cut, self.cont)
    }

    #[inline]
    pub fn set_bits_and_cut(&mut self, bits: Vec<u64>, cut: i64) {
        self.bits = bits;
        self.cut = cut;
        self.cont_flipped = false;
    }

    #[inline]
    pub(crate) fn add_cut_delta(&mut self, delta: i64) {
        self.cut += delta;
    }

    #[inline]
    pub(crate) fn clear_lazy_flip(&mut self) {
        self.cont_flipped = false;
    }

    #[inline]
    pub fn update_bits_and_cut<F>(&mut self, f: F)
    where
        F: FnOnce(&mut [u64], &mut C) -> i64,
    {
        self.cut = f(&mut self.bits, &mut self.cont);
        self.cont_flipped = false;
    }

    #[inline]
    pub fn update_cut_with<F>(&mut self, f: F)
    where
        F: FnOnce(&[u64]) -> i64,
    {
        self.cut = f(&self.bits);
        self.cont_flipped = false;
    }

    #[inline]
    pub(crate) fn bits_mut(&mut self) -> &mut [u64] {
        &mut self.bits
    }

    #[inline]
    pub(crate) fn bits_cut_mut(&mut self) -> (&mut [u64], &mut i64) {
        (&mut self.bits, &mut self.cut)
    }

    #[inline]
    pub(crate) fn bits_and_state_mut(&mut self) -> (&mut [u64], &mut C) {
        (&mut self.bits, &mut self.cont)
    }

    #[inline]
    pub fn flush_lazy_flip(&mut self) {
        if self.cont_flipped {
            self.cont.global_flip();
            self.cont_flipped = false;
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairExchangeStats {
    pub skipped_identical: bool,
    pub global_flipped: bool,
    pub disagreement_nodes: usize,
    pub num_clusters: usize,
    pub exchanged_clusters: usize,
    pub cut_gain: i64,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RgcxPassStats {
    pub total_pairs: usize,
    pub skipped_identical_pairs: usize,
    pub total_disagreement_nodes: usize,
    pub total_clusters: usize,
    pub exchanged_clusters: usize,
    pub total_cut_gain: i64,
}

impl RgcxPassStats {
    #[inline]
    pub fn merge(&mut self, p: PairExchangeStats) {
        self.total_pairs += 1;
        if p.skipped_identical {
            self.skipped_identical_pairs += 1;
        }
        self.total_disagreement_nodes += p.disagreement_nodes;
        self.total_clusters += p.num_clusters;
        self.exchanged_clusters += p.exchanged_clusters;
        self.total_cut_gain += p.cut_gain;
    }

    #[inline]
    pub fn accumulate(&mut self, other: RgcxPassStats) {
        self.total_pairs += other.total_pairs;
        self.skipped_identical_pairs += other.skipped_identical_pairs;
        self.total_disagreement_nodes += other.total_disagreement_nodes;
        self.total_clusters += other.total_clusters;
        self.exchanged_clusters += other.exchanged_clusters;
        self.total_cut_gain += other.total_cut_gain;
    }
}

pub fn pair_exchange<C: ContinuousReplica>(
    graph: &Graph,
    ws: &mut RgcxWorkspace,
    rep_a: &mut RgcxReplica<C>,
    rep_b: &mut RgcxReplica<C>,
) -> PairExchangeStats {
    pair_exchange_with_continuous(graph, ws, rep_a, rep_b, true)
}

pub fn pair_exchange_with_continuous<C: ContinuousReplica>(
    graph: &Graph,
    ws: &mut RgcxWorkspace,
    rep_a: &mut RgcxReplica<C>,
    rep_b: &mut RgcxReplica<C>,
    update_continuous: bool,
) -> PairExchangeStats {
    let num_words = graph.num_words();
    let num_nodes = graph.num_nodes();
    if num_nodes == 0 {
        return PairExchangeStats {
            skipped_identical: true,
            ..Default::default()
        };
    }

    let has_fields = graph.has_fields();
    let min_cluster_cap = rgcx_cluster_cap(num_nodes, has_fields);
    assert_eq!(rep_a.bits.len(), num_words);
    assert_eq!(rep_b.bits.len(), num_words);
    assert!(ws.xor_bits.len() >= num_words);
    assert!(ws.visited_bits.len() >= num_words);
    assert!(ws.cluster.len() >= min_cluster_cap);

    let last_w = num_words - 1;
    let last_mask = graph.last_word_mask();
    rep_a.bits[last_w] &= last_mask;
    rep_b.bits[last_w] &= last_mask;

    let mut d = 0usize;
    for w in 0..last_w {
        let x = rep_a.bits[w] ^ rep_b.bits[w];
        ws.xor_bits[w] = x;
        d += x.count_ones() as usize;
    }
    let last_x = (rep_a.bits[last_w] ^ rep_b.bits[last_w]) & last_mask;
    ws.xor_bits[last_w] = last_x;
    d += last_x.count_ones() as usize;

    if d == 0 {
        return PairExchangeStats {
            skipped_identical: true,
            ..Default::default()
        };
    }

    let mut global_flipped = false;
    if !has_fields && d > num_nodes / 2 {
        global_flipped = true;
        for w in 0..num_words {
            rep_b.bits[w] = !rep_b.bits[w];
            ws.xor_bits[w] = !ws.xor_bits[w];
        }
        rep_b.bits[last_w] &= last_mask;
        ws.xor_bits[last_w] &= last_mask;
        if update_continuous {
            rep_b.cont_flipped = !rep_b.cont_flipped;
        }
        d = num_nodes - d;
        if d == 0 {
            return PairExchangeStats {
                skipped_identical: true,
                global_flipped: true,
                ..Default::default()
            };
        }
    }

    let (t, u) = if rep_a.cut >= rep_b.cut {
        (rep_a, rep_b)
    } else {
        (rep_b, rep_a)
    };

    debug_assert!(ws.visited_bits[..num_words].iter().all(|&v| v == 0));

    let mut num_clusters = 0usize;
    let mut exchanged_clusters = 0usize;
    let mut total_gain = 0i64;
    let flip_on_swap = if update_continuous {
        t.cont_flipped ^ u.cont_flipped
    } else {
        false
    };

    match graph.adj() {
        Adjacency::UnitDeg4(adj4) => {
            debug_assert!(!has_fields);
            assert_eq!(adj4.len(), num_nodes);
            for w in 0..num_words {
                let xor_w = ws.xor_bits[w];
                if xor_w == 0 {
                    continue;
                }
                let mut rem = xor_w & !ws.visited_bits[w];
                while rem != 0 {
                    let tz = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    let start_mask = 1u64 << tz;
                    if (ws.visited_bits[w] & start_mask) != 0 {
                        continue;
                    }
                    let start = (w << 6) + tz;
                    debug_assert!(start < num_nodes);

                    ws.visited_bits[w] |= start_mask;
                    ws.cluster[0] = start as u32;
                    let mut head = 0usize;
                    let mut tail = 1usize;
                    let mut delta = 0i64;

                    while head < tail {
                        let i = ws.cluster[head] as usize;
                        head += 1;
                        debug_assert!(i < num_nodes);
                        let si = (t.bits[i >> 6] >> (i & 63)) & 1;
                        let nbrs = adj4[i];
                        for entry in nbrs {
                            let j = (entry & INDEX_MASK_U32) as usize;
                            debug_assert!(j < num_nodes);
                            let jw = j >> 6;
                            let j_mask = 1u64 << (j & 63);
                            if (ws.xor_bits[jw] & j_mask) != 0 {
                                if (ws.visited_bits[jw] & j_mask) == 0 {
                                    debug_assert!(jw >= w);
                                    ws.visited_bits[jw] |= j_mask;
                                    debug_assert!(tail < ws.cluster.len());
                                    ws.cluster[tail] = j as u32;
                                    tail += 1;
                                }
                            } else {
                                let sj = (t.bits[jw] >> (j & 63)) & 1;
                                let neg = ((si ^ sj) ^ ((entry >> 31) as u64)) as i64;
                                delta += 1 - (neg << 1);
                            }
                        }
                    }

                    num_clusters += 1;
                    if delta > 0 {
                        exchanged_clusters += 1;
                        total_gain += delta;
                        let verts = &ws.cluster[..tail];
                        for &v in verts {
                            let vi = v as usize;
                            let mask = 1u64 << (vi & 63);
                            t.bits[vi >> 6] ^= mask;
                            u.bits[vi >> 6] ^= mask;
                        }
                        if update_continuous {
                            t.cont.swap_cluster(&mut u.cont, verts, flip_on_swap);
                        }
                        t.cut += delta;
                        u.cut -= delta;
                    }
                }
                ws.visited_bits[w] = 0;
            }
        }
        Adjacency::Csr {
            offsets,
            nbr_idx,
            nbr_w,
        } => {
            assert_eq!(offsets.len(), num_nodes + 1);
            assert_eq!(nbr_idx.len(), nbr_w.len());
            let fields = graph.fields();
            assert!(fields.is_empty() || fields.len() == num_nodes);
            for w in 0..num_words {
                let xor_w = ws.xor_bits[w];
                if xor_w == 0 {
                    continue;
                }
                let mut rem = xor_w & !ws.visited_bits[w];
                while rem != 0 {
                    let tz = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    let start_mask = 1u64 << tz;
                    if (ws.visited_bits[w] & start_mask) != 0 {
                        continue;
                    }
                    let start = (w << 6) + tz;
                    debug_assert!(start < num_nodes);

                    ws.visited_bits[w] |= start_mask;
                    ws.cluster[0] = start as u32;
                    let mut head = 0usize;
                    let mut tail = 1usize;
                    let mut delta_pair = 0i64;
                    let mut delta_field = 0i64;

                    while head < tail {
                        let i = ws.cluster[head] as usize;
                        head += 1;
                        let si = (t.bits[i >> 6] >> (i & 63)) & 1;
                        if !fields.is_empty() {
                            let h_i = i64::from(fields[i]);
                            delta_field += if si != 0 { h_i << 1 } else { -(h_i << 1) };
                        }
                        let lo = offsets[i] as usize;
                        let hi = offsets[i + 1] as usize;
                        for e in lo..hi {
                            let j = nbr_idx[e] as usize;
                            let jw = j >> 6;
                            let j_mask = 1u64 << (j & 63);
                            if (ws.xor_bits[jw] & j_mask) != 0 {
                                if (ws.visited_bits[jw] & j_mask) == 0 {
                                    debug_assert!(jw >= w);
                                    ws.visited_bits[jw] |= j_mask;
                                    debug_assert!(tail < ws.cluster.len());
                                    ws.cluster[tail] = j as u32;
                                    tail += 1;
                                }
                            } else {
                                let sj = (t.bits[jw] >> (j & 63)) & 1;
                                let w_ij = i64::from(nbr_w[e]);
                                delta_pair += if si == sj { w_ij } else { -w_ij };
                            }
                        }
                    }

                    let delta = if fields.is_empty() {
                        delta_pair
                    } else {
                        (delta_pair << 1) + delta_field
                    };

                    num_clusters += 1;
                    if delta > 0 {
                        exchanged_clusters += 1;
                        total_gain += delta;
                        let verts = &ws.cluster[..tail];
                        for &v in verts {
                            let vi = v as usize;
                            let mask = 1u64 << (vi & 63);
                            t.bits[vi >> 6] ^= mask;
                            u.bits[vi >> 6] ^= mask;
                        }
                        if update_continuous {
                            t.cont.swap_cluster(&mut u.cont, verts, flip_on_swap);
                        }
                        t.cut += delta;
                        u.cut -= delta;
                    }
                }
                ws.visited_bits[w] = 0;
            }
        }
    }

    debug_assert!(ws.visited_bits.iter().all(|&v| v == 0));

    PairExchangeStats {
        skipped_identical: false,
        global_flipped,
        disagreement_nodes: d,
        num_clusters,
        exchanged_clusters,
        cut_gain: total_gain,
    }
}

#[inline]
fn pair_exchange_slice<C: ContinuousReplica>(
    graph: &Graph,
    ws: &mut RgcxWorkspace,
    replicas: &mut [RgcxReplica<C>],
    idx_a: usize,
    idx_b: usize,
    update_continuous: bool,
) -> PairExchangeStats {
    if idx_a < idx_b {
        let (left, right) = replicas.split_at_mut(idx_b);
        pair_exchange_with_continuous(graph, ws, &mut left[idx_a], &mut right[0], update_continuous)
    } else {
        let (left, right) = replicas.split_at_mut(idx_a);
        pair_exchange_with_continuous(graph, ws, &mut right[0], &mut left[idx_b], update_continuous)
    }
}

type PairRef<'a, C> = (
    usize,
    usize,
    &'a mut RgcxReplica<C>,
    &'a mut RgcxReplica<C>,
    PairExchangeStats,
);

pub struct RgcxEngine<C: ContinuousReplica> {
    num_nodes: usize,
    has_fields: bool,
    workspaces: Vec<RgcxWorkspace>,
    order: Vec<usize>,
    cached_r: usize,
    rounds_down: Vec<Vec<(usize, usize)>>,
    rounds_up: Vec<Vec<(usize, usize)>>,
    _marker: PhantomData<fn() -> C>,
}

impl<C: ContinuousReplica> RgcxEngine<C> {
    pub fn new(graph: &Graph, num_replicas: usize, parallel: bool) -> Self {
        let num_ws = if parallel {
            let max_width = (num_replicas / 2).max(1);
            rayon::current_num_threads().min(max_width).max(1)
        } else {
            1
        };
        let workspaces = (0..num_ws).map(|_| RgcxWorkspace::new(graph)).collect();
        let rounds_down = build_butterfly_rounds(num_replicas, true);
        let rounds_up = build_butterfly_rounds(num_replicas, false);
        Self {
            num_nodes: graph.num_nodes(),
            has_fields: graph.has_fields(),
            workspaces,
            order: (0..num_replicas).collect(),
            cached_r: num_replicas,
            rounds_down,
            rounds_up,
            _marker: PhantomData,
        }
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    #[inline]
    pub fn num_workspaces(&self) -> usize {
        self.workspaces.len()
    }

    #[inline]
    pub fn workspace_bytes(&self) -> usize {
        self.workspaces.iter().map(RgcxWorkspace::heap_bytes).sum()
    }

    fn ensure_butterfly_rounds(&mut self, r: usize) {
        if self.cached_r != r {
            self.rounds_down = build_butterfly_rounds(r, true);
            self.rounds_up = build_butterfly_rounds(r, false);
            self.cached_r = r;
        }
    }

    fn ensure_workspaces(&mut self, graph: &Graph, r: usize, parallel: bool) {
        let num_nodes = graph.num_nodes();
        let has_fields = graph.has_fields();
        let num_words = graph.num_words();
        let cluster_cap = rgcx_cluster_cap(num_nodes, has_fields);
        let target_ws = if parallel {
            let max_width = (r / 2).max(1);
            rayon::current_num_threads().min(max_width).max(1)
        } else {
            1
        };
        self.workspaces.truncate(target_ws);
        let dims_changed = self.num_nodes != num_nodes || self.has_fields != has_fields;
        if dims_changed {
            self.num_nodes = num_nodes;
            self.has_fields = has_fields;
            for ws in &mut self.workspaces {
                ws.resize_for_graph(graph);
            }
        } else {
            for ws in &mut self.workspaces {
                if ws.xor_bits.len() != num_words
                    || ws.visited_bits.len() != num_words
                    || ws.cluster.len() != cluster_cap
                {
                    ws.resize_for_graph(graph);
                }
            }
        }
        while self.workspaces.len() < target_ws {
            self.workspaces.push(RgcxWorkspace::new(graph));
        }
    }

    #[inline]
    fn record_pair_effect(effects: &mut [ReplicaEffect], idx_a: usize, idx_b: usize, ps: PairExchangeStats) {
        if ps.exchanged_clusters > 0 {
            effects[idx_a].record_cluster_exchange();
            effects[idx_b].record_cluster_exchange();
        } else if ps.global_flipped {
            effects[idx_b].record_global_flip();
        }
    }

    pub fn run_pass(
        &mut self,
        graph: &Graph,
        replicas: &mut [RgcxReplica<C>],
        parallel: bool,
        schedule: PairSchedule,
    ) -> (RgcxPassStats, Vec<ReplicaEffect>) {
        self.run_pass_with_continuous(graph, replicas, parallel, schedule, true)
    }

    pub fn run_pass_with_continuous(
        &mut self,
        graph: &Graph,
        replicas: &mut [RgcxReplica<C>],
        parallel: bool,
        schedule: PairSchedule,
        update_continuous: bool,
    ) -> (RgcxPassStats, Vec<ReplicaEffect>) {
        let r = replicas.len();
        self.ensure_workspaces(graph, r, parallel);
        if r < 2 {
            return (RgcxPassStats::default(), vec![ReplicaEffect::Unchanged; r]);
        }
        match schedule {
            PairSchedule::Butterfly2 => {
                self.run_butterfly2(graph, replicas, parallel, update_continuous)
            }
            PairSchedule::All => self.run_all_pairs(graph, replicas, parallel, update_continuous),
        }
    }

    fn sort_order_by_cut(order: &mut Vec<usize>, replicas: &[RgcxReplica<C>]) {
        let r = replicas.len();
        order.clear();
        order.extend(0..r);
        order
            .sort_unstable_by(|&a, &b| replicas[b].cut.cmp(&replicas[a].cut).then_with(|| a.cmp(&b)));
    }

    fn sort_order_by_cut_refs(order: &mut Vec<usize>, refs: &[Option<&mut RgcxReplica<C>>]) {
        let r = refs.len();
        order.clear();
        order.extend(0..r);
        order.sort_unstable_by(|&a, &b| {
            let ca = refs[a].as_deref().expect("replica ref present").cut;
            let cb = refs[b].as_deref().expect("replica ref present").cut;
            cb.cmp(&ca).then_with(|| a.cmp(&b))
        });
    }

    fn flush_all_lazy_flips(&self, replicas: &mut [RgcxReplica<C>], parallel: bool) {
        if parallel {
            replicas.par_iter_mut().for_each(|rep| {
                rep.flush_lazy_flip();
            });
        } else {
            for rep in replicas.iter_mut() {
                rep.flush_lazy_flip();
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_serial_round(
        graph: &Graph,
        ws: &mut RgcxWorkspace,
        order: &[usize],
        round: &[(usize, usize)],
        replicas: &mut [RgcxReplica<C>],
        stats: &mut RgcxPassStats,
        effects: &mut [ReplicaEffect],
        update_continuous: bool,
    ) {
        for &(p, q) in round {
            let idx_a = order[p];
            let idx_b = order[q];
            let ps = pair_exchange_slice(graph, ws, replicas, idx_a, idx_b, update_continuous);
            stats.merge(ps);
            Self::record_pair_effect(effects, idx_a, idx_b, ps);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_disjoint_round_par<'a>(
        graph: &Graph,
        order: &[usize],
        round: &[(usize, usize)],
        refs: &mut [Option<&'a mut RgcxReplica<C>>],
        pool: &ScratchPool<RgcxWorkspace>,
        pairs: &mut Vec<PairRef<'a, C>>,
        effects: &mut [ReplicaEffect],
        update_continuous: bool,
    ) -> RgcxPassStats {
        let mut stats = RgcxPassStats::default();
        if round.is_empty() {
            return stats;
        }
        if round.len() == 1 {
            let (p, q) = round[0];
            let idx_a = order[p];
            let idx_b = order[q];
            let ra = refs[idx_a].take().expect("disjoint replica a");
            let rb = refs[idx_b].take().expect("disjoint replica b");
            let mut ws = pool.checkout(|| RgcxWorkspace::new(graph));
            let ps = pair_exchange_with_continuous(graph, &mut ws, ra, rb, update_continuous);
            stats.merge(ps);
            Self::record_pair_effect(effects, idx_a, idx_b, ps);
            refs[idx_a] = Some(ra);
            refs[idx_b] = Some(rb);
            return stats;
        }

        pairs.clear();
        for &(p, q) in round {
            let idx_a = order[p];
            let idx_b = order[q];
            let ra = refs[idx_a].take().expect("disjoint replica a");
            let rb = refs[idx_b].take().expect("disjoint replica b");
            pairs.push((idx_a, idx_b, ra, rb, PairExchangeStats::default()));
        }

        pairs.par_iter_mut().for_each_init(
            || pool.checkout(|| RgcxWorkspace::new(graph)),
            |ws, (_, _, ra, rb, ps)| {
                *ps = pair_exchange_with_continuous(graph, ws, ra, rb, update_continuous);
            },
        );

        for (idx_a, idx_b, ra, rb, ps) in pairs.drain(..) {
            stats.merge(ps);
            Self::record_pair_effect(effects, idx_a, idx_b, ps);
            refs[idx_a] = Some(ra);
            refs[idx_b] = Some(rb);
        }
        stats
    }

    fn run_butterfly2(
        &mut self,
        graph: &Graph,
        replicas: &mut [RgcxReplica<C>],
        parallel: bool,
        update_continuous: bool,
    ) -> (RgcxPassStats, Vec<ReplicaEffect>) {
        let r = replicas.len();
        self.ensure_butterfly_rounds(r);
        let mut effects = vec![ReplicaEffect::Unchanged; r];
        let mut stats = RgcxPassStats::default();

        if !parallel || self.workspaces.len() <= 1 {
            Self::sort_order_by_cut(&mut self.order, replicas);
            let ws = &mut self.workspaces[0];
            for round in &self.rounds_down {
                Self::run_serial_round(
                    graph,
                    ws,
                    &self.order,
                    round,
                    replicas,
                    &mut stats,
                    &mut effects,
                    update_continuous,
                );
            }

            Self::sort_order_by_cut(&mut self.order, replicas);
            let ws = &mut self.workspaces[0];
            for round in &self.rounds_up {
                Self::run_serial_round(
                    graph,
                    ws,
                    &self.order,
                    round,
                    replicas,
                    &mut stats,
                    &mut effects,
                    update_continuous,
                );
            }

            if update_continuous {
                self.flush_all_lazy_flips(replicas, false);
            }
            return (stats, effects);
        }

        let pool = ScratchPool::new(std::mem::take(&mut self.workspaces));
        {
            let mut refs: Vec<Option<&mut RgcxReplica<C>>> = replicas.iter_mut().map(Some).collect();
            let mut pairs: Vec<PairRef<'_, C>> = Vec::with_capacity(r / 2);

            Self::sort_order_by_cut_refs(&mut self.order, &refs);
            for round in &self.rounds_down {
                stats.accumulate(Self::execute_disjoint_round_par(
                    graph,
                    &self.order,
                    round,
                    &mut refs,
                    &pool,
                    &mut pairs,
                    &mut effects,
                    update_continuous,
                ));
            }

            Self::sort_order_by_cut_refs(&mut self.order, &refs);
            for round in &self.rounds_up {
                stats.accumulate(Self::execute_disjoint_round_par(
                    graph,
                    &self.order,
                    round,
                    &mut refs,
                    &pool,
                    &mut pairs,
                    &mut effects,
                    update_continuous,
                ));
            }
        }
        self.workspaces = pool.into_inner();

        if update_continuous {
            self.flush_all_lazy_flips(replicas, true);
        }
        (stats, effects)
    }

    fn run_all_pairs(
        &mut self,
        graph: &Graph,
        replicas: &mut [RgcxReplica<C>],
        parallel: bool,
        update_continuous: bool,
    ) -> (RgcxPassStats, Vec<ReplicaEffect>) {
        let r = replicas.len();
        let mut effects = vec![ReplicaEffect::Unchanged; r];
        Self::sort_order_by_cut(&mut self.order, replicas);

        if !parallel || self.workspaces.len() <= 1 {
            let mut stats = RgcxPassStats::default();
            let ws = &mut self.workspaces[0];
            for p in 0..(r - 1) {
                let idx_a = self.order[p];
                for &idx_b in &self.order[(p + 1)..r] {
                    let ps =
                        pair_exchange_slice(graph, ws, replicas, idx_a, idx_b, update_continuous);
                    stats.merge(ps);
                    Self::record_pair_effect(&mut effects, idx_a, idx_b, ps);
                }
            }
            if update_continuous {
                self.flush_all_lazy_flips(replicas, false);
            }
            return (stats, effects);
        }

        let mut stats = RgcxPassStats::default();
        let max_diag = 2 * r - 3;
        let mut diag_round: Vec<(usize, usize)> = Vec::with_capacity(r / 2);
        let pool = ScratchPool::new(std::mem::take(&mut self.workspaces));

        {
            let mut refs: Vec<Option<&mut RgcxReplica<C>>> = replicas.iter_mut().map(Some).collect();
            let mut pairs: Vec<PairRef<'_, C>> = Vec::with_capacity(r / 2);

            for diag in 1..=max_diag {
                fill_all_pairs_round(r, diag, &mut diag_round);
                stats.accumulate(Self::execute_disjoint_round_par(
                    graph,
                    &self.order,
                    &diag_round,
                    &mut refs,
                    &pool,
                    &mut pairs,
                    &mut effects,
                    update_continuous,
                ));
            }
        }
        self.workspaces = pool.into_inner();

        if update_continuous {
            self.flush_all_lazy_flips(replicas, true);
        }
        (stats, effects)
    }
}

pub fn best_cut_and_idx<C: ContinuousReplica>(replicas: &[RgcxReplica<C>]) -> (i64, usize) {
    let mut best_cut = i64::MIN;
    let mut best_idx = 0usize;
    for (idx, rep) in replicas.iter().enumerate() {
        if rep.cut > best_cut {
            best_cut = rep.cut;
            best_idx = idx;
        }
    }
    (best_cut, best_idx)
}

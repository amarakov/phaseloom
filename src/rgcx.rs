use crate::graph::{Adjacency, Graph, INDEX_MASK_U32};
use crate::s1::U16_HALF_TURN;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::sync::Mutex;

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
    bits: Vec<u64>,
    cut: i64,
    cont_flipped: bool,
    cont: C,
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

#[inline]
pub(crate) fn rgcx_cluster_cap(num_nodes: usize, has_fields: bool) -> usize {
    if has_fields {
        num_nodes.max(1)
    } else {
        (num_nodes / 2).max(1)
    }
}

#[inline]
pub fn estimate_rgcx_workspace_bytes(num_nodes: usize, has_fields: bool) -> usize {
    let words = num_nodes.div_ceil(64);
    let cluster_cap = rgcx_cluster_cap(num_nodes, has_fields);
    words
        .saturating_mul(8)
        .saturating_add(words.saturating_mul(8))
        .saturating_add(cluster_cap.saturating_mul(4))
}

#[derive(Debug, Clone)]
pub struct RgcxWorkspace {
    xor_bits: Vec<u64>,
    visited_bits: Vec<u64>,
    cluster: Vec<u32>,
}

impl RgcxWorkspace {
    pub fn new(graph: &Graph) -> Self {
        let cluster_cap = rgcx_cluster_cap(graph.num_nodes(), graph.has_fields());
        let num_words = graph.num_words();
        Self {
            xor_bits: vec![0u64; num_words],
            visited_bits: vec![0u64; num_words],
            cluster: vec![0u32; cluster_cap],
        }
    }

    pub fn resize_for_graph(&mut self, graph: &Graph) {
        let num_words = graph.num_words();
        let cluster_cap = rgcx_cluster_cap(graph.num_nodes(), graph.has_fields());
        self.xor_bits.resize(num_words, 0);
        self.visited_bits.resize(num_words, 0);
        self.visited_bits.fill(0);
        self.cluster.resize(cluster_cap, 0);
    }

    #[inline]
    pub fn heap_bytes(&self) -> usize {
        self.xor_bits
            .len()
            .saturating_mul(8)
            .saturating_add(self.visited_bits.len().saturating_mul(8))
            .saturating_add(self.cluster.len().saturating_mul(4))
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PairSchedule {
    #[default]
    Butterfly2,
    All,
}

impl PairSchedule {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "butterfly2" | "bfly2" => Ok(Self::Butterfly2),
            "all" | "full" => Ok(Self::All),
            other => Err(format!(
                "invalid pair schedule '{}': expected butterfly2 or all",
                other
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Butterfly2 => "butterfly2",
            Self::All => "all",
        }
    }
}

pub fn build_butterfly_rounds(r: usize, coarse_to_fine: bool) -> Vec<Vec<(usize, usize)>> {
    if r < 2 {
        return Vec::new();
    }
    let p2 = r.next_power_of_two();
    let mut strides = Vec::new();
    let mut s = p2 / 2;
    while s >= 1 {
        strides.push(s);
        s >>= 1;
    }
    if !coarse_to_fine {
        strides.reverse();
    }
    let mut rounds = Vec::with_capacity(strides.len());
    for stride in strides {
        let mut round = Vec::with_capacity(r / 2);
        for i in 0..r {
            let j = i ^ stride;
            if i < j && j < r {
                round.push((i, j));
            }
        }
        if !round.is_empty() {
            rounds.push(round);
        }
    }
    rounds
}

pub(crate) struct ScratchPool<T> {
    items: Mutex<Vec<T>>,
}

pub(crate) struct ScratchGuard<'a, T> {
    pool: &'a ScratchPool<T>,
    item: Option<T>,
}

impl<T> ScratchPool<T> {
    pub(crate) fn new(items: Vec<T>) -> Self {
        Self {
            items: Mutex::new(items),
        }
    }

    pub(crate) fn checkout(&self, fallback: impl FnOnce() -> T) -> ScratchGuard<'_, T> {
        let popped = self
            .items
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop();
        let item = popped.unwrap_or_else(fallback);
        ScratchGuard {
            pool: self,
            item: Some(item),
        }
    }

    pub(crate) fn into_inner(self) -> Vec<T> {
        self.items
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
    }
}

impl<T> Deref for ScratchGuard<'_, T> {
    type Target = T;
    fn deref(&self) -> &Self::Target {
        self.item.as_ref().expect("scratch guard occupied")
    }
}

impl<T> DerefMut for ScratchGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.item.as_mut().expect("scratch guard occupied")
    }
}

impl<T> Drop for ScratchGuard<'_, T> {
    fn drop(&mut self) {
        if let Some(item) = self.item.take() {
            if let Ok(mut guard) = self.pool.items.lock() {
                guard.push(item);
            }
        }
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
                for &(p, q) in round {
                    let idx_a = self.order[p];
                    let idx_b = self.order[q];
                    let ps = if idx_a < idx_b {
                        let (left, right) = replicas.split_at_mut(idx_b);
                        pair_exchange_with_continuous(
                            graph,
                            ws,
                            &mut left[idx_a],
                            &mut right[0],
                            update_continuous,
                        )
                    } else {
                        let (left, right) = replicas.split_at_mut(idx_a);
                        pair_exchange_with_continuous(
                            graph,
                            ws,
                            &mut right[0],
                            &mut left[idx_b],
                            update_continuous,
                        )
                    };
                    stats.merge(ps);
                    Self::record_pair_effect(&mut effects, idx_a, idx_b, ps);
                }
            }

            Self::sort_order_by_cut(&mut self.order, replicas);
            let ws = &mut self.workspaces[0];
            for round in &self.rounds_up {
                for &(p, q) in round {
                    let idx_a = self.order[p];
                    let idx_b = self.order[q];
                    let ps = if idx_a < idx_b {
                        let (left, right) = replicas.split_at_mut(idx_b);
                        pair_exchange_with_continuous(
                            graph,
                            ws,
                            &mut left[idx_a],
                            &mut right[0],
                            update_continuous,
                        )
                    } else {
                        let (left, right) = replicas.split_at_mut(idx_a);
                        pair_exchange_with_continuous(
                            graph,
                            ws,
                            &mut right[0],
                            &mut left[idx_b],
                            update_continuous,
                        )
                    };
                    stats.merge(ps);
                    Self::record_pair_effect(&mut effects, idx_a, idx_b, ps);
                }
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
                    let ps = if idx_a < idx_b {
                        let (left, right) = replicas.split_at_mut(idx_b);
                        pair_exchange_with_continuous(
                            graph,
                            ws,
                            &mut left[idx_a],
                            &mut right[0],
                            update_continuous,
                        )
                    } else {
                        let (left, right) = replicas.split_at_mut(idx_a);
                        pair_exchange_with_continuous(
                            graph,
                            ws,
                            &mut right[0],
                            &mut left[idx_b],
                            update_continuous,
                        )
                    };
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
                let p_min = diag.saturating_sub(r - 1);
                let p_max = ((diag - 1) / 2).min(r - 2);
                if p_min > p_max {
                    continue;
                }
                diag_round.clear();
                for p in p_min..=p_max {
                    diag_round.push((p, diag - p));
                }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{generate_torus_edges, TorusDim};
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn random_s1_replicas(graph: &Graph, r: usize, seed: u64) -> Vec<RgcxReplica<S1Replica>> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let n = graph.num_nodes();
        (0..r)
            .map(|_| {
                let mut phases = Vec::with_capacity(n);
                let mut bits = vec![0u64; graph.num_words()];
                for i in 0..n {
                    let p: u16 = rng.random();
                    phases.push(p);
                    if p < U16_HALF_TURN {
                        bits[i >> 6] |= 1u64 << (i & 63);
                    }
                }
                let cut = graph.calculate_cut_bits(&bits);
                RgcxReplica::new_for_graph(graph, bits, cut, S1Replica(phases))
            })
            .collect()
    }

    #[test]
    fn lemma1_conservation_and_non_decrease() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 10, 55).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        let mut reps = random_s1_replicas(&g, 16, 777);
        let mut ws = RgcxWorkspace::new(&g);

        for i in 0..8 {
            let before_sum = reps[2 * i].cut + reps[2 * i + 1].cut;
            let before_max = reps[2 * i].cut.max(reps[2 * i + 1].cut);
            let (left, right) = reps.split_at_mut(2 * i + 1);
            let ps = pair_exchange(&g, &mut ws, &mut left[2 * i], &mut right[0]);
            left[2 * i].flush_lazy_flip();
            right[0].flush_lazy_flip();

            let cut_a = g.calculate_cut_bits(&left[2 * i].bits);
            let cut_b = g.calculate_cut_bits(&right[0].bits);
            assert_eq!(left[2 * i].cut, cut_a);
            assert_eq!(right[0].cut, cut_b);
            assert_eq!(cut_a + cut_b, before_sum);
            assert!(cut_a.max(cut_b) >= before_max);
            assert_eq!(cut_a.max(cut_b) - before_max, ps.cut_gain);

            for rep in [&left[2 * i], &right[0]] {
                for u in 0..n {
                    let bit = ((rep.bits[u >> 6] >> (u & 63)) & 1) != 0;
                    let phase_bit = rep.cont.0[u] < U16_HALF_TURN;
                    assert_eq!(bit, phase_bit);
                }
            }
        }
    }

    #[test]
    fn butterfly2_and_all_are_seq_par_and_csr_bit_identical() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 10, 123).unwrap();
        let g_deg4 = Graph::from_edges(n, edges.clone()).unwrap();
        let g_csr = Graph::from_edges_csr(n, edges).unwrap();

        for schedule in [PairSchedule::Butterfly2, PairSchedule::All] {
            let mut reps_seq = random_s1_replicas(&g_deg4, 16, 999);
            let mut reps_par = reps_seq.clone();
            let mut reps_csr = reps_seq.clone();

            let mut eng_seq = RgcxEngine::new(&g_deg4, 16, false);
            let mut eng_par = RgcxEngine::new(&g_deg4, 16, true);
            let mut eng_csr = RgcxEngine::new(&g_csr, 16, false);

            let (st_seq, dirty_seq) = eng_seq.run_pass(&g_deg4, &mut reps_seq, false, schedule);
            let (st_par, dirty_par) = eng_par.run_pass(&g_deg4, &mut reps_par, true, schedule);
            let (st_csr, dirty_csr) = eng_csr.run_pass(&g_csr, &mut reps_csr, false, schedule);

            assert_eq!(st_seq, st_par);
            assert_eq!(st_seq, st_csr);
            assert_eq!(dirty_seq, dirty_par);
            assert_eq!(dirty_seq, dirty_csr);
            for i in 0..16 {
                assert_eq!(reps_seq[i].cut, reps_par[i].cut);
                assert_eq!(reps_seq[i].bits, reps_par[i].bits);
                assert_eq!(reps_seq[i].cont, reps_par[i].cont);
                assert_eq!(reps_seq[i].cut, reps_csr[i].cut);
                assert_eq!(reps_seq[i].bits, reps_csr[i].bits);
                assert_eq!(reps_seq[i].cont, reps_csr[i].cont);
            }
        }
    }

    #[test]
    fn lemma1_exact_conservation_with_i32_weights_and_linear_fields() {
        let mut rng = ChaCha8Rng::seed_from_u64(2026);
        let n = 64usize;
        let mut edges = Vec::new();
        for u in 0..n {
            for offset in [1usize, 8usize, 13usize] {
                let v = (u + offset) % n;
                if u < v {
                    let w: i32 = rng.random_range(-5000..=5000);
                    edges.push((u as u32, v as u32, w));
                }
            }
        }
        let fields: Vec<i32> = (0..n).map(|_| rng.random_range(-3000..=3000)).collect();
        let g = Graph::from_edges_and_fields(n, edges, fields).unwrap();
        assert!(g.has_fields());

        let mut reps: Vec<RgcxReplica<S1Replica>> = (0..16)
            .map(|_| {
                let mut phases = Vec::with_capacity(n);
                let mut bits = vec![0u64; g.num_words()];
                for i in 0..n {
                    let p: u16 = rng.random();
                    phases.push(p);
                    if p.wrapping_add(16384) < U16_HALF_TURN {
                        bits[i >> 6] |= 1u64 << (i & 63);
                    }
                }
                let cut = g.calculate_cut_bits(&bits);
                RgcxReplica::new_for_graph(&g, bits, cut, S1Replica(phases))
            })
            .collect();

        let mut ws = RgcxWorkspace::new(&g);
        let mut saw_exchange = false;
        let mut saw_large_disagreement = false;
        for i in 0..8 {
            let before_sum = reps[2 * i].cut + reps[2 * i + 1].cut;
            let before_e_sum = g.ising_energy_from_objective(reps[2 * i].cut)
                + g.ising_energy_from_objective(reps[2 * i + 1].cut);
            let before_max = reps[2 * i].cut.max(reps[2 * i + 1].cut);
            let (left, right) = reps.split_at_mut(2 * i + 1);
            let ps = pair_exchange(&g, &mut ws, &mut left[2 * i], &mut right[0]);
            assert!(!ps.global_flipped);
            assert!(!left[2 * i].cont_flipped);
            assert!(!right[0].cont_flipped);
            if ps.disagreement_nodes > n / 2 {
                saw_large_disagreement = true;
            }
            if ps.exchanged_clusters > 0 {
                saw_exchange = true;
            }

            let obj_a = g.calculate_cut_bits(&left[2 * i].bits);
            let obj_b = g.calculate_cut_bits(&right[0].bits);
            assert_eq!(left[2 * i].cut, obj_a);
            assert_eq!(right[0].cut, obj_b);
            assert_eq!(obj_a + obj_b, before_sum);
            assert_eq!(
                g.ising_energy_from_objective(obj_a) + g.ising_energy_from_objective(obj_b),
                before_e_sum
            );
            assert!(obj_a.max(obj_b) >= before_max);
            assert_eq!(obj_a.max(obj_b) - before_max, ps.cut_gain);

            for rep in [&left[2 * i], &right[0]] {
                for u in 0..n {
                    let bit = ((rep.bits[u >> 6] >> (u & 63)) & 1) != 0;
                    let phase_bit = rep.cont.0[u].wrapping_add(16384) < U16_HALF_TURN;
                    assert_eq!(bit, phase_bit);
                }
            }
        }
        assert!(saw_exchange);

        let mut comp_a = reps[0].clone();
        let mut comp_b = reps[0].clone();
        for word in comp_b.bits_mut().iter_mut().take(g.num_words()) {
            *word = (!*word) & g.last_word_mask();
        }
        for p in &mut comp_b.state_mut().0 {
            *p ^= U16_HALF_TURN;
        }
        let comp_b_cut = g.calculate_cut_bits(comp_b.bits());
        let comp_b_bits = comp_b.bits().to_vec();
        comp_b.set_bits_and_cut(comp_b_bits, comp_b_cut);
        let sum_before = comp_a.cut + comp_b.cut;
        let ps_comp = pair_exchange(&g, &mut ws, &mut comp_a, &mut comp_b);
        assert!(!ps_comp.global_flipped);
        assert_eq!(ps_comp.disagreement_nodes, n);
        assert_eq!(comp_a.cut, g.calculate_cut_bits(&comp_a.bits));
        assert_eq!(comp_b.cut, g.calculate_cut_bits(&comp_b.bits));
        assert_eq!(comp_a.cut + comp_b.cut, sum_before);
        let _ = saw_large_disagreement;

        let mut reps_seq = reps.clone();
        let mut reps_par = reps;
        let mut eng_seq = RgcxEngine::new(&g, 16, false);
        let mut eng_par = RgcxEngine::new(&g, 16, true);
        let (st_seq, dirty_seq) =
            eng_seq.run_pass(&g, &mut reps_seq, false, PairSchedule::Butterfly2);
        let (st_par, dirty_par) =
            eng_par.run_pass(&g, &mut reps_par, true, PairSchedule::Butterfly2);
        assert_eq!(st_seq, st_par);
        assert_eq!(dirty_seq, dirty_par);
        for i in 0..16 {
            assert_eq!(reps_seq[i].cut, g.calculate_cut_bits(&reps_seq[i].bits));
            assert_eq!(reps_seq[i].cut, reps_par[i].cut);
            assert_eq!(reps_seq[i].bits, reps_par[i].bits);
            assert_eq!(reps_seq[i].cont, reps_par[i].cont);
        }
    }

    #[test]
    fn s3_replica_f32_matches_s3_replica_f64_across_rgcx_passes() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 10, 313).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        let mut rng = ChaCha8Rng::seed_from_u64(4242);

        let mut reps_f32: Vec<RgcxReplica<S3ReplicaF32>> = Vec::with_capacity(16);
        let mut reps_f64: Vec<RgcxReplica<S3ReplicaF64>> = Vec::with_capacity(16);
        for _ in 0..16 {
            let mut v32 = Vec::with_capacity(n);
            let mut v64 = Vec::with_capacity(n);
            let mut bits = vec![0u64; g.num_words()];
            for i in 0..n {
                let x0 = (rng.random::<f32>() - 0.5) * 2.0;
                let x1 = (rng.random::<f32>() - 0.5) * 2.0;
                let x2 = (rng.random::<f32>() - 0.5) * 2.0;
                let x3 = (rng.random::<f32>() - 0.5) * 2.0;
                let inv = 1.0_f32 / (x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3).max(1e-6).sqrt();
                let q = [x0 * inv, x1 * inv, x2 * inv, x3 * inv];
                if q[0] >= 0.0 {
                    bits[i >> 6] |= 1u64 << (i & 63);
                }
                v32.push(q);
                v64.push([
                    f64::from(q[0]),
                    f64::from(q[1]),
                    f64::from(q[2]),
                    f64::from(q[3]),
                ]);
            }
            let cut = g.calculate_cut_bits(&bits);
            reps_f32.push(RgcxReplica::new_for_graph(&g, bits.clone(), cut, S3ReplicaF32(v32)));
            reps_f64.push(RgcxReplica::new_for_graph(&g, bits, cut, S3ReplicaF64(v64)));
        }

        let mut reps_f32_par = reps_f32.clone();
        let mut eng32_seq = RgcxEngine::new(&g, 16, false);
        let mut eng32_par = RgcxEngine::new(&g, 16, true);
        let mut eng64_seq = RgcxEngine::new(&g, 16, false);

        let (st32_seq, d32_seq) =
            eng32_seq.run_pass(&g, &mut reps_f32, false, PairSchedule::Butterfly2);
        let (st32_par, d32_par) =
            eng32_par.run_pass(&g, &mut reps_f32_par, true, PairSchedule::Butterfly2);
        let (st64_seq, d64_seq) =
            eng64_seq.run_pass(&g, &mut reps_f64, false, PairSchedule::Butterfly2);

        assert_eq!(st32_seq, st32_par);
        assert_eq!(st32_seq, st64_seq);
        assert_eq!(d32_seq, d32_par);
        assert_eq!(d32_seq, d64_seq);
        for i in 0..16 {
            assert_eq!(reps_f32[i].cut, g.calculate_cut_bits(&reps_f32[i].bits));
            assert_eq!(reps_f32[i].cut, reps_f64[i].cut);
            assert_eq!(reps_f32[i].bits, reps_f64[i].bits);
            assert_eq!(reps_f32[i].bits, reps_f32_par[i].bits);
            assert_eq!(reps_f32[i].cont, reps_f32_par[i].cont);
            for u in 0..n {
                let bit = ((reps_f32[i].bits[u >> 6] >> (u & 63)) & 1) != 0;
                assert_eq!(bit, reps_f32[i].cont.0[u][0] >= 0.0);
                for c in 0..4 {
                    assert_eq!(f64::from(reps_f32[i].cont.0[u][c]), reps_f64[i].cont.0[u][c]);
                }
            }
        }
    }

    #[test]
    fn estimate_rgcx_workspace_bytes_matches_packed_bitset_size() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 16, 17).unwrap();
        let g_no_fields = Graph::from_edges(n, edges.clone()).unwrap();
        let fields = vec![1i32; n];
        let g_fields = Graph::from_edges_and_fields(n, edges, fields).unwrap();

        let ws_nf = RgcxWorkspace::new(&g_no_fields);
        assert_eq!(ws_nf.heap_bytes(), estimate_rgcx_workspace_bytes(n, false));

        let ws_f = RgcxWorkspace::new(&g_fields);
        assert_eq!(ws_f.heap_bytes(), estimate_rgcx_workspace_bytes(n, true));

        let n_big = 100_000_000usize;
        let expected_nf = n_big.div_ceil(64) * 8 * 2 + (n_big / 2) * 4;
        assert_eq!(estimate_rgcx_workspace_bytes(n_big, false), expected_nf);
        assert_eq!(expected_nf, 225_000_000);
    }

    #[test]
    fn rgcx_engine_resizes_existing_workspaces_across_graph_dimensions() {
        let g0 = Graph::from_edges(0, Vec::new()).unwrap();
        let (n_small, e_small) = generate_torus_edges(TorusDim::D2, 6, 1).unwrap();
        let g_small = Graph::from_edges(n_small, e_small).unwrap();
        let (n_big, e_big) = generate_torus_edges(TorusDim::D2, 14, 2).unwrap();
        let g_big = Graph::from_edges(n_big, e_big.clone()).unwrap();
        let g_big_fields = Graph::from_edges_and_fields(n_big, e_big, vec![2i32; n_big]).unwrap();

        let mut eng = RgcxEngine::<S1Replica>::new(&g_small, 8, true);
        assert_eq!(eng.num_nodes(), n_small);
        let init_ws_count = eng.num_workspaces();
        assert!(init_ws_count >= 1);

        let mut reps_big = random_s1_replicas(&g_big, 8, 101);
        let (st_big, eff_big) = eng.run_pass(&g_big, &mut reps_big, true, PairSchedule::Butterfly2);
        assert_eq!(eng.num_nodes(), n_big);
        assert_eq!(eng.workspace_bytes(), eng.num_workspaces() * estimate_rgcx_workspace_bytes(n_big, false));
        assert_eq!(eff_big.len(), 8);
        assert!(st_big.total_pairs > 0);
        for rep in &reps_big {
            assert_eq!(rep.cut(), g_big.calculate_cut_bits(rep.bits()));
        }

        let mut reps_f = random_s1_replicas(&g_big_fields, 4, 202);
        let (st_f, eff_f) = eng.run_pass(&g_big_fields, &mut reps_f, false, PairSchedule::All);
        assert_eq!(eng.num_nodes(), n_big);
        assert_eq!(eng.num_workspaces(), 1);
        assert_eq!(eng.workspace_bytes(), estimate_rgcx_workspace_bytes(n_big, true));
        assert_eq!(eff_f.len(), 4);
        assert!(st_f.total_pairs > 0);
        for rep in &reps_f {
            assert_eq!(rep.cut(), g_big_fields.calculate_cut_bits(rep.bits()));
        }

        let mut reps_small = random_s1_replicas(&g_small, 4, 303);
        let (_, _) = eng.run_pass(&g_small, &mut reps_small, false, PairSchedule::Butterfly2);
        assert_eq!(eng.num_nodes(), n_small);
        assert_eq!(eng.workspace_bytes(), estimate_rgcx_workspace_bytes(n_small, false));

        let mut reps_zero = vec![
            RgcxReplica::new_for_graph(&g0, Vec::new(), 0, S1Replica(Vec::new())),
            RgcxReplica::new_for_graph(&g0, Vec::new(), 0, S1Replica(Vec::new())),
        ];
        let (st_zero, eff_zero) = eng.run_pass(&g0, &mut reps_zero, false, PairSchedule::Butterfly2);
        assert_eq!(eng.num_nodes(), 0);
        assert_eq!(eff_zero, vec![ReplicaEffect::Unchanged, ReplicaEffect::Unchanged]);
        assert_eq!(st_zero.skipped_identical_pairs, st_zero.total_pairs);
    }

    #[test]
    fn rgcx_packed_bitset_edge_sizes_and_complement_global_flip_effect() {
        for &n in &[0usize, 1, 63, 64, 65, 129] {
            let mut edges = Vec::new();
            for i in 0..n.saturating_sub(1) {
                edges.push((i as u32, (i + 1) as u32, if (i & 1) == 0 { 1 } else { -1 }));
            }
            let g = Graph::from_edges_csr(n, edges).unwrap();
            let mut reps = random_s1_replicas(&g, 6, 400 + n as u64);
            let mut eng = RgcxEngine::new(&g, 6, false);
            let (st, eff) = eng.run_pass(&g, &mut reps, false, PairSchedule::All);
            assert!(st.total_pairs > 0);
            assert_eq!(eff.len(), 6);
            for rep in &reps {
                assert_eq!(rep.cut(), g.calculate_cut_bits(rep.bits()));
                if let Some(&last) = rep.bits().last() {
                    assert_eq!(last & !g.last_word_mask(), 0);
                }
                for u in 0..n {
                    let bit = ((rep.bits()[u >> 6] >> (u & 63)) & 1) != 0;
                    assert_eq!(bit, rep.state().0[u] < U16_HALF_TURN);
                }
            }
        }

        let n = 100usize;
        let mut edges = Vec::new();
        for i in 0..(n - 1) {
            edges.push((i as u32, (i + 1) as u32, 1));
        }
        let g = Graph::from_edges_csr(n, edges).unwrap();
        let rep_a = random_s1_replicas(&g, 1, 77).pop().unwrap();
        let mut comp_bits = rep_a.bits().to_vec();
        for w in &mut comp_bits {
            *w = !*w;
        }
        if let Some(last) = comp_bits.last_mut() {
            *last &= g.last_word_mask();
        }
        let comp_phases: Vec<u16> = rep_a.state().0.iter().map(|&p| p ^ U16_HALF_TURN).collect();
        let comp_cut = g.calculate_cut_bits(&comp_bits);
        let rep_b = RgcxReplica::new_for_graph(&g, comp_bits, comp_cut, S1Replica(comp_phases));

        let mut pair = vec![rep_a.clone(), rep_b];
        let mut eng = RgcxEngine::new(&g, 2, false);
        let (st, eff) = eng.run_pass(&g, &mut pair, false, PairSchedule::Butterfly2);
        assert_eq!(st.exchanged_clusters, 0);
        assert_eq!(eff[0], ReplicaEffect::Unchanged);
        assert_eq!(eff[1], ReplicaEffect::GlobalFlip);
        assert_eq!(pair[0].bits(), pair[1].bits());
        assert_eq!(pair[0].state().0, pair[1].state().0);

        let mut cancel_eff = ReplicaEffect::Unchanged;
        cancel_eff.record_global_flip();
        assert_eq!(cancel_eff, ReplicaEffect::GlobalFlip);
        assert!(cancel_eff.is_modified());
        assert!(!cancel_eff.needs_repack());
        cancel_eff.record_global_flip();
        assert_eq!(cancel_eff, ReplicaEffect::Unchanged);
        assert!(!cancel_eff.is_modified());
        cancel_eff.record_global_flip();
        cancel_eff.record_cluster_exchange();
        assert_eq!(cancel_eff, ReplicaEffect::ClusterExchange);
        assert!(cancel_eff.is_modified());
        assert!(cancel_eff.needs_repack());
        cancel_eff.record_global_flip();
        assert_eq!(cancel_eff, ReplicaEffect::ClusterExchange);
    }

    #[test]
    fn run_pass_with_continuous_false_matches_binary_and_skips_continuous_updates() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 10, 515).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        let base = random_s1_replicas(&g, 16, 616);
        let mut reps_full = base.clone();
        let mut reps_bin = base.clone();

        let mut eng_full = RgcxEngine::new(&g, 16, true);
        let mut eng_bin = RgcxEngine::new(&g, 16, true);

        let (st_full, eff_full) =
            eng_full.run_pass_with_continuous(&g, &mut reps_full, true, PairSchedule::Butterfly2, true);
        let (st_bin, eff_bin) =
            eng_bin.run_pass_with_continuous(&g, &mut reps_bin, true, PairSchedule::Butterfly2, false);

        assert_eq!(st_full, st_bin);
        assert_eq!(eff_full, eff_bin);
        assert!(st_full.exchanged_clusters > 0);
        let mut any_cont_changed = false;
        for i in 0..16 {
            assert_eq!(reps_full[i].bits(), reps_bin[i].bits());
            assert_eq!(reps_full[i].cut(), reps_bin[i].cut());
            assert_eq!(reps_bin[i].state(), base[i].state());
            assert!(!reps_bin[i].cont_flipped());
            if reps_full[i].state() != base[i].state() {
                any_cont_changed = true;
            }
        }
        assert!(any_cont_changed);
    }
}

use super::schedule::{
    msc_deg4_accept_masks, msc_deg4_strict_improve_mask, sample_bernoulli64, FastXoshiro256Pp,
    geometric_schedule_temp, MscAcceptParams, MSC_PAR_CHUNKS,
};
use crate::exchange::RgcxReplica;
use crate::graph::{Adjacency, Graph, VertexColoring, INDEX_MASK_U32, SIGN_BIT_U32};
use rayon::prelude::*;
use std::collections::VecDeque;

const MSC_PACK_WORD_CHUNK_MIN: usize = 64;

pub(super) trait MscIndex: Copy + Send + Sync {
    fn from_u32(val: u32) -> Self;
    fn to_usize(self) -> usize;
}

impl MscIndex for u16 {
    #[inline(always)]
    fn from_u32(val: u32) -> Self {
        val as u16
    }

    #[inline(always)]
    fn to_usize(self) -> usize {
        self as usize
    }
}

impl MscIndex for u32 {
    #[inline(always)]
    fn from_u32(val: u32) -> Self {
        val
    }

    #[inline(always)]
    fn to_usize(self) -> usize {
        self as usize
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(super) struct MscNode4<I: MscIndex> {
    pub(super) nbr: [I; 4],
    pub(super) sign: [i8; 4],
}

pub(super) type MscNode4U16 = MscNode4<u16>;
pub(super) type MscNode4U32 = MscNode4<u32>;

const _: () = assert!(std::mem::size_of::<MscNode4U16>() == 12);
const _: () = assert!(std::mem::size_of::<MscNode4U32>() == 20);

#[derive(Debug, Clone)]
pub(super) enum MscStorage {
    Deg4U16 {
        even_nbrs: Vec<MscNode4U16>,
        odd_nbrs: Vec<MscNode4U16>,
    },
    Deg4U32 {
        even_nbrs: Vec<MscNode4U32>,
        odd_nbrs: Vec<MscNode4U32>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct MscPackChunk {
    w_lo: usize,
    w_hi: usize,
    e_base: usize,
    e_count: usize,
    o_base: usize,
    o_count: usize,
}

fn compute_pack_chunks(
    orig_to_sub: &[u32],
    num_nodes: usize,
    even_len: usize,
    odd_len: usize,
) -> Vec<MscPackChunk> {
    if num_nodes == 0 {
        return Vec::new();
    }
    let effective_words = num_nodes.div_ceil(64);
    if effective_words < MSC_PACK_WORD_CHUNK_MIN * 2 {
        return Vec::new();
    }
    let word_chunk = effective_words
        .div_ceil(MSC_PAR_CHUNKS)
        .max(MSC_PACK_WORD_CHUNK_MIN);
    let node_chunk = word_chunk << 6;
    let e_counts: Vec<usize> = if num_nodes >= (1 << 18) {
        orig_to_sub
            .par_chunks(node_chunk)
            .map(|chunk| chunk.iter().filter(|&&e| (e & SIGN_BIT_U32) == 0).count())
            .collect()
    } else {
        orig_to_sub
            .chunks(node_chunk)
            .map(|chunk| chunk.iter().filter(|&&e| (e & SIGN_BIT_U32) == 0).count())
            .collect()
    };
    let num_tasks = effective_words.div_ceil(word_chunk);
    debug_assert_eq!(e_counts.len(), num_tasks);
    let mut chunks = Vec::with_capacity(num_tasks);
    let mut e_base = 0usize;
    let mut o_base = 0usize;
    for (t, &e_count) in e_counts.iter().enumerate() {
        let w_lo = t * word_chunk;
        let w_hi = (w_lo + word_chunk).min(effective_words);
        let u_lo = w_lo << 6;
        let u_hi = (w_hi << 6).min(num_nodes);
        let o_count = (u_hi - u_lo) - e_count;
        chunks.push(MscPackChunk {
            w_lo,
            w_hi,
            e_base,
            e_count,
            o_base,
            o_count,
        });
        e_base += e_count;
        o_base += o_count;
    }
    debug_assert_eq!(e_base, even_len);
    debug_assert_eq!(o_base, odd_len);
    chunks
}

fn validate_msc_graph_shape(graph: &Graph) -> Result<usize, String> {
    if graph.has_fields() {
        return Err(
            "metropolis-msc 64-way bit-parallel fast path requires zero linear fields".to_string(),
        );
    }
    let n = graph.num_nodes();
    if n == 0 {
        return Err("metropolis-msc requires a non-empty graph".to_string());
    }
    if !graph.is_unit_weight_4_regular() {
        return Err("metropolis-msc requires a bipartite 4-regular +-1 graph".to_string());
    }
    match graph.adj() {
        Adjacency::UnitDeg4(adj4) => {
            if adj4.len() != n {
                return Err(
                    "metropolis-msc requires a bipartite 4-regular +-1 graph".to_string(),
                );
            }
        }
        Adjacency::Csr {
            offsets,
            nbr_idx,
            nbr_w,
        } => {
            if offsets.len() != n + 1
                || nbr_idx.len() != nbr_w.len()
                || offsets[n] as usize != nbr_idx.len()
            {
                return Err(
                    "metropolis-msc requires a bipartite 4-regular +-1 graph".to_string(),
                );
            }
            for (u, &off) in offsets.iter().enumerate().take(n) {
                let lo = off as usize;
                let hi = offsets[u + 1] as usize;
                if hi.checked_sub(lo) != Some(4) {
                    return Err(
                        "metropolis-msc requires a bipartite 4-regular +-1 graph".to_string(),
                    );
                }
                for &w in &nbr_w[lo..hi] {
                    if w != 1 && w != -1 {
                        return Err(
                            "metropolis-msc requires a bipartite 4-regular +-1 graph".to_string(),
                        );
                    }
                }
            }
        }
    }
    Ok(n)
}

type MscNodePairs<I> = (Vec<MscNode4<I>>, Vec<MscNode4<I>>);

fn build_msc_storage_typed<I: MscIndex>(
    graph: &Graph,
    orig_to_sub: &[u32],
    even_len: usize,
    odd_len: usize,
) -> Result<MscNodePairs<I>, String> {
    let n = orig_to_sub.len();
    let non_bip_err =
        "graph is non-bipartite; metropolis-msc requires a bipartite 4-regular +-1 graph";
    let mut even_nbrs = Vec::with_capacity(even_len);
    let mut odd_nbrs = Vec::with_capacity(odd_len);
    let mut push_node = |u: usize, raw_nbr: [usize; 4], neg: [bool; 4]| -> Result<(), String> {
        let u_sign = orig_to_sub[u] & SIGN_BIT_U32;
        let mut nbr = [I::from_u32(0); 4];
        let mut sign = [0i8; 4];
        for k in 0..4 {
            let v = raw_nbr[k];
            if v >= n {
                return Err(non_bip_err.to_string());
            }
            let sub_v = orig_to_sub[v];
            if (sub_v & SIGN_BIT_U32) == u_sign {
                return Err(non_bip_err.to_string());
            }
            nbr[k] = I::from_u32(sub_v & INDEX_MASK_U32);
            sign[k] = if neg[k] { -1i8 } else { 0i8 };
        }
        let node = MscNode4 { nbr, sign };
        if u_sign == 0 {
            debug_assert_eq!(even_nbrs.len(), (orig_to_sub[u] & INDEX_MASK_U32) as usize);
            even_nbrs.push(node);
        } else {
            debug_assert_eq!(odd_nbrs.len(), (orig_to_sub[u] & INDEX_MASK_U32) as usize);
            odd_nbrs.push(node);
        }
        Ok(())
    };
    match graph.adj() {
        Adjacency::UnitDeg4(adj4) => {
            for (u, &entries) in adj4.iter().enumerate() {
                push_node(
                    u,
                    [
                        (entries[0] & INDEX_MASK_U32) as usize,
                        (entries[1] & INDEX_MASK_U32) as usize,
                        (entries[2] & INDEX_MASK_U32) as usize,
                        (entries[3] & INDEX_MASK_U32) as usize,
                    ],
                    [
                        (entries[0] & SIGN_BIT_U32) != 0,
                        (entries[1] & SIGN_BIT_U32) != 0,
                        (entries[2] & SIGN_BIT_U32) != 0,
                        (entries[3] & SIGN_BIT_U32) != 0,
                    ],
                )?;
            }
        }
        Adjacency::Csr {
            offsets,
            nbr_idx,
            nbr_w,
        } => {
            for (u, &off) in offsets.iter().enumerate().take(n) {
                let lo = off as usize;
                push_node(
                    u,
                    [
                        nbr_idx[lo] as usize,
                        nbr_idx[lo + 1] as usize,
                        nbr_idx[lo + 2] as usize,
                        nbr_idx[lo + 3] as usize,
                    ],
                    [
                        nbr_w[lo] < 0,
                        nbr_w[lo + 1] < 0,
                        nbr_w[lo + 2] < 0,
                        nbr_w[lo + 3] < 0,
                    ],
                )?;
            }
        }
    }
    Ok((even_nbrs, odd_nbrs))
}

fn build_msc_storage(
    graph: &Graph,
    orig_to_sub: &[u32],
    even_len: usize,
    odd_len: usize,
) -> Result<MscStorage, String> {
    if even_len <= (u16::MAX as usize) + 1 && odd_len <= (u16::MAX as usize) + 1 {
        let (even_nbrs, odd_nbrs) = build_msc_storage_typed(graph, orig_to_sub, even_len, odd_len)?;
        Ok(MscStorage::Deg4U16 {
            even_nbrs,
            odd_nbrs,
        })
    } else {
        let (even_nbrs, odd_nbrs) = build_msc_storage_typed(graph, orig_to_sub, even_len, odd_len)?;
        Ok(MscStorage::Deg4U32 {
            even_nbrs,
            odd_nbrs,
        })
    }
}

#[derive(Debug, Clone)]
pub struct MscBipartiteGraph {
    pub(super) graph_id: u64,
    pub(super) num_nodes: usize,
    pub(super) even_len: usize,
    pub(super) odd_len: usize,
    pub(super) orig_to_sub: Vec<u32>,
    pub(super) pack_chunks: Vec<MscPackChunk>,
    pub(super) storage: MscStorage,
}

impl MscBipartiteGraph {
    pub fn try_from_graph(graph: &Graph) -> Result<Self, String> {
        let n = validate_msc_graph_shape(graph)?;

        let mut color = vec![-1i8; n];
        let mut queue = VecDeque::new();
        match graph.adj() {
            Adjacency::UnitDeg4(adj4) => {
                for start in 0..n {
                    if color[start] != -1 {
                        continue;
                    }
                    color[start] = 0;
                    queue.push_back(start);
                    while let Some(u) = queue.pop_front() {
                        let next_c = 1 - color[u];
                        for &entry in &adj4[u] {
                            let v = (entry & INDEX_MASK_U32) as usize;
                            if color[v] == -1 {
                                color[v] = next_c;
                                queue.push_back(v);
                            } else if color[v] != next_c {
                                return Err(
                                    "graph is non-bipartite; metropolis-msc requires a bipartite 4-regular +-1 graph"
                                        .to_string(),
                                );
                            }
                        }
                    }
                }
            }
            Adjacency::Csr {
                offsets,
                nbr_idx,
                ..
            } => {
                for start in 0..n {
                    if color[start] != -1 {
                        continue;
                    }
                    color[start] = 0;
                    queue.push_back(start);
                    while let Some(u) = queue.pop_front() {
                        let next_c = 1 - color[u];
                        let lo = offsets[u] as usize;
                        let hi = offsets[u + 1] as usize;
                        for &v_u32 in &nbr_idx[lo..hi] {
                            let v = v_u32 as usize;
                            if color[v] == -1 {
                                color[v] = next_c;
                                queue.push_back(v);
                            } else if color[v] != next_c {
                                return Err(
                                    "graph is non-bipartite; metropolis-msc requires a bipartite 4-regular +-1 graph"
                                        .to_string(),
                                );
                            }
                        }
                    }
                }
            }
        }
        drop(queue);

        let mut orig_to_sub = vec![0u32; n];
        let mut even_len = 0usize;
        let mut odd_len = 0usize;
        for u in 0..n {
            if color[u] == 0 {
                orig_to_sub[u] = even_len as u32;
                even_len += 1;
            } else {
                orig_to_sub[u] = (odd_len as u32) | SIGN_BIT_U32;
                odd_len += 1;
            }
        }
        drop(color);

        let storage = build_msc_storage(graph, &orig_to_sub, even_len, odd_len)?;
        let pack_chunks = compute_pack_chunks(&orig_to_sub, n, even_len, odd_len);

        Ok(Self {
            graph_id: graph.graph_id(),
            num_nodes: n,
            even_len,
            odd_len,
            orig_to_sub,
            pack_chunks,
            storage,
        })
    }

    pub fn try_from_graph_with_coloring(
        graph: &Graph,
        coloring: &VertexColoring,
    ) -> Result<Self, String> {
        let n = validate_msc_graph_shape(graph)?;
        if coloring.graph_id() != graph.graph_id() {
            return Err(format!(
                "coloring graph_id {} does not match graph graph_id {}",
                coloring.graph_id(),
                graph.graph_id()
            ));
        }
        if coloring.num_nodes() != n {
            return Err(format!(
                "coloring num_nodes {} does not match graph num_nodes {}",
                coloring.num_nodes(),
                n
            ));
        }
        if !coloring.is_bipartite() {
            return Err(
                "graph is non-bipartite; metropolis-msc requires a bipartite 4-regular +-1 graph"
                    .to_string(),
            );
        }
        if coloring.num_colors() != 2 {
            return Err(
                "graph is non-bipartite; metropolis-msc requires a bipartite 4-regular +-1 graph"
                    .to_string(),
            );
        }
        let even_class = coloring.color_class(0);
        let odd_class = coloring.color_class(1);
        let even_len = even_class.len();
        let odd_len = odd_class.len();
        if even_len.saturating_add(odd_len) != n
            || even_len > INDEX_MASK_U32 as usize
            || odd_len > INDEX_MASK_U32 as usize
        {
            return Err(
                "invalid bipartite vertex coloring for metropolis-msc".to_string(),
            );
        }

        let mut orig_to_sub = vec![u32::MAX; n];
        let mut valid = true;
        let mut prev_u: Option<usize> = None;
        let mut local = 0usize;
        even_class.for_each_usize(|u| {
            if !valid || u >= n || prev_u.is_some_and(|p| u <= p) || orig_to_sub[u] != u32::MAX {
                valid = false;
                return;
            }
            orig_to_sub[u] = local as u32;
            prev_u = Some(u);
            local += 1;
        });
        if !valid {
            return Err(
                "invalid bipartite vertex coloring for metropolis-msc".to_string(),
            );
        }
        prev_u = None;
        local = 0;
        odd_class.for_each_usize(|u| {
            if !valid || u >= n || prev_u.is_some_and(|p| u <= p) || orig_to_sub[u] != u32::MAX {
                valid = false;
                return;
            }
            orig_to_sub[u] = (local as u32) | SIGN_BIT_U32;
            prev_u = Some(u);
            local += 1;
        });
        if !valid {
            return Err(
                "invalid bipartite vertex coloring for metropolis-msc".to_string(),
            );
        }

        let storage = build_msc_storage(graph, &orig_to_sub, even_len, odd_len)?;
        let pack_chunks = compute_pack_chunks(&orig_to_sub, n, even_len, odd_len);

        Ok(Self {
            graph_id: graph.graph_id(),
            num_nodes: n,
            even_len,
            odd_len,
            orig_to_sub,
            pack_chunks,
            storage,
        })
    }

    #[inline]
    pub fn pack_chunk_count(&self) -> usize {
        self.pack_chunks.len()
    }

    pub fn heap_bytes(&self) -> usize {
        let map_bytes = self.orig_to_sub.len() * std::mem::size_of::<u32>();
        let chunk_bytes = self.pack_chunks.len() * std::mem::size_of::<MscPackChunk>();
        let storage_bytes = match &self.storage {
            MscStorage::Deg4U16 {
                even_nbrs,
                odd_nbrs,
            } => (even_nbrs.len() + odd_nbrs.len()) * std::mem::size_of::<MscNode4U16>(),
            MscStorage::Deg4U32 {
                even_nbrs,
                odd_nbrs,
            } => (even_nbrs.len() + odd_nbrs.len()) * std::mem::size_of::<MscNode4U32>(),
        };
        map_bytes
            .saturating_add(chunk_bytes)
            .saturating_add(storage_bytes)
    }

    #[inline]
    pub fn graph_id(&self) -> u64 {
        self.graph_id
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    pub fn quench_single_bits(&self, graph: &Graph, bits: &mut [u64]) -> i64 {
        assert_eq!(
            graph.graph_id(),
            self.graph_id,
            "MscBipartiteGraph graph_id mismatch"
        );
        let mut delta_cut = 0i64;
        match graph.adj() {
            Adjacency::UnitDeg4(adj4) => loop {
                let mut flipped_any = false;
                for (i, row) in adj4.iter().enumerate() {
                    let si = (bits[i >> 6] >> (i & 63)) & 1;
                    let mut g_pair = 0i64;
                    for &entry in row {
                        let j = (entry & INDEX_MASK_U32) as usize;
                        let sj = (bits[j >> 6] >> (j & 63)) & 1;
                        let w = if (entry & SIGN_BIT_U32) != 0 {
                            -1i64
                        } else {
                            1i64
                        };
                        g_pair += if si == sj { w } else { -w };
                    }
                    if g_pair > 0 {
                        bits[i >> 6] ^= 1u64 << (i & 63);
                        delta_cut += g_pair;
                        flipped_any = true;
                    }
                }
                if !flipped_any {
                    break;
                }
            },
            Adjacency::Csr {
                offsets,
                nbr_idx,
                nbr_w,
            } => {
                let n = self.num_nodes;
                if !graph.is_unit_weight_4_regular()
                    || offsets.len() != n + 1
                    || nbr_idx.len() != nbr_w.len()
                    || offsets[n] as usize != nbr_idx.len()
                {
                    return 0;
                }
                loop {
                    let mut flipped_any = false;
                    for i in 0..n {
                        let lo = offsets[i] as usize;
                        let hi = offsets[i + 1] as usize;
                        if hi.checked_sub(lo) != Some(4) {
                            return delta_cut;
                        }
                        let si = (bits[i >> 6] >> (i & 63)) & 1;
                        let mut g_pair = 0i64;
                        for e in lo..hi {
                            let j = nbr_idx[e] as usize;
                            let sj = (bits[j >> 6] >> (j & 63)) & 1;
                            let w = if nbr_w[e] < 0 { -1i64 } else { 1i64 };
                            g_pair += if si == sj { w } else { -w };
                        }
                        if g_pair > 0 {
                            bits[i >> 6] ^= 1u64 << (i & 63);
                            delta_cut += g_pair;
                            flipped_any = true;
                        }
                    }
                    if !flipped_any {
                        break;
                    }
                }
            }
        }
        delta_cut
    }
}


#[inline]
pub(crate) fn transpose64x64(a: &mut [u64; 64]) {
    let mut j = 32usize;
    let mut m = 0x0000_0000_FFFF_FFFF_u64;
    while j != 0 {
        let mut k = 0usize;
        while k < 64 {
            for i in k..(k + j) {
                let t = ((a[i] >> j) ^ a[i + j]) & m;
                a[i + j] ^= t;
                a[i] ^= t << j;
            }
            k += j << 1;
        }
        j >>= 1;
        m ^= m << j;
    }
}

#[inline(always)]
fn bit_slice_add_u64(acc: &mut [u64; 32], mut carry: u64) {
    for slot in acc.iter_mut() {
        let next_carry = *slot & carry;
        *slot ^= carry;
        carry = next_carry;
        if carry == 0 {
            break;
        }
    }
}

#[inline]
fn decode_bit_slice_cuts(pos_acc: &[u64; 32], neg_acc: &[u64; 32]) -> [i64; 64] {
    let mut cuts = [0i64; 64];
    for (bit, (&pw, &nw)) in pos_acc.iter().zip(neg_acc.iter()).enumerate() {
        if pw == 0 && nw == 0 {
            continue;
        }
        let val = 1i64 << bit;
        let mut p = pw;
        while p != 0 {
            let b = p.trailing_zeros() as usize;
            p &= p - 1;
            cuts[b] += val;
        }
        let mut n = nw;
        while n != 0 {
            let b = n.trailing_zeros() as usize;
            n &= n - 1;
            cuts[b] -= val;
        }
    }
    cuts
}

#[inline]
pub(super) fn msc_update_chunk<I: MscIndex>(
    spin_chunk: &mut [u64],
    nbr_chunk: &[MscNode4<I>],
    opp_spins: &[u64],
    params: &MscAcceptParams,
    rng_a: &mut FastXoshiro256Pp,
    rng_b: &mut FastXoshiro256Pp,
) {
    assert_eq!(spin_chunk.len(), nbr_chunk.len());
    debug_assert!(nbr_chunk
        .iter()
        .all(|nd| nd.nbr.iter().all(|&j| j.to_usize() < opp_spins.len())));
    let p2_active = params.p2.thresh != 0;
    let p4_active = params.p4.thresh != 0;

    for (s_slot, node) in spin_chunk.iter_mut().zip(nbr_chunk.iter()) {
        let s_i = *s_slot;
        let (s0, s1, s2, s3) = unsafe {
            (
                *opp_spins.get_unchecked(node.nbr[0].to_usize()),
                *opp_spins.get_unchecked(node.nbr[1].to_usize()),
                *opp_spins.get_unchecked(node.nbr[2].to_usize()),
                *opp_spins.get_unchecked(node.nbr[3].to_usize()),
            )
        };
        let w0 = node.sign[0] as i64 as u64;
        let w1 = node.sign[1] as i64 as u64;
        let w2 = node.sign[2] as i64 as u64;
        let w3 = node.sign[3] as i64 as u64;

        let d0 = (s_i ^ s0) ^ w0;
        let d1 = (s_i ^ s1) ^ w1;
        let d2 = (s_i ^ s2) ^ w2;
        let d3 = (s_i ^ s3) ^ w3;

        let (always_acc, is_neg2, is_neg4) = msc_deg4_accept_masks(d0, d1, d2, d3);
        let mut flip = always_acc;
        if is_neg2 != 0 && p2_active {
            flip |= sample_bernoulli64(rng_a, rng_b, is_neg2, &params.p2);
        }
        if is_neg4 != 0 && p4_active {
            flip |= sample_bernoulli64(rng_b, rng_a, is_neg4, &params.p4);
        }
        *s_slot = s_i ^ flip;
    }
}

#[inline]
pub(super) fn msc_quench_chunk<I: MscIndex>(
    spin_chunk: &mut [u64],
    nbr_chunk: &[MscNode4<I>],
    opp_spins: &[u64],
) -> u64 {
    assert_eq!(spin_chunk.len(), nbr_chunk.len());
    debug_assert!(nbr_chunk
        .iter()
        .all(|nd| nd.nbr.iter().all(|&j| j.to_usize() < opp_spins.len())));
    let mut changed = 0u64;
    for (s_slot, node) in spin_chunk.iter_mut().zip(nbr_chunk.iter()) {
        let s_i = *s_slot;
        let (s0, s1, s2, s3) = unsafe {
            (
                *opp_spins.get_unchecked(node.nbr[0].to_usize()),
                *opp_spins.get_unchecked(node.nbr[1].to_usize()),
                *opp_spins.get_unchecked(node.nbr[2].to_usize()),
                *opp_spins.get_unchecked(node.nbr[3].to_usize()),
            )
        };
        let w0 = node.sign[0] as i64 as u64;
        let w1 = node.sign[1] as i64 as u64;
        let w2 = node.sign[2] as i64 as u64;
        let w3 = node.sign[3] as i64 as u64;

        let d0 = (s_i ^ s0) ^ w0;
        let d1 = (s_i ^ s1) ^ w1;
        let d2 = (s_i ^ s2) ^ w2;
        let d3 = (s_i ^ s3) ^ w3;

        let flip = msc_deg4_strict_improve_mask(d0, d1, d2, d3);
        *s_slot = s_i ^ flip;
        changed |= flip;
    }
    changed
}

fn msc_evaluate_cuts_typed<I: MscIndex>(
    even_spins: &[u64],
    odd_spins: &[u64],
    even_nbrs: &[MscNode4<I>],
    chunk_len: usize,
    parallel: bool,
) -> [i64; 64] {
    let add_in_place = |dst: &mut [i64; 64], src: &[i64; 64]| {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d += s;
        }
    };
    let eval_chunk = |(s_chunk, n_chunk): (&[u64], &[MscNode4<I>])| -> [i64; 64] {
        let mut pos_acc = [0u64; 32];
        let mut neg_acc = [0u64; 32];
        for (&s_i, node) in s_chunk.iter().zip(n_chunk.iter()) {
            for k in 0..4 {
                let s_j = odd_spins[node.nbr[k].to_usize()];
                let cut_mask = s_i ^ s_j;
                if node.sign[k] == 0 {
                    bit_slice_add_u64(&mut pos_acc, cut_mask);
                } else {
                    bit_slice_add_u64(&mut neg_acc, cut_mask);
                }
            }
        }
        decode_bit_slice_cuts(&pos_acc, &neg_acc)
    };

    if parallel && even_spins.len() >= 512 {
        even_spins
            .par_chunks(chunk_len)
            .zip(even_nbrs.par_chunks(chunk_len))
            .fold(
                || [0i64; 64],
                |mut acc, pair| {
                    let part = eval_chunk(pair);
                    add_in_place(&mut acc, &part);
                    acc
                },
            )
            .reduce(
                || [0i64; 64],
                |mut a, b| {
                    add_in_place(&mut a, &b);
                    a
                },
            )
    } else {
        let mut total = [0i64; 64];
        for pair in even_spins.chunks(chunk_len).zip(even_nbrs.chunks(chunk_len)) {
            let part = eval_chunk(pair);
            add_in_place(&mut total, &part);
        }
        total
    }
}

#[allow(clippy::too_many_arguments)]
fn msc_update_sublattice<I: MscIndex>(
    spins: &mut [u64],
    nbrs: &[MscNode4<I>],
    opp: &[u64],
    rngs: &mut [(FastXoshiro256Pp, FastXoshiro256Pp)],
    params: &MscAcceptParams,
    chunk_len: usize,
    parallel: bool,
) {
    if parallel {
        spins
            .par_chunks_mut(chunk_len)
            .zip(nbrs.par_chunks(chunk_len))
            .zip(rngs.par_iter_mut())
            .for_each(|((s_ch, n_ch), (ra, rb))| {
                msc_update_chunk(s_ch, n_ch, opp, params, ra, rb);
            });
    } else {
        for ((s_ch, n_ch), (ra, rb)) in spins
            .chunks_mut(chunk_len)
            .zip(nbrs.chunks(chunk_len))
            .zip(rngs.iter_mut())
        {
            msc_update_chunk(s_ch, n_ch, opp, params, ra, rb);
        }
    }
}

fn msc_quench_sublattice<I: MscIndex>(
    spins: &mut [u64],
    nbrs: &[MscNode4<I>],
    opp: &[u64],
    chunk_len: usize,
    parallel: bool,
) -> u64 {
    if parallel {
        spins
            .par_chunks_mut(chunk_len)
            .zip(nbrs.par_chunks(chunk_len))
            .map(|(s_ch, n_ch)| msc_quench_chunk(s_ch, n_ch, opp))
            .reduce(|| 0u64, |a, b| a | b)
    } else {
        let mut c = 0u64;
        for (s_ch, n_ch) in spins.chunks_mut(chunk_len).zip(nbrs.chunks(chunk_len)) {
            c |= msc_quench_chunk(s_ch, n_ch, opp);
        }
        c
    }
}

#[allow(clippy::too_many_arguments)]
fn msc_run_sweeps_typed<I: MscIndex>(
    state: &mut MscBatchState,
    even_nbrs: &[MscNode4<I>],
    odd_nbrs: &[MscNode4<I>],
    params: &MscAcceptParams,
    num_sweeps: usize,
    even_chunk_len: usize,
    odd_chunk_len: usize,
    par_even: bool,
    par_odd: bool,
) {
    for _ in 0..num_sweeps {
        msc_update_sublattice(
            &mut state.even_spins,
            even_nbrs,
            &state.odd_spins,
            &mut state.even_rngs,
            params,
            even_chunk_len,
            par_even,
        );
        msc_update_sublattice(
            &mut state.odd_spins,
            odd_nbrs,
            &state.even_spins,
            &mut state.odd_rngs,
            params,
            odd_chunk_len,
            par_odd,
        );
    }
}

fn msc_quench_typed<I: MscIndex>(
    state: &mut MscBatchState,
    even_nbrs: &[MscNode4<I>],
    odd_nbrs: &[MscNode4<I>],
    even_chunk_len: usize,
    odd_chunk_len: usize,
    par_even: bool,
    par_odd: bool,
) {
    loop {
        let even_changed = msc_quench_sublattice(
            &mut state.even_spins,
            even_nbrs,
            &state.odd_spins,
            even_chunk_len,
            par_even,
        );
        let odd_changed = msc_quench_sublattice(
            &mut state.odd_spins,
            odd_nbrs,
            &state.even_spins,
            odd_chunk_len,
            par_odd,
        );
        if (even_changed | odd_changed) == 0 {
            break;
        }
    }
}

pub struct MscBatchState {
    pub(super) even_spins: Vec<u64>,
    pub(super) odd_spins: Vec<u64>,
    pub(super) even_rngs: Vec<(FastXoshiro256Pp, FastXoshiro256Pp)>,
    pub(super) odd_rngs: Vec<(FastXoshiro256Pp, FastXoshiro256Pp)>,
}

impl MscBatchState {
    pub fn new(graph: &MscBipartiteGraph, batch_seed: u64) -> Self {
        let mk_rng_pair = |tag: u64, chunk: usize| {
            let base = batch_seed
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(((chunk as u64) << 1) ^ tag);
            (
                FastXoshiro256Pp::seed_from_u64(base),
                FastXoshiro256Pp::seed_from_u64(base ^ 0xD1B5_4A32_D192_ED03),
            )
        };
        let even_rngs = (0..MSC_PAR_CHUNKS)
            .map(|c| mk_rng_pair(0x4556_454E_0000_0001, c))
            .collect();
        let odd_rngs = (0..MSC_PAR_CHUNKS)
            .map(|c| mk_rng_pair(0x4F44_4400_0000_0002, c))
            .collect();
        Self {
            even_spins: vec![0u64; graph.even_len],
            odd_spins: vec![0u64; graph.odd_len],
            even_rngs,
            odd_rngs,
        }
    }

    pub fn pack_from_replicas(
        &mut self,
        graph: &MscBipartiteGraph,
        num_words: usize,
        replicas: &[RgcxReplica<()>],
    ) {
        self.pack_from_replicas_par(graph, num_words, replicas, false);
    }

    pub fn pack_from_replicas_par(
        &mut self,
        graph: &MscBipartiteGraph,
        num_words: usize,
        replicas: &[RgcxReplica<()>],
        parallel: bool,
    ) {
        let active = replicas.len().min(64);
        let n = graph.num_nodes;
        assert_eq!(self.even_spins.len(), graph.even_len);
        assert_eq!(self.odd_spins.len(), graph.odd_len);
        if n == 0 || num_words == 0 {
            return;
        }
        let effective_words = n.div_ceil(64);
        assert!(num_words >= effective_words);
        if !parallel || graph.pack_chunks.is_empty() {
            for w in 0..effective_words {
                let mut buf = [0u64; 64];
                for (b, rep) in replicas.iter().take(active).enumerate() {
                    buf[b] = rep.bits()[w];
                }
                transpose64x64(&mut buf);
                let base = w << 6;
                let count = (n - base).min(64);
                for (lane, &word) in buf.iter().take(count).enumerate() {
                    let entry = graph.orig_to_sub[base + lane];
                    let local = (entry & INDEX_MASK_U32) as usize;
                    if (entry & SIGN_BIT_U32) == 0 {
                        self.even_spins[local] = word;
                    } else {
                        self.odd_spins[local] = word;
                    }
                }
            }
            return;
        }

        struct PackTask<'a> {
            chunk: MscPackChunk,
            even_slice: &'a mut [u64],
            odd_slice: &'a mut [u64],
        }

        let mut tasks: Vec<PackTask<'_>> = Vec::with_capacity(graph.pack_chunks.len());
        let mut even_rem = self.even_spins.as_mut_slice();
        let mut odd_rem = self.odd_spins.as_mut_slice();
        for &chunk in &graph.pack_chunks {
            let (even_slice, next_even) = even_rem.split_at_mut(chunk.e_count);
            let (odd_slice, next_odd) = odd_rem.split_at_mut(chunk.o_count);
            even_rem = next_even;
            odd_rem = next_odd;
            tasks.push(PackTask {
                chunk,
                even_slice,
                odd_slice,
            });
        }
        debug_assert!(even_rem.is_empty());
        debug_assert!(odd_rem.is_empty());

        tasks.par_iter_mut().for_each(|task| {
            for w in task.chunk.w_lo..task.chunk.w_hi {
                let mut buf = [0u64; 64];
                for (b, rep) in replicas.iter().take(active).enumerate() {
                    buf[b] = rep.bits()[w];
                }
                transpose64x64(&mut buf);
                let base = w << 6;
                let count = (n - base).min(64);
                for (lane, &word) in buf.iter().take(count).enumerate() {
                    let entry = graph.orig_to_sub[base + lane];
                    let local = (entry & INDEX_MASK_U32) as usize;
                    if (entry & SIGN_BIT_U32) == 0 {
                        task.even_slice[local - task.chunk.e_base] = word;
                    } else {
                        task.odd_slice[local - task.chunk.o_base] = word;
                    }
                }
            }
        });
    }

    pub fn pack_random_lanes(
        &mut self,
        graph: &MscBipartiteGraph,
        seed: u64,
        lane_base: usize,
        active: usize,
        rng_lane_mask: u64,
        last_mask: u64,
    ) {
        let active = active.min(64);
        let n = graph.num_nodes;
        assert_eq!(self.even_spins.len(), graph.even_len);
        assert_eq!(self.odd_spins.len(), graph.odd_len);
        if n == 0 || active == 0 || rng_lane_mask == 0 {
            return;
        }
        let effective_words = n.div_ceil(64);
        let mut active_lanes = [0usize; 64];
        let mut active_rng_mask = 0u64;
        let mut num_rng = 0usize;
        for lane in 0..active {
            if ((rng_lane_mask >> lane) & 1) != 0 {
                active_lanes[num_rng] = lane;
                active_rng_mask |= 1u64 << lane;
                num_rng += 1;
            }
        }
        if num_rng == 0 {
            return;
        }
        let keep_mask = !active_rng_mask;
        let mut rngs: [FastXoshiro256Pp; 64] = std::array::from_fn(|i| {
            let lane = if i < num_rng { active_lanes[i] } else { 0 };
            FastXoshiro256Pp::seed_from_u64(seed.wrapping_add((lane_base + lane) as u64))
        });
        let active_lanes = &active_lanes[..num_rng];
        let rngs = &mut rngs[..num_rng];
        let last_word = effective_words - 1;
        for w in 0..effective_words {
            let mut buf = [0u64; 64];
            if w == last_word {
                for (&lane, rng) in active_lanes.iter().zip(rngs.iter_mut()) {
                    buf[lane] = rng.next_u64() & last_mask;
                }
            } else {
                for (&lane, rng) in active_lanes.iter().zip(rngs.iter_mut()) {
                    buf[lane] = rng.next_u64();
                }
            }
            transpose64x64(&mut buf);
            let base = w << 6;
            let count = (n - base).min(64);
            for (bit_pos, &word) in buf.iter().take(count).enumerate() {
                let entry = graph.orig_to_sub[base + bit_pos];
                let local = (entry & INDEX_MASK_U32) as usize;
                if (entry & SIGN_BIT_U32) == 0 {
                    self.even_spins[local] =
                        (self.even_spins[local] & keep_mask) | (word & active_rng_mask);
                } else {
                    self.odd_spins[local] =
                        (self.odd_spins[local] & keep_mask) | (word & active_rng_mask);
                }
            }
        }
    }

    pub fn pack_single_lane_par(
        &mut self,
        graph: &MscBipartiteGraph,
        lane: usize,
        bits: &[u64],
        parallel: bool,
    ) {
        assert!(lane < 64);
        let n = graph.num_nodes;
        assert_eq!(self.even_spins.len(), graph.even_len);
        assert_eq!(self.odd_spins.len(), graph.odd_len);
        let effective_words = n.div_ceil(64);
        assert!(bits.len() >= effective_words);
        if n == 0 || effective_words == 0 {
            return;
        }
        let inv_mask = !(1u64 << lane);
        if !parallel || graph.pack_chunks.is_empty() {
            for (u, &entry) in graph.orig_to_sub.iter().enumerate() {
                let local = (entry & INDEX_MASK_U32) as usize;
                let bit = (bits[u >> 6] >> (u & 63)) & 1;
                if (entry & SIGN_BIT_U32) == 0 {
                    self.even_spins[local] = (self.even_spins[local] & inv_mask) | (bit << lane);
                } else {
                    self.odd_spins[local] = (self.odd_spins[local] & inv_mask) | (bit << lane);
                }
            }
            return;
        }

        struct LanePackTask<'a> {
            chunk: MscPackChunk,
            even_slice: &'a mut [u64],
            odd_slice: &'a mut [u64],
        }

        let mut tasks = Vec::with_capacity(graph.pack_chunks.len());
        let mut even_rem = self.even_spins.as_mut_slice();
        let mut odd_rem = self.odd_spins.as_mut_slice();
        for &chunk in &graph.pack_chunks {
            let (even_slice, next_even) = even_rem.split_at_mut(chunk.e_count);
            let (odd_slice, next_odd) = odd_rem.split_at_mut(chunk.o_count);
            even_rem = next_even;
            odd_rem = next_odd;
            tasks.push(LanePackTask {
                chunk,
                even_slice,
                odd_slice,
            });
        }
        debug_assert!(even_rem.is_empty());
        debug_assert!(odd_rem.is_empty());

        tasks.par_iter_mut().for_each(|task| {
            let u_lo = task.chunk.w_lo << 6;
            let u_hi = (task.chunk.w_hi << 6).min(n);
            for (off, &entry) in graph.orig_to_sub[u_lo..u_hi].iter().enumerate() {
                let u = u_lo + off;
                let local = (entry & INDEX_MASK_U32) as usize;
                let bit = (bits[u >> 6] >> (u & 63)) & 1;
                if (entry & SIGN_BIT_U32) == 0 {
                    let slot = &mut task.even_slice[local - task.chunk.e_base];
                    *slot = (*slot & inv_mask) | (bit << lane);
                } else {
                    let slot = &mut task.odd_slice[local - task.chunk.o_base];
                    *slot = (*slot & inv_mask) | (bit << lane);
                }
            }
        });
    }

    pub fn unpack_lane_into(
        &self,
        graph: &MscBipartiteGraph,
        lane: usize,
        out_bits: &mut [u64],
        parallel: bool,
    ) {
        assert!(lane < 64);
        let n = graph.num_nodes;
        assert_eq!(self.even_spins.len(), graph.even_len);
        assert_eq!(self.odd_spins.len(), graph.odd_len);
        let effective_words = n.div_ceil(64);
        assert!(out_bits.len() >= effective_words);
        if n == 0 {
            for w in out_bits {
                *w = 0;
            }
            return;
        }
        let last_mask = if n & 63 == 0 {
            u64::MAX
        } else {
            (1u64 << (n & 63)) - 1
        };
        if !parallel || effective_words < MSC_PACK_WORD_CHUNK_MIN * 2 {
            for (w, slot) in out_bits[..effective_words].iter_mut().enumerate() {
                let base = w << 6;
                let count = (n - base).min(64);
                let mut word = 0u64;
                for (bit_pos, &entry) in graph.orig_to_sub[base..base + count].iter().enumerate() {
                    let local = (entry & INDEX_MASK_U32) as usize;
                    let spin = if (entry & SIGN_BIT_U32) == 0 {
                        self.even_spins[local]
                    } else {
                        self.odd_spins[local]
                    };
                    word |= ((spin >> lane) & 1) << bit_pos;
                }
                *slot = word;
            }
        } else {
            let word_chunk = effective_words
                .div_ceil(MSC_PAR_CHUNKS)
                .max(MSC_PACK_WORD_CHUNK_MIN);
            out_bits[..effective_words]
                .par_chunks_mut(word_chunk)
                .enumerate()
                .for_each(|(t, out_chunk)| {
                    let w_lo = t * word_chunk;
                    for (offset, slot) in out_chunk.iter_mut().enumerate() {
                        let w = w_lo + offset;
                        let base = w << 6;
                        let count = (n - base).min(64);
                        let mut word = 0u64;
                        for (bit_pos, &entry) in
                            graph.orig_to_sub[base..base + count].iter().enumerate()
                        {
                            let local = (entry & INDEX_MASK_U32) as usize;
                            let spin = if (entry & SIGN_BIT_U32) == 0 {
                                self.even_spins[local]
                            } else {
                                self.odd_spins[local]
                            };
                            word |= ((spin >> lane) & 1) << bit_pos;
                        }
                        *slot = word;
                    }
                });
        }
        out_bits[effective_words - 1] &= last_mask;
        for w in &mut out_bits[effective_words..] {
            *w = 0;
        }
    }

    pub fn unpack_to_replicas(
        &self,
        graph: &MscBipartiteGraph,
        num_words: usize,
        replicas: &mut [RgcxReplica<()>],
    ) {
        self.unpack_to_replicas_par(graph, num_words, replicas, false);
    }

    pub fn unpack_to_replicas_par(
        &self,
        graph: &MscBipartiteGraph,
        num_words: usize,
        replicas: &mut [RgcxReplica<()>],
        parallel: bool,
    ) {
        let active = replicas.len().min(64);
        let n = graph.num_nodes;
        if active == 0 || n == 0 || num_words == 0 {
            return;
        }
        const WORD_CHUNK: usize = 64;
        let effective_words = n.div_ceil(64);
        assert!(num_words >= effective_words);
        if !parallel || effective_words < WORD_CHUNK * 2 {
            for w in 0..effective_words {
                let mut buf = [0u64; 64];
                let base = w << 6;
                let count = (n - base).min(64);
                for (lane, slot) in buf.iter_mut().take(count).enumerate() {
                    let entry = graph.orig_to_sub[base + lane];
                    let local = (entry & INDEX_MASK_U32) as usize;
                    *slot = if (entry & SIGN_BIT_U32) == 0 {
                        self.even_spins[local]
                    } else {
                        self.odd_spins[local]
                    };
                }
                transpose64x64(&mut buf);
                for (b, rep) in replicas.iter_mut().take(active).enumerate() {
                    rep.bits_mut()[w] = buf[b];
                }
            }
            return;
        }

        struct UnpackTask<'a> {
            w_lo: usize,
            w_hi: usize,
            rep_chunks: [&'a mut [u64]; 64],
        }

        let word_chunk = effective_words.div_ceil(MSC_PAR_CHUNKS).max(WORD_CHUNK);
        let num_tasks = effective_words.div_ceil(word_chunk);
        let mut iters: Vec<std::slice::ChunksMut<'_, u64>> = replicas
            .iter_mut()
            .take(active)
            .map(|rep| rep.bits_mut()[..effective_words].chunks_mut(word_chunk))
            .collect();
        let mut tasks: Vec<UnpackTask<'_>> = Vec::with_capacity(num_tasks);
        for t in 0..num_tasks {
            let w_lo = t * word_chunk;
            let w_hi = (w_lo + word_chunk).min(effective_words);
            let mut rep_chunks: [&mut [u64]; 64] = std::array::from_fn(|_| &mut [][..]);
            for (b, iter) in iters.iter_mut().enumerate() {
                rep_chunks[b] = iter.next().expect("replica bits chunk");
            }
            tasks.push(UnpackTask {
                w_lo,
                w_hi,
                rep_chunks,
            });
        }

        tasks.par_iter_mut().for_each(|task| {
            for (offset, w) in (task.w_lo..task.w_hi).enumerate() {
                let mut buf = [0u64; 64];
                let base = w << 6;
                let count = (n - base).min(64);
                for (lane, slot) in buf.iter_mut().take(count).enumerate() {
                    let entry = graph.orig_to_sub[base + lane];
                    let local = (entry & INDEX_MASK_U32) as usize;
                    *slot = if (entry & SIGN_BIT_U32) == 0 {
                        self.even_spins[local]
                    } else {
                        self.odd_spins[local]
                    };
                }
                transpose64x64(&mut buf);
                for (chunk, &word) in task.rep_chunks.iter_mut().take(active).zip(buf.iter()) {
                    chunk[offset] = word;
                }
            }
        });
    }

    pub fn evaluate_cuts(&self, graph: &MscBipartiteGraph, parallel: bool) -> [i64; 64] {
        let even_len = graph.even_len;
        if even_len == 0 {
            return [0i64; 64];
        }
        assert_eq!(self.even_spins.len(), even_len);
        assert_eq!(self.odd_spins.len(), graph.odd_len);
        let chunk_len = even_len.div_ceil(MSC_PAR_CHUNKS).max(1);
        match &graph.storage {
            MscStorage::Deg4U16 { even_nbrs, .. } => msc_evaluate_cuts_typed(
                &self.even_spins,
                &self.odd_spins,
                even_nbrs,
                chunk_len,
                parallel,
            ),
            MscStorage::Deg4U32 { even_nbrs, .. } => msc_evaluate_cuts_typed(
                &self.even_spins,
                &self.odd_spins,
                even_nbrs,
                chunk_len,
                parallel,
            ),
        }
    }

    pub fn run_sweeps(
        &mut self,
        graph: &MscBipartiteGraph,
        params: &MscAcceptParams,
        num_sweeps: usize,
        parallel_sublattice: bool,
    ) {
        if num_sweeps == 0 {
            return;
        }
        assert_eq!(self.even_spins.len(), graph.even_len);
        assert_eq!(self.odd_spins.len(), graph.odd_len);
        let even_chunk_len = graph.even_len.div_ceil(MSC_PAR_CHUNKS).max(1);
        let odd_chunk_len = graph.odd_len.div_ceil(MSC_PAR_CHUNKS).max(1);
        let par_even = parallel_sublattice && graph.even_len >= 512;
        let par_odd = parallel_sublattice && graph.odd_len >= 512;
        match &graph.storage {
            MscStorage::Deg4U16 {
                even_nbrs,
                odd_nbrs,
            } => msc_run_sweeps_typed(
                self,
                even_nbrs,
                odd_nbrs,
                params,
                num_sweeps,
                even_chunk_len,
                odd_chunk_len,
                par_even,
                par_odd,
            ),
            MscStorage::Deg4U32 {
                even_nbrs,
                odd_nbrs,
            } => msc_run_sweeps_typed(
                self,
                even_nbrs,
                odd_nbrs,
                params,
                num_sweeps,
                even_chunk_len,
                odd_chunk_len,
                par_even,
                par_odd,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_sweeps_schedule(
        &mut self,
        graph: &MscBipartiteGraph,
        t_init: f64,
        t_final: f64,
        start_sweep: usize,
        total_sweeps: usize,
        num_sweeps: usize,
        parallel_sublattice: bool,
    ) {
        for k in 0..num_sweeps {
            let temp = geometric_schedule_temp(t_init, t_final, start_sweep + k, total_sweeps);
            let params = MscAcceptParams::new(temp);
            self.run_sweeps(graph, &params, 1, parallel_sublattice);
        }
    }

    pub fn quench(&mut self, graph: &MscBipartiteGraph, parallel_sublattice: bool) {
        assert_eq!(self.even_spins.len(), graph.even_len);
        assert_eq!(self.odd_spins.len(), graph.odd_len);
        let even_chunk_len = graph.even_len.div_ceil(MSC_PAR_CHUNKS).max(1);
        let odd_chunk_len = graph.odd_len.div_ceil(MSC_PAR_CHUNKS).max(1);
        let par_even = parallel_sublattice && graph.even_len >= 512;
        let par_odd = parallel_sublattice && graph.odd_len >= 512;
        match &graph.storage {
            MscStorage::Deg4U16 {
                even_nbrs,
                odd_nbrs,
            } => msc_quench_typed(
                self,
                even_nbrs,
                odd_nbrs,
                even_chunk_len,
                odd_chunk_len,
                par_even,
                par_odd,
            ),
            MscStorage::Deg4U32 {
                even_nbrs,
                odd_nbrs,
            } => msc_quench_typed(
                self,
                even_nbrs,
                odd_nbrs,
                even_chunk_len,
                odd_chunk_len,
                par_even,
                par_odd,
            ),
        }
    }
}

use crate::graph::{Adjacency, ColorClassRef, Graph, VertexColoring, INDEX_MASK_U32, SIGN_BIT_U32};
use crate::rgcx::RgcxReplica;
use rayon::prelude::*;
use std::collections::VecDeque;

pub const MSC_PAR_CHUNKS: usize = 32;
const MSC_PACK_WORD_CHUNK_MIN: usize = 64;
const MSC_RARE_P_CUTOFF: f64 = 0.02;

#[derive(Debug, Clone)]
pub struct FastXoshiro256Pp {
    s: [u64; 4],
}

impl FastXoshiro256Pp {
    pub fn seed_from_u64(mut x: u64) -> Self {
        let mut next_sm = || {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        Self {
            s: [next_sm(), next_sm(), next_sm(), next_sm()],
        }
    }

    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        let res = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        res
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct MscNode4U16 {
    nbr: [u16; 4],
    sign: [i8; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct MscNode4U32 {
    nbr: [u32; 4],
    sign: [i8; 4],
}

const _: () = assert!(std::mem::size_of::<MscNode4U16>() == 12);
const _: () = assert!(std::mem::size_of::<MscNode4U32>() == 20);

#[derive(Debug, Clone)]
enum MscStorage {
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
struct MscPackChunk {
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
            for u in 0..n {
                let lo = offsets[u] as usize;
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

fn build_msc_storage(
    graph: &Graph,
    orig_to_sub: &[u32],
    even_len: usize,
    odd_len: usize,
) -> Result<MscStorage, String> {
    let n = orig_to_sub.len();
    let non_bip_err =
        "graph is non-bipartite; metropolis-msc requires a bipartite 4-regular +-1 graph";
    if even_len <= (u16::MAX as usize) + 1 && odd_len <= (u16::MAX as usize) + 1 {
        let mut even_nbrs = Vec::with_capacity(even_len);
        let mut odd_nbrs = Vec::with_capacity(odd_len);
        match graph.adj() {
            Adjacency::UnitDeg4(adj4) => {
                for (u, &entries) in adj4.iter().enumerate() {
                    let u_sign = orig_to_sub[u] & SIGN_BIT_U32;
                    let mut nbr = [0u16; 4];
                    let mut sign = [0i8; 4];
                    for k in 0..4 {
                        let v = (entries[k] & INDEX_MASK_U32) as usize;
                        if v >= n {
                            return Err(non_bip_err.to_string());
                        }
                        let sub_v = orig_to_sub[v];
                        if (sub_v & SIGN_BIT_U32) == u_sign {
                            return Err(non_bip_err.to_string());
                        }
                        nbr[k] = (sub_v & INDEX_MASK_U32) as u16;
                        sign[k] = if (entries[k] & SIGN_BIT_U32) != 0 {
                            -1i8
                        } else {
                            0i8
                        };
                    }
                    let node = MscNode4U16 { nbr, sign };
                    if u_sign == 0 {
                        debug_assert_eq!(even_nbrs.len(), (orig_to_sub[u] & INDEX_MASK_U32) as usize);
                        even_nbrs.push(node);
                    } else {
                        debug_assert_eq!(odd_nbrs.len(), (orig_to_sub[u] & INDEX_MASK_U32) as usize);
                        odd_nbrs.push(node);
                    }
                }
            }
            Adjacency::Csr {
                offsets,
                nbr_idx,
                nbr_w,
            } => {
                for u in 0..n {
                    let u_sign = orig_to_sub[u] & SIGN_BIT_U32;
                    let lo = offsets[u] as usize;
                    let mut nbr = [0u16; 4];
                    let mut sign = [0i8; 4];
                    for k in 0..4 {
                        let v = nbr_idx[lo + k] as usize;
                        if v >= n {
                            return Err(non_bip_err.to_string());
                        }
                        let sub_v = orig_to_sub[v];
                        if (sub_v & SIGN_BIT_U32) == u_sign {
                            return Err(non_bip_err.to_string());
                        }
                        nbr[k] = (sub_v & INDEX_MASK_U32) as u16;
                        sign[k] = if nbr_w[lo + k] < 0 { -1i8 } else { 0i8 };
                    }
                    let node = MscNode4U16 { nbr, sign };
                    if u_sign == 0 {
                        debug_assert_eq!(even_nbrs.len(), (orig_to_sub[u] & INDEX_MASK_U32) as usize);
                        even_nbrs.push(node);
                    } else {
                        debug_assert_eq!(odd_nbrs.len(), (orig_to_sub[u] & INDEX_MASK_U32) as usize);
                        odd_nbrs.push(node);
                    }
                }
            }
        }
        Ok(MscStorage::Deg4U16 {
            even_nbrs,
            odd_nbrs,
        })
    } else {
        let mut even_nbrs = Vec::with_capacity(even_len);
        let mut odd_nbrs = Vec::with_capacity(odd_len);
        match graph.adj() {
            Adjacency::UnitDeg4(adj4) => {
                for (u, &entries) in adj4.iter().enumerate() {
                    let u_sign = orig_to_sub[u] & SIGN_BIT_U32;
                    let mut nbr = [0u32; 4];
                    let mut sign = [0i8; 4];
                    for k in 0..4 {
                        let v = (entries[k] & INDEX_MASK_U32) as usize;
                        if v >= n {
                            return Err(non_bip_err.to_string());
                        }
                        let sub_v = orig_to_sub[v];
                        if (sub_v & SIGN_BIT_U32) == u_sign {
                            return Err(non_bip_err.to_string());
                        }
                        nbr[k] = sub_v & INDEX_MASK_U32;
                        sign[k] = if (entries[k] & SIGN_BIT_U32) != 0 {
                            -1i8
                        } else {
                            0i8
                        };
                    }
                    let node = MscNode4U32 { nbr, sign };
                    if u_sign == 0 {
                        debug_assert_eq!(even_nbrs.len(), (orig_to_sub[u] & INDEX_MASK_U32) as usize);
                        even_nbrs.push(node);
                    } else {
                        debug_assert_eq!(odd_nbrs.len(), (orig_to_sub[u] & INDEX_MASK_U32) as usize);
                        odd_nbrs.push(node);
                    }
                }
            }
            Adjacency::Csr {
                offsets,
                nbr_idx,
                nbr_w,
            } => {
                for u in 0..n {
                    let u_sign = orig_to_sub[u] & SIGN_BIT_U32;
                    let lo = offsets[u] as usize;
                    let mut nbr = [0u32; 4];
                    let mut sign = [0i8; 4];
                    for k in 0..4 {
                        let v = nbr_idx[lo + k] as usize;
                        if v >= n {
                            return Err(non_bip_err.to_string());
                        }
                        let sub_v = orig_to_sub[v];
                        if (sub_v & SIGN_BIT_U32) == u_sign {
                            return Err(non_bip_err.to_string());
                        }
                        nbr[k] = sub_v & INDEX_MASK_U32;
                        sign[k] = if nbr_w[lo + k] < 0 { -1i8 } else { 0i8 };
                    }
                    let node = MscNode4U32 { nbr, sign };
                    if u_sign == 0 {
                        debug_assert_eq!(even_nbrs.len(), (orig_to_sub[u] & INDEX_MASK_U32) as usize);
                        even_nbrs.push(node);
                    } else {
                        debug_assert_eq!(odd_nbrs.len(), (orig_to_sub[u] & INDEX_MASK_U32) as usize);
                        odd_nbrs.push(node);
                    }
                }
            }
        }
        Ok(MscStorage::Deg4U32 {
            even_nbrs,
            odd_nbrs,
        })
    }
}

#[derive(Debug, Clone)]
pub struct MscBipartiteGraph {
    graph_id: u64,
    num_nodes: usize,
    even_len: usize,
    odd_len: usize,
    orig_to_sub: Vec<u32>,
    pack_chunks: Vec<MscPackChunk>,
    storage: MscStorage,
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

    #[inline]
    pub fn even_len(&self) -> usize {
        self.even_len
    }

    #[inline]
    pub fn odd_len(&self) -> usize {
        self.odd_len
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
pub fn geometric_schedule_temp(
    t_init: f64,
    t_final: f64,
    sweep_idx: usize,
    total_sweeps: usize,
) -> f64 {
    if total_sweeps <= 1 {
        return t_final;
    }
    let denom = (total_sweeps - 1) as f64;
    let frac = (sweep_idx.min(total_sweeps - 1) as f64) / denom;
    t_init * (t_final / t_init).powf(frac)
}

#[inline(always)]
fn msc_deg4_accept_masks(d0: u64, d1: u64, d2: u64, d3: u64) -> (u64, u64, u64) {
    let s01 = d0 ^ d1;
    let c01 = d0 & d1;
    let s23 = d2 ^ d3;
    let c23 = d2 & d3;
    let is_neg4 = c01 & c23;
    let is_neg2 = (c01 & s23) | (c23 & s01);
    let always_acc = !(is_neg2 | is_neg4);
    (always_acc, is_neg2, is_neg4)
}

#[inline(always)]
fn msc_deg4_strict_improve_mask(d0: u64, d1: u64, d2: u64, d3: u64) -> u64 {
    let s01 = d0 ^ d1;
    let c01 = d0 & d1;
    let s23 = d2 ^ d3;
    let c23 = d2 & d3;
    !(c01 | c23 | (s01 & s23))
}

#[derive(Debug, Clone, Copy)]
struct MscBernoulliParam {
    thresh: u64,
    leading_zeros: u32,
    trailing_zeros: u32,
    use_rare: bool,
    any_thresh: u64,
    k1_thresh: u64,
    cdf: [u64; 64],
}

impl MscBernoulliParam {
    fn from_prob(p: f64) -> Self {
        if !(p.is_finite() && p > 0.0) {
            return Self {
                thresh: 0,
                leading_zeros: 64,
                trailing_zeros: 64,
                use_rare: false,
                any_thresh: 0,
                k1_thresh: 0,
                cdf: [0u64; 64],
            };
        }
        let scale = (u64::MAX as f64) + 1.0;
        let thresh = if p >= 1.0 {
            u64::MAX
        } else {
            (p * scale) as u64
        };
        if thresh == 0 {
            return Self {
                thresh: 0,
                leading_zeros: 64,
                trailing_zeros: 64,
                use_rare: false,
                any_thresh: 0,
                k1_thresh: 0,
                cdf: [0u64; 64],
            };
        }

        let mut cdf = [0u64; 64];
        let mut use_rare = false;
        let mut any_thresh = 0u64;
        let mut k1_thresh = 0u64;

        if p < MSC_RARE_P_CUTOFF {
            let prob_0 = (64.0 * (-p).ln_1p()).exp();
            let ratio = p / (1.0 - p);
            let mut pk = prob_0;
            let mut cum = 0.0_f64;
            for (idx, slot) in cdf.iter_mut().enumerate() {
                let k = (idx + 1) as f64;
                pk *= ((65.0 - k) / k) * ratio;
                cum += pk;
                let scaled = cum * scale;
                *slot = if scaled >= (u64::MAX as f64) {
                    u64::MAX
                } else {
                    scaled as u64
                };
            }
            any_thresh = cdf[63];
            k1_thresh = cdf[0];
            use_rare = any_thresh > 0;
        }

        Self {
            thresh,
            leading_zeros: thresh.leading_zeros(),
            trailing_zeros: thresh.trailing_zeros(),
            use_rare,
            any_thresh,
            k1_thresh,
            cdf,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MscAcceptParams {
    p2: MscBernoulliParam,
    p4: MscBernoulliParam,
}

impl MscAcceptParams {
    pub fn new(temp: f64) -> Self {
        let reject_cutoff = if temp > 0.0 { -20.0 * temp } else { 0.0 };
        let calc = |abs_delta_e: f64| -> MscBernoulliParam {
            let neg_delta_e = -abs_delta_e;
            if temp <= 0.0 || neg_delta_e < reject_cutoff {
                MscBernoulliParam::from_prob(0.0)
            } else {
                MscBernoulliParam::from_prob((neg_delta_e / temp).exp())
            }
        };
        Self {
            p2: calc(4.0),
            p4: calc(8.0),
        }
    }
}

#[inline(always)]
fn sample_bernoulli64(
    rng_a: &mut FastXoshiro256Pp,
    rng_b: &mut FastXoshiro256Pp,
    mask: u64,
    param: &MscBernoulliParam,
) -> u64 {
    if mask == 0 || param.thresh == 0 {
        return 0;
    }
    if param.use_rare {
        let u = rng_a.next_u64();
        if u >= param.any_thresh {
            return 0;
        }
        if u < param.k1_thresh {
            return mask & (1u64 << (rng_b.next_u64() & 63));
        }
        let mut k = 2u32;
        while (k as usize) < 64 && u >= param.cdf[(k as usize) - 1] {
            k += 1;
        }
        if k == 64 {
            return mask;
        }
        let mut out = 0u64;
        loop {
            let mut r = rng_b.next_u64();
            for _ in 0..10 {
                out |= 1u64 << (r & 63);
                r >>= 6;
                if out.count_ones() == k {
                    return mask & out;
                }
            }
        }
    }

    let mut undecided = mask;
    let mut rem_lz = param.leading_zeros;
    while rem_lz >= 2 {
        let r0 = rng_a.next_u64();
        let r1 = rng_b.next_u64();
        undecided &= r0 & r1;
        if undecided == 0 {
            return 0;
        }
        rem_lz -= 2;
    }
    if rem_lz == 1 {
        undecided &= rng_a.next_u64();
        if undecided == 0 {
            return 0;
        }
    }
    let mut accepted = 0u64;
    let mut bit = 63 - param.leading_zeros;
    loop {
        let r = rng_a.next_u64();
        if ((param.thresh >> bit) & 1) != 0 {
            accepted |= undecided & !r;
            undecided &= r;
        } else {
            undecided &= !r;
        }
        if undecided == 0 || bit == param.trailing_zeros {
            break;
        }
        bit -= 1;
    }
    accepted
}

#[inline]
pub fn transpose64x64(a: &mut [u64; 64]) {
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
fn msc_update_chunk_u16(
    spin_chunk: &mut [u64],
    nbr_chunk: &[MscNode4U16],
    opp_spins: &[u64],
    params: &MscAcceptParams,
    rng_a: &mut FastXoshiro256Pp,
    rng_b: &mut FastXoshiro256Pp,
) {
    assert_eq!(spin_chunk.len(), nbr_chunk.len());
    debug_assert!(nbr_chunk
        .iter()
        .all(|nd| nd.nbr.iter().all(|&j| (j as usize) < opp_spins.len())));
    let p2_active = params.p2.thresh != 0;
    let p4_active = params.p4.thresh != 0;

    for (s_slot, node) in spin_chunk.iter_mut().zip(nbr_chunk.iter()) {
        let s_i = *s_slot;
        let (s0, s1, s2, s3) = unsafe {
            (
                *opp_spins.get_unchecked(node.nbr[0] as usize),
                *opp_spins.get_unchecked(node.nbr[1] as usize),
                *opp_spins.get_unchecked(node.nbr[2] as usize),
                *opp_spins.get_unchecked(node.nbr[3] as usize),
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
fn msc_update_chunk_u32(
    spin_chunk: &mut [u64],
    nbr_chunk: &[MscNode4U32],
    opp_spins: &[u64],
    params: &MscAcceptParams,
    rng_a: &mut FastXoshiro256Pp,
    rng_b: &mut FastXoshiro256Pp,
) {
    assert_eq!(spin_chunk.len(), nbr_chunk.len());
    debug_assert!(nbr_chunk
        .iter()
        .all(|nd| nd.nbr.iter().all(|&j| (j as usize) < opp_spins.len())));
    let p2_active = params.p2.thresh != 0;
    let p4_active = params.p4.thresh != 0;

    for (s_slot, node) in spin_chunk.iter_mut().zip(nbr_chunk.iter()) {
        let s_i = *s_slot;
        let (s0, s1, s2, s3) = unsafe {
            (
                *opp_spins.get_unchecked(node.nbr[0] as usize),
                *opp_spins.get_unchecked(node.nbr[1] as usize),
                *opp_spins.get_unchecked(node.nbr[2] as usize),
                *opp_spins.get_unchecked(node.nbr[3] as usize),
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
fn msc_quench_chunk_u16(
    spin_chunk: &mut [u64],
    nbr_chunk: &[MscNode4U16],
    opp_spins: &[u64],
) -> u64 {
    assert_eq!(spin_chunk.len(), nbr_chunk.len());
    debug_assert!(nbr_chunk
        .iter()
        .all(|nd| nd.nbr.iter().all(|&j| (j as usize) < opp_spins.len())));
    let mut changed = 0u64;
    for (s_slot, node) in spin_chunk.iter_mut().zip(nbr_chunk.iter()) {
        let s_i = *s_slot;
        let (s0, s1, s2, s3) = unsafe {
            (
                *opp_spins.get_unchecked(node.nbr[0] as usize),
                *opp_spins.get_unchecked(node.nbr[1] as usize),
                *opp_spins.get_unchecked(node.nbr[2] as usize),
                *opp_spins.get_unchecked(node.nbr[3] as usize),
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

#[inline]
fn msc_quench_chunk_u32(
    spin_chunk: &mut [u64],
    nbr_chunk: &[MscNode4U32],
    opp_spins: &[u64],
) -> u64 {
    assert_eq!(spin_chunk.len(), nbr_chunk.len());
    debug_assert!(nbr_chunk
        .iter()
        .all(|nd| nd.nbr.iter().all(|&j| (j as usize) < opp_spins.len())));
    let mut changed = 0u64;
    for (s_slot, node) in spin_chunk.iter_mut().zip(nbr_chunk.iter()) {
        let s_i = *s_slot;
        let (s0, s1, s2, s3) = unsafe {
            (
                *opp_spins.get_unchecked(node.nbr[0] as usize),
                *opp_spins.get_unchecked(node.nbr[1] as usize),
                *opp_spins.get_unchecked(node.nbr[2] as usize),
                *opp_spins.get_unchecked(node.nbr[3] as usize),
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

pub struct MscBatchState {
    even_spins: Vec<u64>,
    odd_spins: Vec<u64>,
    even_rngs: Vec<(FastXoshiro256Pp, FastXoshiro256Pp)>,
    odd_rngs: Vec<(FastXoshiro256Pp, FastXoshiro256Pp)>,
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
        let odd_spins = &self.odd_spins;
        let add_in_place = |dst: &mut [i64; 64], src: &[i64; 64]| {
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d += s;
            }
        };

        match &graph.storage {
            MscStorage::Deg4U16 { even_nbrs, .. } => {
                let eval_chunk = |(s_chunk, n_chunk): (&[u64], &[MscNode4U16])| -> [i64; 64] {
                    let mut pos_acc = [0u64; 32];
                    let mut neg_acc = [0u64; 32];
                    for (&s_i, node) in s_chunk.iter().zip(n_chunk.iter()) {
                        for k in 0..4 {
                            let s_j = odd_spins[node.nbr[k] as usize];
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

                if parallel && even_len >= 512 {
                    self.even_spins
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
                    for pair in self
                        .even_spins
                        .chunks(chunk_len)
                        .zip(even_nbrs.chunks(chunk_len))
                    {
                        let part = eval_chunk(pair);
                        add_in_place(&mut total, &part);
                    }
                    total
                }
            }
            MscStorage::Deg4U32 { even_nbrs, .. } => {
                let eval_chunk = |(s_chunk, n_chunk): (&[u64], &[MscNode4U32])| -> [i64; 64] {
                    let mut pos_acc = [0u64; 32];
                    let mut neg_acc = [0u64; 32];
                    for (&s_i, node) in s_chunk.iter().zip(n_chunk.iter()) {
                        for k in 0..4 {
                            let s_j = odd_spins[node.nbr[k] as usize];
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

                if parallel && even_len >= 512 {
                    self.even_spins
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
                    for pair in self
                        .even_spins
                        .chunks(chunk_len)
                        .zip(even_nbrs.chunks(chunk_len))
                    {
                        let part = eval_chunk(pair);
                        add_in_place(&mut total, &part);
                    }
                    total
                }
            }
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
            } => {
                for _ in 0..num_sweeps {
                    {
                        let opp = &self.odd_spins;
                        if par_even {
                            self.even_spins
                                .par_chunks_mut(even_chunk_len)
                                .zip(even_nbrs.par_chunks(even_chunk_len))
                                .zip(self.even_rngs.par_iter_mut())
                                .for_each(|((s_ch, n_ch), (ra, rb))| {
                                    msc_update_chunk_u16(s_ch, n_ch, opp, params, ra, rb);
                                });
                        } else {
                            for ((s_ch, n_ch), (ra, rb)) in self
                                .even_spins
                                .chunks_mut(even_chunk_len)
                                .zip(even_nbrs.chunks(even_chunk_len))
                                .zip(self.even_rngs.iter_mut())
                            {
                                msc_update_chunk_u16(s_ch, n_ch, opp, params, ra, rb);
                            }
                        }
                    }
                    {
                        let opp = &self.even_spins;
                        if par_odd {
                            self.odd_spins
                                .par_chunks_mut(odd_chunk_len)
                                .zip(odd_nbrs.par_chunks(odd_chunk_len))
                                .zip(self.odd_rngs.par_iter_mut())
                                .for_each(|((s_ch, n_ch), (ra, rb))| {
                                    msc_update_chunk_u16(s_ch, n_ch, opp, params, ra, rb);
                                });
                        } else {
                            for ((s_ch, n_ch), (ra, rb)) in self
                                .odd_spins
                                .chunks_mut(odd_chunk_len)
                                .zip(odd_nbrs.chunks(odd_chunk_len))
                                .zip(self.odd_rngs.iter_mut())
                            {
                                msc_update_chunk_u16(s_ch, n_ch, opp, params, ra, rb);
                            }
                        }
                    }
                }
            }
            MscStorage::Deg4U32 {
                even_nbrs,
                odd_nbrs,
            } => {
                for _ in 0..num_sweeps {
                    {
                        let opp = &self.odd_spins;
                        if par_even {
                            self.even_spins
                                .par_chunks_mut(even_chunk_len)
                                .zip(even_nbrs.par_chunks(even_chunk_len))
                                .zip(self.even_rngs.par_iter_mut())
                                .for_each(|((s_ch, n_ch), (ra, rb))| {
                                    msc_update_chunk_u32(s_ch, n_ch, opp, params, ra, rb);
                                });
                        } else {
                            for ((s_ch, n_ch), (ra, rb)) in self
                                .even_spins
                                .chunks_mut(even_chunk_len)
                                .zip(even_nbrs.chunks(even_chunk_len))
                                .zip(self.even_rngs.iter_mut())
                            {
                                msc_update_chunk_u32(s_ch, n_ch, opp, params, ra, rb);
                            }
                        }
                    }
                    {
                        let opp = &self.even_spins;
                        if par_odd {
                            self.odd_spins
                                .par_chunks_mut(odd_chunk_len)
                                .zip(odd_nbrs.par_chunks(odd_chunk_len))
                                .zip(self.odd_rngs.par_iter_mut())
                                .for_each(|((s_ch, n_ch), (ra, rb))| {
                                    msc_update_chunk_u32(s_ch, n_ch, opp, params, ra, rb);
                                });
                        } else {
                            for ((s_ch, n_ch), (ra, rb)) in self
                                .odd_spins
                                .chunks_mut(odd_chunk_len)
                                .zip(odd_nbrs.chunks(odd_chunk_len))
                                .zip(self.odd_rngs.iter_mut())
                            {
                                msc_update_chunk_u32(s_ch, n_ch, opp, params, ra, rb);
                            }
                        }
                    }
                }
            }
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
            } => loop {
                let even_changed = {
                    let opp = &self.odd_spins;
                    if par_even {
                        self.even_spins
                            .par_chunks_mut(even_chunk_len)
                            .zip(even_nbrs.par_chunks(even_chunk_len))
                            .map(|(s_ch, n_ch)| msc_quench_chunk_u16(s_ch, n_ch, opp))
                            .reduce(|| 0u64, |a, b| a | b)
                    } else {
                        let mut c = 0u64;
                        for (s_ch, n_ch) in self
                            .even_spins
                            .chunks_mut(even_chunk_len)
                            .zip(even_nbrs.chunks(even_chunk_len))
                        {
                            c |= msc_quench_chunk_u16(s_ch, n_ch, opp);
                        }
                        c
                    }
                };
                let odd_changed = {
                    let opp = &self.even_spins;
                    if par_odd {
                        self.odd_spins
                            .par_chunks_mut(odd_chunk_len)
                            .zip(odd_nbrs.par_chunks(odd_chunk_len))
                            .map(|(s_ch, n_ch)| msc_quench_chunk_u16(s_ch, n_ch, opp))
                            .reduce(|| 0u64, |a, b| a | b)
                    } else {
                        let mut c = 0u64;
                        for (s_ch, n_ch) in self
                            .odd_spins
                            .chunks_mut(odd_chunk_len)
                            .zip(odd_nbrs.chunks(odd_chunk_len))
                        {
                            c |= msc_quench_chunk_u16(s_ch, n_ch, opp);
                        }
                        c
                    }
                };
                if (even_changed | odd_changed) == 0 {
                    break;
                }
            },
            MscStorage::Deg4U32 {
                even_nbrs,
                odd_nbrs,
            } => loop {
                let even_changed = {
                    let opp = &self.odd_spins;
                    if par_even {
                        self.even_spins
                            .par_chunks_mut(even_chunk_len)
                            .zip(even_nbrs.par_chunks(even_chunk_len))
                            .map(|(s_ch, n_ch)| msc_quench_chunk_u32(s_ch, n_ch, opp))
                            .reduce(|| 0u64, |a, b| a | b)
                    } else {
                        let mut c = 0u64;
                        for (s_ch, n_ch) in self
                            .even_spins
                            .chunks_mut(even_chunk_len)
                            .zip(even_nbrs.chunks(even_chunk_len))
                        {
                            c |= msc_quench_chunk_u32(s_ch, n_ch, opp);
                        }
                        c
                    }
                };
                let odd_changed = {
                    let opp = &self.even_spins;
                    if par_odd {
                        self.odd_spins
                            .par_chunks_mut(odd_chunk_len)
                            .zip(odd_nbrs.par_chunks(odd_chunk_len))
                            .map(|(s_ch, n_ch)| msc_quench_chunk_u32(s_ch, n_ch, opp))
                            .reduce(|| 0u64, |a, b| a | b)
                    } else {
                        let mut c = 0u64;
                        for (s_ch, n_ch) in self
                            .odd_spins
                            .chunks_mut(odd_chunk_len)
                            .zip(odd_nbrs.chunks(odd_chunk_len))
                        {
                            c |= msc_quench_chunk_u32(s_ch, n_ch, opp);
                        }
                        c
                    }
                };
                if (even_changed | odd_changed) == 0 {
                    break;
                }
            },
        }
    }
}

#[derive(Debug, Clone)]
enum GeneralMetropolisStorage {
    Owned {
        colors: Vec<Vec<u32>>,
        offsets: Vec<u32>,
        nbr_idx: Vec<u32>,
        nbr_w: Vec<i32>,
        fields: Vec<i32>,
    },
    Borrowed,
}

#[derive(Debug, Clone)]
pub struct GeneralMetropolisGraph {
    graph_id: u64,
    num_nodes: usize,
    storage: GeneralMetropolisStorage,
}

#[derive(Clone, Copy)]
enum ColorSource<'a> {
    Owned(&'a [Vec<u32>]),
    Coloring(&'a VertexColoring),
}

impl<'a> ColorSource<'a> {
    #[inline(always)]
    fn num_colors(self) -> usize {
        match self {
            Self::Owned(classes) => classes.len(),
            Self::Coloring(coloring) => coloring.num_colors(),
        }
    }

    #[inline(always)]
    fn color_class(self, c: usize) -> ColorClassRef<'a> {
        match self {
            Self::Owned(classes) => ColorClassRef::Slice(&classes[c]),
            Self::Coloring(coloring) => coloring.color_class(c),
        }
    }

    #[inline(always)]
    fn assert_ranges_in_bounds(self, n: usize) {
        if let Self::Coloring(coloring) = self {
            for c in 0..coloring.num_colors() {
                if let ColorClassRef::Range { start, len } = coloring.color_class(c) {
                    assert!(u64::from(start) + u64::from(len) <= n as u64);
                }
            }
        }
    }
}

macro_rules! for_color_source_idx {
    ($cls:expr, $i:ident, $body:block) => {
        match $cls {
            ColorClassRef::Range { start, len } => {
                let s = start as usize;
                let e = s + len as usize;
                for $i in s..e $body
            }
            ColorClassRef::Slice(verts) => {
                for &u_u32 in verts {
                    let $i = u_u32 as usize;
                    $body
                }
            }
        }
    };
}

impl GeneralMetropolisGraph {
    pub fn from_graph(graph: &Graph, coloring: &VertexColoring) -> Self {
        let n = graph.num_nodes();
        assert_eq!(coloring.graph_id(), graph.graph_id());
        assert_eq!(coloring.num_nodes(), n);
        let (offsets, nbr_idx, nbr_w) = match graph.adj() {
            Adjacency::UnitDeg4(adj4) => {
                let mut offsets = Vec::with_capacity(n + 1);
                let mut nbr_idx = Vec::with_capacity(4 * n);
                let mut nbr_w = Vec::with_capacity(4 * n);
                offsets.push(0u32);
                for row in adj4 {
                    for &entry in row {
                        nbr_idx.push(entry & INDEX_MASK_U32);
                        nbr_w.push(if (entry & SIGN_BIT_U32) != 0 { -1 } else { 1 });
                    }
                    offsets.push(nbr_idx.len() as u32);
                }
                (offsets, nbr_idx, nbr_w)
            }
            Adjacency::Csr {
                offsets,
                nbr_idx,
                nbr_w,
            } => (offsets.clone(), nbr_idx.clone(), nbr_w.clone()),
        };
        let fields = graph.fields().to_vec();
        assert_eq!(offsets.len(), n + 1);
        assert_eq!(nbr_idx.len(), nbr_w.len());
        assert_eq!(offsets[n] as usize, nbr_idx.len());
        assert!(offsets.windows(2).all(|w| w[0] <= w[1]));
        assert!(nbr_idx.iter().all(|&v| (v as usize) < n));
        assert!(fields.is_empty() || fields.len() == n);
        Self {
            graph_id: graph.graph_id(),
            num_nodes: n,
            storage: GeneralMetropolisStorage::Owned {
                colors: coloring.colors_to_vec(),
                offsets,
                nbr_idx,
                nbr_w,
                fields,
            },
        }
    }

    pub fn from_graph_ref(graph: &Graph, coloring: &VertexColoring) -> Self {
        let n = graph.num_nodes();
        assert_eq!(coloring.graph_id(), graph.graph_id());
        assert_eq!(coloring.num_nodes(), n);
        match graph.adj() {
            Adjacency::UnitDeg4(adj4) => {
                assert_eq!(adj4.len(), n);
                for row in adj4 {
                    for &entry in row {
                        assert!(((entry & INDEX_MASK_U32) as usize) < n);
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
                assert_eq!(offsets[n] as usize, nbr_idx.len());
                assert!(offsets.windows(2).all(|w| w[0] <= w[1]));
                assert!(nbr_idx.iter().all(|&v| (v as usize) < n));
            }
        }
        assert!(graph.fields().is_empty() || graph.fields().len() == n);
        Self {
            graph_id: graph.graph_id(),
            num_nodes: n,
            storage: GeneralMetropolisStorage::Borrowed,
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
    pub fn is_borrowed(&self) -> bool {
        matches!(self.storage, GeneralMetropolisStorage::Borrowed)
    }

    pub fn heap_bytes(&self) -> usize {
        match &self.storage {
            GeneralMetropolisStorage::Owned {
                colors,
                offsets,
                nbr_idx,
                nbr_w,
                fields,
            } => {
                colors.iter().map(|v| v.len() * 4).sum::<usize>()
                    + offsets.len() * 4
                    + nbr_idx.len() * 4
                    + nbr_w.len() * 4
                    + fields.len() * 4
            }
            GeneralMetropolisStorage::Borrowed => 0,
        }
    }

    fn init_local_fields_csr(
        n: usize,
        offsets: &[u32],
        nbr_idx: &[u32],
        nbr_w: &[i32],
        fields: &[i32],
        bits: &[u64],
        h_eff: &mut Vec<i64>,
    ) {
        assert!(bits.len() >= n.div_ceil(64));
        assert_eq!(offsets.len(), n + 1);
        assert_eq!(nbr_idx.len(), nbr_w.len());
        assert_eq!(offsets[n] as usize, nbr_idx.len());
        assert!(fields.is_empty() || fields.len() == n);
        h_eff.resize(n, 0);
        if n == 0 {
            return;
        }
        let has_fields = !fields.is_empty();
        unsafe {
            for i in 0..n {
                let mut acc = if has_fields {
                    i64::from(*fields.get_unchecked(i))
                } else {
                    0i64
                };
                let lo = *offsets.get_unchecked(i) as usize;
                let hi = *offsets.get_unchecked(i + 1) as usize;
                for e in lo..hi {
                    let j = *nbr_idx.get_unchecked(e) as usize;
                    let sj = (*bits.get_unchecked(j >> 6) >> (j & 63)) & 1;
                    let w = i64::from(*nbr_w.get_unchecked(e));
                    acc += if sj != 0 { w } else { -w };
                }
                *h_eff.get_unchecked_mut(i) = acc;
            }
        }
    }

    fn init_local_fields_deg4(n: usize, adj4: &[[u32; 4]], bits: &[u64], h_eff: &mut Vec<i64>) {
        assert_eq!(adj4.len(), n);
        assert!(bits.len() >= n.div_ceil(64));
        h_eff.resize(n, 0);
        if n == 0 {
            return;
        }
        unsafe {
            for i in 0..n {
                let mut acc = 0i64;
                for &entry in adj4.get_unchecked(i) {
                    let j = (entry & INDEX_MASK_U32) as usize;
                    let sj = (*bits.get_unchecked(j >> 6) >> (j & 63)) & 1;
                    let w = if (entry & SIGN_BIT_U32) != 0 {
                        -1i64
                    } else {
                        1i64
                    };
                    acc += if sj != 0 { w } else { -w };
                }
                *h_eff.get_unchecked_mut(i) = acc;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_sweeps_csr(
        n: usize,
        colors: ColorSource<'_>,
        offsets: &[u32],
        nbr_idx: &[u32],
        nbr_w: &[i32],
        fields: &[i32],
        bits: &mut [u64],
        h_eff: &mut [i64],
        rng: &mut FastXoshiro256Pp,
        temp: f64,
        num_sweeps: usize,
    ) -> i64 {
        if num_sweeps == 0 || n == 0 {
            return 0;
        }
        assert_eq!(h_eff.len(), n);
        assert!(bits.len() >= n.div_ceil(64));
        assert_eq!(offsets.len(), n + 1);
        assert_eq!(nbr_idx.len(), nbr_w.len());
        assert_eq!(offsets[n] as usize, nbr_idx.len());
        assert!(fields.is_empty() || fields.len() == n);
        let has_fields = !fields.is_empty();
        let reject_cutoff = if temp > 0.0 { -20.0 * temp } else { 0.0 };
        let inv_temp = if temp > 0.0 { 1.0 / temp } else { 0.0 };
        const U53_SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        let mut delta_cut = 0i64;
        colors.assert_ranges_in_bounds(n);

        unsafe {
            for _ in 0..num_sweeps {
                for c in 0..colors.num_colors() {
                    for_color_source_idx!(colors.color_class(c), i, {
                        let word_idx = i >> 6;
                        let bit_shift = i & 63;
                        let si = (*bits.get_unchecked(word_idx) >> bit_shift) & 1;
                        let h_i = *h_eff.get_unchecked(i);
                        let signed_h = if si != 0 { h_i } else { -h_i };
                        let neg_delta_e = signed_h << 1;
                        let accept = if neg_delta_e >= 0 {
                            true
                        } else if temp > 0.0 && (neg_delta_e as f64) >= reject_cutoff {
                            let p = ((neg_delta_e as f64) * inv_temp).exp();
                            let u_f64 = ((rng.next_u64() >> 11) as f64) * U53_SCALE;
                            u_f64 < p
                        } else {
                            false
                        };
                        if accept {
                            *bits.get_unchecked_mut(word_idx) ^= 1u64 << bit_shift;
                            delta_cut += if has_fields { neg_delta_e } else { signed_h };
                            let lo = *offsets.get_unchecked(i) as usize;
                            let hi = *offsets.get_unchecked(i + 1) as usize;
                            if si != 0 {
                                for e in lo..hi {
                                    let j = *nbr_idx.get_unchecked(e) as usize;
                                    let w2 = i64::from(*nbr_w.get_unchecked(e)) << 1;
                                    *h_eff.get_unchecked_mut(j) -= w2;
                                }
                            } else {
                                for e in lo..hi {
                                    let j = *nbr_idx.get_unchecked(e) as usize;
                                    let w2 = i64::from(*nbr_w.get_unchecked(e)) << 1;
                                    *h_eff.get_unchecked_mut(j) += w2;
                                }
                            }
                        }
                    });
                }
            }
        }
        delta_cut
    }

    #[allow(clippy::too_many_arguments)]
    fn run_sweeps_deg4(
        n: usize,
        colors: ColorSource<'_>,
        adj4: &[[u32; 4]],
        bits: &mut [u64],
        h_eff: &mut [i64],
        rng: &mut FastXoshiro256Pp,
        temp: f64,
        num_sweeps: usize,
    ) -> i64 {
        if num_sweeps == 0 || n == 0 {
            return 0;
        }
        assert_eq!(adj4.len(), n);
        assert_eq!(h_eff.len(), n);
        assert!(bits.len() >= n.div_ceil(64));
        let reject_cutoff = if temp > 0.0 { -20.0 * temp } else { 0.0 };
        let inv_temp = if temp > 0.0 { 1.0 / temp } else { 0.0 };
        const U53_SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        let mut delta_cut = 0i64;
        colors.assert_ranges_in_bounds(n);

        unsafe {
            for _ in 0..num_sweeps {
                for c in 0..colors.num_colors() {
                    for_color_source_idx!(colors.color_class(c), i, {
                        let word_idx = i >> 6;
                        let bit_shift = i & 63;
                        let si = (*bits.get_unchecked(word_idx) >> bit_shift) & 1;
                        let h_i = *h_eff.get_unchecked(i);
                        let signed_h = if si != 0 { h_i } else { -h_i };
                        let neg_delta_e = signed_h << 1;
                        let accept = if neg_delta_e >= 0 {
                            true
                        } else if temp > 0.0 && (neg_delta_e as f64) >= reject_cutoff {
                            let p = ((neg_delta_e as f64) * inv_temp).exp();
                            let u_f64 = ((rng.next_u64() >> 11) as f64) * U53_SCALE;
                            u_f64 < p
                        } else {
                            false
                        };
                        if accept {
                            *bits.get_unchecked_mut(word_idx) ^= 1u64 << bit_shift;
                            delta_cut += signed_h;
                            let row = adj4.get_unchecked(i);
                            if si != 0 {
                                for &entry in row {
                                    let j = (entry & INDEX_MASK_U32) as usize;
                                    let w2 = if (entry & SIGN_BIT_U32) != 0 {
                                        -2i64
                                    } else {
                                        2i64
                                    };
                                    *h_eff.get_unchecked_mut(j) -= w2;
                                }
                            } else {
                                for &entry in row {
                                    let j = (entry & INDEX_MASK_U32) as usize;
                                    let w2 = if (entry & SIGN_BIT_U32) != 0 {
                                        -2i64
                                    } else {
                                        2i64
                                    };
                                    *h_eff.get_unchecked_mut(j) += w2;
                                }
                            }
                        }
                    });
                }
            }
        }
        delta_cut
    }

    #[allow(clippy::too_many_arguments)]
    fn quench_csr(
        n: usize,
        colors: ColorSource<'_>,
        offsets: &[u32],
        nbr_idx: &[u32],
        nbr_w: &[i32],
        fields: &[i32],
        bits: &mut [u64],
        h_eff: &mut [i64],
    ) -> i64 {
        if n == 0 {
            return 0;
        }
        assert_eq!(h_eff.len(), n);
        assert!(bits.len() >= n.div_ceil(64));
        assert_eq!(offsets.len(), n + 1);
        assert_eq!(nbr_idx.len(), nbr_w.len());
        assert_eq!(offsets[n] as usize, nbr_idx.len());
        assert!(fields.is_empty() || fields.len() == n);
        let has_fields = !fields.is_empty();
        let mut delta_cut = 0i64;
        colors.assert_ranges_in_bounds(n);
        unsafe {
            loop {
                let mut flipped_any = false;
                for c in 0..colors.num_colors() {
                    for_color_source_idx!(colors.color_class(c), i, {
                        let word_idx = i >> 6;
                        let bit_shift = i & 63;
                        let si = (*bits.get_unchecked(word_idx) >> bit_shift) & 1;
                        let h_i = *h_eff.get_unchecked(i);
                        let signed_h = if si != 0 { h_i } else { -h_i };
                        let neg_delta_e = signed_h << 1;
                        if neg_delta_e > 0 {
                            *bits.get_unchecked_mut(word_idx) ^= 1u64 << bit_shift;
                            delta_cut += if has_fields { neg_delta_e } else { signed_h };
                            let lo = *offsets.get_unchecked(i) as usize;
                            let hi = *offsets.get_unchecked(i + 1) as usize;
                            if si != 0 {
                                for e in lo..hi {
                                    let j = *nbr_idx.get_unchecked(e) as usize;
                                    let w2 = i64::from(*nbr_w.get_unchecked(e)) << 1;
                                    *h_eff.get_unchecked_mut(j) -= w2;
                                }
                            } else {
                                for e in lo..hi {
                                    let j = *nbr_idx.get_unchecked(e) as usize;
                                    let w2 = i64::from(*nbr_w.get_unchecked(e)) << 1;
                                    *h_eff.get_unchecked_mut(j) += w2;
                                }
                            }
                            flipped_any = true;
                        }
                    });
                }
                if !flipped_any {
                    break;
                }
            }
        }
        delta_cut
    }

    fn quench_deg4(
        n: usize,
        colors: ColorSource<'_>,
        adj4: &[[u32; 4]],
        bits: &mut [u64],
        h_eff: &mut [i64],
    ) -> i64 {
        if n == 0 {
            return 0;
        }
        assert_eq!(adj4.len(), n);
        assert_eq!(h_eff.len(), n);
        assert!(bits.len() >= n.div_ceil(64));
        let mut delta_cut = 0i64;
        colors.assert_ranges_in_bounds(n);
        unsafe {
            loop {
                let mut flipped_any = false;
                for c in 0..colors.num_colors() {
                    for_color_source_idx!(colors.color_class(c), i, {
                        let word_idx = i >> 6;
                        let bit_shift = i & 63;
                        let si = (*bits.get_unchecked(word_idx) >> bit_shift) & 1;
                        let h_i = *h_eff.get_unchecked(i);
                        let signed_h = if si != 0 { h_i } else { -h_i };
                        let neg_delta_e = signed_h << 1;
                        if neg_delta_e > 0 {
                            *bits.get_unchecked_mut(word_idx) ^= 1u64 << bit_shift;
                            delta_cut += signed_h;
                            let row = adj4.get_unchecked(i);
                            if si != 0 {
                                for &entry in row {
                                    let j = (entry & INDEX_MASK_U32) as usize;
                                    let w2 = if (entry & SIGN_BIT_U32) != 0 {
                                        -2i64
                                    } else {
                                        2i64
                                    };
                                    *h_eff.get_unchecked_mut(j) -= w2;
                                }
                            } else {
                                for &entry in row {
                                    let j = (entry & INDEX_MASK_U32) as usize;
                                    let w2 = if (entry & SIGN_BIT_U32) != 0 {
                                        -2i64
                                    } else {
                                        2i64
                                    };
                                    *h_eff.get_unchecked_mut(j) += w2;
                                }
                            }
                            flipped_any = true;
                        }
                    });
                }
                if !flipped_any {
                    break;
                }
            }
        }
        delta_cut
    }

    pub fn init_local_fields(&self, bits: &[u64], h_eff: &mut Vec<i64>) {
        match &self.storage {
            GeneralMetropolisStorage::Owned {
                offsets,
                nbr_idx,
                nbr_w,
                fields,
                ..
            } => Self::init_local_fields_csr(
                self.num_nodes,
                offsets,
                nbr_idx,
                nbr_w,
                fields,
                bits,
                h_eff,
            ),
            GeneralMetropolisStorage::Borrowed => {
                panic!("borrowed GeneralMetropolisGraph requires init_local_fields_with_graph")
            }
        }
    }

    pub fn init_local_fields_with_graph(
        &self,
        graph: &Graph,
        bits: &[u64],
        h_eff: &mut Vec<i64>,
    ) {
        assert_eq!(graph.graph_id(), self.graph_id);
        match &self.storage {
            GeneralMetropolisStorage::Owned {
                offsets,
                nbr_idx,
                nbr_w,
                fields,
                ..
            } => Self::init_local_fields_csr(
                self.num_nodes,
                offsets,
                nbr_idx,
                nbr_w,
                fields,
                bits,
                h_eff,
            ),
            GeneralMetropolisStorage::Borrowed => {
                assert_eq!(graph.num_nodes(), self.num_nodes);
                match graph.adj() {
                    Adjacency::UnitDeg4(adj4) => {
                        Self::init_local_fields_deg4(self.num_nodes, adj4, bits, h_eff);
                    }
                    Adjacency::Csr {
                        offsets,
                        nbr_idx,
                        nbr_w,
                    } => {
                        Self::init_local_fields_csr(
                            self.num_nodes,
                            offsets,
                            nbr_idx,
                            nbr_w,
                            graph.fields(),
                            bits,
                            h_eff,
                        );
                    }
                }
            }
        }
    }

    pub fn run_sweeps_with_fields(
        &self,
        bits: &mut [u64],
        h_eff: &mut [i64],
        rng: &mut FastXoshiro256Pp,
        temp: f64,
        num_sweeps: usize,
    ) -> i64 {
        match &self.storage {
            GeneralMetropolisStorage::Owned {
                colors,
                offsets,
                nbr_idx,
                nbr_w,
                fields,
            } => Self::run_sweeps_csr(
                self.num_nodes,
                ColorSource::Owned(colors),
                offsets,
                nbr_idx,
                nbr_w,
                fields,
                bits,
                h_eff,
                rng,
                temp,
                num_sweeps,
            ),
            GeneralMetropolisStorage::Borrowed => {
                panic!("borrowed GeneralMetropolisGraph requires run_sweeps_with_fields_and_graph")
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_sweeps_with_fields_and_graph(
        &self,
        graph: &Graph,
        coloring: &VertexColoring,
        bits: &mut [u64],
        h_eff: &mut [i64],
        rng: &mut FastXoshiro256Pp,
        temp: f64,
        num_sweeps: usize,
    ) -> i64 {
        assert_eq!(graph.graph_id(), self.graph_id);
        if matches!(self.storage, GeneralMetropolisStorage::Borrowed) {
            assert_eq!(coloring.graph_id(), graph.graph_id());
            assert_eq!(coloring.num_nodes(), self.num_nodes);
        }
        if num_sweeps == 0 || self.num_nodes == 0 {
            return 0;
        }
        match &self.storage {
            GeneralMetropolisStorage::Owned {
                colors,
                offsets,
                nbr_idx,
                nbr_w,
                fields,
            } => Self::run_sweeps_csr(
                self.num_nodes,
                ColorSource::Owned(colors),
                offsets,
                nbr_idx,
                nbr_w,
                fields,
                bits,
                h_eff,
                rng,
                temp,
                num_sweeps,
            ),
            GeneralMetropolisStorage::Borrowed => {
                assert_eq!(graph.num_nodes(), self.num_nodes);
                match graph.adj() {
                    Adjacency::UnitDeg4(adj4) => Self::run_sweeps_deg4(
                        self.num_nodes,
                        ColorSource::Coloring(coloring),
                        adj4,
                        bits,
                        h_eff,
                        rng,
                        temp,
                        num_sweeps,
                    ),
                    Adjacency::Csr {
                        offsets,
                        nbr_idx,
                        nbr_w,
                    } => Self::run_sweeps_csr(
                        self.num_nodes,
                        ColorSource::Coloring(coloring),
                        offsets,
                        nbr_idx,
                        nbr_w,
                        graph.fields(),
                        bits,
                        h_eff,
                        rng,
                        temp,
                        num_sweeps,
                    ),
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_sweeps_schedule_with_fields(
        &self,
        bits: &mut [u64],
        h_eff: &mut [i64],
        rng: &mut FastXoshiro256Pp,
        t_init: f64,
        t_final: f64,
        start_sweep: usize,
        total_sweeps: usize,
        num_sweeps: usize,
    ) -> i64 {
        if num_sweeps == 0 || self.num_nodes == 0 {
            return 0;
        }
        let mut delta_cut = 0i64;
        for k in 0..num_sweeps {
            let temp = geometric_schedule_temp(t_init, t_final, start_sweep + k, total_sweeps);
            delta_cut += self.run_sweeps_with_fields(bits, h_eff, rng, temp, 1);
        }
        delta_cut
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_sweeps_schedule_with_fields_and_graph(
        &self,
        graph: &Graph,
        coloring: &VertexColoring,
        bits: &mut [u64],
        h_eff: &mut [i64],
        rng: &mut FastXoshiro256Pp,
        t_init: f64,
        t_final: f64,
        start_sweep: usize,
        total_sweeps: usize,
        num_sweeps: usize,
    ) -> i64 {
        assert_eq!(graph.graph_id(), self.graph_id);
        if matches!(self.storage, GeneralMetropolisStorage::Borrowed) {
            assert_eq!(coloring.graph_id(), graph.graph_id());
            assert_eq!(coloring.num_nodes(), self.num_nodes);
        }
        if num_sweeps == 0 || self.num_nodes == 0 {
            return 0;
        }
        match &self.storage {
            GeneralMetropolisStorage::Owned {
                colors,
                offsets,
                nbr_idx,
                nbr_w,
                fields,
            } => {
                let mut delta_cut = 0i64;
                for k in 0..num_sweeps {
                    let temp =
                        geometric_schedule_temp(t_init, t_final, start_sweep + k, total_sweeps);
                    delta_cut += Self::run_sweeps_csr(
                        self.num_nodes,
                        ColorSource::Owned(colors),
                        offsets,
                        nbr_idx,
                        nbr_w,
                        fields,
                        bits,
                        h_eff,
                        rng,
                        temp,
                        1,
                    );
                }
                delta_cut
            }
            GeneralMetropolisStorage::Borrowed => {
                assert_eq!(graph.num_nodes(), self.num_nodes);
                let mut delta_cut = 0i64;
                match graph.adj() {
                    Adjacency::UnitDeg4(adj4) => {
                        for k in 0..num_sweeps {
                            let temp = geometric_schedule_temp(
                                t_init,
                                t_final,
                                start_sweep + k,
                                total_sweeps,
                            );
                            delta_cut += Self::run_sweeps_deg4(
                                self.num_nodes,
                                ColorSource::Coloring(coloring),
                                adj4,
                                bits,
                                h_eff,
                                rng,
                                temp,
                                1,
                            );
                        }
                    }
                    Adjacency::Csr {
                        offsets,
                        nbr_idx,
                        nbr_w,
                    } => {
                        let fields = graph.fields();
                        for k in 0..num_sweeps {
                            let temp = geometric_schedule_temp(
                                t_init,
                                t_final,
                                start_sweep + k,
                                total_sweeps,
                            );
                            delta_cut += Self::run_sweeps_csr(
                                self.num_nodes,
                                ColorSource::Coloring(coloring),
                                offsets,
                                nbr_idx,
                                nbr_w,
                                fields,
                                bits,
                                h_eff,
                                rng,
                                temp,
                                1,
                            );
                        }
                    }
                }
                delta_cut
            }
        }
    }

    pub fn quench_with_fields(&self, bits: &mut [u64], h_eff: &mut [i64]) -> i64 {
        match &self.storage {
            GeneralMetropolisStorage::Owned {
                colors,
                offsets,
                nbr_idx,
                nbr_w,
                fields,
            } => Self::quench_csr(
                self.num_nodes,
                ColorSource::Owned(colors),
                offsets,
                nbr_idx,
                nbr_w,
                fields,
                bits,
                h_eff,
            ),
            GeneralMetropolisStorage::Borrowed => {
                panic!("borrowed GeneralMetropolisGraph requires quench_with_fields_and_graph")
            }
        }
    }

    pub fn quench_with_fields_and_graph(
        &self,
        graph: &Graph,
        coloring: &VertexColoring,
        bits: &mut [u64],
        h_eff: &mut [i64],
    ) -> i64 {
        assert_eq!(graph.graph_id(), self.graph_id);
        if matches!(self.storage, GeneralMetropolisStorage::Borrowed) {
            assert_eq!(coloring.graph_id(), graph.graph_id());
            assert_eq!(coloring.num_nodes(), self.num_nodes);
        }
        if self.num_nodes == 0 {
            return 0;
        }
        match &self.storage {
            GeneralMetropolisStorage::Owned {
                colors,
                offsets,
                nbr_idx,
                nbr_w,
                fields,
            } => Self::quench_csr(
                self.num_nodes,
                ColorSource::Owned(colors),
                offsets,
                nbr_idx,
                nbr_w,
                fields,
                bits,
                h_eff,
            ),
            GeneralMetropolisStorage::Borrowed => {
                assert_eq!(graph.num_nodes(), self.num_nodes);
                match graph.adj() {
                    Adjacency::UnitDeg4(adj4) => Self::quench_deg4(
                        self.num_nodes,
                        ColorSource::Coloring(coloring),
                        adj4,
                        bits,
                        h_eff,
                    ),
                    Adjacency::Csr {
                        offsets,
                        nbr_idx,
                        nbr_w,
                    } => Self::quench_csr(
                        self.num_nodes,
                        ColorSource::Coloring(coloring),
                        offsets,
                        nbr_idx,
                        nbr_w,
                        graph.fields(),
                        bits,
                        h_eff,
                    ),
                }
            }
        }
    }

    pub fn run_sweeps_single(
        &self,
        bits: &mut [u64],
        rng: &mut FastXoshiro256Pp,
        temp: f64,
        num_sweeps: usize,
    ) -> i64 {
        if num_sweeps == 0 || self.num_nodes == 0 {
            return 0;
        }
        let mut h_eff = Vec::with_capacity(self.num_nodes);
        self.init_local_fields(bits, &mut h_eff);
        self.run_sweeps_with_fields(bits, &mut h_eff, rng, temp, num_sweeps)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_sweeps_schedule_single(
        &self,
        bits: &mut [u64],
        rng: &mut FastXoshiro256Pp,
        t_init: f64,
        t_final: f64,
        start_sweep: usize,
        total_sweeps: usize,
        num_sweeps: usize,
    ) -> i64 {
        if num_sweeps == 0 || self.num_nodes == 0 {
            return 0;
        }
        let mut h_eff = Vec::with_capacity(self.num_nodes);
        self.init_local_fields(bits, &mut h_eff);
        self.run_sweeps_schedule_with_fields(
            bits,
            &mut h_eff,
            rng,
            t_init,
            t_final,
            start_sweep,
            total_sweeps,
            num_sweeps,
        )
    }

    pub fn quench_single(&self, bits: &mut [u64]) -> i64 {
        if self.num_nodes == 0 {
            return 0;
        }
        let mut h_eff = Vec::with_capacity(self.num_nodes);
        self.init_local_fields(bits, &mut h_eff);
        self.quench_with_fields(bits, &mut h_eff)
    }

    pub fn quench_single_with_graph(
        &self,
        graph: &Graph,
        coloring: &VertexColoring,
        bits: &mut [u64],
    ) -> i64 {
        if self.num_nodes == 0 {
            return 0;
        }
        let mut h_eff = Vec::with_capacity(self.num_nodes);
        self.init_local_fields_with_graph(graph, bits, &mut h_eff);
        self.quench_with_fields_and_graph(graph, coloring, bits, &mut h_eff)
    }

    pub fn run_sweeps_single_full_recompute(
        &self,
        bits: &mut [u64],
        rng: &mut FastXoshiro256Pp,
        temp: f64,
        num_sweeps: usize,
    ) -> i64 {
        if num_sweeps == 0 || self.num_nodes == 0 {
            return 0;
        }
        let GeneralMetropolisStorage::Owned {
            colors,
            offsets,
            nbr_idx,
            nbr_w,
            fields,
        } = &self.storage
        else {
            panic!("run_sweeps_single_full_recompute requires owned GeneralMetropolisGraph");
        };
        let has_fields = !fields.is_empty();
        let reject_cutoff = if temp > 0.0 { -20.0 * temp } else { 0.0 };
        let inv_temp = if temp > 0.0 { 1.0 / temp } else { 0.0 };
        const U53_SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        let mut delta_cut = 0i64;

        for _ in 0..num_sweeps {
            for color_verts in colors {
                for &u_u32 in color_verts {
                    let i = u_u32 as usize;
                    let si = (bits[i >> 6] >> (i & 63)) & 1;
                    let lo = offsets[i] as usize;
                    let hi = offsets[i + 1] as usize;
                    let mut g_pair = 0i64;
                    for e in lo..hi {
                        let j = nbr_idx[e] as usize;
                        let sj = (bits[j >> 6] >> (j & 63)) & 1;
                        let w = i64::from(nbr_w[e]);
                        g_pair += if si == sj { w } else { -w };
                    }
                    let (neg_delta_e, delta_obj) = if has_fields {
                        let h = i64::from(fields[i]);
                        let g = (g_pair << 1) + if si != 0 { h << 1 } else { -(h << 1) };
                        (g, g)
                    } else {
                        (g_pair << 1, g_pair)
                    };
                    let accept = if neg_delta_e >= 0 {
                        true
                    } else if temp > 0.0 && (neg_delta_e as f64) >= reject_cutoff {
                        let p = ((neg_delta_e as f64) * inv_temp).exp();
                        let u_f64 = ((rng.next_u64() >> 11) as f64) * U53_SCALE;
                        u_f64 < p
                    } else {
                        false
                    };
                    if accept {
                        bits[i >> 6] ^= 1u64 << (i & 63);
                        delta_cut += delta_obj;
                    }
                }
            }
        }
        delta_cut
    }

    pub fn quench_single_full_recompute(&self, bits: &mut [u64]) -> i64 {
        if self.num_nodes == 0 {
            return 0;
        }
        let GeneralMetropolisStorage::Owned {
            colors,
            offsets,
            nbr_idx,
            nbr_w,
            fields,
        } = &self.storage
        else {
            panic!("quench_single_full_recompute requires owned GeneralMetropolisGraph");
        };
        let has_fields = !fields.is_empty();
        let mut delta_cut = 0i64;
        loop {
            let mut flipped_any = false;
            for color_verts in colors {
                for &u_u32 in color_verts {
                    let i = u_u32 as usize;
                    let si = (bits[i >> 6] >> (i & 63)) & 1;
                    let lo = offsets[i] as usize;
                    let hi = offsets[i + 1] as usize;
                    let mut g_pair = 0i64;
                    for e in lo..hi {
                        let j = nbr_idx[e] as usize;
                        let sj = (bits[j >> 6] >> (j & 63)) & 1;
                        let w = i64::from(nbr_w[e]);
                        g_pair += if si == sj { w } else { -w };
                    }
                    let (neg_delta_e, delta_obj) = if has_fields {
                        let h = i64::from(fields[i]);
                        let g = (g_pair << 1) + if si != 0 { h << 1 } else { -(h << 1) };
                        (g, g)
                    } else {
                        (g_pair << 1, g_pair)
                    };
                    if neg_delta_e > 0 {
                        bits[i >> 6] ^= 1u64 << (i & 63);
                        delta_cut += delta_obj;
                        flipped_any = true;
                    }
                }
            }
            if !flipped_any {
                break;
            }
        }
        delta_cut
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{generate_torus_edges, TorusDim};

    #[test]
    fn accept_masks_and_transpose64x64_are_exact() {
        for state in 0u64..16 {
            let d0 = if (state & 1) != 0 { u64::MAX } else { 0 };
            let d1 = if (state & 2) != 0 { u64::MAX } else { 0 };
            let d2 = if (state & 4) != 0 { u64::MAX } else { 0 };
            let d3 = if (state & 8) != 0 { u64::MAX } else { 0 };
            let cnt = state.count_ones();
            let (always, neg2, neg4) = msc_deg4_accept_masks(d0, d1, d2, d3);
            assert_eq!(always, if cnt <= 2 { u64::MAX } else { 0 });
            assert_eq!(neg2, if cnt == 3 { u64::MAX } else { 0 });
            assert_eq!(neg4, if cnt == 4 { u64::MAX } else { 0 });
            let strict_imp = msc_deg4_strict_improve_mask(d0, d1, d2, d3);
            assert_eq!(strict_imp, if cnt <= 1 { u64::MAX } else { 0 });
        }

        let mut rng = FastXoshiro256Pp::seed_from_u64(42);
        let mut orig = [0u64; 64];
        for slot in &mut orig {
            *slot = rng.next_u64();
        }
        let mut mat = orig;
        transpose64x64(&mut mat);
        for (r, &orig_row) in orig.iter().enumerate() {
            for (c, &mat_col) in mat.iter().enumerate() {
                assert_eq!((orig_row >> c) & 1, (mat_col >> r) & 1);
            }
        }
        transpose64x64(&mut mat);
        assert_eq!(mat, orig);
    }

    #[test]
    fn bernoulli64_matches_exact_mean_for_rare_and_dense_probs() {
        let mut ra = FastXoshiro256Pp::seed_from_u64(101);
        let mut rb = FastXoshiro256Pp::seed_from_u64(202);
        for p in [0.0005, 0.005, 0.1353352832366127, 0.5] {
            let param = MscBernoulliParam::from_prob(p);
            let samples = 20_000usize;
            let mut ones = 0u64;
            for _ in 0..samples {
                ones += sample_bernoulli64(&mut ra, &mut rb, u64::MAX, &param).count_ones() as u64;
            }
            let total_bits = (samples * 64) as f64;
            let emp = (ones as f64) / total_bits;
            let se = (p * (1.0 - p) / total_bits).sqrt();
            assert!((emp - p).abs() < 5.0 * se + 1e-4);
        }
    }

    #[test]
    fn msc_detailed_balance_matches_exact_boltzmann_on_4x4_torus() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 4, 7).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        let msc_g = MscBipartiteGraph::try_from_graph(&g).unwrap();

        let temp = 2.0_f64;
        let mut z = 0.0_f64;
        let mut num = 0.0_f64;
        for bits_u32 in 0u32..(1u32 << 16) {
            let bits = [bits_u32 as u64];
            let cut = g.calculate_cut_bits(&bits);
            let e = g.ising_energy_from_objective(cut) as f64;
            let w = (-e / temp).exp();
            z += w;
            num += (cut as f64) * w;
        }
        let exact_mean_cut = num / z;

        let mut replicas: Vec<RgcxReplica<()>> = (0..64)
            .map(|i| {
                let mut rng = FastXoshiro256Pp::seed_from_u64(1000 + i as u64);
                let w = rng.next_u64() & g.last_word_mask();
                let cut = g.calculate_cut_bits(&[w]);
                RgcxReplica::new_for_graph(&g, vec![w], cut, ())
            })
            .collect();
        let mut batch = MscBatchState::new(&msc_g, 555);
        batch.pack_from_replicas(&msc_g, g.num_words(), &replicas);
        let params = MscAcceptParams::new(temp);
        batch.run_sweeps(&msc_g, &params, 200, false);

        let mut sum_cut = 0.0_f64;
        let mut count = 0usize;
        for _ in 0..400 {
            batch.run_sweeps(&msc_g, &params, 5, false);
            let cuts = batch.evaluate_cuts(&msc_g, false);
            for &c in &cuts {
                sum_cut += c as f64;
                count += 1;
            }
        }
        let emp_mean = sum_cut / (count as f64);
        assert!((emp_mean - exact_mean_cut).abs() < 0.15);

        batch.unpack_to_replicas(&msc_g, g.num_words(), &mut replicas);
        let cuts_after = batch.evaluate_cuts(&msc_g, false);
        for (i, rep) in replicas.iter().enumerate() {
            assert_eq!(cuts_after[i], g.calculate_cut_bits(rep.bits()));
        }
    }

    #[test]
    fn msc_rejects_non_bipartite_graph() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 5, 11).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        assert!(MscBipartiteGraph::try_from_graph(&g).is_err());
    }

    #[test]
    fn general_metropolis_detailed_balance_matches_exact_boltzmann_with_fields() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 4, 19).unwrap();
        let fields: Vec<i32> = (0..n)
            .map(|i| match i % 4 {
                0 => 1,
                1 => -1,
                2 => 2,
                _ => 0,
            })
            .collect();
        let g = Graph::from_edges_and_fields(n, edges, fields).unwrap();
        assert!(MscBipartiteGraph::try_from_graph(&g).is_err());
        let vc = VertexColoring::compute(&g);
        let mg = GeneralMetropolisGraph::from_graph(&g, &vc);

        let temp = 1.5_f64;
        let mut z = 0.0_f64;
        let mut num = 0.0_f64;
        for bits_u32 in 0u32..(1u32 << 16) {
            let bits = [bits_u32 as u64];
            let obj = g.calculate_cut_bits(&bits) as f64;
            let w = (obj / temp).exp();
            z += w;
            num += obj * w;
        }
        let exact_mean = num / z;

        let mut sum_obj = 0.0_f64;
        let mut count = 0usize;
        for r in 0..32usize {
            let mut rng = FastXoshiro256Pp::seed_from_u64(5000 + r as u64);
            let mut bits = [rng.next_u64() & g.last_word_mask()];
            mg.run_sweeps_single(&mut bits, &mut rng, temp, 200);
            for _ in 0..400 {
                mg.run_sweeps_single(&mut bits, &mut rng, temp, 5);
                sum_obj += g.calculate_cut_bits(&bits) as f64;
                count += 1;
            }
        }
        let emp_mean = sum_obj / (count as f64);
        assert!((emp_mean - exact_mean).abs() < 0.20);
    }

    #[test]
    fn ising_temperature_continuity_between_zero_and_tiny_field_and_incremental_cut() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 4, 29).unwrap();
        let g0 = Graph::from_edges(n, edges.clone()).unwrap();
        let vc0 = VertexColoring::compute(&g0);
        let mg0 = GeneralMetropolisGraph::from_graph(&g0, &vc0);
        let msc0 = MscBipartiteGraph::try_from_graph(&g0).unwrap();

        let scale = 1000i32;
        let scaled_edges: Vec<(u32, u32, i32)> = edges
            .iter()
            .map(|&(u, v, w)| (u, v, w * scale))
            .collect();
        let mut tiny_fields = vec![0i32; n];
        tiny_fields[0] = 1;
        let g_tiny = Graph::from_edges_and_fields(n, scaled_edges, tiny_fields).unwrap();
        assert!(g_tiny.has_fields());
        let vc_tiny = VertexColoring::compute(&g_tiny);
        let mg_tiny = GeneralMetropolisGraph::from_graph(&g_tiny, &vc_tiny);

        let temp_phys = 2.0_f64;
        let temp_scaled = temp_phys * (scale as f64);

        let mut z = 0.0_f64;
        let mut e_num = 0.0_f64;
        for bits_u32 in 0u32..(1u32 << 16) {
            let bits = [bits_u32 as u64];
            let e = g0.ising_energy_from_objective(g0.calculate_cut_bits(&bits)) as f64;
            let w = (-e / temp_phys).exp();
            z += w;
            e_num += e * w;
        }
        let exact_mean_e = e_num / z;

        let mut sum_e0 = 0.0_f64;
        let mut sum_e_tiny = 0.0_f64;
        let mut count = 0usize;
        for r in 0..32usize {
            let mut rng0 = FastXoshiro256Pp::seed_from_u64(8000 + r as u64);
            let mut bits0 = [rng0.next_u64() & g0.last_word_mask()];
            let mut cut0 = g0.calculate_cut_bits(&bits0);
            cut0 += mg0.run_sweeps_single(&mut bits0, &mut rng0, temp_phys, 200);
            assert_eq!(cut0, g0.calculate_cut_bits(&bits0));

            let mut rng1 = FastXoshiro256Pp::seed_from_u64(8000 + r as u64);
            let mut bits1 = [rng1.next_u64() & g_tiny.last_word_mask()];
            let mut cut1 = g_tiny.calculate_cut_bits(&bits1);
            cut1 += mg_tiny.run_sweeps_single(&mut bits1, &mut rng1, temp_scaled, 200);
            assert_eq!(cut1, g_tiny.calculate_cut_bits(&bits1));

            for _ in 0..300 {
                cut0 += mg0.run_sweeps_single(&mut bits0, &mut rng0, temp_phys, 5);
                cut1 += mg_tiny.run_sweeps_single(&mut bits1, &mut rng1, temp_scaled, 5);
                sum_e0 += g0.ising_energy_from_objective(cut0) as f64;
                sum_e_tiny += (g_tiny.ising_energy_from_objective(cut1) as f64) / (scale as f64);
                count += 1;
            }
            assert_eq!(cut0, g0.calculate_cut_bits(&bits0));
            assert_eq!(cut1, g_tiny.calculate_cut_bits(&bits1));
        }

        let mean_e0 = sum_e0 / (count as f64);
        let mean_e_tiny = sum_e_tiny / (count as f64);
        assert!((mean_e0 - exact_mean_e).abs() < 0.25);
        assert!((mean_e_tiny - exact_mean_e).abs() < 0.25);
        assert!((mean_e0 - mean_e_tiny).abs() < 0.30);

        let replicas: Vec<RgcxReplica<()>> = (0..64)
            .map(|i| {
                let mut rng = FastXoshiro256Pp::seed_from_u64(9000 + i as u64);
                let w = rng.next_u64() & g0.last_word_mask();
                let cut = g0.calculate_cut_bits(&[w]);
                RgcxReplica::new_for_graph(&g0, vec![w], cut, ())
            })
            .collect();
        let mut batch = MscBatchState::new(&msc0, 777);
        batch.pack_from_replicas(&msc0, g0.num_words(), &replicas);
        let params = MscAcceptParams::new(temp_phys);
        batch.run_sweeps(&msc0, &params, 200, false);
        let mut sum_e_msc = 0.0_f64;
        let mut cnt_msc = 0usize;
        for _ in 0..300 {
            batch.run_sweeps(&msc0, &params, 5, false);
            for c in batch.evaluate_cuts(&msc0, false) {
                sum_e_msc += g0.ising_energy_from_objective(c) as f64;
                cnt_msc += 1;
            }
        }
        let mean_e_msc = sum_e_msc / (cnt_msc as f64);
        assert!((mean_e_msc - exact_mean_e).abs() < 0.25);
        assert!((mean_e_msc - mean_e_tiny).abs() < 0.30);
    }

    #[test]
    fn quench_reaches_strict_local_minimum_for_msc_and_general() {
        let assert_local_min = |g: &Graph, bits: &[u64]| {
            let base_e = g.ising_energy_from_objective(g.calculate_cut_bits(bits));
            let mut trial = bits.to_vec();
            for u in 0..g.num_nodes() {
                trial[u >> 6] ^= 1u64 << (u & 63);
                let flipped_e = g.ising_energy_from_objective(g.calculate_cut_bits(&trial));
                assert!(
                    flipped_e >= base_e,
                    "vertex {} flip lowered Ising energy from {} to {}",
                    u,
                    base_e,
                    flipped_e
                );
                trial[u >> 6] ^= 1u64 << (u & 63);
            }
        };

        let (n, edges) = generate_torus_edges(TorusDim::D2, 6, 41).unwrap();
        let g0 = Graph::from_edges(n, edges.clone()).unwrap();
        let msc0 = MscBipartiteGraph::try_from_graph(&g0).unwrap();
        let mut replicas: Vec<RgcxReplica<()>> = (0..64)
            .map(|i| {
                let mut rng = FastXoshiro256Pp::seed_from_u64(3000 + i as u64);
                let w = rng.next_u64() & g0.last_word_mask();
                let cut = g0.calculate_cut_bits(&[w]);
                RgcxReplica::new_for_graph(&g0, vec![w], cut, ())
            })
            .collect();
        let mut batch = MscBatchState::new(&msc0, 123);
        batch.pack_from_replicas(&msc0, g0.num_words(), &replicas);
        batch.quench(&msc0, false);
        batch.unpack_to_replicas(&msc0, g0.num_words(), &mut replicas);
        let cuts = batch.evaluate_cuts(&msc0, false);
        for (idx, rep) in replicas.iter().enumerate() {
            assert_eq!(cuts[idx], g0.calculate_cut_bits(rep.bits()));
            assert_local_min(&g0, rep.bits());
        }

        let mut single_bits = [0x0123_4567_89AB_CDEFu64 & g0.last_word_mask()];
        let c_init = g0.calculate_cut_bits(&single_bits);
        let dc = msc0.quench_single_bits(&g0, &mut single_bits);
        assert_eq!(c_init + dc, g0.calculate_cut_bits(&single_bits));
        assert_local_min(&g0, &single_bits);

        let fields: Vec<i32> = (0..n).map(|i| ((i as i32 % 5) - 2) * 3).collect();
        let gf = Graph::from_edges_and_fields(n, edges, fields).unwrap();
        let vcf = VertexColoring::compute(&gf);
        let mgf = GeneralMetropolisGraph::from_graph(&gf, &vcf);
        let mut rng = FastXoshiro256Pp::seed_from_u64(777);
        let mut bits = [rng.next_u64() & gf.last_word_mask()];
        let c0 = gf.calculate_cut_bits(&bits);
        let dc1 = mgf.run_sweeps_schedule_single(&mut bits, &mut rng, 10.0, 0.5, 0, 50, 50);
        assert_eq!(c0 + dc1, gf.calculate_cut_bits(&bits));
        let dc2 = mgf.quench_single(&mut bits);
        assert_eq!(c0 + dc1 + dc2, gf.calculate_cut_bits(&bits));
        assert_local_min(&gf, &bits);
    }

    #[test]
    fn msc_node_layouts_are_compact_and_u32_matches_u16() {
        assert_eq!(std::mem::size_of::<MscNode4U16>(), 12);
        assert_eq!(std::mem::size_of::<MscNode4U32>(), 20);
        assert_eq!(std::mem::align_of::<MscNode4U16>(), 2);
        assert_eq!(std::mem::align_of::<MscNode4U32>(), 4);

        let (n, edges) = generate_torus_edges(TorusDim::D2, 8, 73).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        let msc_g = MscBipartiteGraph::try_from_graph(&g).unwrap();
        let MscStorage::Deg4U16 { even_nbrs, .. } = &msc_g.storage else {
            panic!("expected Deg4U16 for 8x8 torus");
        };
        let even_u32: Vec<MscNode4U32> = even_nbrs
            .iter()
            .map(|nd| MscNode4U32 {
                nbr: [
                    u32::from(nd.nbr[0]),
                    u32::from(nd.nbr[1]),
                    u32::from(nd.nbr[2]),
                    u32::from(nd.nbr[3]),
                ],
                sign: nd.sign,
            })
            .collect();

        let mut init_rng = FastXoshiro256Pp::seed_from_u64(999);
        let mut even_a: Vec<u64> = (0..even_nbrs.len()).map(|_| init_rng.next_u64()).collect();
        let mut even_b = even_a.clone();
        let odd: Vec<u64> = (0..msc_g.odd_len).map(|_| init_rng.next_u64()).collect();

        let params = MscAcceptParams::new(1.7);
        let mut ra_a = FastXoshiro256Pp::seed_from_u64(11);
        let mut rb_a = FastXoshiro256Pp::seed_from_u64(22);
        let mut ra_b = ra_a.clone();
        let mut rb_b = rb_a.clone();

        msc_update_chunk_u16(&mut even_a, even_nbrs, &odd, &params, &mut ra_a, &mut rb_a);
        msc_update_chunk_u32(&mut even_b, &even_u32, &odd, &params, &mut ra_b, &mut rb_b);
        assert_eq!(even_a, even_b);

        let ch_a = msc_quench_chunk_u16(&mut even_a, even_nbrs, &odd);
        let ch_b = msc_quench_chunk_u32(&mut even_b, &even_u32, &odd);
        assert_eq!(ch_a, ch_b);
        assert_eq!(even_a, even_b);
    }

    fn assert_msc_graphs_identical(a: &MscBipartiteGraph, b: &MscBipartiteGraph) {
        assert_eq!(a.graph_id, b.graph_id);
        assert_eq!(a.num_nodes, b.num_nodes);
        assert_eq!(a.even_len, b.even_len);
        assert_eq!(a.odd_len, b.odd_len);
        assert_eq!(a.orig_to_sub, b.orig_to_sub);
        assert_eq!(a.pack_chunks, b.pack_chunks);
        match (&a.storage, &b.storage) {
            (
                MscStorage::Deg4U16 {
                    even_nbrs: ea,
                    odd_nbrs: oa,
                },
                MscStorage::Deg4U16 {
                    even_nbrs: eb,
                    odd_nbrs: ob,
                },
            ) => {
                assert_eq!(ea.len(), eb.len());
                assert_eq!(oa.len(), ob.len());
                for (x, y) in ea.iter().zip(eb.iter()) {
                    assert_eq!(x.nbr, y.nbr);
                    assert_eq!(x.sign, y.sign);
                }
                for (x, y) in oa.iter().zip(ob.iter()) {
                    assert_eq!(x.nbr, y.nbr);
                    assert_eq!(x.sign, y.sign);
                }
            }
            (
                MscStorage::Deg4U32 {
                    even_nbrs: ea,
                    odd_nbrs: oa,
                },
                MscStorage::Deg4U32 {
                    even_nbrs: eb,
                    odd_nbrs: ob,
                },
            ) => {
                assert_eq!(ea.len(), eb.len());
                assert_eq!(oa.len(), ob.len());
                for (x, y) in ea.iter().zip(eb.iter()) {
                    assert_eq!(x.nbr, y.nbr);
                    assert_eq!(x.sign, y.sign);
                }
                for (x, y) in oa.iter().zip(ob.iter()) {
                    assert_eq!(x.nbr, y.nbr);
                    assert_eq!(x.sign, y.sign);
                }
            }
            _ => panic!("MscStorage variant mismatch"),
        }
    }

    #[test]
    fn try_from_graph_with_coloring_matches_bfs_connected_and_disconnected() {
        let (n1, edges1) = generate_torus_edges(TorusDim::D2, 8, 17).unwrap();
        let g_deg4 = Graph::from_edges(n1, edges1.clone()).unwrap();
        let g_csr = Graph::from_edges_csr(n1, edges1.clone()).unwrap();
        let vc_deg4 = VertexColoring::compute(&g_deg4);
        let vc_csr = VertexColoring::compute(&g_csr);
        assert_msc_graphs_identical(
            &MscBipartiteGraph::try_from_graph(&g_deg4).unwrap(),
            &MscBipartiteGraph::try_from_graph_with_coloring(&g_deg4, &vc_deg4).unwrap(),
        );
        assert_msc_graphs_identical(
            &MscBipartiteGraph::try_from_graph(&g_csr).unwrap(),
            &MscBipartiteGraph::try_from_graph_with_coloring(&g_csr, &vc_csr).unwrap(),
        );

        let (n2, edges2) = generate_torus_edges(TorusDim::D2, 6, 31).unwrap();
        let mut disc_edges = edges1;
        for (u, v, w) in edges2 {
            disc_edges.push((u + n1 as u32, v + n1 as u32, w));
        }
        let g_disc_deg4 = Graph::from_edges(n1 + n2, disc_edges.clone()).unwrap();
        let g_disc_csr = Graph::from_edges_csr(n1 + n2, disc_edges).unwrap();
        let vc_disc_deg4 = VertexColoring::compute(&g_disc_deg4);
        let vc_disc_csr = VertexColoring::compute(&g_disc_csr);
        assert_msc_graphs_identical(
            &MscBipartiteGraph::try_from_graph(&g_disc_deg4).unwrap(),
            &MscBipartiteGraph::try_from_graph_with_coloring(&g_disc_deg4, &vc_disc_deg4).unwrap(),
        );
        assert_msc_graphs_identical(
            &MscBipartiteGraph::try_from_graph(&g_disc_csr).unwrap(),
            &MscBipartiteGraph::try_from_graph_with_coloring(&g_disc_csr, &vc_disc_csr).unwrap(),
        );

        assert!(MscBipartiteGraph::try_from_graph_with_coloring(&g_deg4, &vc_csr).is_err());

        let (n_odd, edges_odd) = generate_torus_edges(TorusDim::D2, 5, 13).unwrap();
        let g_odd = Graph::from_edges(n_odd, edges_odd).unwrap();
        let vc_odd = VertexColoring::compute(&g_odd);
        assert!(!vc_odd.is_bipartite());
        assert!(MscBipartiteGraph::try_from_graph_with_coloring(&g_odd, &vc_odd).is_err());
    }

    #[test]
    fn pack_random_single_lane_and_unpack_lane_match_full_batch_par_and_seq() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 96, 53).unwrap();
        assert_eq!(n, 9216);
        let g = Graph::from_edges(n, edges).unwrap();
        let vc = VertexColoring::compute(&g);
        let msc_g = MscBipartiteGraph::try_from_graph_with_coloring(&g, &vc).unwrap();
        assert!(!msc_g.pack_chunks.is_empty());

        let num_words = g.num_words();
        let last_mask = g.last_word_mask();
        let seed = 0x1234_5678_9ABC_DEF0_u64;
        let r = 64usize;

        let mut replicas: Vec<RgcxReplica<()>> = (0..r)
            .map(|idx| {
                let mut rng = FastXoshiro256Pp::seed_from_u64(seed.wrapping_add(idx as u64));
                let mut bits = vec![0u64; num_words];
                for w in &mut bits {
                    *w = rng.next_u64();
                }
                if let Some(last) = bits.last_mut() {
                    *last &= last_mask;
                }
                RgcxReplica::new(bits, i64::MIN, ())
            })
            .collect();

        let mut rng_ov = FastXoshiro256Pp::seed_from_u64(0xCAFE_BABE);
        let ov0: Vec<u64> = (0..num_words).map(|_| rng_ov.next_u64()).collect();
        let ov7: Vec<u64> = (0..num_words).map(|_| rng_ov.next_u64()).collect();
        let mut ov0_m = ov0.clone();
        let mut ov7_m = ov7.clone();
        *ov0_m.last_mut().unwrap() &= last_mask;
        *ov7_m.last_mut().unwrap() &= last_mask;
        replicas[0].set_bits_and_cut(ov0_m.clone(), i64::MIN);
        replicas[7].set_bits_and_cut(ov7_m.clone(), i64::MIN);

        for &par in &[false, true] {
            let mut st_full = MscBatchState::new(&msc_g, 77);
            st_full.pack_from_replicas_par(&msc_g, num_words, &replicas, par);

            let mut st_dir = MscBatchState::new(&msc_g, 77);
            let rng_mask = !((1u64 << 0) | (1u64 << 7));
            st_dir.pack_random_lanes(&msc_g, seed, 0, r, rng_mask, last_mask);
            st_dir.pack_single_lane_par(&msc_g, 0, &ov0_m, par);
            st_dir.pack_single_lane_par(&msc_g, 7, &ov7_m, par);

            assert_eq!(st_full.even_spins, st_dir.even_spins);
            assert_eq!(st_full.odd_spins, st_dir.odd_spins);

            let mut st_pre = MscBatchState::new(&msc_g, 77);
            st_pre.pack_single_lane_par(&msc_g, 0, &ov0_m, par);
            st_pre.pack_single_lane_par(&msc_g, 7, &ov7_m, par);
            st_pre.pack_random_lanes(&msc_g, seed, 0, r, rng_mask, last_mask);
            assert_eq!(st_full.even_spins, st_pre.even_spins);
            assert_eq!(st_full.odd_spins, st_pre.odd_spins);

            let cuts_seq = st_dir.evaluate_cuts(&msc_g, false);
            let cuts_par = st_dir.evaluate_cuts(&msc_g, true);
            assert_eq!(cuts_seq, cuts_par);

            for lane in [0usize, 1, 7, 31, 63] {
                let mut unpacked = vec![0u64; num_words];
                st_dir.unpack_lane_into(&msc_g, lane, &mut unpacked, par);
                assert_eq!(&unpacked[..], replicas[lane].bits());
                assert_eq!(g.calculate_cut_bits(&unpacked), cuts_par[lane]);
            }
        }
    }

    #[test]
    fn msc_and_general_metropolis_support_contiguous_ranges_without_materializing_colors() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 16, 616).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        let vc = VertexColoring::compute(&g);
        let (g_rcm, _) = g.clone().into_reordered_color_contiguous_rcm_guarded(&vc);
        let vc_idx = VertexColoring::compute(&g_rcm);
        let vc_rng = vc.to_rcm_contiguous_ranges(g_rcm.graph_id());
        assert!(vc_rng.is_stored_contiguous());
        assert!(vc_rng.heap_bytes() <= 64);

        let msc_idx = MscBipartiteGraph::try_from_graph_with_coloring(&g_rcm, &vc_idx).unwrap();
        let msc_rng = MscBipartiteGraph::try_from_graph_with_coloring(&g_rcm, &vc_rng).unwrap();
        assert_msc_graphs_identical(&msc_idx, &msc_rng);
        assert!(vc_rng.heap_bytes() <= 64);

        let mg_ref = GeneralMetropolisGraph::from_graph_ref(&g_rcm, &vc_rng);
        let mg_owned = GeneralMetropolisGraph::from_graph(&g_rcm, &vc_idx);
        let mut bits_a = vec![0xAAAA_5555_AAAA_5555u64; g_rcm.num_words()];
        *bits_a.last_mut().unwrap() &= g_rcm.last_word_mask();
        let mut bits_b = bits_a.clone();
        let mut h_a = Vec::new();
        let mut h_b = Vec::new();
        mg_owned.init_local_fields(&bits_a, &mut h_a);
        mg_ref.init_local_fields_with_graph(&g_rcm, &bits_b, &mut h_b);
        let mut rng_a = FastXoshiro256Pp::seed_from_u64(42);
        let mut rng_b = FastXoshiro256Pp::seed_from_u64(42);
        let da = mg_owned.run_sweeps_with_fields(&mut bits_a, &mut h_a, &mut rng_a, 1.2, 8);
        let db = mg_ref.run_sweeps_with_fields_and_graph(
            &g_rcm,
            &vc_rng,
            &mut bits_b,
            &mut h_b,
            &mut rng_b,
            1.2,
            8,
        );
        assert_eq!(da, db);
        assert_eq!(bits_a, bits_b);
        assert_eq!(h_a, h_b);
        let da2 =
            mg_owned.run_sweeps_schedule_with_fields(&mut bits_a, &mut h_a, &mut rng_a, 2.0, 0.5, 0, 10, 4);
        let db2 = mg_ref.run_sweeps_schedule_with_fields_and_graph(
            &g_rcm,
            &vc_rng,
            &mut bits_b,
            &mut h_b,
            &mut rng_b,
            2.0,
            0.5,
            0,
            10,
            4,
        );
        assert_eq!(da2, db2);
        assert_eq!(bits_a, bits_b);
        assert_eq!(h_a, h_b);
        let qa = mg_owned.quench_with_fields(&mut bits_a, &mut h_a);
        let qb = mg_ref.quench_with_fields_and_graph(&g_rcm, &vc_rng, &mut bits_b, &mut h_b);
        assert_eq!(qa, qb);
        assert_eq!(bits_a, bits_b);
        assert_eq!(h_a, h_b);
        assert!(vc_rng.heap_bytes() <= 64);

        let (n_odd, e_odd) = generate_torus_edges(TorusDim::D2, 15, 717).unwrap();
        let g_odd = Graph::from_edges(n_odd, e_odd).unwrap();
        let vc_odd = VertexColoring::compute(&g_odd);
        let (g_odd_rcm, _) = g_odd.into_reordered_color_contiguous_rcm_guarded(&vc_odd);
        let vc_odd_rng = vc_odd.to_rcm_contiguous_ranges(g_odd_rcm.graph_id());
        let mg_odd_ref = GeneralMetropolisGraph::from_graph_ref(&g_odd_rcm, &vc_odd_rng);
        let mg_odd_owned = GeneralMetropolisGraph::from_graph(&g_odd_rcm, &vc_odd_rng);
        let mut bo_a = vec![0x1234_5678_9ABC_DEF0u64; g_odd_rcm.num_words()];
        *bo_a.last_mut().unwrap() &= g_odd_rcm.last_word_mask();
        let mut bo_b = bo_a.clone();
        let mut ho_a = Vec::new();
        let mut ho_b = Vec::new();
        mg_odd_owned.init_local_fields(&bo_a, &mut ho_a);
        mg_odd_ref.init_local_fields_with_graph(&g_odd_rcm, &bo_b, &mut ho_b);
        let mut ro_a = FastXoshiro256Pp::seed_from_u64(99);
        let mut ro_b = FastXoshiro256Pp::seed_from_u64(99);
        let d_oa = mg_odd_owned.run_sweeps_with_fields(&mut bo_a, &mut ho_a, &mut ro_a, 1.5, 6);
        let d_ob = mg_odd_ref.run_sweeps_with_fields_and_graph(
            &g_odd_rcm,
            &vc_odd_rng,
            &mut bo_b,
            &mut ho_b,
            &mut ro_b,
            1.5,
            6,
        );
        assert_eq!(d_oa, d_ob);
        assert_eq!(bo_a, bo_b);
        assert_eq!(ho_a, ho_b);
        assert!(vc_odd_rng.heap_bytes() <= 64);
    }
}

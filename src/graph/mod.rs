mod coloring;
mod gset;
mod objective;
mod rcm;

pub use coloring::{ColorClassRef, VertexColoring};
pub use gset::{
    detect_signed_torus_dimensions, generate_torus_edges, load_gset_file, load_gset_reader,
    write_torus_gset, EdgeList, TorusDim,
};
use gset::validate_weight_bounds;
#[cfg(feature = "torus-cert")]
pub(crate) use gset::{
    extract_torus_prefer_cuts, lookup_prefer_cut, lookup_prefer_cut_csr,
    validate_csr_deg4_buffers, verify_torus_bonds,
};
pub use objective::{CutValue, GraphObjective, IsingEnergy, ObjectiveConvention};
pub use rcm::{permute_bits_new_to_old, permute_bits_old_to_new};

use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_GRAPH_ID: AtomicU64 = AtomicU64::new(1);

pub(crate) const SIGN_BIT_U32: u32 = 1u32 << 31;
pub(crate) const INDEX_MASK_U32: u32 = 0x7FFF_FFFF;
pub const RCM_MIN_NODES: usize = 256;
pub const RCM_MAX_SPAN_INFLATION_RATIO: f64 = 10.0;


#[derive(Debug, Clone)]
pub enum Adjacency {
    UnitDeg4(Vec<[u32; 4]>),
    Csr {
        offsets: Vec<u32>,
        nbr_idx: Vec<u32>,
        nbr_w: Vec<i32>,
    },
}

#[derive(Debug, Clone)]
pub struct Graph {
    graph_id: u64,
    num_nodes: usize,
    num_words: usize,
    last_word_mask: u64,
    edges: Vec<(u32, u32, i32)>,
    fields: Vec<i32>,
    adj: Adjacency,
    min_degree: usize,
    max_degree: usize,
    weight_min: i32,
    weight_max: i32,
    field_min: i32,
    field_max: i32,
    nonzero_fields: usize,
    unit_weights: bool,
    weights_fit_i8: bool,
    total_edge_weight: i64,
}

impl Graph {
    pub fn from_edges(num_nodes: usize, edges: Vec<(u32, u32, i32)>) -> Result<Self, String> {
        Self::from_edges_inner(num_nodes, edges, Vec::new(), true)
    }

    pub fn from_edges_csr(num_nodes: usize, edges: Vec<(u32, u32, i32)>) -> Result<Self, String> {
        Self::from_edges_inner(num_nodes, edges, Vec::new(), false)
    }

    pub fn from_edges_and_fields(
        num_nodes: usize,
        edges: Vec<(u32, u32, i32)>,
        fields: Vec<i32>,
    ) -> Result<Self, String> {
        Self::from_edges_inner(num_nodes, edges, fields, true)
    }

    pub fn from_edges_and_fields_csr(
        num_nodes: usize,
        edges: Vec<(u32, u32, i32)>,
        fields: Vec<i32>,
    ) -> Result<Self, String> {
        Self::from_edges_inner(num_nodes, edges, fields, false)
    }

    pub fn validate_weight_bounds(
        sum_abs_w: i128,
        sum_abs_h: i128,
        total_edge_weight: i128,
    ) -> Result<(), String> {
        validate_weight_bounds(sum_abs_w, sum_abs_h, total_edge_weight)
    }

    fn from_edges_inner(
        num_nodes: usize,
        edges: Vec<(u32, u32, i32)>,
        fields_in: Vec<i32>,
        allow_unit_deg4: bool,
    ) -> Result<Self, String> {
        if num_nodes > INDEX_MASK_U32 as usize {
            return Err(format!(
                "num_nodes {} exceeds 31-bit vertex index limit {}",
                num_nodes, INDEX_MASK_U32
            ));
        }
        if !fields_in.is_empty() && fields_in.len() != num_nodes {
            return Err(format!(
                "fields length {} does not match num_nodes {}",
                fields_in.len(),
                num_nodes
            ));
        }

        let mut nonzero_fields = 0usize;
        let mut field_min = i32::MAX;
        let mut field_max = i32::MIN;
        let mut sum_abs_h = 0i128;
        for &h in &fields_in {
            if h != 0 {
                nonzero_fields += 1;
                sum_abs_h = sum_abs_h
                    .checked_add(i128::from(h.unsigned_abs()))
                    .ok_or_else(|| "field magnitude sum overflow".to_string())?;
            }
            if h < field_min {
                field_min = h;
            }
            if h > field_max {
                field_max = h;
            }
        }
        let fields = if nonzero_fields == 0 {
            drop(fields_in);
            field_min = 0;
            field_max = 0;
            Vec::new()
        } else {
            fields_in
        };
        let has_fields = !fields.is_empty();

        let mut degrees = vec![0u32; num_nodes];
        let mut unit_weights = true;
        let mut weights_fit_i8 = true;
        let mut weight_min = i32::MAX;
        let mut weight_max = i32::MIN;
        let mut total_edge_weight_i128 = 0i128;
        let mut sum_abs_w = 0i128;

        for &(u, v, w) in &edges {
            let ui = u as usize;
            let vi = v as usize;
            if ui >= num_nodes || vi >= num_nodes {
                return Err(format!(
                    "edge endpoint out of range 0..{}: ({}, {})",
                    num_nodes, u, v
                ));
            }
            if ui == vi {
                return Err(format!("self-loop detected on vertex {}", u));
            }
            degrees[ui] = degrees[ui]
                .checked_add(1)
                .ok_or_else(|| format!("degree overflow on vertex {}", u))?;
            degrees[vi] = degrees[vi]
                .checked_add(1)
                .ok_or_else(|| format!("degree overflow on vertex {}", v))?;
            if w != 1 && w != -1 {
                unit_weights = false;
            }
            if w < i32::from(i8::MIN) || w > i32::from(i8::MAX) {
                weights_fit_i8 = false;
            }
            if w < weight_min {
                weight_min = w;
            }
            if w > weight_max {
                weight_max = w;
            }
            total_edge_weight_i128 = total_edge_weight_i128
                .checked_add(i128::from(w))
                .ok_or_else(|| "total edge weight overflow".to_string())?;
            sum_abs_w = sum_abs_w
                .checked_add(i128::from(w.unsigned_abs()))
                .ok_or_else(|| "edge weight magnitude sum overflow".to_string())?;
        }
        validate_weight_bounds(sum_abs_w, sum_abs_h, total_edge_weight_i128)?;
        let total_edge_weight = i64::try_from(total_edge_weight_i128)
            .map_err(|_| "total edge weight i64 overflow".to_string())?;

        if edges.is_empty() {
            weight_min = 0;
            weight_max = 0;
        }

        let min_degree = degrees.iter().copied().min().unwrap_or(0) as usize;
        let max_degree = degrees.iter().copied().max().unwrap_or(0) as usize;

        let total_half_edges = edges
            .len()
            .checked_mul(2)
            .ok_or_else(|| "half-edge count overflow".to_string())?;
        if total_half_edges > u32::MAX as usize {
            return Err(format!(
                "half-edge count {} exceeds u32::MAX",
                total_half_edges
            ));
        }

        let is_unit_deg4 = allow_unit_deg4
            && !has_fields
            && num_nodes > 0
            && unit_weights
            && min_degree == 4
            && max_degree == 4;

        let adj = if is_unit_deg4 {
            drop(degrees);
            let mut adj4 = vec![[0u32; 4]; num_nodes];
            let mut counts = vec![0u8; num_nodes];
            for &(u, v, w) in &edges {
                let ui = u as usize;
                let vi = v as usize;
                let sign = if w < 0 { SIGN_BIT_U32 } else { 0 };
                let pu = counts[ui] as usize;
                counts[ui] += 1;
                adj4[ui][pu] = v | sign;
                let pv = counts[vi] as usize;
                counts[vi] += 1;
                adj4[vi][pv] = u | sign;
            }
            drop(counts);
            for (i, row) in adj4.iter_mut().enumerate() {
                row.sort_unstable_by_key(|&entry| entry & INDEX_MASK_U32);
                for win in row.windows(2) {
                    let a = win[0] & INDEX_MASK_U32;
                    let b = win[1] & INDEX_MASK_U32;
                    if a == b {
                        return Err(format!("duplicate undirected edge detected: ({}, {})", i, a));
                    }
                }
            }
            Adjacency::UnitDeg4(adj4)
        } else {
            let mut offsets = vec![0u32; num_nodes + 1];
            for i in 0..num_nodes {
                offsets[i + 1] = offsets[i] + degrees[i];
            }
            drop(degrees);
            let mut nbr_idx = vec![0u32; total_half_edges];
            let mut nbr_w = vec![0i32; total_half_edges];
            for &(u, v, w) in &edges {
                let ui = u as usize;
                let vi = v as usize;
                let pu = offsets[ui] as usize;
                offsets[ui] += 1;
                nbr_idx[pu] = v;
                nbr_w[pu] = w;
                let pv = offsets[vi] as usize;
                offsets[vi] += 1;
                nbr_idx[pv] = u;
                nbr_w[pv] = w;
            }
            if num_nodes > 0 {
                offsets.copy_within(0..num_nodes, 1);
                offsets[0] = 0;
            }
            let mut row_buf: Vec<(u32, i32)> = Vec::with_capacity(max_degree);
            for i in 0..num_nodes {
                let lo = offsets[i] as usize;
                let hi = offsets[i + 1] as usize;
                if hi - lo > 1 {
                    row_buf.clear();
                    for k in lo..hi {
                        row_buf.push((nbr_idx[k], nbr_w[k]));
                    }
                    row_buf.sort_unstable_by_key(|&(nbr, _)| nbr);
                    for win in row_buf.windows(2) {
                        if win[0].0 == win[1].0 {
                            return Err(format!(
                                "duplicate undirected edge detected: ({}, {})",
                                i, win[0].0
                            ));
                        }
                    }
                    for (k, &(nbr, w)) in (lo..hi).zip(row_buf.iter()) {
                        nbr_idx[k] = nbr;
                        nbr_w[k] = w;
                    }
                }
            }
            Adjacency::Csr {
                offsets,
                nbr_idx,
                nbr_w,
            }
        };

        let num_words = num_nodes.div_ceil(64);
        let rem = num_nodes & 63;
        let last_word_mask = if num_nodes == 0 {
            0
        } else if rem == 0 {
            u64::MAX
        } else {
            (1u64 << rem) - 1
        };

        Ok(Self {
            graph_id: NEXT_GRAPH_ID.fetch_add(1, Ordering::Relaxed),
            num_nodes,
            num_words,
            last_word_mask,
            edges,
            fields,
            adj,
            min_degree,
            max_degree,
            weight_min,
            weight_max,
            field_min,
            field_max,
            nonzero_fields,
            unit_weights,
            weights_fit_i8,
            total_edge_weight,
        })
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
    pub fn num_edges(&self) -> usize {
        self.edges.len()
    }

    #[inline]
    pub fn num_words(&self) -> usize {
        self.num_words
    }

    #[inline]
    pub fn last_word_mask(&self) -> u64 {
        self.last_word_mask
    }

    #[inline]
    pub fn edges(&self) -> &[(u32, u32, i32)] {
        &self.edges
    }

    #[inline]
    pub fn fields(&self) -> &[i32] {
        &self.fields
    }

    #[inline]
    pub fn has_fields(&self) -> bool {
        !self.fields.is_empty()
    }

    #[inline]
    pub fn field_at(&self, u: usize) -> i32 {
        if self.fields.is_empty() {
            0
        } else {
            self.fields[u]
        }
    }

    #[inline]
    pub fn field_min(&self) -> i32 {
        self.field_min
    }

    #[inline]
    pub fn field_max(&self) -> i32 {
        self.field_max
    }

    #[inline]
    pub fn nonzero_fields(&self) -> usize {
        self.nonzero_fields
    }

    #[inline]
    pub fn adj(&self) -> &Adjacency {
        &self.adj
    }

    #[inline]
    pub fn min_degree(&self) -> usize {
        self.min_degree
    }

    #[inline]
    pub fn max_degree(&self) -> usize {
        self.max_degree
    }

    #[inline]
    pub fn weight_min(&self) -> i32 {
        self.weight_min
    }

    #[inline]
    pub fn weight_max(&self) -> i32 {
        self.weight_max
    }

    #[inline]
    pub fn unit_weights(&self) -> bool {
        self.unit_weights
    }

    pub fn heap_bytes(&self) -> usize {
        let edges_bytes = self.edges.len() * std::mem::size_of::<(u32, u32, i32)>();
        let fields_bytes = self.fields.len() * std::mem::size_of::<i32>();
        let adj_bytes = match &self.adj {
            Adjacency::UnitDeg4(rows) => rows.len() * std::mem::size_of::<[u32; 4]>(),
            Adjacency::Csr {
                offsets,
                nbr_idx,
                nbr_w,
            } => {
                offsets.len() * std::mem::size_of::<u32>()
                    + nbr_idx.len() * std::mem::size_of::<u32>()
                    + nbr_w.len() * std::mem::size_of::<i32>()
            }
        };
        edges_bytes
            .saturating_add(fields_bytes)
            .saturating_add(adj_bytes)
    }

    #[inline]
    pub fn is_unit_weight_4_regular(&self) -> bool {
        !self.has_fields()
            && self.num_nodes > 0
            && self.unit_weights
            && self.min_degree == 4
            && self.max_degree == 4
    }

    #[inline]
    pub fn uses_unit_deg4_storage(&self) -> bool {
        matches!(self.adj, Adjacency::UnitDeg4(_))
    }

    #[inline]
    pub fn weights_fit_i8(&self) -> bool {
        self.weights_fit_i8
    }

    #[inline]
    pub fn total_edge_weight(&self) -> i64 {
        self.total_edge_weight
    }

    #[inline]
    pub fn objective_convention(&self) -> ObjectiveConvention {
        if self.fields.is_empty() {
            ObjectiveConvention::EdgeCut
        } else {
            ObjectiveConvention::FieldIsing2x
        }
    }

    #[inline]
    pub fn scale_pair_delta(&self, raw_pair_delta: i64) -> i64 {
        self.objective_convention().scale_pair_delta(raw_pair_delta)
    }

    #[inline]
    pub fn ising_energy_from_typed_objective(&self, objective: GraphObjective) -> IsingEnergy {
        self.objective_convention()
            .ising_energy_from_objective(self.total_edge_weight, objective)
    }

    #[inline]
    pub fn cut_value_from_objective(&self, objective: GraphObjective) -> Option<CutValue> {
        self.objective_convention()
            .cut_value_from_objective(objective)
    }

    #[inline]
    pub fn ising_energy_from_objective(&self, objective: i64) -> i64 {
        self.ising_energy_from_typed_objective(GraphObjective(objective))
            .raw()
    }

    pub fn evaluate_edge_cut_bits(&self, bits: &[u64]) -> CutValue {
        assert!(
            bits.len() >= self.num_words,
            "bits length {} < num_words {}",
            bits.len(),
            self.num_words
        );
        let mut pair_cut = 0i64;
        for &(u, v, w) in &self.edges {
            let ui = u as usize;
            let vi = v as usize;
            let su = (bits[ui >> 6] >> (ui & 63)) & 1;
            let sv = (bits[vi >> 6] >> (vi & 63)) & 1;
            if su != sv {
                pair_cut += i64::from(w);
            }
        }
        CutValue(pair_cut)
    }

    pub fn evaluate_objective_bits(&self, bits: &[u64]) -> GraphObjective {
        let pair_cut = self.evaluate_edge_cut_bits(bits).raw();
        if self.fields.is_empty() {
            GraphObjective(pair_cut)
        } else {
            let mut obj = pair_cut << 1;
            for (i, &h) in self.fields.iter().enumerate() {
                if h != 0 {
                    let si = (bits[i >> 6] >> (i & 63)) & 1;
                    obj += if si != 0 {
                        -i64::from(h)
                    } else {
                        i64::from(h)
                    };
                }
            }
            GraphObjective(obj)
        }
    }

    pub fn evaluate_ising_energy_bits(&self, bits: &[u64]) -> IsingEnergy {
        self.ising_energy_from_typed_objective(self.evaluate_objective_bits(bits))
    }

    pub fn calculate_cut_bits(&self, bits: &[u64]) -> i64 {
        self.evaluate_objective_bits(bits).raw()
    }

    pub fn mean_neighbor_span(&self) -> f64 {
        let mut span_sum = 0u64;
        let mut counted = 0usize;
        match &self.adj {
            Adjacency::UnitDeg4(adj4) => {
                for row in adj4 {
                    let lo = (row[0] & INDEX_MASK_U32) as u64;
                    let hi = (row[3] & INDEX_MASK_U32) as u64;
                    span_sum += hi.saturating_sub(lo);
                    counted += 1;
                }
            }
            Adjacency::Csr {
                offsets, nbr_idx, ..
            } => {
                for u in 0..self.num_nodes {
                    let lo = offsets[u] as usize;
                    let hi = offsets[u + 1] as usize;
                    if hi - lo >= 2 {
                        let min_nbr = nbr_idx[lo] as u64;
                        let max_nbr = nbr_idx[hi - 1] as u64;
                        span_sum += max_nbr.saturating_sub(min_nbr);
                        counted += 1;
                    }
                }
            }
        }
        if counted == 0 {
            0.0
        } else {
            (span_sum as f64) / (counted as f64)
        }
    }

    pub fn is_color_contiguous_and_tight(&self, coloring: &VertexColoring) -> bool {
        if !coloring.is_contiguous(self.num_nodes) {
            return false;
        }
        if self.num_nodes <= 64 {
            return true;
        }
        let tight_threshold = ((self.num_nodes as f64) * 0.125).clamp(64.0, 512.0);
        self.mean_neighbor_span() <= tight_threshold
    }

    pub fn should_rcm_reorder(&self, coloring: &VertexColoring) -> bool {
        self.num_nodes >= RCM_MIN_NODES && !self.is_color_contiguous_and_tight(coloring)
    }

    pub fn should_apply_rcm_for_span(orig_span: f64, rcm_span: f64) -> bool {
        !(orig_span > 0.0 && rcm_span > orig_span * RCM_MAX_SPAN_INFLATION_RATIO)
    }

    fn projected_mean_neighbor_span(&self, old_to_new: &[u32]) -> f64 {
        let mut span_sum = 0u64;
        let mut counted = 0usize;
        match &self.adj {
            Adjacency::UnitDeg4(adj4) => {
                for row in adj4 {
                    let mut lo = u32::MAX;
                    let mut hi = 0u32;
                    for &entry in row {
                        let nv = old_to_new[(entry & INDEX_MASK_U32) as usize];
                        if nv < lo {
                            lo = nv;
                        }
                        if nv > hi {
                            hi = nv;
                        }
                    }
                    span_sum += u64::from(hi.saturating_sub(lo));
                    counted += 1;
                }
            }
            Adjacency::Csr {
                offsets, nbr_idx, ..
            } => {
                for u in 0..self.num_nodes {
                    let lo_e = offsets[u] as usize;
                    let hi_e = offsets[u + 1] as usize;
                    if hi_e - lo_e >= 2 {
                        let mut min_nbr = u32::MAX;
                        let mut max_nbr = 0u32;
                        for &v in &nbr_idx[lo_e..hi_e] {
                            let nv = old_to_new[v as usize];
                            if nv < min_nbr {
                                min_nbr = nv;
                            }
                            if nv > max_nbr {
                                max_nbr = nv;
                            }
                        }
                        span_sum += u64::from(max_nbr.saturating_sub(min_nbr));
                        counted += 1;
                    }
                }
            }
        }
        if counted == 0 {
            0.0
        } else {
            (span_sum as f64) / (counted as f64)
        }
    }

    fn compute_color_contiguous_rcm_order(
        &self,
        coloring: &VertexColoring,
    ) -> (Vec<u32>, Vec<u32>) {
        let n = self.num_nodes;
        if n == 0 {
            return (Vec::new(), Vec::new());
        }
        assert!(n <= u32::MAX as usize, "num_nodes {} exceeds u32::MAX", n);

        let is_regular = self.min_degree == self.max_degree;
        let by_degree: Vec<u32> = if is_regular {
            Vec::new()
        } else {
            match &self.adj {
                Adjacency::UnitDeg4(_) => {
                    unreachable!("nonregular graph cannot use Adjacency::UnitDeg4")
                }
                Adjacency::Csr { offsets, .. } => {
                    let min_d = self.min_degree;
                    let span = self.max_degree - min_d + 1;
                    if span <= n {
                        let mut counts = vec![0u32; span];
                        for u in 0..n {
                            let d = (offsets[u + 1] - offsets[u]) as usize - min_d;
                            counts[d] += 1;
                        }
                        let mut acc = 0u32;
                        for c in &mut counts {
                            let cnt = *c;
                            *c = acc;
                            acc += cnt;
                        }
                        let mut sorted = vec![0u32; n];
                        for u in 0..n {
                            let d = (offsets[u + 1] - offsets[u]) as usize - min_d;
                            let pos = counts[d] as usize;
                            sorted[pos] = u as u32;
                            counts[d] = (pos + 1) as u32;
                        }
                        sorted
                    } else {
                        let mut sorted: Vec<u32> = (0..n as u32).collect();
                        sorted.sort_unstable_by(|&a, &b| {
                            let da = offsets[a as usize + 1] - offsets[a as usize];
                            let db = offsets[b as usize + 1] - offsets[b as usize];
                            da.cmp(&db).then_with(|| a.cmp(&b))
                        });
                        sorted
                    }
                }
            }
        };

        let num_words = n.div_ceil(64);
        let mut visited = vec![0u64; num_words];
        let mut rcm_order: Vec<u32> = Vec::with_capacity(n);
        let mut nbr_buf: Vec<(u32, u32)> = Vec::new();
        let mut deg_cursor = 0usize;

        while deg_cursor < n {
            let start = loop {
                if deg_cursor == n {
                    break None;
                }
                let cand = if is_regular {
                    deg_cursor as u32
                } else {
                    by_degree[deg_cursor]
                };
                deg_cursor += 1;
                let ci = cand as usize;
                if ((visited[ci >> 6] >> (ci & 63)) & 1) == 0 {
                    break Some(cand);
                }
            };
            let Some(start) = start else {
                break;
            };
            let si = start as usize;
            visited[si >> 6] |= 1u64 << (si & 63);
            let comp_start = rcm_order.len();
            rcm_order.push(start);
            let mut head = comp_start;

            while head < rcm_order.len() {
                let u = rcm_order[head] as usize;
                head += 1;
                match &self.adj {
                    Adjacency::UnitDeg4(adj4) => {
                        for &entry in &adj4[u] {
                            let v = entry & INDEX_MASK_U32;
                            let vi = v as usize;
                            if ((visited[vi >> 6] >> (vi & 63)) & 1) == 0 {
                                visited[vi >> 6] |= 1u64 << (vi & 63);
                                rcm_order.push(v);
                            }
                        }
                    }
                    Adjacency::Csr {
                        offsets, nbr_idx, ..
                    } => {
                        let lo = offsets[u] as usize;
                        let hi = offsets[u + 1] as usize;
                        if is_regular {
                            for &v in &nbr_idx[lo..hi] {
                                let vi = v as usize;
                                if ((visited[vi >> 6] >> (vi & 63)) & 1) == 0 {
                                    visited[vi >> 6] |= 1u64 << (vi & 63);
                                    rcm_order.push(v);
                                }
                            }
                        } else {
                            nbr_buf.clear();
                            for &v in &nbr_idx[lo..hi] {
                                let vi = v as usize;
                                if ((visited[vi >> 6] >> (vi & 63)) & 1) == 0 {
                                    let deg_v = offsets[vi + 1] - offsets[vi];
                                    nbr_buf.push((deg_v, v));
                                }
                            }
                            if nbr_buf.len() > 1 {
                                nbr_buf.sort_unstable();
                            }
                            for &(_, v) in &nbr_buf {
                                let vi = v as usize;
                                visited[vi >> 6] |= 1u64 << (vi & 63);
                                rcm_order.push(v);
                            }
                        }
                    }
                }
            }

            rcm_order[comp_start..].reverse();
        }

        drop(nbr_buf);
        drop(visited);
        drop(by_degree);
        debug_assert_eq!(rcm_order.len(), n);

        let num_colors = coloring.num_colors();
        assert!(
            u64::try_from(num_colors).expect("num_colors fits in u64")
                <= u64::from(u32::MAX) + 1,
            "num_colors {} exceeds u32::MAX + 1",
            num_colors
        );
        let mut color_offsets = Vec::with_capacity(num_colors);
        let mut acc = 0usize;
        for c in 0..num_colors {
            color_offsets.push(acc);
            acc += coloring.color_class(c).len();
        }
        debug_assert_eq!(acc, n);

        trait RcmColorIdx: Copy {
            fn from_usize(c: usize) -> Self;
            fn to_usize(self) -> usize;
        }
        impl RcmColorIdx for u8 {
            #[inline(always)]
            fn from_usize(c: usize) -> Self {
                c as u8
            }
            #[inline(always)]
            fn to_usize(self) -> usize {
                self as usize
            }
        }
        impl RcmColorIdx for u16 {
            #[inline(always)]
            fn from_usize(c: usize) -> Self {
                c as u16
            }
            #[inline(always)]
            fn to_usize(self) -> usize {
                self as usize
            }
        }
        impl RcmColorIdx for u32 {
            #[inline(always)]
            fn from_usize(c: usize) -> Self {
                c as u32
            }
            #[inline(always)]
            fn to_usize(self) -> usize {
                self as usize
            }
        }

        fn scatter_color_order<C: RcmColorIdx>(
            coloring: &VertexColoring,
            rcm_order: &[u32],
            color_offsets: &mut [usize],
            n: usize,
        ) -> Vec<u32> {
            let num_colors = coloring.num_colors();
            let mut vertex_color = vec![C::from_usize(0); n];
            for c in 0..num_colors {
                let c_val = C::from_usize(c);
                coloring.color_class(c).for_each_usize(|u| {
                    vertex_color[u] = c_val;
                });
            }
            let mut new_to_old = vec![0u32; n];
            for &old_u in rcm_order {
                let c = vertex_color[old_u as usize].to_usize();
                let pos = color_offsets[c];
                new_to_old[pos] = old_u;
                color_offsets[c] = pos + 1;
            }
            new_to_old
        }

        let new_to_old = if num_colors <= u8::MAX as usize + 1 {
            scatter_color_order::<u8>(coloring, &rcm_order, &mut color_offsets, n)
        } else if num_colors <= u16::MAX as usize + 1 {
            scatter_color_order::<u16>(coloring, &rcm_order, &mut color_offsets, n)
        } else {
            scatter_color_order::<u32>(coloring, &rcm_order, &mut color_offsets, n)
        };
        drop(color_offsets);
        drop(rcm_order);

        let mut old_to_new = vec![0u32; n];
        for (new_u, &old_u) in new_to_old.iter().enumerate() {
            old_to_new[old_u as usize] = new_u as u32;
        }
        (new_to_old, old_to_new)
    }

    pub fn reorder_color_contiguous_rcm(&self) -> (Graph, Vec<u32>) {
        let n = self.num_nodes;
        if n == 0 {
            return (self.clone(), Vec::new());
        }
        let coloring = VertexColoring::compute(self);
        let (new_to_old, old_to_new) = self.compute_color_contiguous_rcm_order(&coloring);
        drop(coloring);

        let mut new_edges = Vec::with_capacity(self.edges.len());
        for &(u, v, w) in &self.edges {
            let nu = old_to_new[u as usize];
            let nv = old_to_new[v as usize];
            if nu < nv {
                new_edges.push((nu, nv, w));
            } else {
                new_edges.push((nv, nu, w));
            }
        }
        drop(old_to_new);

        let new_fields = if self.fields.is_empty() {
            Vec::new()
        } else {
            new_to_old
                .iter()
                .map(|&old_u| self.fields[old_u as usize])
                .collect()
        };

        let allow_unit_deg4 = matches!(self.adj, Adjacency::UnitDeg4(_));
        let reordered = Graph::from_edges_inner(n, new_edges, new_fields, allow_unit_deg4)
            .expect("reordered graph must be valid");
        (reordered, new_to_old)
    }

    pub fn into_reordered_color_contiguous_rcm_guarded(
        mut self,
        coloring: &VertexColoring,
    ) -> (Graph, Option<Vec<u32>>) {
        if !self.should_rcm_reorder(coloring) {
            return (self, None);
        }
        let n = self.num_nodes;
        let (new_to_old, old_to_new) = self.compute_color_contiguous_rcm_order(coloring);
        let orig_span = self.mean_neighbor_span();
        let rcm_span = self.projected_mean_neighbor_span(&old_to_new);
        if !Self::should_apply_rcm_for_span(orig_span, rcm_span) {
            return (self, None);
        }

        let allow_unit_deg4 = matches!(self.adj, Adjacency::UnitDeg4(_));
        self.adj = Adjacency::UnitDeg4(Vec::new());

        let mut edges = std::mem::take(&mut self.edges);
        for (u, v, _) in &mut edges {
            let nu = old_to_new[*u as usize];
            let nv = old_to_new[*v as usize];
            if nu < nv {
                *u = nu;
                *v = nv;
            } else {
                *u = nv;
                *v = nu;
            }
        }
        drop(old_to_new);

        let old_fields = std::mem::take(&mut self.fields);
        let new_fields = if old_fields.is_empty() {
            Vec::new()
        } else {
            new_to_old
                .iter()
                .map(|&old_u| old_fields[old_u as usize])
                .collect()
        };
        drop(old_fields);

        let reordered = Graph::from_edges_inner(n, edges, new_fields, allow_unit_deg4)
            .expect("reordered graph must be valid");
        (reordered, Some(new_to_old))
    }
}


#[cfg(test)]
mod tests;

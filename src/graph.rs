use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_GRAPH_ID: AtomicU64 = AtomicU64::new(1);

pub const SIGN_BIT_U32: u32 = 1u32 << 31;
pub const INDEX_MASK_U32: u32 = 0x7FFF_FFFF;
pub const RCM_MIN_NODES: usize = 256;
pub const RCM_MAX_SPAN_INFLATION_RATIO: f64 = 10.0;

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[repr(transparent)]
#[serde(transparent)]
pub struct CutValue(pub i64);

impl CutValue {
    #[inline]
    pub const fn raw(self) -> i64 {
        self.0
    }
}

impl std::fmt::Display for CutValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[repr(transparent)]
#[serde(transparent)]
pub struct GraphObjective(pub i64);

impl GraphObjective {
    #[inline]
    pub const fn raw(self) -> i64 {
        self.0
    }
}

impl std::fmt::Display for GraphObjective {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[repr(transparent)]
#[serde(transparent)]
pub struct IsingEnergy(pub i64);

impl IsingEnergy {
    #[inline]
    pub const fn raw(self) -> i64 {
        self.0
    }
}

impl std::fmt::Display for IsingEnergy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ObjectiveConvention {
    EdgeCut,
    FieldIsing2x,
}

impl ObjectiveConvention {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            ObjectiveConvention::EdgeCut => "edge-cut",
            ObjectiveConvention::FieldIsing2x => "field-ising2x",
        }
    }

    #[inline]
    pub const fn scale_pair_delta(self, raw_pair_delta: i64) -> i64 {
        match self {
            ObjectiveConvention::EdgeCut => raw_pair_delta,
            ObjectiveConvention::FieldIsing2x => raw_pair_delta << 1,
        }
    }

    #[inline]
    pub const fn ising_energy_from_objective(
        self,
        total_edge_weight: i64,
        obj: GraphObjective,
    ) -> IsingEnergy {
        match self {
            ObjectiveConvention::EdgeCut => IsingEnergy(total_edge_weight - 2 * obj.0),
            ObjectiveConvention::FieldIsing2x => IsingEnergy(total_edge_weight - obj.0),
        }
    }

    #[inline]
    pub const fn cut_value_from_objective(self, obj: GraphObjective) -> Option<CutValue> {
        match self {
            ObjectiveConvention::EdgeCut => Some(CutValue(obj.0)),
            ObjectiveConvention::FieldIsing2x => None,
        }
    }
}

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

pub fn permute_bits_old_to_new(
    old_bits: &[u64],
    new_to_old: &[u32],
    last_word_mask: u64,
) -> Vec<u64> {
    let n = new_to_old.len();
    let num_words = n.div_ceil(64);
    assert!(old_bits.len() >= num_words);
    let mut out = vec![0u64; num_words];
    for (new_u, &old_u_u32) in new_to_old.iter().enumerate() {
        let old_u = old_u_u32 as usize;
        let bit = (old_bits[old_u >> 6] >> (old_u & 63)) & 1;
        out[new_u >> 6] |= bit << (new_u & 63);
    }
    if let Some(last) = out.last_mut() {
        *last &= last_word_mask;
    }
    out
}

pub fn permute_bits_new_to_old(
    new_bits: &[u64],
    new_to_old: &[u32],
    last_word_mask: u64,
) -> Vec<u64> {
    let n = new_to_old.len();
    let num_words = n.div_ceil(64);
    assert!(new_bits.len() >= num_words);
    let mut out = vec![0u64; num_words];
    for (new_u, &old_u_u32) in new_to_old.iter().enumerate() {
        let old_u = old_u_u32 as usize;
        let bit = (new_bits[new_u >> 6] >> (new_u & 63)) & 1;
        out[old_u >> 6] |= bit << (old_u & 63);
    }
    if let Some(last) = out.last_mut() {
        *last &= last_word_mask;
    }
    out
}

pub fn load_gset_file(path: &Path) -> Result<Graph, String> {
    let file = File::open(path)
        .map_err(|e| format!("failed to open GSET file '{}': {}", path.display(), e))?;
    let max_initial_edges = file.metadata().ok().and_then(|meta| {
        if meta.is_file() {
            Some(usize::try_from(meta.len() / 6).unwrap_or(usize::MAX))
        } else {
            None
        }
    });
    let reader = BufReader::with_capacity(64 * 1024, file);
    load_gset_reader_with_cap(reader, &path.display().to_string(), max_initial_edges)
}

pub fn load_gset_reader<R: BufRead>(reader: R, label: &str) -> Result<Graph, String> {
    load_gset_reader_with_cap(reader, label, None)
}

fn load_gset_reader_with_cap<R: BufRead>(
    mut reader: R,
    label: &str,
    max_initial_edges: Option<usize>,
) -> Result<Graph, String> {
    let mut line = String::with_capacity(128);
    let mut line_no = 0usize;
    let mut header: Option<(usize, usize)> = None;

    loop {
        line.clear();
        let n_read = reader
            .read_line(&mut line)
            .map_err(|e| format!("I/O error reading '{}': {}", label, e))?;
        if n_read == 0 {
            break;
        }
        line_no += 1;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let n_tok = parts
            .next()
            .ok_or_else(|| format!("missing N in header of '{}' line {}", label, line_no))?;
        let m_tok = parts
            .next()
            .ok_or_else(|| format!("missing M in header of '{}' line {}", label, line_no))?;
        if parts.next().is_some() {
            return Err(format!(
                "extra tokens in header of '{}' line {}",
                label, line_no
            ));
        }
        let n_i64: i64 = n_tok.parse().map_err(|e| {
            format!(
                "invalid node count '{}' in '{}' line {}: {}",
                n_tok, label, line_no, e
            )
        })?;
        let m_i64: i64 = m_tok.parse().map_err(|e| {
            format!(
                "invalid edge count '{}' in '{}' line {}: {}",
                m_tok, label, line_no, e
            )
        })?;
        if n_i64 < 0 || m_i64 < 0 {
            return Err(format!(
                "negative header (N={}, M={}) in '{}' line {}",
                n_i64, m_i64, label, line_no
            ));
        }
        header = Some((n_i64 as usize, m_i64 as usize));
        break;
    }

    let (num_nodes, declared_edges) =
        header.ok_or_else(|| format!("empty GSET input '{}'", label))?;
    if num_nodes > INDEX_MASK_U32 as usize {
        return Err(format!(
            "node count {} exceeds 31-bit index limit in '{}'",
            num_nodes, label
        ));
    }

    let n_u64 = num_nodes as u64;
    let max_valid_edges = (n_u64.saturating_mul(n_u64.saturating_sub(1)) / 2)
        .min(u64::from(u32::MAX / 2))
        .min(((isize::MAX as usize) / std::mem::size_of::<(u32, u32, i32)>()) as u64)
        as usize;
    let stream_cap = max_initial_edges.unwrap_or(1 << 24);
    let initial_cap = declared_edges.min(stream_cap).min(max_valid_edges);
    let mut edges: Vec<(u32, u32, i32)> = Vec::new();
    edges.try_reserve_exact(initial_cap).map_err(|e| {
        format!(
            "failed to allocate edge buffer ({} entries) for '{}': {}",
            initial_cap, label, e
        )
    })?;
    let mut fields: Vec<i32> = Vec::new();
    let mut field_entries = 0usize;
    loop {
        line.clear();
        let n_read = reader
            .read_line(&mut line)
            .map_err(|e| format!("I/O error reading '{}' line {}: {}", label, line_no + 1, e))?;
        if n_read == 0 {
            break;
        }
        line_no += 1;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let u_tok = parts
            .next()
            .ok_or_else(|| format!("missing u in '{}' line {}", label, line_no))?;
        let v_tok = parts
            .next()
            .ok_or_else(|| format!("missing v in '{}' line {}", label, line_no))?;
        let w_tok = parts
            .next()
            .ok_or_else(|| format!("missing w in '{}' line {}", label, line_no))?;
        if parts.next().is_some() {
            return Err(format!(
                "extra tokens on edge line {} in '{}'",
                line_no, label
            ));
        }
        let u_raw: i64 = u_tok.parse().map_err(|e| {
            format!(
                "invalid u '{}' in '{}' line {}: {}",
                u_tok, label, line_no, e
            )
        })?;
        let v_raw: i64 = v_tok.parse().map_err(|e| {
            format!(
                "invalid v '{}' in '{}' line {}: {}",
                v_tok, label, line_no, e
            )
        })?;
        let w_raw: i32 = w_tok.parse().map_err(|e| {
            format!(
                "invalid weight '{}' in '{}' line {}: {}",
                w_tok, label, line_no, e
            )
        })?;
        if u_raw < 1 || u_raw > num_nodes as i64 || v_raw < 1 || v_raw > num_nodes as i64 {
            return Err(format!(
                "vertex out of range 1..={} on line {} of '{}': ({}, {})",
                num_nodes, line_no, label, u_raw, v_raw
            ));
        }
        let u = (u_raw - 1) as u32;
        let v = (v_raw - 1) as u32;
        if u == v {
            if fields.is_empty() {
                fields.resize(num_nodes, 0);
            }
            let ui = u as usize;
            fields[ui] = fields[ui].checked_add(w_raw).ok_or_else(|| {
                format!(
                    "linear field overflow on vertex {} line {} of '{}'",
                    u_raw, line_no, label
                )
            })?;
            field_entries += 1;
        } else if u < v {
            edges.push((u, v, w_raw));
        } else {
            edges.push((v, u, w_raw));
        }
    }

    let total_entries = edges.len() + field_entries;
    if total_entries != declared_edges {
        return Err(format!(
            "entry count mismatch in '{}': header declared {}, parsed {} ({} edges + {} fields)",
            label,
            declared_edges,
            total_entries,
            edges.len(),
            field_entries
        ));
    }

    if edges.capacity() > edges.len()
        && (edges.len() <= (1 << 24) || edges.capacity() - edges.len() >= edges.len() / 2)
    {
        edges.shrink_to_fit();
    }

    Graph::from_edges_and_fields(num_nodes, edges, fields)
}

#[derive(Debug, Clone, Copy)]
pub enum ColorClassRef<'a> {
    Range { start: u32, len: u32 },
    Slice(&'a [u32]),
}

impl ColorClassRef<'_> {
    #[inline(always)]
    pub fn len(self) -> usize {
        match self {
            Self::Range { len, .. } => len as usize,
            Self::Slice(verts) => verts.len(),
        }
    }

    #[inline(always)]
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    #[inline(always)]
    pub fn for_each_usize(self, mut f: impl FnMut(usize)) {
        match self {
            Self::Range { start, len } => {
                let s = start as usize;
                let e = s + len as usize;
                for i in s..e {
                    f(i);
                }
            }
            Self::Slice(verts) => {
                for &u in verts {
                    f(u as usize);
                }
            }
        }
    }
}

fn expand_contiguous_ranges(ranges: &[(u32, u32)]) -> Vec<Vec<u32>> {
    ranges
        .iter()
        .map(|&(start, len)| (0..len).map(|k| start + k).collect())
        .collect()
}

#[derive(Debug)]
enum ColorClassLayout {
    Indexed(Vec<Vec<u32>>),
    ContiguousRanges {
        ranges: Vec<(u32, u32)>,
        cached_indexed: std::sync::OnceLock<Vec<Vec<u32>>>,
    },
}

impl Clone for ColorClassLayout {
    fn clone(&self) -> Self {
        match self {
            Self::Indexed(classes) => Self::Indexed(classes.clone()),
            Self::ContiguousRanges { ranges, .. } => Self::ContiguousRanges {
                ranges: ranges.clone(),
                cached_indexed: std::sync::OnceLock::new(),
            },
        }
    }
}

#[derive(Debug, Clone)]
pub struct VertexColoring {
    graph_id: u64,
    num_nodes: usize,
    is_bipartite: bool,
    layout: ColorClassLayout,
}

impl VertexColoring {
    pub fn compute(graph: &Graph) -> Self {
        let graph_id = graph.graph_id();
        let n = graph.num_nodes();
        if n == 0 {
            return Self {
                graph_id,
                num_nodes: 0,
                is_bipartite: true,
                layout: ColorClassLayout::Indexed(Vec::new()),
            };
        }
        if let Some(two_colors) = try_bfs_two_color(graph) {
            return Self {
                graph_id,
                num_nodes: n,
                is_bipartite: true,
                layout: ColorClassLayout::Indexed(two_colors),
            };
        }
        let greedy_colors = greedy_vertex_color(graph);
        Self {
            graph_id,
            num_nodes: n,
            is_bipartite: false,
            layout: ColorClassLayout::Indexed(greedy_colors),
        }
    }

    pub fn from_contiguous_ranges(
        graph_id: u64,
        num_nodes: usize,
        is_bipartite: bool,
        ranges: Vec<(u32, u32)>,
    ) -> Self {
        assert!(
            num_nodes <= u32::MAX as usize,
            "num_nodes {} exceeds u32::MAX",
            num_nodes
        );
        let mut expected = 0u64;
        for &(start, len) in &ranges {
            assert_eq!(
                u64::from(start),
                expected,
                "contiguous color ranges must partition 0..num_nodes without gaps or overlap"
            );
            expected = expected
                .checked_add(u64::from(len))
                .expect("contiguous color range length overflow");
        }
        assert_eq!(
            expected, num_nodes as u64,
            "contiguous color range total length must equal num_nodes"
        );
        Self {
            graph_id,
            num_nodes,
            is_bipartite,
            layout: ColorClassLayout::ContiguousRanges {
                ranges,
                cached_indexed: std::sync::OnceLock::new(),
            },
        }
    }

    pub fn to_rcm_contiguous_ranges(&self, new_graph_id: u64) -> Self {
        assert!(
            self.num_nodes <= u32::MAX as usize,
            "num_nodes {} exceeds u32::MAX",
            self.num_nodes
        );
        let num_colors = self.num_colors();
        let mut ranges = Vec::with_capacity(num_colors);
        let mut acc = 0u32;
        for c in 0..num_colors {
            let len = self.color_class(c).len() as u32;
            ranges.push((acc, len));
            acc = acc
                .checked_add(len)
                .expect("RCM contiguous color range overflow");
        }
        assert_eq!(acc as usize, self.num_nodes);
        Self {
            graph_id: new_graph_id,
            num_nodes: self.num_nodes,
            is_bipartite: self.is_bipartite,
            layout: ColorClassLayout::ContiguousRanges {
                ranges,
                cached_indexed: std::sync::OnceLock::new(),
            },
        }
    }

    pub fn detect_contiguous_ranges(&self) -> Option<Vec<(u32, u32)>> {
        match &self.layout {
            ColorClassLayout::ContiguousRanges { ranges, .. } => Some(ranges.clone()),
            ColorClassLayout::Indexed(classes) => {
                if self.num_nodes > u32::MAX as usize {
                    return None;
                }
                let mut ranges = Vec::with_capacity(classes.len());
                let mut expected = 0usize;
                for verts in classes {
                    let start = expected;
                    for &u in verts {
                        if u as usize != expected {
                            return None;
                        }
                        expected += 1;
                    }
                    ranges.push((start as u32, verts.len() as u32));
                }
                if expected == self.num_nodes {
                    Some(ranges)
                } else {
                    None
                }
            }
        }
    }

    pub fn into_compact_if_contiguous(self) -> Self {
        if matches!(self.layout, ColorClassLayout::ContiguousRanges { .. }) {
            return self;
        }
        if let Some(ranges) = self.detect_contiguous_ranges() {
            Self {
                graph_id: self.graph_id,
                num_nodes: self.num_nodes,
                is_bipartite: self.is_bipartite,
                layout: ColorClassLayout::ContiguousRanges {
                    ranges,
                    cached_indexed: std::sync::OnceLock::new(),
                },
            }
        } else {
            self
        }
    }

    pub fn ensure_indexed(&mut self) {
        if let ColorClassLayout::ContiguousRanges {
            ranges,
            cached_indexed,
        } = &mut self.layout
        {
            let classes = cached_indexed
                .take()
                .unwrap_or_else(|| expand_contiguous_ranges(ranges));
            self.layout = ColorClassLayout::Indexed(classes);
        }
    }

    pub fn colors_to_vec(&self) -> Vec<Vec<u32>> {
        match &self.layout {
            ColorClassLayout::Indexed(classes) => classes.clone(),
            ColorClassLayout::ContiguousRanges {
                ranges,
                cached_indexed,
            } => {
                if let Some(classes) = cached_indexed.get() {
                    classes.clone()
                } else {
                    expand_contiguous_ranges(ranges)
                }
            }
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
    pub fn is_stored_contiguous(&self) -> bool {
        matches!(self.layout, ColorClassLayout::ContiguousRanges { .. })
    }

    #[inline]
    pub fn contiguous_ranges(&self) -> Option<&[(u32, u32)]> {
        match &self.layout {
            ColorClassLayout::ContiguousRanges { ranges, .. } => Some(ranges.as_slice()),
            ColorClassLayout::Indexed(_) => None,
        }
    }

    #[inline]
    pub fn num_colors(&self) -> usize {
        match &self.layout {
            ColorClassLayout::Indexed(classes) => classes.len(),
            ColorClassLayout::ContiguousRanges { ranges, .. } => ranges.len(),
        }
    }

    #[inline]
    pub fn color_class(&self, color_idx: usize) -> ColorClassRef<'_> {
        match &self.layout {
            ColorClassLayout::Indexed(classes) => ColorClassRef::Slice(&classes[color_idx]),
            ColorClassLayout::ContiguousRanges { ranges, .. } => {
                let (start, len) = ranges[color_idx];
                ColorClassRef::Range { start, len }
            }
        }
    }

    #[inline]
    pub fn colors(&self) -> &[Vec<u32>] {
        match &self.layout {
            ColorClassLayout::Indexed(classes) => classes,
            ColorClassLayout::ContiguousRanges {
                ranges,
                cached_indexed,
            } => cached_indexed
                .get_or_init(|| expand_contiguous_ranges(ranges))
                .as_slice(),
        }
    }

    pub fn heap_bytes(&self) -> usize {
        match &self.layout {
            ColorClassLayout::Indexed(classes) => classes
                .iter()
                .map(|v| v.len() * std::mem::size_of::<u32>())
                .sum(),
            ColorClassLayout::ContiguousRanges {
                ranges,
                cached_indexed,
            } => {
                let base = ranges.len() * std::mem::size_of::<(u32, u32)>();
                let cached = cached_indexed.get().map_or(0, |classes| {
                    classes
                        .iter()
                        .map(|v| v.len() * std::mem::size_of::<u32>())
                        .sum()
                });
                base + cached
            }
        }
    }

    pub fn is_contiguous(&self, num_nodes: usize) -> bool {
        match &self.layout {
            ColorClassLayout::Indexed(classes) => {
                let mut expected = 0usize;
                for verts in classes {
                    for &u in verts {
                        if u as usize != expected {
                            return false;
                        }
                        expected += 1;
                    }
                }
                expected == num_nodes
            }
            ColorClassLayout::ContiguousRanges { ranges, .. } => {
                let mut expected = 0u64;
                for &(start, len) in ranges {
                    if u64::from(start) != expected {
                        return false;
                    }
                    expected += u64::from(len);
                }
                expected == num_nodes as u64
            }
        }
    }
}

fn try_bfs_two_color(graph: &Graph) -> Option<Vec<Vec<u32>>> {
    let n = graph.num_nodes();
    assert!(n <= u32::MAX as usize, "num_nodes {} exceeds u32::MAX", n);
    let mut color = vec![-1i8; n];
    let mut queue: VecDeque<u32> = VecDeque::new();
    let mut even_count = 0usize;

    for start in 0..n {
        if color[start] != -1 {
            continue;
        }
        color[start] = 0;
        even_count += 1;
        queue.push_back(start as u32);
        while let Some(u_u32) = queue.pop_front() {
            let u = u_u32 as usize;
            let next_c = 1 - color[u];
            match graph.adj() {
                Adjacency::UnitDeg4(adj4) => {
                    for &entry in &adj4[u] {
                        let v_u32 = entry & INDEX_MASK_U32;
                        let v = v_u32 as usize;
                        if color[v] == -1 {
                            color[v] = next_c;
                            if next_c == 0 {
                                even_count += 1;
                            }
                            queue.push_back(v_u32);
                        } else if color[v] != next_c {
                            return None;
                        }
                    }
                }
                Adjacency::Csr {
                    offsets, nbr_idx, ..
                } => {
                    let lo = offsets[u] as usize;
                    let hi = offsets[u + 1] as usize;
                    for &v_u32 in &nbr_idx[lo..hi] {
                        let v = v_u32 as usize;
                        if color[v] == -1 {
                            color[v] = next_c;
                            if next_c == 0 {
                                even_count += 1;
                            }
                            queue.push_back(v_u32);
                        } else if color[v] != next_c {
                            return None;
                        }
                    }
                }
            }
        }
    }
    drop(queue);

    let mut even = Vec::with_capacity(even_count);
    let mut odd = Vec::with_capacity(n - even_count);
    for (u, &c) in color.iter().enumerate() {
        if c == 0 {
            even.push(u as u32);
        } else {
            odd.push(u as u32);
        }
    }
    drop(color);
    let mut classes = Vec::with_capacity(2);
    if !even.is_empty() {
        classes.push(even);
    }
    if !odd.is_empty() {
        classes.push(odd);
    }
    Some(classes)
}

fn greedy_vertex_color(graph: &Graph) -> Vec<Vec<u32>> {
    let n = graph.num_nodes();
    let mut color = vec![u32::MAX; n];
    let mut num_colors = 0usize;
    let mut overflow_mark: Vec<u32> = Vec::new();
    let mut overflow_stamp = 0u32;

    match graph.adj() {
        Adjacency::UnitDeg4(adj4) => {
            for (u, row) in adj4.iter().enumerate() {
                let mut mask = 0u64;
                for &entry in row {
                    let cv = color[(entry & INDEX_MASK_U32) as usize];
                    if cv != u32::MAX {
                        debug_assert!(cv < 5);
                        mask |= 1u64 << cv;
                    }
                }
                let chosen = (!mask).trailing_zeros();
                color[u] = chosen;
                if (chosen as usize) + 1 > num_colors {
                    num_colors = (chosen as usize) + 1;
                }
            }
        }
        Adjacency::Csr {
            offsets, nbr_idx, ..
        } => {
            for u in 0..n {
                let mut mask = 0u64;
                let mut has_high = false;
                let lo = offsets[u] as usize;
                let hi = offsets[u + 1] as usize;
                for &v_u32 in &nbr_idx[lo..hi] {
                    let cv = color[v_u32 as usize];
                    if cv != u32::MAX {
                        if cv < 64 {
                            mask |= 1u64 << cv;
                        } else {
                            has_high = true;
                        }
                    }
                }

                let chosen = if mask != u64::MAX {
                    (!mask).trailing_zeros()
                } else {
                    overflow_stamp += 1;
                    if overflow_mark.len() < num_colors + 1 {
                        overflow_mark.resize(num_colors + 1, 0);
                    }
                    if has_high {
                        for &v_u32 in &nbr_idx[lo..hi] {
                            let cv = color[v_u32 as usize];
                            if cv != u32::MAX && cv >= 64 {
                                overflow_mark[cv as usize] = overflow_stamp;
                            }
                        }
                    }
                    let mut c = 64usize;
                    while c < overflow_mark.len() && overflow_mark[c] == overflow_stamp {
                        c += 1;
                    }
                    c as u32
                };

                color[u] = chosen;
                if (chosen as usize) + 1 > num_colors {
                    num_colors = (chosen as usize) + 1;
                }
            }
        }
    }

    drop(overflow_mark);
    let mut counts = vec![0usize; num_colors];
    for &c in &color {
        counts[c as usize] += 1;
    }
    let mut classes: Vec<Vec<u32>> = counts.into_iter().map(Vec::with_capacity).collect();
    for (u, &c) in color.iter().enumerate() {
        classes[c as usize].push(u as u32);
    }
    drop(color);
    classes
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TorusDim {
    D2,
    D3,
}

pub type EdgeList = Vec<(u32, u32, i32)>;

fn torus_dimensions(dim: TorusDim, length: usize) -> Result<(usize, usize), String> {
    if length < 3 {
        return Err(format!("torus side length must be >= 3, got {}", length));
    }
    match dim {
        TorusDim::D2 => {
            let n = length
                .checked_mul(length)
                .ok_or_else(|| "2D torus node count overflow".to_string())?;
            let m = n
                .checked_mul(2)
                .ok_or_else(|| "2D torus edge count overflow".to_string())?;
            if n > INDEX_MASK_U32 as usize {
                return Err(format!("2D torus node count {} exceeds index limit", n));
            }
            Ok((n, m))
        }
        TorusDim::D3 => {
            let l2 = length
                .checked_mul(length)
                .ok_or_else(|| "3D torus slice overflow".to_string())?;
            let n = l2
                .checked_mul(length)
                .ok_or_else(|| "3D torus node count overflow".to_string())?;
            let m = n
                .checked_mul(3)
                .ok_or_else(|| "3D torus edge count overflow".to_string())?;
            if n > INDEX_MASK_U32 as usize {
                return Err(format!("3D torus node count {} exceeds index limit", n));
            }
            Ok((n, m))
        }
    }
}

fn for_each_torus_edge<E, F>(
    dim: TorusDim,
    length: usize,
    seed: u64,
    mut emit: F,
) -> Result<(), E>
where
    F: FnMut(u32, u32, i32) -> Result<(), E>,
{
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    match dim {
        TorusDim::D2 => {
            for y in 0..length {
                let ny = (y + 1) % length;
                for x in 0..length {
                    let nx = (x + 1) % length;
                    let u = (y * length + x) as u32;
                    let vx = (y * length + nx) as u32;
                    let vy = (ny * length + x) as u32;
                    let wx = if rng.random::<bool>() { 1i32 } else { -1i32 };
                    let wy = if rng.random::<bool>() { 1i32 } else { -1i32 };
                    if u < vx {
                        emit(u, vx, wx)?;
                    } else {
                        emit(vx, u, wx)?;
                    }
                    if u < vy {
                        emit(u, vy, wy)?;
                    } else {
                        emit(vy, u, wy)?;
                    }
                }
            }
        }
        TorusDim::D3 => {
            let l2 = length * length;
            for z in 0..length {
                let nz = (z + 1) % length;
                for y in 0..length {
                    let ny = (y + 1) % length;
                    for x in 0..length {
                        let nx = (x + 1) % length;
                        let u = (z * l2 + y * length + x) as u32;
                        let vx = (z * l2 + y * length + nx) as u32;
                        let vy = (z * l2 + ny * length + x) as u32;
                        let vz = (nz * l2 + y * length + x) as u32;
                        for v in [vx, vy, vz] {
                            let w = if rng.random::<bool>() { 1i32 } else { -1i32 };
                            if u < v {
                                emit(u, v, w)?;
                            } else {
                                emit(v, u, w)?;
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

pub fn generate_torus_edges(
    dim: TorusDim,
    length: usize,
    seed: u64,
) -> Result<(usize, EdgeList), String> {
    let (n, m) = torus_dimensions(dim, length)?;
    let mut edges = Vec::with_capacity(m);
    let _ = for_each_torus_edge(dim, length, seed, |u, v, w| {
        edges.push((u, v, w));
        Ok::<(), ()>(())
    });
    Ok((n, edges))
}

pub fn write_torus_gset(
    path: &Path,
    dim: TorusDim,
    length: usize,
    seed: u64,
) -> Result<(usize, usize), String> {
    let (n, m) = torus_dimensions(dim, length)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "failed to create parent directory '{}': {}",
                    parent.display(),
                    e
                )
            })?;
        }
    }
    let file = File::create(path)
        .map_err(|e| format!("failed to create '{}': {}", path.display(), e))?;
    let mut writer = BufWriter::with_capacity(64 * 1024, file);
    writeln!(writer, "{} {}", n, m)
        .map_err(|e| format!("failed writing header to '{}': {}", path.display(), e))?;
    for_each_torus_edge(dim, length, seed, |u, v, w| {
        writeln!(writer, "{} {} {}", u + 1, v + 1, w)
            .map_err(|e| format!("failed writing edge to '{}': {}", path.display(), e))
    })?;
    writer
        .flush()
        .map_err(|e| format!("failed flushing '{}': {}", path.display(), e))?;
    Ok((n, m))
}

fn validate_weight_bounds(
    sum_abs_w: i128,
    sum_abs_h: i128,
    total_edge_weight: i128,
) -> Result<(), String> {
    if sum_abs_w < 0 || sum_abs_h < 0 {
        return Err("weight/field magnitude sums must be non-negative".to_string());
    }
    let max_abs_obj = sum_abs_w
        .checked_mul(2)
        .and_then(|v| v.checked_add(sum_abs_h))
        .ok_or_else(|| "objective weight bound overflow".to_string())?;
    if max_abs_obj > i128::from(i64::MAX) {
        return Err(format!(
            "weight/field magnitude bound {} exceeds i64::MAX",
            max_abs_obj
        ));
    }
    let max_abs_delta = sum_abs_w
        .checked_add(sum_abs_h)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| "objective delta bound overflow".to_string())?;
    if max_abs_delta > i128::from(i64::MAX) {
        return Err(format!(
            "objective delta magnitude bound {} exceeds i64::MAX",
            max_abs_delta
        ));
    }
    let min_e = total_edge_weight.checked_sub(max_abs_obj);
    let max_e = total_edge_weight.checked_add(max_abs_obj);
    match (min_e, max_e) {
        (Some(lo), Some(hi)) if lo >= i128::from(i64::MIN) && hi <= i128::from(i64::MAX) => Ok(()),
        _ => Err("ising energy range exceeds i64 bounds".to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn verify_valid_vertex_coloring(graph: &Graph, vc: &VertexColoring) {
        let mut assigned = vec![u32::MAX; graph.num_nodes()];
        for (c, verts) in vc.colors().iter().enumerate() {
            for w in verts.windows(2) {
                assert!(w[0] < w[1]);
            }
            for &u in verts {
                assert_eq!(assigned[u as usize], u32::MAX);
                assigned[u as usize] = c as u32;
            }
        }
        assert!(assigned.iter().all(|&c| c != u32::MAX));
        for &(u, v, _) in graph.edges() {
            assert_ne!(assigned[u as usize], assigned[v as usize]);
        }
    }

    #[test]
    fn streaming_gset_parser_validates_strictly() {
        let good = "\n 4 4 \n1 2 1\n2 3 -1\n3 4 2\n4 1 -2\n\n";
        let g = load_gset_reader(Cursor::new(good), "good").unwrap();
        assert_eq!(g.num_nodes(), 4);
        assert_eq!(g.num_edges(), 4);
        assert!(!g.unit_weights());
        assert!(!g.has_fields());
        assert!(g.weights_fit_i8());
        assert_eq!(g.weight_min(), -2);
        assert_eq!(g.weight_max(), 2);

        let with_field = "3 3\n1 2 1000\n2 2 -250\n2 2 50\n";
        let gf = load_gset_reader(Cursor::new(with_field), "with_field").unwrap();
        assert_eq!(gf.num_nodes(), 3);
        assert_eq!(gf.num_edges(), 1);
        assert!(gf.has_fields());
        assert!(!gf.weights_fit_i8());
        assert_eq!(gf.nonzero_fields(), 1);
        assert_eq!(gf.field_at(0), 0);
        assert_eq!(gf.field_at(1), -200);
        assert_eq!(gf.field_at(2), 0);
        assert_eq!(gf.field_min(), -200);
        assert_eq!(gf.field_max(), 0);
        assert_eq!(gf.calculate_cut_bits(&[0b001]), 2 * 1000 - 200);
        assert_eq!(gf.calculate_cut_bits(&[0b010]), 2 * 1000 + 200);
        assert_eq!(gf.calculate_cut_bits(&[0b000]), -200);
        assert_eq!(gf.calculate_cut_bits(&[0b011]), 200);
        assert_eq!(gf.ising_energy_from_objective(gf.calculate_cut_bits(&[0b001])), -800);
        assert_eq!(gf.ising_energy_from_objective(gf.calculate_cut_bits(&[0b010])), -1200);
        assert_eq!(gf.ising_energy_from_objective(gf.calculate_cut_bits(&[0b000])), 1200);
        assert_eq!(gf.ising_energy_from_objective(gf.calculate_cut_bits(&[0b011])), 800);

        let dup = "3 2\n1 2 1\n2 1 -1\n";
        assert!(load_gset_reader(Cursor::new(dup), "dup").is_err());

        let oob = "3 1\n1 4 1\n";
        assert!(load_gset_reader(Cursor::new(oob), "oob").is_err());

        let overflow_w = "3 1\n1 2 3000000000\n";
        assert!(load_gset_reader(Cursor::new(overflow_w), "overflow_w").is_err());

        assert!(Graph::from_edges(3, vec![(1, 1, 1)]).is_err());
    }

    #[test]
    fn vertex_coloring_handles_bipartite_and_odd_torus() {
        let (n_even, e_even) = generate_torus_edges(TorusDim::D2, 6, 42).unwrap();
        let g_even = Graph::from_edges(n_even, e_even).unwrap();
        assert!(matches!(g_even.adj(), Adjacency::UnitDeg4(_)));
        let vc_even = VertexColoring::compute(&g_even);
        assert!(vc_even.is_bipartite());
        assert_eq!(vc_even.num_colors(), 2);
        verify_valid_vertex_coloring(&g_even, &vc_even);

        let (n_odd, e_odd) = generate_torus_edges(TorusDim::D2, 5, 42).unwrap();
        let g_odd = Graph::from_edges(n_odd, e_odd).unwrap();
        let vc_odd = VertexColoring::compute(&g_odd);
        assert!(!vc_odd.is_bipartite());
        assert!(vc_odd.num_colors() >= 3);
        verify_valid_vertex_coloring(&g_odd, &vc_odd);

        let (n_3d, e_3d) = generate_torus_edges(TorusDim::D3, 4, 7).unwrap();
        let g_3d = Graph::from_edges(n_3d, e_3d).unwrap();
        assert_eq!(g_3d.min_degree(), 6);
        assert_eq!(g_3d.max_degree(), 6);
        let vc_3d = VertexColoring::compute(&g_3d);
        assert!(vc_3d.is_bipartite());
        assert_eq!(vc_3d.num_colors(), 2);
        verify_valid_vertex_coloring(&g_3d, &vc_3d);
    }

    #[test]
    fn torus_generator_is_deterministic() {
        let a = generate_torus_edges(TorusDim::D2, 8, 12345).unwrap();
        let b = generate_torus_edges(TorusDim::D2, 8, 12345).unwrap();
        assert_eq!(a, b);
    }

    fn reference_rcm_order(graph: &Graph, coloring: &VertexColoring) -> (Vec<u32>, Vec<u32>) {
        let n = graph.num_nodes();
        if n == 0 {
            return (Vec::new(), Vec::new());
        }
        let degrees: Vec<u32> = match graph.adj() {
            Adjacency::UnitDeg4(_) => vec![4u32; n],
            Adjacency::Csr { offsets, .. } => (0..n).map(|u| offsets[u + 1] - offsets[u]).collect(),
        };
        let mut by_degree: Vec<usize> = (0..n).collect();
        by_degree.sort_unstable_by(|&a, &b| degrees[a].cmp(&degrees[b]).then_with(|| a.cmp(&b)));

        let mut visited = vec![false; n];
        let mut rcm_order = Vec::with_capacity(n);
        let mut comp = Vec::new();
        let mut nbr_buf = Vec::new();
        let mut deg_cursor = 0usize;

        while deg_cursor < n {
            while deg_cursor < n && visited[by_degree[deg_cursor]] {
                deg_cursor += 1;
            }
            if deg_cursor == n {
                break;
            }
            let start = by_degree[deg_cursor];
            deg_cursor += 1;
            visited[start] = true;
            comp.clear();
            comp.push(start);
            let mut head = 0usize;

            while head < comp.len() {
                let u = comp[head];
                head += 1;
                nbr_buf.clear();
                match graph.adj() {
                    Adjacency::UnitDeg4(adj4) => {
                        for &entry in &adj4[u] {
                            let v = (entry & INDEX_MASK_U32) as usize;
                            if !visited[v] {
                                nbr_buf.push(v);
                            }
                        }
                    }
                    Adjacency::Csr {
                        offsets, nbr_idx, ..
                    } => {
                        let lo = offsets[u] as usize;
                        let hi = offsets[u + 1] as usize;
                        for &v_u32 in &nbr_idx[lo..hi] {
                            let v = v_u32 as usize;
                            if !visited[v] {
                                nbr_buf.push(v);
                            }
                        }
                    }
                }
                if nbr_buf.len() > 1 {
                    nbr_buf.sort_unstable_by(|&a, &b| {
                        degrees[a].cmp(&degrees[b]).then_with(|| a.cmp(&b))
                    });
                }
                for &v in &nbr_buf {
                    visited[v] = true;
                    comp.push(v);
                }
            }

            comp.reverse();
            rcm_order.extend_from_slice(&comp);
        }

        let mut vertex_color = vec![0usize; n];
        for (c, verts) in coloring.colors().iter().enumerate() {
            for &u in verts {
                vertex_color[u as usize] = c;
            }
        }
        let mut color_buckets: Vec<Vec<u32>> = coloring
            .colors()
            .iter()
            .map(|verts| Vec::with_capacity(verts.len()))
            .collect();
        for &old_u in &rcm_order {
            color_buckets[vertex_color[old_u]].push(old_u as u32);
        }
        let mut new_to_old = Vec::with_capacity(n);
        for bucket in &color_buckets {
            new_to_old.extend_from_slice(bucket);
        }
        let mut old_to_new = vec![0u32; n];
        for (new_u, &old_u) in new_to_old.iter().enumerate() {
            old_to_new[old_u as usize] = new_u as u32;
        }
        (new_to_old, old_to_new)
    }

    #[test]
    fn rcm_order_matches_reference_algorithm_exactly() {
        let g_empty = Graph::from_edges(0, Vec::new()).unwrap();
        let g_isolated = Graph::from_edges(7, Vec::new()).unwrap();

        let (n_even, e_even) = generate_torus_edges(TorusDim::D2, 10, 42).unwrap();
        let g_unit4 = Graph::from_edges(n_even, e_even.clone()).unwrap();
        let g_reg_csr = Graph::from_edges_csr(n_even, e_even).unwrap();

        let (n_odd, e_odd) = generate_torus_edges(TorusDim::D2, 9, 43).unwrap();
        let g_odd = Graph::from_edges(n_odd, e_odd).unwrap();

        let (n_3d, e_3d) = generate_torus_edges(TorusDim::D3, 4, 44).unwrap();
        let g_3d = Graph::from_edges(n_3d, e_3d).unwrap();

        let mut disc_edges = Vec::new();
        for i in 0..8u32 {
            disc_edges.push((i, (i + 1) % 8, 1));
        }
        disc_edges.push((0, 3, -2));
        disc_edges.push((2, 6, 3));
        for i in 12..25u32 {
            disc_edges.push((i, 12 + ((i - 12 + 1) % 13), -1));
        }
        disc_edges.push((12, 17, 4));
        disc_edges.push((13, 19, -5));
        let g_disc = Graph::from_edges(30, disc_edges).unwrap();

        let mut clique256_edges = Vec::with_capacity(256 * 255 / 2);
        for u in 0..256u32 {
            for v in (u + 1)..256u32 {
                clique256_edges.push((u, v, if ((u + v) & 1) == 0 { 1 } else { -1 }));
            }
        }
        let g_k256 = Graph::from_edges(256, clique256_edges).unwrap();

        let mut clique_edges = Vec::with_capacity(260 * 259 / 2);
        for u in 0..260u32 {
            for v in (u + 1)..260u32 {
                clique_edges.push((u, v, if ((u + v) & 1) == 0 { 1 } else { -1 }));
            }
        }
        let g_k260 = Graph::from_edges(260, clique_edges).unwrap();

        for (name, g) in [
            ("empty", g_empty),
            ("isolated", g_isolated),
            ("unit4", g_unit4),
            ("reg_csr", g_reg_csr),
            ("odd_torus", g_odd),
            ("3d_torus", g_3d),
            ("disconnected", g_disc),
            ("k256_exact_u8_boundary", g_k256),
            ("k260_over_256_colors", g_k260),
        ] {
            let vc = VertexColoring::compute(&g);
            if name == "k256_exact_u8_boundary" {
                assert_eq!(vc.num_colors(), 256);
            }
            if name == "k260_over_256_colors" {
                assert_eq!(vc.num_colors(), 260);
            }
            let actual = g.compute_color_contiguous_rcm_order(&vc);
            let expected = reference_rcm_order(&g, &vc);
            assert_eq!(actual, expected, "RCM permutation mismatch on {}", name);
        }
    }

    #[test]
    fn write_torus_gset_matches_generate_torus_edges_byte_for_byte() {
        let base_dir = std::env::temp_dir().join(format!(
            "phaseloom_stream_gset_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base_dir);
        std::fs::create_dir_all(&base_dir).unwrap();

        let cases = [
            ("d2_l3", TorusDim::D2, 3usize, 11u64),
            ("d2_l11", TorusDim::D2, 11usize, 999u64),
            ("d2_l16", TorusDim::D2, 16usize, 4242u64),
            ("d3_l3", TorusDim::D3, 3usize, 77u64),
            ("d3_l5", TorusDim::D3, 5usize, 888u64),
        ];

        for (tag, dim, length, seed) in cases {
            let path = base_dir.join(format!("{}.txt", tag));
            let (n_written, m_written) = write_torus_gset(&path, dim, length, seed).unwrap();
            let (n_gen, edges_gen) = generate_torus_edges(dim, length, seed).unwrap();
            assert_eq!(n_written, n_gen);
            assert_eq!(m_written, edges_gen.len());

            let mut expected = String::new();
            use std::fmt::Write as _;
            writeln!(&mut expected, "{} {}", n_gen, edges_gen.len()).unwrap();
            for &(u, v, w) in &edges_gen {
                writeln!(&mut expected, "{} {} {}", u + 1, v + 1, w).unwrap();
            }
            let written_bytes = std::fs::read(&path).unwrap();
            assert_eq!(
                written_bytes,
                expected.as_bytes(),
                "byte-for-byte mismatch on {}",
                tag
            );

            let loaded = load_gset_file(&path).unwrap();
            assert_eq!(loaded.num_nodes(), n_gen);
            assert_eq!(loaded.edges(), edges_gen.as_slice());
            assert_eq!(loaded.edges.capacity(), loaded.edges.len());
        }

        let bad_path = base_dir.join("should_not_exist.txt");
        assert!(write_torus_gset(&bad_path, TorusDim::D2, 2, 1).is_err());
        assert!(!bad_path.exists());

        let _ = std::fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn load_gset_file_bounds_preallocation_and_shrinks_excess_capacity() {
        let base_dir = std::env::temp_dir().join(format!(
            "phaseloom_gset_cap_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base_dir);
        std::fs::create_dir_all(&base_dir).unwrap();

        let no_newline_path = base_dir.join("no_newline.txt");
        std::fs::write(&no_newline_path, "2 1\n1 2 1").unwrap();
        let g_no_nl = load_gset_file(&no_newline_path).unwrap();
        assert_eq!(g_no_nl.num_nodes(), 2);
        assert_eq!(g_no_nl.edges(), &[(0, 1, 1)]);
        assert_eq!(g_no_nl.edges.capacity(), g_no_nl.edges.len());

        let fields_path = base_dir.join("with_fields.txt");
        std::fs::write(
            &fields_path,
            "4 5\n1 2 3\n2 3 -4\n1 1 10\n2 2 -20\n4 4 30\n",
        )
        .unwrap();
        let g_fields = load_gset_file(&fields_path).unwrap();
        assert_eq!(g_fields.num_edges(), 2);
        assert_eq!(g_fields.edges.capacity(), g_fields.edges.len());
        assert_eq!(g_fields.fields(), &[10, -20, 0, 30]);

        let malicious_path = base_dir.join("malicious.txt");
        std::fs::write(&malicious_path, "4 1000000000\n1 2 1\n").unwrap();
        assert!(load_gset_file(&malicious_path).is_err());

        let zero_edges_path = base_dir.join("zero.txt");
        std::fs::write(&zero_edges_path, "5 0\n").unwrap();
        let g_zero = load_gset_file(&zero_edges_path).unwrap();
        assert_eq!(g_zero.num_nodes(), 5);
        assert_eq!(g_zero.num_edges(), 0);
        assert_eq!(g_zero.edges.capacity(), 0);

        let reader_fields = "4 4\n1 2 1\n1 1 5\n2 2 -3\n3 3 7\n";
        let g_rf = load_gset_reader(Cursor::new(reader_fields), "reader_fields").unwrap();
        assert_eq!(g_rf.num_edges(), 1);
        assert_eq!(g_rf.edges.capacity(), g_rf.edges.len());

        let _ = std::fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn try_bfs_two_color_u32_queue_handles_disconnected_and_cycles() {
        let mut bip_edges = Vec::new();
        for i in 0..6u32 {
            bip_edges.push((i, (i + 1) % 6, 1));
        }
        bip_edges.push((10, 11, -1));
        bip_edges.push((11, 12, 1));
        let g_bip = Graph::from_edges(15, bip_edges).unwrap();
        let vc_bip = VertexColoring::compute(&g_bip);
        assert!(vc_bip.is_bipartite());
        assert_eq!(vc_bip.num_colors(), 2);
        verify_valid_vertex_coloring(&g_bip, &vc_bip);

        let odd_edges = vec![(0, 1, 1), (1, 2, 1), (2, 0, 1), (4, 5, 1)];
        let g_odd = Graph::from_edges(6, odd_edges).unwrap();
        let vc_odd = VertexColoring::compute(&g_odd);
        assert!(!vc_odd.is_bipartite());
        verify_valid_vertex_coloring(&g_odd, &vc_odd);

        let star_edges: Vec<(u32, u32, i32)> = (1..=50u32).map(|v| (0, v, 1)).collect();
        let g_star = Graph::from_edges(51, star_edges).unwrap();
        let vc_star = VertexColoring::compute(&g_star);
        assert!(vc_star.is_bipartite());
        assert_eq!(vc_star.colors().len(), 2);
        assert_eq!(vc_star.colors()[0].len(), 1);
        assert_eq!(vc_star.colors()[0].capacity(), 1);
        assert_eq!(vc_star.colors()[1].len(), 50);
        assert_eq!(vc_star.colors()[1].capacity(), 50);
        verify_valid_vertex_coloring(&g_star, &vc_star);

        let (n_o5, e_o5) = generate_torus_edges(TorusDim::D2, 11, 55).unwrap();
        let g_o5 = Graph::from_edges(n_o5, e_o5).unwrap();
        let vc_o5 = VertexColoring::compute(&g_o5);
        assert!(!vc_o5.is_bipartite());
        for cls in vc_o5.colors() {
            assert_eq!(cls.capacity(), cls.len());
        }
    }

    #[test]
    fn rcm_reorder_and_guarded_preserve_nonzero_fields_and_drop_zero_fields() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 18, 707).unwrap();
        let g_zero_fields = Graph::from_edges_and_fields(n, edges.clone(), vec![0i32; n]).unwrap();
        assert!(!g_zero_fields.has_fields());
        assert!(g_zero_fields.fields().is_empty());

        let fields: Vec<i32> = (0..n).map(|i| ((i as i32 * 37) % 101) - 50).collect();
        let g = Graph::from_edges_and_fields(n, edges, fields.clone()).unwrap();
        assert!(g.has_fields());

        let (reord_ref, map_ref) = g.reorder_color_contiguous_rcm();
        assert_eq!(reord_ref.fields().len(), n);
        for (new_u, &old_u) in map_ref.iter().enumerate() {
            assert_eq!(reord_ref.field_at(new_u), fields[old_u as usize]);
        }

        let vc = VertexColoring::compute(&g);
        assert!(g.should_rcm_reorder(&vc));
        let (reord_guarded, maybe_map) = g
            .clone()
            .into_reordered_color_contiguous_rcm_guarded(&vc);
        let map_guarded = maybe_map.expect("guarded RCM should apply to L=18 torus with fields");
        assert_eq!(map_guarded, map_ref);
        assert_eq!(reord_guarded.fields(), reord_ref.fields());
        assert_eq!(reord_guarded.edges(), reord_ref.edges());

        let mut rng = ChaCha8Rng::seed_from_u64(808);
        for _ in 0..8 {
            let mut old_bits = vec![0u64; g.num_words()];
            for w in &mut old_bits {
                *w = rng.random();
            }
            if let Some(last) = old_bits.last_mut() {
                *last &= g.last_word_mask();
            }
            let new_bits = permute_bits_old_to_new(&old_bits, &map_guarded, g.last_word_mask());
            let c_orig = g.calculate_cut_bits(&old_bits);
            let c_reord = reord_guarded.calculate_cut_bits(&new_bits);
            assert_eq!(c_orig, c_reord);
            assert_eq!(
                g.ising_energy_from_objective(c_orig),
                reord_guarded.ising_energy_from_objective(c_reord)
            );
        }
    }

    #[test]
    fn small_n_field_heavy_and_dos_gset_headers_bound_capacity() {
        let mut field_heavy = String::from("4 202\n1 2 5\n3 4 -7\n");
        for i in 0..200 {
            let v = (i % 4) + 1;
            field_heavy.push_str(&format!("{} {} 1\n", v, v));
        }
        let g = load_gset_reader_with_cap(
            Cursor::new(field_heavy.as_str()),
            "field_heavy",
            Some(10_000_000),
        )
        .unwrap();
        assert_eq!(g.num_nodes(), 4);
        assert_eq!(g.num_edges(), 2);
        assert_eq!(g.edges.capacity(), g.edges.len());
        assert_eq!(g.fields(), &[50, 50, 50, 50]);

        let huge_decl_small_n = "4 1000000000\n1 2 1\n";
        assert!(load_gset_reader_with_cap(
            Cursor::new(huge_decl_small_n),
            "dos_small_n",
            Some(usize::MAX),
        )
        .is_err());

        let zero_n_huge_decl = "0 1000000000\n";
        assert!(load_gset_reader_with_cap(
            Cursor::new(zero_n_huge_decl),
            "dos_zero_n",
            Some(usize::MAX),
        )
        .is_err());
    }

    #[test]
    fn csr_inplace_offsets_cursor_restores_exact_adjacency_across_edge_cases() {
        let g_empty = Graph::from_edges_csr(0, Vec::new()).unwrap();
        match g_empty.adj() {
            Adjacency::Csr {
                offsets,
                nbr_idx,
                nbr_w,
            } => {
                assert_eq!(offsets, &[0]);
                assert!(nbr_idx.is_empty());
                assert!(nbr_w.is_empty());
            }
            Adjacency::UnitDeg4(_) => panic!("expected CSR"),
        }

        let g_iso = Graph::from_edges_csr(5, Vec::new()).unwrap();
        match g_iso.adj() {
            Adjacency::Csr {
                offsets,
                nbr_idx,
                nbr_w,
            } => {
                assert_eq!(offsets, &[0, 0, 0, 0, 0, 0]);
                assert!(nbr_idx.is_empty());
                assert!(nbr_w.is_empty());
            }
            Adjacency::UnitDeg4(_) => panic!("expected CSR"),
        }

        let mixed_edges = vec![(0, 3, -5), (1, 3, 2), (1, 4, 7), (4, 6, -9)];
        let g_mixed = Graph::from_edges_csr(8, mixed_edges.clone()).unwrap();
        match g_mixed.adj() {
            Adjacency::Csr {
                offsets,
                nbr_idx,
                nbr_w,
            } => {
                assert_eq!(offsets, &[0, 1, 3, 3, 5, 7, 7, 8, 8]);
                assert_eq!(nbr_idx, &[3, 3, 4, 0, 1, 1, 6, 4]);
                assert_eq!(nbr_w, &[-5, 2, 7, -5, 2, 7, -9, -9]);
            }
            Adjacency::UnitDeg4(_) => panic!("expected CSR"),
        }

        let (n_2d, e_2d) = generate_torus_edges(TorusDim::D2, 8, 314).unwrap();
        let g_u4 = Graph::from_edges(n_2d, e_2d.clone()).unwrap();
        let g_csr = Graph::from_edges_csr(n_2d, e_2d).unwrap();
        match (g_u4.adj(), g_csr.adj()) {
            (
                Adjacency::UnitDeg4(adj4),
                Adjacency::Csr {
                    offsets,
                    nbr_idx,
                    nbr_w,
                },
            ) => {
                for u in 0..n_2d {
                    let lo = offsets[u] as usize;
                    let hi = offsets[u + 1] as usize;
                    assert_eq!(hi - lo, 4);
                    for (k, &entry) in adj4[u].iter().enumerate() {
                        assert_eq!(nbr_idx[lo + k], entry & INDEX_MASK_U32);
                        let expected_w = if (entry & SIGN_BIT_U32) != 0 { -1 } else { 1 };
                        assert_eq!(nbr_w[lo + k], expected_w);
                    }
                }
            }
            _ => panic!("expected UnitDeg4 and Csr"),
        }
    }

    #[test]
    fn weight_bounds_reject_i64_objective_and_energy_overflow() {
        let half = i128::from(i64::MAX) / 2;
        assert!(validate_weight_bounds(half, 0, 0).is_ok());
        assert!(validate_weight_bounds(half + 1, 0, 0).is_err());
        assert!(validate_weight_bounds(half, 2, 0).is_err());
        assert!(validate_weight_bounds(half, 1, 0).is_err());
        assert!(validate_weight_bounds(half - 1, 1, 0).is_ok());
        assert!(validate_weight_bounds(10, 0, i128::from(i64::MAX) - 9).is_err());
        assert!(validate_weight_bounds(10, 0, i128::from(i64::MIN) + 9).is_err());
        assert!(validate_weight_bounds(10, 0, i128::from(i64::MAX) - 20).is_ok());
        let g = Graph::from_edges_and_fields(
            3,
            vec![(0, 1, i32::MAX), (1, 2, i32::MIN)],
            vec![i32::MAX, 0, i32::MIN],
        )
        .unwrap();
        let c0 = g.calculate_cut_bits(&[0]);
        let c1 = g.calculate_cut_bits(&[1]);
        let _ = g.ising_energy_from_objective(c0);
        let _ = g.ising_energy_from_objective(c1);
    }

    #[test]
    fn rcm_contiguous_ranges_match_recomputed_coloring_and_roundtrip() {
        let g_empty = Graph::from_edges(0, Vec::new()).unwrap();
        let g_iso = Graph::from_edges(12, Vec::new()).unwrap();
        let (n_even, e_even) = generate_torus_edges(TorusDim::D2, 16, 17).unwrap();
        let g_even = Graph::from_edges(n_even, e_even).unwrap();
        let (n_odd, e_odd) = generate_torus_edges(TorusDim::D2, 15, 19).unwrap();
        let g_odd = Graph::from_edges(n_odd, e_odd).unwrap();
        let (n_3d, e_3d) = generate_torus_edges(TorusDim::D3, 6, 23).unwrap();
        let g_3d = Graph::from_edges(n_3d, e_3d).unwrap();

        let mut disc_edges = Vec::new();
        for i in 0..8u32 {
            disc_edges.push((i, (i + 1) % 8, 1));
        }
        disc_edges.push((0, 3, -1));
        for i in 10..19u32 {
            disc_edges.push((i, 10 + ((i - 10 + 1) % 9), -1));
        }
        let g_disc = Graph::from_edges(24, disc_edges).unwrap();

        for (name, g) in [
            ("empty", g_empty),
            ("isolated", g_iso),
            ("even_2d", g_even),
            ("odd_2d", g_odd),
            ("even_3d", g_3d),
            ("disconnected", g_disc),
        ] {
            let vc = VertexColoring::compute(&g);
            let (reord, _map) = g.reorder_color_contiguous_rcm();
            let vc_recomp = VertexColoring::compute(&reord);
            let vc_direct = vc.to_rcm_contiguous_ranges(reord.graph_id());
            assert!(vc_direct.is_stored_contiguous(), "{}", name);
            assert!(vc_direct.is_contiguous(reord.num_nodes()), "{}", name);
            assert_eq!(vc_direct.is_bipartite(), vc_recomp.is_bipartite(), "{}", name);
            assert_eq!(
                vc_direct.contiguous_ranges().unwrap(),
                vc_recomp.detect_contiguous_ranges().unwrap().as_slice(),
                "{}",
                name
            );
            assert_eq!(
                vc_direct.num_colors() * std::mem::size_of::<(u32, u32)>(),
                vc_direct.heap_bytes(),
                "{}",
                name
            );
            let mut round = vc_direct.clone();
            round.ensure_indexed();
            assert!(!round.is_stored_contiguous(), "{}", name);
            assert_eq!(round.colors(), vc_recomp.colors(), "{}", name);
            let compact = round.into_compact_if_contiguous();
            assert!(compact.is_stored_contiguous(), "{}", name);
            assert_eq!(
                compact.contiguous_ranges(),
                vc_direct.contiguous_ranges(),
                "{}",
                name
            );
            let _ = reord.compute_color_contiguous_rcm_order(&vc_direct);
        }
    }

    #[test]
    fn contiguous_ranges_lazy_colors_clone_reset_and_empty_class() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 6, 71).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        let (reord, _) = g.reorder_color_contiguous_rcm();
        let vc_idx = VertexColoring::compute(&reord);
        let vc_rng = VertexColoring::compute(&g).to_rcm_contiguous_ranges(reord.graph_id());
        assert_eq!(vc_rng.heap_bytes(), 2 * std::mem::size_of::<(u32, u32)>());
        assert_eq!(vc_rng.colors(), vc_idx.colors());
        let expected_cached =
            vc_rng.heap_bytes();
        assert!(expected_cached > 2 * std::mem::size_of::<(u32, u32)>());
        let cloned = vc_rng.clone();
        assert_eq!(cloned.heap_bytes(), 2 * std::mem::size_of::<(u32, u32)>());

        let vc_with_empty = VertexColoring::from_contiguous_ranges(
            reord.graph_id(),
            n,
            true,
            vec![(0, 18), (18, 0), (18, 18)],
        );
        assert_eq!(vc_with_empty.num_colors(), 3);
        assert_eq!(vc_with_empty.colors()[1].len(), 0);
        assert_eq!(vc_with_empty.colors()[2].len(), 18);
        assert!(vc_with_empty.is_contiguous(n));
    }

    #[test]
    fn rcm_guarded_handles_more_than_65536_contiguous_ranges() {
        let half = 1_000usize;
        let n = half * 2;
        let mut edges = Vec::with_capacity(half * 2);
        for i in 0..half {
            let u = i as u32;
            let v0 = (half + ((i * 73) % half)) as u32;
            let v1 = (half + ((i * 73 + 500) % half)) as u32;
            edges.push((u, v0, 1));
            edges.push((u, v1, 1));
        }
        let g = Graph::from_edges(n, edges).unwrap();
        let mut ranges = vec![(0u32, 0u32); 65_536];
        ranges.push((0, half as u32));
        ranges.push((half as u32, half as u32));
        let vc = VertexColoring::from_contiguous_ranges(g.graph_id(), n, true, ranges);
        assert_eq!(vc.num_colors(), 65_538);
        assert!(g.should_rcm_reorder(&vc));
        let (_out_g, _perm) = g.into_reordered_color_contiguous_rcm_guarded(&vc);
    }
}

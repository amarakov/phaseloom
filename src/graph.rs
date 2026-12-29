use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

pub const SIGN_BIT_U32: u32 = 1u32 << 31;
pub const INDEX_MASK_U32: u32 = 0x7FFF_FFFF;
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
        for &h in &fields_in {
            if h != 0 {
                nonzero_fields += 1;
            }
            if h < field_min {
                field_min = h;
            }
            if h > field_max {
                field_max = h;
            }
        }
        let fields = if nonzero_fields == 0 {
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
        let mut total_edge_weight = 0i64;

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
            total_edge_weight = total_edge_weight
                .checked_add(i64::from(w))
                .ok_or_else(|| "total edge weight i64 overflow".to_string())?;
        }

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
            let mut cursor = offsets[..num_nodes].to_vec();
            let mut nbr_idx = vec![0u32; total_half_edges];
            let mut nbr_w = vec![0i32; total_half_edges];
            for &(u, v, w) in &edges {
                let ui = u as usize;
                let vi = v as usize;
                let pu = cursor[ui] as usize;
                cursor[ui] += 1;
                nbr_idx[pu] = v;
                nbr_w[pu] = w;
                let pv = cursor[vi] as usize;
                cursor[vi] += 1;
                nbr_idx[pv] = u;
                nbr_w[pv] = w;
            }
            drop(cursor);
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

    #[inline]
    pub fn weights_fit_i8(&self) -> bool {
        self.weights_fit_i8
    }

    #[inline]
    pub fn total_edge_weight(&self) -> i64 {
        self.total_edge_weight
    }

    #[inline]
    pub fn ising_energy_from_objective(&self, objective: i64) -> i64 {
        if self.fields.is_empty() {
            self.total_edge_weight - 2 * objective
        } else {
            self.total_edge_weight - objective
        }
    }

    pub fn calculate_cut_bits(&self, bits: &[u64]) -> i64 {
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
        if self.fields.is_empty() {
            pair_cut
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
            obj
        }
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
    ) -> (Vec<usize>, Vec<u32>) {
        let n = self.num_nodes;
        if n == 0 {
            return (Vec::new(), Vec::new());
        }

        let degrees: Vec<u32> = match &self.adj {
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
                match &self.adj {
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

        debug_assert_eq!(rcm_order.len(), n);

        let mut vertex_color = vec![0usize; n];
        for (c, verts) in coloring.colors().iter().enumerate() {
            for &u in verts {
                vertex_color[u as usize] = c;
            }
        }

        let mut color_buckets: Vec<Vec<usize>> = coloring
            .colors()
            .iter()
            .map(|verts| Vec::with_capacity(verts.len()))
            .collect();
        for &old_u in &rcm_order {
            color_buckets[vertex_color[old_u]].push(old_u);
        }

        let mut new_to_old = Vec::with_capacity(n);
        for bucket in &color_buckets {
            new_to_old.extend_from_slice(bucket);
        }
        debug_assert_eq!(new_to_old.len(), n);

        let mut old_to_new = vec![0u32; n];
        for (new_u, &old_u) in new_to_old.iter().enumerate() {
            old_to_new[old_u] = new_u as u32;
        }
        (new_to_old, old_to_new)
    }

    pub fn reorder_color_contiguous_rcm(&self) -> (Graph, Vec<usize>) {
        let n = self.num_nodes;
        if n == 0 {
            return (self.clone(), Vec::new());
        }
        let coloring = VertexColoring::compute(self);
        let (new_to_old, old_to_new) = self.compute_color_contiguous_rcm_order(&coloring);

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

        let new_fields = if self.fields.is_empty() {
            Vec::new()
        } else {
            new_to_old.iter().map(|&old_u| self.fields[old_u]).collect()
        };

        let allow_unit_deg4 = matches!(self.adj, Adjacency::UnitDeg4(_));
        let reordered = Graph::from_edges_inner(n, new_edges, new_fields, allow_unit_deg4)
            .expect("reordered graph must be valid");
        (reordered, new_to_old)
    }

    pub fn into_reordered_color_contiguous_rcm_guarded(
        mut self,
        coloring: &VertexColoring,
    ) -> (Graph, Option<Vec<usize>>) {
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

        let old_fields = std::mem::take(&mut self.fields);
        let new_fields = if old_fields.is_empty() {
            Vec::new()
        } else {
            new_to_old.iter().map(|&old_u| old_fields[old_u]).collect()
        };
        drop(old_fields);
        drop(old_to_new);

        let reordered = Graph::from_edges_inner(n, edges, new_fields, allow_unit_deg4)
            .expect("reordered graph must be valid");
        (reordered, Some(new_to_old))
    }
}

pub fn permute_bits_old_to_new(
    old_bits: &[u64],
    new_to_old: &[usize],
    last_word_mask: u64,
) -> Vec<u64> {
    let n = new_to_old.len();
    let num_words = n.div_ceil(64);
    assert!(old_bits.len() >= num_words);
    let mut out = vec![0u64; num_words];
    for (new_u, &old_u) in new_to_old.iter().enumerate() {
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
    new_to_old: &[usize],
    last_word_mask: u64,
) -> Vec<u64> {
    let n = new_to_old.len();
    let num_words = n.div_ceil(64);
    assert!(new_bits.len() >= num_words);
    let mut out = vec![0u64; num_words];
    for (new_u, &old_u) in new_to_old.iter().enumerate() {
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
    let reader = BufReader::with_capacity(64 * 1024, file);
    load_gset_reader(reader, &path.display().to_string())
}

pub fn load_gset_reader<R: BufRead>(mut reader: R, label: &str) -> Result<Graph, String> {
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

    let mut edges = Vec::with_capacity(declared_edges.min(1 << 24));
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

    Graph::from_edges_and_fields(num_nodes, edges, fields)
}

#[derive(Debug, Clone)]
pub struct VertexColoring {
    is_bipartite: bool,
    colors: Vec<Vec<u32>>,
}

impl VertexColoring {
    pub fn compute(graph: &Graph) -> Self {
        let n = graph.num_nodes();
        if n == 0 {
            return Self {
                is_bipartite: true,
                colors: Vec::new(),
            };
        }
        if let Some(two_colors) = try_bfs_two_color(graph) {
            return Self {
                is_bipartite: true,
                colors: two_colors,
            };
        }
        let greedy_colors = greedy_vertex_color(graph);
        Self {
            is_bipartite: false,
            colors: greedy_colors,
        }
    }

    #[inline]
    pub fn is_bipartite(&self) -> bool {
        self.is_bipartite
    }

    #[inline]
    pub fn num_colors(&self) -> usize {
        self.colors.len()
    }

    #[inline]
    pub fn colors(&self) -> &[Vec<u32>] {
        &self.colors
    }

    pub fn is_contiguous(&self, num_nodes: usize) -> bool {
        let mut expected = 0usize;
        for verts in &self.colors {
            for &u in verts {
                if u as usize != expected {
                    return false;
                }
                expected += 1;
            }
        }
        expected == num_nodes
    }
}

fn try_bfs_two_color(graph: &Graph) -> Option<Vec<Vec<u32>>> {
    let n = graph.num_nodes();
    let mut color = vec![-1i8; n];
    let mut queue = VecDeque::new();

    for start in 0..n {
        if color[start] != -1 {
            continue;
        }
        color[start] = 0;
        queue.push_back(start);
        while let Some(u) = queue.pop_front() {
            let next_c = 1 - color[u];
            match graph.adj() {
                Adjacency::UnitDeg4(adj4) => {
                    for &entry in &adj4[u] {
                        let v = (entry & INDEX_MASK_U32) as usize;
                        if color[v] == -1 {
                            color[v] = next_c;
                            queue.push_back(v);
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
                            queue.push_back(v);
                        } else if color[v] != next_c {
                            return None;
                        }
                    }
                }
            }
        }
    }

    let mut even = Vec::with_capacity(n.div_ceil(2));
    let mut odd = Vec::with_capacity(n / 2);
    for (u, &c) in color.iter().enumerate() {
        if c == 0 {
            even.push(u as u32);
        } else {
            odd.push(u as u32);
        }
    }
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

    for u in 0..n {
        let mut mask = 0u64;
        let mut has_high = false;

        match graph.adj() {
            Adjacency::UnitDeg4(adj4) => {
                for &entry in &adj4[u] {
                    let v = (entry & INDEX_MASK_U32) as usize;
                    let cv = color[v];
                    if cv != u32::MAX {
                        if cv < 64 {
                            mask |= 1u64 << cv;
                        } else {
                            has_high = true;
                        }
                    }
                }
            }
            Adjacency::Csr {
                offsets, nbr_idx, ..
            } => {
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
            }
        }

        let chosen = if mask != u64::MAX {
            (!mask).trailing_zeros()
        } else {
            overflow_stamp = overflow_stamp.wrapping_add(1);
            if overflow_stamp == 0 {
                overflow_mark.fill(0);
                overflow_stamp = 1;
            }
            if overflow_mark.len() < num_colors + 1 {
                overflow_mark.resize(num_colors + 1, 0);
            }
            if has_high {
                match graph.adj() {
                    Adjacency::UnitDeg4(adj4) => {
                        for &entry in &adj4[u] {
                            let cv = color[(entry & INDEX_MASK_U32) as usize];
                            if cv != u32::MAX && cv >= 64 {
                                overflow_mark[cv as usize] = overflow_stamp;
                            }
                        }
                    }
                    Adjacency::Csr {
                        offsets, nbr_idx, ..
                    } => {
                        let lo = offsets[u] as usize;
                        let hi = offsets[u + 1] as usize;
                        for &v_u32 in &nbr_idx[lo..hi] {
                            let cv = color[v_u32 as usize];
                            if cv != u32::MAX && cv >= 64 {
                                overflow_mark[cv as usize] = overflow_stamp;
                            }
                        }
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

    let mut classes = vec![Vec::new(); num_colors];
    for (u, &c) in color.iter().enumerate() {
        classes[c as usize].push(u as u32);
    }
    classes
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TorusDim {
    D2,
    D3,
}

pub type EdgeList = Vec<(u32, u32, i32)>;

pub fn generate_torus_edges(
    dim: TorusDim,
    length: usize,
    seed: u64,
) -> Result<(usize, EdgeList), String> {
    if length < 3 {
        return Err(format!("torus side length must be >= 3, got {}", length));
    }
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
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
            let mut edges = Vec::with_capacity(m);
            for y in 0..length {
                let ny = (y + 1) % length;
                for x in 0..length {
                    let nx = (x + 1) % length;
                    let u = (y * length + x) as u32;
                    let vx = (y * length + nx) as u32;
                    let vy = (ny * length + x) as u32;
                    let wx = if rng.random::<bool>() { 1i32 } else { -1i32 };
                    let wy = if rng.random::<bool>() { 1i32 } else { -1i32 };
                    edges.push(if u < vx { (u, vx, wx) } else { (vx, u, wx) });
                    edges.push(if u < vy { (u, vy, wy) } else { (vy, u, wy) });
                }
            }
            Ok((n, edges))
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
            let mut edges = Vec::with_capacity(m);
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
                            edges.push(if u < v { (u, v, w) } else { (v, u, w) });
                        }
                    }
                }
            }
            Ok((n, edges))
        }
    }
}

pub fn write_torus_gset(
    path: &Path,
    dim: TorusDim,
    length: usize,
    seed: u64,
) -> Result<(usize, usize), String> {
    let (n, edges) = generate_torus_edges(dim, length, seed)?;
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
    writeln!(writer, "{} {}", n, edges.len())
        .map_err(|e| format!("failed writing header to '{}': {}", path.display(), e))?;
    for &(u, v, w) in &edges {
        writeln!(writer, "{} {} {}", u + 1, v + 1, w)
            .map_err(|e| format!("failed writing edge to '{}': {}", path.display(), e))?;
    }
    writer
        .flush()
        .map_err(|e| format!("failed flushing '{}': {}", path.display(), e))?;
    Ok((n, edges.len()))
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
}

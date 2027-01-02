use crate::bit_torus::{
    apply_torus_matching_pairs, check_zero_face_parity_xor, cut_bits_packed, get_bit,
    last_word_mask, odd_face_defects_packed, project_seam_spins_packed, torus_winding_xor,
    verify_spins_match_cut_xor,
};
use crate::graph::{Adjacency, Graph, INDEX_MASK_U32, SIGN_BIT_U32};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use warpblossom::{NodeId, SolverConfig, Topology, WarmState, WarpBlossomSolver, WeightMode};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttemptResult {
    pub matching_cost: usize,
    pub winding: [bool; 2],
    pub cut: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecodeResult {
    pub width: usize,
    pub height: usize,
    pub odd_faces: usize,
    pub upper_bound: i64,
    pub attempts: Vec<AttemptResult>,
    pub first_feasible_try: Option<usize>,
    pub has_direct_witness: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TorusMatchingRepair {
    width: usize,
    height: usize,
    prefer_cut_h: Vec<u64>,
    prefer_cut_v: Vec<u64>,
    repaired_h: Vec<u64>,
    repaired_v: Vec<u64>,
    winding: [bool; 2],
    upper_bound: i64,
    graph_id: u64,
    certified_provenance: bool,
}

impl TorusMatchingRepair {
    #[inline]
    pub fn width(&self) -> usize {
        self.width
    }

    #[inline]
    pub fn height(&self) -> usize {
        self.height
    }

    #[inline]
    pub fn prefer_cut_h(&self) -> &[u64] {
        &self.prefer_cut_h
    }

    #[inline]
    pub fn prefer_cut_v(&self) -> &[u64] {
        &self.prefer_cut_v
    }

    #[inline]
    pub fn repaired_h(&self) -> &[u64] {
        &self.repaired_h
    }

    #[inline]
    pub fn repaired_v(&self) -> &[u64] {
        &self.repaired_v
    }

    #[inline]
    pub fn winding(&self) -> [bool; 2] {
        self.winding
    }

    #[inline]
    pub fn upper_bound(&self) -> i64 {
        self.upper_bound
    }

    #[inline]
    pub fn graph_id(&self) -> u64 {
        self.graph_id
    }

    #[inline]
    pub fn is_certified(&self) -> bool {
        self.certified_provenance
    }

    pub fn heap_bytes(&self) -> usize {
        (self.prefer_cut_h.len()
            + self.prefer_cut_v.len()
            + self.repaired_h.len()
            + self.repaired_v.len())
            * std::mem::size_of::<u64>()
    }

    pub(crate) fn verify_matches_graph(&self, graph: &Graph) -> Result<(), String> {
        if !self.certified_provenance {
            return Err("repair lacks certified dual-bound provenance".into());
        }
        if self.graph_id != graph.graph_id() {
            return Err(format!(
                "repair graph_id {} does not match graph graph_id {}",
                self.graph_id,
                graph.graph_id()
            ));
        }
        let n = self
            .width
            .checked_mul(self.height)
            .ok_or_else(|| "torus dimensions overflow usize".to_string())?;
        if n != graph.num_nodes() {
            return Err(format!(
                "repair node count {} does not match graph node count {}",
                n,
                graph.num_nodes()
            ));
        }
        let n_words = n.div_ceil(64);
        if self.prefer_cut_h.len() != n_words
            || self.prefer_cut_v.len() != n_words
            || self.repaired_h.len() != n_words
            || self.repaired_v.len() != n_words
        {
            return Err("repair buffer lengths do not match torus dimensions".into());
        }
        if !graph.is_unit_weight_4_regular() {
            return Err("graph does not match repair torus topology".into());
        }
        if self.width < 3 || self.height < 3 || n < 9 || n > u32::MAX as usize {
            return Err("repair torus dimensions out of valid range".into());
        }
        if n.checked_mul(2) != Some(graph.num_edges()) {
            return Err("graph does not match repair torus topology".into());
        }
        if n_words > 0 {
            let unused_mask = !last_word_mask(n);
            if (self.prefer_cut_h[n_words - 1] & unused_mask) != 0
                || (self.prefer_cut_v[n_words - 1] & unused_mask) != 0
                || (self.repaired_h[n_words - 1] & unused_mask) != 0
                || (self.repaired_v[n_words - 1] & unused_mask) != 0
            {
                return Err("repair buffers contain nonzero unused padding bits".into());
            }
        }
        let w = self.width;
        let h = self.height;
        let matches_bonds = match graph.adj() {
            Adjacency::UnitDeg4(adj4) => {
                if adj4.len() != n {
                    return Err("graph does not match repair torus topology".into());
                }
                verify_torus_bonds(w, h, &self.prefer_cut_h, &self.prefer_cut_v, |u, target| {
                    lookup_prefer_cut(&adj4[u], target)
                })
            }
            Adjacency::Csr {
                offsets,
                nbr_idx,
                nbr_w,
            } => {
                if !validate_csr_deg4_buffers(offsets, nbr_idx, nbr_w, n) {
                    return Err("graph does not match repair torus topology".into());
                }
                verify_torus_bonds(w, h, &self.prefer_cut_h, &self.prefer_cut_v, |u, target| {
                    lookup_prefer_cut_csr(offsets, nbr_idx, nbr_w, u, target)
                })
            }
        };
        if !matches_bonds {
            return Err("repair bond data does not match graph bonds".into());
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn with_test_overrides(
        mut self,
        width: usize,
        height: usize,
        prefer_cut_h: Vec<u64>,
        upper_bound: i64,
        graph_id: u64,
        certified_provenance: bool,
    ) -> Self {
        self.width = width;
        self.height = height;
        self.prefer_cut_h = prefer_cut_h;
        self.upper_bound = upper_bound;
        self.graph_id = graph_id;
        self.certified_provenance = certified_provenance;
        self
    }
}

pub fn warm_start_seam_coords(
    width: usize,
    height: usize,
    winding: [bool; 2],
    idx: usize,
    n_warm: usize,
) -> (usize, usize) {
    if n_warm == 0 || width == 0 || height == 0 {
        return (0, 0);
    }
    match (winding[0], winding[1]) {
        (true, false) => ((idx * width) / n_warm, 0),
        (false, true) => (0, (idx * height) / n_warm),
        (true, true) => {
            let sx = (idx * width) / n_warm;
            let sy = ((((idx as f64) * 0.618_033_988_749_894_9).fract()) * (height as f64))
                as usize
                % height;
            (sx, sy)
        }
        (false, false) => (0, 0),
    }
}

pub fn project_mwpm_seam_spins(
    repair: &TorusMatchingRepair,
    seam_x: usize,
    seam_y: usize,
) -> Vec<u64> {
    let w = repair.width;
    let h = repair.height;
    let n = w.checked_mul(h).expect("torus dimensions overflow usize");
    let n_words = n.div_ceil(64);
    assert_eq!(repair.prefer_cut_h.len(), n_words);
    assert_eq!(repair.prefer_cut_v.len(), n_words);
    assert_eq!(repair.repaired_h.len(), n_words);
    assert_eq!(repair.repaired_v.len(), n_words);
    if n == 0 {
        return Vec::new();
    }
    project_seam_spins_packed(
        w,
        h,
        &repair.prefer_cut_h,
        &repair.prefer_cut_v,
        &repair.repaired_h,
        &repair.repaired_v,
        seam_x,
        seam_y,
        true,
    )
}

struct PackedRepair {
    h: Vec<u64>,
    v: Vec<u64>,
    cost: usize,
}

fn emit_shifted_rows(
    slice: &[NodeId],
    w: usize,
    h: usize,
    sx: usize,
    sy: usize,
    out: &mut Vec<NodeId>,
) {
    let col_split_off = w - sx;
    let mut i = 0usize;
    while i < slice.len() {
        let fy0 = slice[i].index() / w;
        let src_row_base = fy0 * w;
        let src_row_end = src_row_base + w;
        let fy = {
            let t = fy0 + sy;
            if t >= h {
                t - h
            } else {
                t
            }
        };
        let dst_row_base = fy * w;
        if sx == 0 {
            while i < slice.len() && slice[i].index() < src_row_end {
                let fx0 = slice[i].index() - src_row_base;
                out.push(NodeId((dst_row_base + fx0) as u32));
                i += 1;
            }
        } else {
            let split_val = src_row_base + col_split_off;
            let mut mid = i;
            while mid < slice.len() && slice[mid].index() < split_val {
                mid += 1;
            }
            let mut end = mid;
            while end < slice.len() && slice[end].index() < src_row_end {
                end += 1;
            }
            for &node in &slice[mid..end] {
                let fx = node.index() - split_val;
                out.push(NodeId((dst_row_base + fx) as u32));
            }
            for &node in &slice[i..mid] {
                let fx = node.index() - src_row_base + sx;
                out.push(NodeId((dst_row_base + fx) as u32));
            }
            i = end;
        }
    }
}

fn shift_defects_linear_into(
    defects: &[NodeId],
    w: usize,
    h: usize,
    sx: usize,
    sy: usize,
    out: &mut Vec<NodeId>,
) {
    out.clear();
    if out.capacity() < defects.len() {
        out.reserve_exact(defects.len());
    }
    if defects.is_empty() {
        return;
    }
    let sx = sx % w;
    let sy = sy % h;
    if sy == 0 {
        emit_shifted_rows(defects, w, h, sx, 0, out);
    } else {
        let row_split_val = (h - sy) * w;
        let row_split = defects.partition_point(|n| n.index() < row_split_val);
        emit_shifted_rows(&defects[row_split..], w, h, sx, sy, out);
        emit_shifted_rows(&defects[..row_split], w, h, sx, sy, out);
    }
    debug_assert_eq!(out.len(), defects.len());
}

struct Grid {
    width: usize,
    height: usize,
    prefer_cut_h: Vec<u64>,
    prefer_cut_v: Vec<u64>,
    defects: Vec<NodeId>,
    positive: i64,
}

#[inline]
fn lookup_prefer_cut(row: &[u32; 4], target: usize) -> Option<bool> {
    let t = target as u32;
    for &entry in row {
        if (entry & INDEX_MASK_U32) == t {
            return Some((entry & SIGN_BIT_U32) == 0);
        }
    }
    None
}

#[inline]
fn validate_csr_deg4_buffers(offsets: &[u32], nbr_idx: &[u32], nbr_w: &[i32], n: usize) -> bool {
    let Some(half_edges) = n.checked_mul(2) else {
        return false;
    };
    let Some(expected_edges) = half_edges.checked_mul(2) else {
        return false;
    };
    offsets.len() == n + 1
        && nbr_idx.len() == expected_edges
        && nbr_w.len() == expected_edges
        && offsets[n] as usize == expected_edges
}

#[inline]
fn lookup_prefer_cut_csr(
    offsets: &[u32],
    nbr_idx: &[u32],
    nbr_w: &[i32],
    u: usize,
    target: usize,
) -> Option<bool> {
    let lo = offsets[u] as usize;
    let hi = offsets[u + 1] as usize;
    if hi - lo != 4 {
        return None;
    }
    let t = target as u32;
    for e in lo..hi {
        if nbr_idx[e] == t {
            return match nbr_w[e] {
                1 => Some(true),
                -1 => Some(false),
                _ => None,
            };
        }
    }
    None
}

#[inline]
fn verify_torus_bonds<F>(
    width: usize,
    height: usize,
    prefer_cut_h: &[u64],
    prefer_cut_v: &[u64],
    mut lookup: F,
) -> bool
where
    F: FnMut(usize, usize) -> Option<bool>,
{
    for y in 0..height {
        let row = y * width;
        let next_row = if y + 1 == height { 0 } else { row + width };
        for x in 0..width {
            let u = row + x;
            let right = row + if x + 1 == width { 0 } else { x + 1 };
            let down = next_row + x;
            if lookup(u, right) != Some(get_bit(prefer_cut_h, u))
                || lookup(u, down) != Some(get_bit(prefer_cut_v, u))
            {
                return false;
            }
        }
    }
    true
}

#[inline]
fn verify_torus_topology<F>(n: usize, mut candidates: [u32; 4], mut has_edge: F) -> Option<(usize, usize)>
where
    F: FnMut(usize, u32) -> bool,
{
    candidates.sort_unstable();
    for width_u32 in candidates {
        let width = width_u32 as usize;
        if width < 3 || n % width != 0 {
            continue;
        }
        let height = n / width;
        if height < 3 {
            continue;
        }
        let w_minus_1 = (width - 1) as u32;
        if !candidates.contains(&w_minus_1) {
            continue;
        }
        let mut matches = true;
        for y in 0..height {
            let row_base = y * width;
            let next_row = if y + 1 == height { 0 } else { row_base + width };
            for x in 0..width {
                let u = row_base + x;
                let right = (row_base + if x + 1 == width { 0 } else { x + 1 }) as u32;
                let down = (next_row + x) as u32;
                if !(has_edge(u, right) && has_edge(u, down)) {
                    matches = false;
                    break;
                }
            }
            if !matches {
                break;
            }
        }
        if matches {
            return Some((width, height));
        }
    }
    None
}

#[inline]
fn fill_prefer_cuts<F>(width: usize, height: usize, mut lookup: F) -> Option<(Vec<u64>, Vec<u64>, i64)>
where
    F: FnMut(usize, usize) -> Option<bool>,
{
    let n = width * height;
    let n_words = n.div_ceil(64);
    let mut prefer_cut_h = vec![0u64; n_words];
    let mut prefer_cut_v = vec![0u64; n_words];
    let mut positive = 0i64;
    for y in 0..height {
        let row = y * width;
        let next_row = if y + 1 == height { 0 } else { row + width };
        for x in 0..width {
            let u = row + x;
            let right = row + if x + 1 == width { 0 } else { x + 1 };
            let down = next_row + x;
            let h_pos = lookup(u, right)?;
            let v_pos = lookup(u, down)?;
            let word_idx = u >> 6;
            let shift = u & 63;
            prefer_cut_h[word_idx] |= u64::from(h_pos) << shift;
            prefer_cut_v[word_idx] |= u64::from(v_pos) << shift;
            positive += i64::from(h_pos) + i64::from(v_pos);
        }
    }
    Some((prefer_cut_h, prefer_cut_v, positive))
}

pub fn detect_signed_torus_dimensions(graph: &Graph) -> Option<(usize, usize)> {
    let n = graph.num_nodes();
    if n < 9 || n > u32::MAX as usize || !graph.is_unit_weight_4_regular() {
        return None;
    }
    if n.checked_mul(2) != Some(graph.num_edges()) {
        return None;
    }
    match graph.adj() {
        Adjacency::UnitDeg4(adj4) => {
            if adj4.len() != n {
                return None;
            }
            let mut candidates = [0u32; 4];
            for (dst, &src) in candidates.iter_mut().zip(adj4[0].iter()) {
                *dst = src & INDEX_MASK_U32;
            }
            verify_torus_topology(n, candidates, |u, target| {
                adj4[u].iter().any(|&e| (e & INDEX_MASK_U32) == target)
            })
        }
        Adjacency::Csr {
            offsets,
            nbr_idx,
            nbr_w,
        } => {
            if !validate_csr_deg4_buffers(offsets, nbr_idx, nbr_w, n) {
                return None;
            }
            let lo0 = offsets[0] as usize;
            let hi0 = offsets[1] as usize;
            if hi0 - lo0 != 4 {
                return None;
            }
            let mut candidates = [0u32; 4];
            candidates.copy_from_slice(&nbr_idx[lo0..hi0]);
            verify_torus_topology(n, candidates, |u, target| {
                let lo = offsets[u] as usize;
                let hi = offsets[u + 1] as usize;
                hi - lo == 4 && nbr_idx[lo..hi].contains(&target)
            })
        }
    }
}

pub(crate) fn extract_torus_prefer_cuts(
    graph: &Graph,
    width: usize,
    height: usize,
) -> Option<(Vec<u64>, Vec<u64>, i64)> {
    let n = width.checked_mul(height)?;
    if n != graph.num_nodes() {
        return None;
    }
    match graph.adj() {
        Adjacency::UnitDeg4(adj4) => {
            if adj4.len() != n {
                return None;
            }
            fill_prefer_cuts(width, height, |u, target| {
                lookup_prefer_cut(&adj4[u], target)
            })
        }
        Adjacency::Csr {
            offsets,
            nbr_idx,
            nbr_w,
        } => {
            if !validate_csr_deg4_buffers(offsets, nbr_idx, nbr_w, n) {
                return None;
            }
            fill_prefer_cuts(width, height, |u, target| {
                lookup_prefer_cut_csr(offsets, nbr_idx, nbr_w, u, target)
            })
        }
    }
}

impl Grid {
    fn from_graph_with_dims(graph: &Graph, dims: Option<(usize, usize)>) -> Option<Self> {
        let (width, height) = match dims {
            Some((w, h)) => {
                if !graph.is_unit_weight_4_regular() {
                    return None;
                }
                let n = graph.num_nodes();
                if w < 3 || h < 3 || n < 9 || n > u32::MAX as usize {
                    return None;
                }
                if w.checked_mul(h) != Some(n) || n.checked_mul(2) != Some(graph.num_edges()) {
                    return None;
                }
                (w, h)
            }
            None => detect_signed_torus_dimensions(graph)?,
        };
        let (prefer_cut_h, prefer_cut_v, positive) =
            extract_torus_prefer_cuts(graph, width, height)?;
        let defects = odd_face_defects_packed(width, height, &prefer_cut_h, &prefer_cut_v);
        Some(Self {
            width,
            height,
            prefer_cut_h,
            prefer_cut_v,
            defects,
            positive,
        })
    }

    fn minimum_repair(
        &self,
        shift: (usize, usize),
        threads: usize,
        keep_warm_state: bool,
        shifted_scratch: &mut Vec<NodeId>,
    ) -> Result<(PackedRepair, Option<WarmState>), String> {
        let w = self.width;
        let h = self.height;
        let n = w * h;
        let n_words = n.div_ceil(64);
        if n > (u32::MAX as usize) / 4 {
            return Err(format!(
                "torus vertex count {} exceeds warpblossom index limit",
                n
            ));
        }
        let topo = Topology::TorusGrid2D {
            width: w as u32,
            height: h as u32,
        };
        let cfg = SolverConfig {
            parallel_threads: threads.max(1),
            enable_dist1_prematch: true,
            verify_certificate_debug: cfg!(debug_assertions),
            ..SolverConfig::default()
        };
        let (sx, sy) = (shift.0 % w, shift.1 % h);
        let native_coords = sx == 0 && sy == 0;

        if self.defects.is_empty() {
            let warm_opt = if keep_warm_state && native_coords {
                let mut solver = WarpBlossomSolver::new(topo, WeightMode::UnitWeight, cfg)
                    .map_err(|e| format!("warpblossom init failed: {}", e))?;
                let (_sol, warm) = solver
                    .solve_with_warm_state(&[], None)
                    .map_err(|e| format!("warpblossom empty torus solve failed: {}", e))?;
                Some(warm)
            } else {
                None
            };
            return Ok((
                PackedRepair {
                    h: vec![0u64; n_words],
                    v: vec![0u64; n_words],
                    cost: 0,
                },
                warm_opt,
            ));
        }

        let (sol, warm_opt) = {
            let defects_slice: &[NodeId] = if native_coords {
                &self.defects
            } else {
                shift_defects_linear_into(&self.defects, w, h, sx, sy, shifted_scratch);
                shifted_scratch.as_slice()
            };
            let mut solver = WarpBlossomSolver::new(topo, WeightMode::UnitWeight, cfg)
                .map_err(|e| format!("warpblossom init failed: {}", e))?;
            if keep_warm_state && native_coords {
                let (sol, warm) = solver
                    .solve_with_warm_state(defects_slice, None)
                    .map_err(|e| format!("warpblossom torus solve failed: {}", e))?;
                (sol, Some(warm))
            } else {
                let sol = solver
                    .solve(defects_slice, None)
                    .map_err(|e| format!("warpblossom torus solve failed: {}", e))?;
                (sol, None)
            }
        };

        let (repaired_h, repaired_v, repair_cost) =
            apply_torus_matching_pairs(w, h, (sx, sy), &sol)?;
        drop(sol);
        let cost =
            usize::try_from(repair_cost).map_err(|_| "matching repair size overflow".to_string())?;
        Ok((
            PackedRepair {
                h: repaired_h,
                v: repaired_v,
                cost,
            },
            warm_opt,
        ))
    }

    fn candidate(&self, repair: &PackedRepair) -> Result<AttemptResult, String> {
        let w = self.width;
        let h = self.height;
        let n = w * h;
        let n_words = n.div_ceil(64);
        let repaired_h = repair.h.as_slice();
        let repaired_v = repair.v.as_slice();
        if repaired_h.len() != n_words || repaired_v.len() != n_words {
            return Err("wrong number of repair edges".into());
        }
        let cost = repair.cost;
        if !check_zero_face_parity_xor(
            w,
            h,
            &self.prefer_cut_h,
            repaired_h,
            &self.prefer_cut_v,
            repaired_v,
        ) {
            return Err("matching failed a face parity check".into());
        }
        let winding = torus_winding_xor(w, h, &self.prefer_cut_h, repaired_h, &self.prefer_cut_v, repaired_v);
        let mut result = AttemptResult {
            matching_cost: cost,
            winding,
            cut: None,
        };
        if winding[0] || winding[1] {
            return Ok(result);
        }

        let spins = project_seam_spins_packed(
            w,
            h,
            &self.prefer_cut_h,
            &self.prefer_cut_v,
            repaired_h,
            repaired_v,
            w - 1,
            h - 1,
            false,
        );
        if !verify_spins_match_cut_xor(
            w,
            h,
            &self.prefer_cut_h,
            repaired_h,
            &self.prefer_cut_v,
            repaired_v,
            &spins,
        ) {
            return Err("reconstructed cut differs from matching".into());
        }
        let cut_val = cut_bits_packed(w, h, &self.prefer_cut_h, &self.prefer_cut_v, &spins);
        drop(spins);
        if cut_val != self.positive - cost as i64 {
            return Err("original-edge score differs from repair cost".into());
        }
        result.cut = Some(cut_val);
        Ok(result)
    }
}

pub fn certify_torus_graph_with_dims(
    graph: &Graph,
    dims: Option<(usize, usize)>,
    attempts: usize,
    seed: u64,
    stop_on_first: bool,
    threads: usize,
    keep_warm_state: bool,
) -> Result<Option<(DecodeResult, TorusMatchingRepair, Option<WarmState>)>, String> {
    if attempts == 0 {
        return Err("certify attempts must be >= 1".into());
    }
    let Some(grid) = Grid::from_graph_with_dims(graph, dims) else {
        return Ok(None);
    };
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut result = DecodeResult {
        width: grid.width,
        height: grid.height,
        odd_faces: grid.defects.len(),
        upper_bound: 0,
        attempts: Vec::new(),
        first_feasible_try: None,
        has_direct_witness: false,
    };
    let mut last_repaired_h = Vec::new();
    let mut last_repaired_v = Vec::new();
    let mut last_winding = [false, false];
    let mut last_warm: Option<WarmState> = None;
    let mut shifted_scratch: Vec<NodeId> = Vec::new();

    for index in 0..attempts {
        let shift = if index == 0 {
            (0usize, 0usize)
        } else {
            (
                rng.random_range(0..grid.width),
                rng.random_range(0..grid.height),
            )
        };
        if !result.has_direct_witness {
            drop(std::mem::take(&mut last_repaired_h));
            drop(std::mem::take(&mut last_repaired_v));
        }
        let want_warm = keep_warm_state
            && index == 0
            && attempts == 1
            && grid.width >= 4
            && grid.height >= 4;
        let (repair_bits, warm_opt) =
            grid.minimum_repair(shift, threads, want_warm, &mut shifted_scratch)?;
        let attempt = grid.candidate(&repair_bits)?;
        let upper = grid.positive - attempt.matching_cost as i64;
        if index > 0 && upper != result.upper_bound {
            return Err("matching upper bound changed across attempts".into());
        }
        result.upper_bound = upper;
        let found_witness = attempt.cut.is_some();
        if !result.has_direct_witness {
            last_winding = attempt.winding;
            last_repaired_h = repair_bits.h;
            last_repaired_v = repair_bits.v;
        } else {
            drop(repair_bits);
        }
        result.attempts.push(attempt);
        if !result.has_direct_witness && found_witness {
            result.first_feasible_try = Some(index + 1);
            result.has_direct_witness = true;
            drop(warm_opt);
            last_warm = None;
            if stop_on_first {
                break;
            }
        } else if !result.has_direct_witness {
            last_warm = warm_opt;
        } else {
            drop(warm_opt);
            last_warm = None;
        }
    }

    drop(shifted_scratch);
    let Grid {
        width,
        height,
        prefer_cut_h,
        prefer_cut_v,
        defects,
        ..
    } = grid;
    drop(defects);

    let repair_info = TorusMatchingRepair {
        width,
        height,
        prefer_cut_h,
        prefer_cut_v,
        repaired_h: last_repaired_h,
        repaired_v: last_repaired_v,
        winding: last_winding,
        upper_bound: result.upper_bound,
        graph_id: graph.graph_id(),
        certified_provenance: true,
    };
    Ok(Some((result, repair_info, last_warm)))
}

pub fn certify_torus_graph_with_options(
    graph: &Graph,
    attempts: usize,
    seed: u64,
    stop_on_first: bool,
    threads: usize,
    keep_warm_state: bool,
) -> Result<Option<(DecodeResult, TorusMatchingRepair, Option<WarmState>)>, String> {
    certify_torus_graph_with_dims(
        graph,
        None,
        attempts,
        seed,
        stop_on_first,
        threads,
        keep_warm_state,
    )
}

pub fn certify_torus_graph(
    graph: &Graph,
    attempts: usize,
    seed: u64,
    stop_on_first: bool,
) -> Result<Option<(DecodeResult, TorusMatchingRepair)>, String> {
    let Some((dec, repair, _warm)) =
        certify_torus_graph_with_options(graph, attempts, seed, stop_on_first, 1, false)?
    else {
        return Ok(None);
    };
    Ok(Some((dec, repair)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{generate_torus_edges, TorusDim};

    fn small_torus_graph(signs: u32) -> Graph {
        let mut edges = Vec::new();
        for u in 0..9usize {
            let (y, x) = (u / 3, u % 3);
            for v in [3 * y + (x + 1) % 3, 3 * ((y + 1) % 3) + x] {
                let w = if signs & (1 << edges.len()) == 0 {
                    -1i32
                } else {
                    1i32
                };
                let (a, b) = if u < v { (u as u32, v as u32) } else { (v as u32, u as u32) };
                edges.push((a, b, w));
            }
        }
        Graph::from_edges(9, edges).unwrap()
    }

    #[test]
    fn certifier_matches_exact_enumeration_on_3x3_tori() {
        for signs in [0u32, 1, 0x15555, 0x295e, 0x37a94, 0x3ffff] {
            let g = small_torus_graph(signs);
            let mut raw_edges = Vec::new();
            for u in 0..9usize {
                let (y, x) = (u / 3, u % 3);
                for v in [3 * y + (x + 1) % 3, 3 * ((y + 1) % 3) + x] {
                    let w = if signs & (1 << raw_edges.len()) == 0 {
                        -1i8
                    } else {
                        1i8
                    };
                    raw_edges.push((u, v, w));
                }
            }
            let mut best = [i64::MIN; 4];
            for spins in (0u32..512).step_by(2) {
                for (twists, slot) in best.iter_mut().enumerate() {
                    let cut: i64 = raw_edges
                        .iter()
                        .enumerate()
                        .filter(|&(e, &(u, v, _))| {
                            let wrap_x = e % 2 == 0 && u % 3 == 2 && (twists & 1) != 0;
                            let wrap_y = e % 2 == 1 && u / 3 == 2 && (twists & 2) != 0;
                            ((((spins >> u) ^ (spins >> v)) & 1) != 0) ^ wrap_x ^ wrap_y
                        })
                        .map(|(_, &(_, _, w))| i64::from(w))
                        .sum();
                    *slot = (*slot).max(cut);
                }
            }
            let (dec, repair) = certify_torus_graph(&g, 4, 0, false).unwrap().unwrap();
            assert_eq!(dec.upper_bound, *best.iter().max().unwrap());
            let projected = project_mwpm_seam_spins(&repair, 1, 2);
            let proj_cut = g.calculate_cut_bits(&projected);
            assert!(proj_cut <= dec.upper_bound);
            assert!(proj_cut >= dec.upper_bound - 2 * ((repair.width + repair.height) as i64));
            if !repair.winding[0] && !repair.winding[1] {
                assert_eq!(proj_cut, dec.upper_bound);
            }
        }
    }

    #[test]
    fn certifier_returns_none_for_3d_torus() {
        let (n, edges) = generate_torus_edges(TorusDim::D3, 4, 9).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        assert!(certify_torus_graph(&g, 1, 0, true).unwrap().is_none());
    }

    #[test]
    fn certifier_returns_none_for_2d_torus_with_fields() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 4, 9).unwrap();
        let mut fields = vec![0i32; n];
        fields[0] = 1;
        let g = Graph::from_edges_and_fields(n, edges, fields).unwrap();
        assert!(detect_signed_torus_dimensions(&g).is_none());
        assert!(certify_torus_graph(&g, 1, 0, true).unwrap().is_none());
    }

    #[test]
    fn certify_torus_graph_with_options_warm_state_consistency_across_attempts() {
        use crate::kw_window::solve_kw_from_repair_with_warm;

        let mut saw_direct_single = false;
        let mut saw_nonzero_single = false;
        let mut saw_multi_found = false;
        let mut saw_multi_unfound = false;

        for seed in 1u64..=64 {
            let (n, edges) = generate_torus_edges(TorusDim::D2, 16, seed).unwrap();
            let g = Graph::from_edges(n, edges).unwrap();

            let (d1_nowarm, _r1_nowarm, w1_nowarm) =
                certify_torus_graph_with_options(&g, 1, seed, true, 1, false)
                    .unwrap()
                    .unwrap();
            assert!(w1_nowarm.is_none());

            let (d1, r1, w1) = certify_torus_graph_with_options(&g, 1, seed, true, 1, true)
                .unwrap()
                .unwrap();
            assert_eq!(d1.upper_bound, d1_nowarm.upper_bound);
            if d1.has_direct_witness {
                assert!(w1.is_none());
                assert!(!r1.winding[0] && !r1.winding[1]);
                saw_direct_single = true;
            } else {
                assert!(w1.is_some());
                assert!(r1.winding[0] || r1.winding[1]);
                let kw_warm = solve_kw_from_repair_with_warm(&g, &r1, w1, 4, 1).unwrap();
                let kw_cold = solve_kw_from_repair_with_warm(&g, &r1, None, 4, 1).unwrap();
                assert_eq!(kw_warm.upper_bound, d1.upper_bound);
                assert_eq!(kw_warm.init_cut, kw_cold.init_cut);
                assert_eq!(kw_warm.best_cut, g.calculate_cut_bits(&kw_warm.best_bits));
                assert!(kw_warm.best_cut <= d1.upper_bound);
                if !kw_warm.window_records.is_empty() && !kw_cold.window_records.is_empty() {
                    assert_eq!(
                        kw_warm.window_records[0].cut_after,
                        kw_cold.window_records[0].cut_after
                    );
                    assert_eq!(
                        kw_warm.window_records[0].repair_cost,
                        kw_cold.window_records[0].repair_cost
                    );
                }
                saw_nonzero_single = true;
            }

            let (dm, rm, wm) = certify_torus_graph_with_options(&g, 4, seed, true, 1, true)
                .unwrap()
                .unwrap();
            assert!(wm.is_none());
            assert_eq!(dm.upper_bound, d1.upper_bound);
            if dm.has_direct_witness {
                saw_multi_found = true;
            } else {
                assert_eq!(dm.attempts.len(), 4);
                let kw_multi = solve_kw_from_repair_with_warm(&g, &rm, wm, 4, 1).unwrap();
                assert_eq!(kw_multi.upper_bound, dm.upper_bound);
                assert_eq!(kw_multi.best_cut, g.calculate_cut_bits(&kw_multi.best_bits));
                assert!(kw_multi.best_cut >= kw_multi.init_cut);
                assert!(kw_multi.best_cut <= dm.upper_bound);
                saw_multi_unfound = true;
            }

            let (dm_all, rm_all, wm_all) =
                certify_torus_graph_with_options(&g, 3, seed, false, 1, true)
                    .unwrap()
                    .unwrap();
            assert!(wm_all.is_none());
            assert_eq!(dm_all.attempts.len(), 3);
            assert_eq!(dm_all.upper_bound, d1.upper_bound);
            assert_eq!(
                dm_all.has_direct_witness,
                !rm_all.winding[0] && !rm_all.winding[1]
            );
            if dm_all.has_direct_witness {
                let bits = project_mwpm_seam_spins(&rm_all, 0, 0);
                assert_eq!(g.calculate_cut_bits(&bits), dm_all.upper_bound);
            }

            if saw_direct_single && saw_nonzero_single && saw_multi_found && saw_multi_unfound {
                break;
            }
        }

        assert!(saw_direct_single);
        assert!(saw_nonzero_single);
        assert!(saw_multi_found);
        assert!(saw_multi_unfound);

        let (n, edges) = generate_torus_edges(TorusDim::D2, 4, 1).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        assert!(certify_torus_graph_with_options(&g, 0, 1, true, 1, true).is_err());

        let mut saw_small_nonzero = false;
        for signs in [0u32, 1, 0x15555, 0x295e, 0x37a94, 0x3ffff] {
            let g3 = small_torus_graph(signs);
            let (d3, _r3, w3) = certify_torus_graph_with_options(&g3, 1, 0, true, 1, true)
                .unwrap()
                .unwrap();
            assert!(w3.is_none());
            if !d3.has_direct_witness {
                saw_small_nonzero = true;
            }
        }
        assert!(saw_small_nonzero);
    }

    #[test]
    fn certify_multi_attempt_no_stop_preserves_first_direct_witness_over_later_nonzero_winding() {
        let mut saw_earlier_direct_then_later_nonzero = false;
        for seed in 1u64..=128 {
            let (n, edges) = generate_torus_edges(TorusDim::D2, 16, seed).unwrap();
            let g = Graph::from_edges(n, edges).unwrap();
            let (dec, repair, warm) =
                certify_torus_graph_with_options(&g, 6, seed, false, 1, true)
                    .unwrap()
                    .unwrap();
            assert!(warm.is_none());
            assert_eq!(dec.attempts.len(), 6);
            assert_eq!(
                dec.has_direct_witness,
                !repair.winding[0] && !repair.winding[1]
            );
            if dec.has_direct_witness {
                let first_idx = dec.first_feasible_try.unwrap() - 1;
                let has_later_nonzero = dec.attempts[(first_idx + 1)..]
                    .iter()
                    .any(|a| a.winding[0] || a.winding[1]);
                let bits = project_mwpm_seam_spins(&repair, 0, 0);
                assert_eq!(g.calculate_cut_bits(&bits), dec.upper_bound);
                let bits_mid = project_mwpm_seam_spins(&repair, 7, 11);
                assert_eq!(g.calculate_cut_bits(&bits_mid), dec.upper_bound);
                if has_later_nonzero {
                    saw_earlier_direct_then_later_nonzero = true;
                    break;
                }
            }
        }
        assert!(saw_earlier_direct_then_later_nonzero);
    }

    #[test]
    fn certify_torus_graph_with_dims_validates_valid_transposed_and_invalid_dims() {
        let w = 6usize;
        let h = 4usize;
        let n = w * h;
        let mut rng = ChaCha8Rng::seed_from_u64(4242);
        let mut edges = Vec::with_capacity(2 * n);
        for y in 0..h {
            let ny = if y + 1 == h { 0 } else { y + 1 };
            for x in 0..w {
                let nx = if x + 1 == w { 0 } else { x + 1 };
                let u = y * w + x;
                for v in [y * w + nx, ny * w + x] {
                    let wt = if rng.random_bool(0.5) { 1i32 } else { -1i32 };
                    let (a, b) = if u < v {
                        (u as u32, v as u32)
                    } else {
                        (v as u32, u as u32)
                    };
                    edges.push((a, b, wt));
                }
            }
        }
        let g = Graph::from_edges(n, edges).unwrap();

        let (dec_auto, rep_auto, _) =
            certify_torus_graph_with_dims(&g, None, 1, 1, true, 1, false)
                .unwrap()
                .unwrap();
        let (dec_valid, rep_valid, _) =
            certify_torus_graph_with_dims(&g, Some((w, h)), 1, 1, true, 1, false)
                .unwrap()
                .unwrap();
        assert_eq!(dec_auto, dec_valid);
        assert_eq!(rep_auto, rep_valid);

        assert!(
            certify_torus_graph_with_dims(&g, Some((h, w)), 1, 1, true, 1, false)
                .unwrap()
                .is_none()
        );
        assert!(
            certify_torus_graph_with_dims(&g, Some((w + 1, h)), 1, 1, true, 1, false)
                .unwrap()
                .is_none()
        );
        assert!(
            certify_torus_graph_with_dims(&g, Some((2, 12)), 1, 1, true, 1, false)
                .unwrap()
                .is_none()
        );
        assert!(
            certify_torus_graph_with_dims(&g, Some((usize::MAX, 2)), 1, 1, true, 1, false)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn verify_matches_graph_accepts_matching_csr_and_rejects_mismatch() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 4, 19).unwrap();
        let g_csr = Graph::from_edges_csr(n, edges.clone()).unwrap();
        let g_unit = Graph::from_edges(n, edges).unwrap();
        assert!(!g_csr.uses_unit_deg4_storage());
        assert!(g_unit.uses_unit_deg4_storage());

        let (dec_csr, rep_csr) = certify_torus_graph(&g_csr, 1, 19, true).unwrap().unwrap();
        let (dec_unit, _rep_unit) = certify_torus_graph(&g_unit, 1, 19, true).unwrap().unwrap();
        assert_eq!(dec_csr, dec_unit);
        assert!(rep_csr.verify_matches_graph(&g_csr).is_ok());
        assert!(rep_csr.verify_matches_graph(&g_unit).is_err());

        let mut flipped_h = rep_csr.prefer_cut_h().to_vec();
        flipped_h[0] ^= 1;
        let bad = rep_csr.clone().with_test_overrides(
            rep_csr.width(),
            rep_csr.height(),
            flipped_h,
            rep_csr.upper_bound(),
            rep_csr.graph_id(),
            true,
        );
        assert!(bad.verify_matches_graph(&g_csr).is_err());
    }

    #[test]
    fn shift_defects_linear_matches_sorted_reference_across_all_shifts() {
        let mut scratch = Vec::new();
        for &(w, h, seed) in &[
            (3usize, 3usize, 1u64),
            (4usize, 5usize, 2u64),
            (5usize, 4usize, 3u64),
            (7usize, 9usize, 4u64),
            (8usize, 6usize, 5u64),
        ] {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let n = w * h;
            let mut defects = Vec::new();
            for u in 0..n {
                if rng.random_bool(0.45) {
                    defects.push(NodeId(u as u32));
                }
            }
            for sy in 0..h {
                for sx in 0..w {
                    let mut expected = Vec::with_capacity(defects.len());
                    for &node in &defects {
                        let f = node.index();
                        let fy0 = f / w;
                        let fx0 = f - fy0 * w;
                        let fx = (fx0 + sx) % w;
                        let fy = (fy0 + sy) % h;
                        expected.push(NodeId((fy * w + fx) as u32));
                    }
                    expected.sort_unstable();
                    shift_defects_linear_into(&defects, w, h, sx, sy, &mut scratch);
                    assert_eq!(
                        scratch, expected,
                        "shift mismatch on {}x{} shift ({}, {})",
                        w, h, sx, sy
                    );
                }
            }
        }
        let empty: Vec<NodeId> = Vec::new();
        shift_defects_linear_into(&empty, 5, 7, 3, 4, &mut scratch);
        assert!(scratch.is_empty());
    }
}

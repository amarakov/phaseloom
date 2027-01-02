use super::packed::{get_bit, last_word_mask, project_seam_spins_packed, toggle_bit};
use crate::graph::{lookup_prefer_cut, lookup_prefer_cut_csr, validate_csr_deg4_buffers, verify_torus_bonds, Adjacency, Graph};
use serde::{Deserialize, Serialize};
use warpblossom::{MatchingSolution, NodeId};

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
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) prefer_cut_h: Vec<u64>,
    pub(super) prefer_cut_v: Vec<u64>,
    pub(super) repaired_h: Vec<u64>,
    pub(super) repaired_v: Vec<u64>,
    pub(super) winding: [bool; 2],
    pub(super) upper_bound: i64,
    pub(super) graph_id: u64,
    pub(super) certified_provenance: bool,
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


pub(super) struct PackedRepair {
    pub(super) h: Vec<u64>,
    pub(super) v: Vec<u64>,
    pub(super) cost: usize,
}

pub(super) fn emit_shifted_rows(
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

pub(super) fn shift_defects_linear_into(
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


pub(crate) fn apply_torus_matching_pairs(
    w: usize,
    h: usize,
    shift: (usize, usize),
    sol: &MatchingSolution,
) -> Result<(Vec<u64>, Vec<u64>, u64), String> {
    let n = w
        .checked_mul(h)
        .ok_or_else(|| "torus dimensions overflow usize".to_string())?;
    let n_words = n.div_ceil(64);
    let sx = shift.0 % w;
    let sy = shift.1 % h;
    let mut repaired_h = vec![0u64; n_words];
    let mut repaired_v = vec![0u64; n_words];
    for pair in &sol.pairs {
        let u_s = pair.u.index();
        let v_s = pair
            .v
            .ok_or_else(|| "unexpected virtual matching on closed torus".to_string())?
            .index();
        let y1_s = u_s / w;
        let x1_s = u_s - y1_s * w;
        let y2_s = v_s / w;
        let x2_s = v_s - y2_s * w;
        let mut x = if sx == 0 {
            x1_s
        } else if x1_s >= sx {
            x1_s - sx
        } else {
            x1_s + w - sx
        };
        let mut y = if sy == 0 {
            y1_s
        } else if y1_s >= sy {
            y1_s - sy
        } else {
            y1_s + h - sy
        };
        let x2 = if sx == 0 {
            x2_s
        } else if x2_s >= sx {
            x2_s - sx
        } else {
            x2_s + w - sx
        };
        let y2 = if sy == 0 {
            y2_s
        } else if y2_s >= sy {
            y2_s - sy
        } else {
            y2_s + h - sy
        };

        let dx_fwd = if x2 >= x { x2 - x } else { x2 + w - x };
        let row = y * w;
        if dx_fwd <= w - dx_fwd {
            for _ in 0..dx_fwd {
                x += 1;
                if x == w {
                    x = 0;
                }
                toggle_bit(&mut repaired_v, row + x);
            }
        } else {
            for _ in 0..(w - dx_fwd) {
                toggle_bit(&mut repaired_v, row + x);
                if x == 0 {
                    x = w - 1;
                } else {
                    x -= 1;
                }
            }
        }

        let dy_fwd = if y2 >= y { y2 - y } else { y2 + h - y };
        if dy_fwd <= h - dy_fwd {
            for _ in 0..dy_fwd {
                y += 1;
                if y == h {
                    y = 0;
                }
                toggle_bit(&mut repaired_h, y * w + x);
            }
        } else {
            for _ in 0..(h - dy_fwd) {
                toggle_bit(&mut repaired_h, y * w + x);
                if y == 0 {
                    y = h - 1;
                } else {
                    y -= 1;
                }
            }
        }
    }

    let mut repair_cost = 0u64;
    for &word in &repaired_h {
        repair_cost += u64::from(word.count_ones());
    }
    for &word in &repaired_v {
        repair_cost += u64::from(word.count_ones());
    }
    let expected_dual = i64::try_from(repair_cost)
        .ok()
        .and_then(|len| len.checked_mul(2))
        .ok_or_else(|| "matching repair size overflow".to_string())?;
    if repair_cost != sol.total_weight || sol.dual_objective_2x != expected_dual {
        return Err("matching cost differs from the solver dual bound".into());
    }
    Ok((repaired_h, repaired_v, repair_cost))
}

pub(crate) fn torus_winding_xor(
    w: usize,
    h: usize,
    j_h: &[u64],
    repaired_h: &[u64],
    j_v: &[u64],
    repaired_v: &[u64],
) -> [bool; 2] {
    let mut wind_h = false;
    for x in 0..w {
        wind_h ^= get_bit(j_h, x) ^ get_bit(repaired_h, x);
    }
    let mut wind_v = false;
    for y in 0..h {
        let u = y * w;
        wind_v ^= get_bit(j_v, u) ^ get_bit(repaired_v, u);
    }
    [wind_h, wind_v]
}

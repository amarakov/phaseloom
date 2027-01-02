use super::candidate::BinaryCandidate;
use super::model::FactorizedIsing;
use super::REFRESH_PERIOD;
use std::collections::BinaryHeap;

#[derive(Clone, Copy)]
pub(super) struct CandEntry {
    g: f64,
    idx: usize,
}

impl PartialEq for CandEntry {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}

impl Eq for CandEntry {}

impl PartialOrd for CandEntry {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CandEntry {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.g
            .total_cmp(&other.g)
            .then_with(|| self.idx.cmp(&other.idx))
    }
}

#[inline]
fn push_bounded_cand(heap: &mut BinaryHeap<CandEntry>, cap: usize, entry: CandEntry) {
    if heap.len() < cap {
        heap.push(entry);
    } else if let Some(&top) = heap.peek() {
        if entry < top {
            if let Some(mut top_mut) = heap.peek_mut() {
                *top_mut = entry;
            }
        }
    }
}

#[inline]
fn ensure_cand_by_vid(
    ones: &[(f64, usize)],
    zeros: &[(f64, usize)],
    cand_by_vid: &mut Vec<(u32, u16)>,
) {
    if !cand_by_vid.is_empty() {
        return;
    }
    let n_ones = ones.len();
    cand_by_vid.reserve(n_ones + zeros.len());
    for (p, &(_, v)) in ones.iter().enumerate() {
        cand_by_vid.push((v as u32, p as u16));
    }
    for (p, &(_, v)) in zeros.iter().enumerate() {
        cand_by_vid.push((v as u32, (n_ones + p) as u16));
    }
    cand_by_vid.sort_unstable_by_key(|&(v, _)| v);
}

pub(super) struct SwapQuenchScratch {
    pub(super) ones_heap: BinaryHeap<CandEntry>,
    pub(super) zeros_heap: BinaryHeap<CandEntry>,
    pub(super) ones: Vec<(f64, usize)>,
    pub(super) zeros: Vec<(f64, usize)>,
    pub(super) g_ones: Vec<f64>,
    pub(super) g_zeros: Vec<f64>,
    pub(super) used_ones: Vec<bool>,
    pub(super) used_zeros: Vec<bool>,
    pub(super) cand_by_vid: Vec<(u32, u16)>,
}

impl SwapQuenchScratch {
    pub(super) fn new() -> Self {
        Self {
            ones_heap: BinaryHeap::new(),
            zeros_heap: BinaryHeap::new(),
            ones: Vec::new(),
            zeros: Vec::new(),
            g_ones: Vec::new(),
            g_zeros: Vec::new(),
            used_ones: Vec::new(),
            used_zeros: Vec::new(),
            cand_by_vid: Vec::new(),
        }
    }
}

impl FactorizedIsing {
    #[allow(clippy::too_many_arguments)]
    fn update_g_after_reg_flip_cands(
        &self,
        x: &[u8],
        flipped: usize,
        old_val: bool,
        n_ones: usize,
        cand_by_vid: &[(u32, u16)],
        g_ones: &mut [f64],
        g_zeros: &mut [f64],
    ) {
        let rlo = self.reg_offsets[flipped] as usize;
        let rhi = self.reg_offsets[flipped + 1] as usize;
        let deg = rhi - rlo;
        if deg == 0 || cand_by_vid.is_empty() {
            return;
        }
        if deg <= cand_by_vid.len() {
            for e in rlo..rhi {
                let v_u32 = self.reg_nbr[e];
                if let Ok(pos) = cand_by_vid.binary_search_by_key(&v_u32, |&(vid, _)| vid) {
                    let slot = cand_by_vid[pos].1 as usize;
                    let w = self.reg_w[e];
                    let delta = if (x[v_u32 as usize] != 0) == old_val {
                        -2.0 * w
                    } else {
                        2.0 * w
                    };
                    if slot < n_ones {
                        g_ones[slot] += delta;
                    } else {
                        g_zeros[slot - n_ones] += delta;
                    }
                }
            }
        } else {
            let nbrs = &self.reg_nbr[rlo..rhi];
            for &(v_u32, slot_u16) in cand_by_vid {
                if let Ok(e_off) = nbrs.binary_search(&v_u32) {
                    let slot = slot_u16 as usize;
                    let w = self.reg_w[rlo + e_off];
                    let delta = if (x[v_u32 as usize] != 0) == old_val {
                        -2.0 * w
                    } else {
                        2.0 * w
                    };
                    if slot < n_ones {
                        g_ones[slot] += delta;
                    } else {
                        g_zeros[slot - n_ones] += delta;
                    }
                }
            }
        }
    }

    fn swap_quench_pass(
        &self,
        x: &mut [u8],
        res: &mut [f64],
        threshold: f64,
        scratch: &mut SwapQuenchScratch,
    ) -> usize {
        let n = self.num_vars;
        let avg_deg = (self.values.len() / n.max(1)).max(1);
        let cand_cap = if avg_deg <= 4 {
            256
        } else if avg_deg <= 32 {
            128
        } else {
            64
        };

        let SwapQuenchScratch {
            ones_heap,
            zeros_heap,
            ones,
            zeros,
            g_ones,
            g_zeros,
            used_ones,
            used_zeros,
            cand_by_vid,
        } = scratch;

        ones_heap.clear();
        zeros_heap.clear();
        if ones_heap.capacity() < cand_cap {
            ones_heap.reserve(cand_cap);
        }
        if zeros_heap.capacity() < cand_cap {
            zeros_heap.reserve(cand_cap);
        }
        for i in 0..n {
            let gi = self.linearized_flip_delta(x, res, i);
            let entry = CandEntry { g: gi, idx: i };
            if x[i] != 0 {
                push_bounded_cand(ones_heap, cand_cap, entry);
            } else {
                push_bounded_cand(zeros_heap, cand_cap, entry);
            }
        }

        let cmp = |a: &(f64, usize), b: &(f64, usize)| {
            a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
        };
        ones.clear();
        ones.extend(ones_heap.drain().map(|e| (e.g, e.idx)));
        ones.sort_unstable_by(cmp);
        zeros.clear();
        zeros.extend(zeros_heap.drain().map(|e| (e.g, e.idx)));
        zeros.sort_unstable_by(cmp);

        let n_ones = ones.len();
        let n_zeros = zeros.len();
        g_ones.clear();
        g_ones.extend(ones.iter().map(|&(g, _)| g));
        g_zeros.clear();
        g_zeros.extend(zeros.iter().map(|&(g, _)| g));
        used_ones.clear();
        used_ones.resize(n_ones, false);
        used_zeros.clear();
        used_zeros.resize(n_zeros, false);
        cand_by_vid.clear();

        let half_mu_sq = 0.5 * self.mu * self.mu;
        let opp_reg_lb = 2.0 * self.min_reg_w;
        let mut swap_flips = 0usize;

        if n_ones > 0 && n_zeros > 0 {
            let mut g_clean_sorted = true;
            for (a_pos, &(_, i)) in ones.iter().enumerate() {
                if used_ones[a_pos] {
                    continue;
                }
                let gi = g_ones[a_pos];
                if g_clean_sorted && gi + zeros[0].0 + opp_reg_lb >= threshold {
                    break;
                }
                let mut best_j: Option<(usize, usize)> = None;
                let mut best_de = threshold;
                let mut best_diff_nsq = 0.0_f64;
                for (b_pos, &(_, j)) in zeros.iter().enumerate() {
                    if used_zeros[b_pos] {
                        continue;
                    }
                    let gj = g_zeros[b_pos];
                    if gi + gj + opp_reg_lb >= best_de {
                        if g_clean_sorted {
                            break;
                        }
                        continue;
                    }
                    let diff_nsq = self.pair_col_diff_norm_sq(i, -1.0, j, 1.0);
                    let w_ij = self.reg_edge_weight(i, j);
                    let de = gi + gj + half_mu_sq * diff_nsq + 2.0 * w_ij;
                    if de < best_de {
                        best_de = de;
                        best_j = Some((b_pos, j));
                        best_diff_nsq = diff_nsq;
                    }
                }
                if let Some((b_pos, j)) = best_j {
                    let exact_de = self.pair_flip_delta_raw(x, res, i, j);
                    if exact_de < threshold {
                        self.apply_pair_flip_raw(x, res, i, j);
                        used_ones[a_pos] = true;
                        used_zeros[b_pos] = true;
                        swap_flips += 2;
                        g_clean_sorted = false;
                        if best_diff_nsq == 0.0 {
                            ensure_cand_by_vid(ones, zeros, cand_by_vid);
                            self.update_g_after_reg_flip_cands(
                                x,
                                i,
                                true,
                                n_ones,
                                cand_by_vid,
                                g_ones,
                                g_zeros,
                            );
                            self.update_g_after_reg_flip_cands(
                                x,
                                j,
                                false,
                                n_ones,
                                cand_by_vid,
                                g_ones,
                                g_zeros,
                            );
                        } else {
                            for (u_pos, &(_, u)) in ones.iter().enumerate().skip(a_pos + 1) {
                                if !used_ones[u_pos] {
                                    g_ones[u_pos] = self.linearized_flip_delta(x, res, u);
                                }
                            }
                            for (v_pos, &(_, v)) in zeros.iter().enumerate() {
                                if !used_zeros[v_pos] {
                                    g_zeros[v_pos] = self.linearized_flip_delta(x, res, v);
                                }
                            }
                        }
                    }
                }
            }
        }

        if self.has_mixed_a_signs {
            let same_reg_lb = -2.0 * self.max_pos_reg_w;
            for group_idx in 0..2 {
                let (group, dx_sign, old_val) = if group_idx == 0 {
                    (ones.as_slice(), -1.0_f64, true)
                } else {
                    (zeros.as_slice(), 1.0_f64, false)
                };
                if group.len() < 2 {
                    continue;
                }
                let mut g_clean_sorted = swap_flips == 0;
                if swap_flips > 0 {
                    let (g_cur, used_cur) = if group_idx == 0 {
                        (g_ones.as_mut_slice(), used_ones.as_slice())
                    } else {
                        (g_zeros.as_mut_slice(), used_zeros.as_slice())
                    };
                    for (u_pos, &(_, u)) in group.iter().enumerate() {
                        if !used_cur[u_pos] {
                            g_cur[u_pos] = self.linearized_flip_delta(x, res, u);
                        }
                    }
                }
                for (a_pos, &(_, i)) in group.iter().enumerate() {
                    let is_used_i = if group_idx == 0 {
                        used_ones[a_pos]
                    } else {
                        used_zeros[a_pos]
                    };
                    if is_used_i {
                        continue;
                    }
                    let gi = if group_idx == 0 {
                        g_ones[a_pos]
                    } else {
                        g_zeros[a_pos]
                    };
                    if g_clean_sorted
                        && a_pos + 1 < group.len()
                        && gi + group[a_pos + 1].0 + same_reg_lb >= threshold
                    {
                        break;
                    }
                    let mut best_j: Option<(usize, usize)> = None;
                    let mut best_de = threshold;
                    let mut best_diff_nsq = 0.0_f64;
                    for (b_pos, &(_, j)) in group.iter().enumerate().skip(a_pos + 1) {
                        let is_used_j = if group_idx == 0 {
                            used_ones[b_pos]
                        } else {
                            used_zeros[b_pos]
                        };
                        if is_used_j {
                            continue;
                        }
                        let gj = if group_idx == 0 {
                            g_ones[b_pos]
                        } else {
                            g_zeros[b_pos]
                        };
                        if gi + gj + same_reg_lb >= best_de {
                            if g_clean_sorted {
                                break;
                            }
                            continue;
                        }
                        let diff_nsq = self.pair_col_diff_norm_sq(i, dx_sign, j, dx_sign);
                        let w_ij = self.reg_edge_weight(i, j);
                        let de = gi + gj + half_mu_sq * diff_nsq - 2.0 * w_ij;
                        if de < best_de {
                            best_de = de;
                            best_j = Some((b_pos, j));
                            best_diff_nsq = diff_nsq;
                        }
                    }
                    if let Some((b_pos, j)) = best_j {
                        let exact_de = self.pair_flip_delta_raw(x, res, i, j);
                        if exact_de < threshold {
                            self.apply_pair_flip_raw(x, res, i, j);
                            if group_idx == 0 {
                                used_ones[a_pos] = true;
                                used_ones[b_pos] = true;
                            } else {
                                used_zeros[a_pos] = true;
                                used_zeros[b_pos] = true;
                            }
                            swap_flips += 2;
                            g_clean_sorted = false;
                            if best_diff_nsq == 0.0 {
                                ensure_cand_by_vid(ones, zeros, cand_by_vid);
                                self.update_g_after_reg_flip_cands(
                                    x,
                                    i,
                                    old_val,
                                    n_ones,
                                    cand_by_vid,
                                    g_ones,
                                    g_zeros,
                                );
                                self.update_g_after_reg_flip_cands(
                                    x,
                                    j,
                                    old_val,
                                    n_ones,
                                    cand_by_vid,
                                    g_ones,
                                    g_zeros,
                                );
                            } else {
                                let (g_cur, used_cur) = if group_idx == 0 {
                                    (g_ones.as_mut_slice(), used_ones.as_slice())
                                } else {
                                    (g_zeros.as_mut_slice(), used_zeros.as_slice())
                                };
                                for (u_pos, &(_, u)) in group.iter().enumerate().skip(a_pos + 1) {
                                    if !used_cur[u_pos] {
                                        g_cur[u_pos] = self.linearized_flip_delta(x, res, u);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if swap_flips > 0 {
            self.refresh_scalar_residual_raw(x, res);
        }
        swap_flips
    }

    pub fn quench_binary(
        &self,
        cand: &mut BinaryCandidate<'_>,
        max_passes: usize,
    ) -> (f64, usize) {
        cand.assert_same_model(self);
        let (energy, flips) = self.quench_binary_raw(&mut cand.x, &mut cand.res, max_passes);
        cand.energy = energy;
        (energy, flips)
    }

    pub(crate) fn quench_binary_raw(
        &self,
        x: &mut [u8],
        res: &mut [f64],
        max_passes: usize,
    ) -> (f64, usize) {
        let mut swap_scratch = SwapQuenchScratch::new();
        self.quench_binary_with_scratch(x, res, max_passes, &mut swap_scratch)
    }

    pub(super) fn quench_binary_with_scratch(
        &self,
        x: &mut [u8],
        res: &mut [f64],
        max_passes: usize,
        swap_scratch: &mut SwapQuenchScratch,
    ) -> (f64, usize) {
        assert_eq!(x.len(), self.num_vars);
        assert_eq!(res.len(), self.num_meas);
        let threshold = -1e-12 * self.energy_scale.max(1e-30);
        let mut total_flips = 0usize;
        let mut passes_used = 0usize;
        while passes_used < max_passes {
            let mut pass_flips = 0usize;
            for i in 0..self.num_vars {
                let de = self.single_flip_delta_raw(x, res, i);
                if de < threshold {
                    self.apply_single_flip_raw(x, res, i);
                    pass_flips += 1;
                }
            }
            passes_used += 1;
            total_flips += pass_flips;
            if passes_used % REFRESH_PERIOD == 0 {
                self.refresh_scalar_residual_raw(x, res);
            }
            if pass_flips == 0 {
                if self.num_meas == 0 || self.mu == 0.0 || self.num_vars < 2 {
                    break;
                }
                let swap_flips = self.swap_quench_pass(x, res, threshold, swap_scratch);
                if swap_flips == 0 {
                    break;
                }
                total_flips += swap_flips;
            }
        }
        self.refresh_scalar_residual_raw(x, res);
        let energy = self.eval_binary_from_residual_raw(x, res).total;
        (energy, total_flips)
    }
}

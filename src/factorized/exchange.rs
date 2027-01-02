use super::candidate::BinaryCandidate;
use super::model::FactorizedIsing;
use super::replica::{BoundedScratchPool, ContState, FactorizedReplica};
use crate::exchange::{build_butterfly_rounds, fill_all_pairs_round, PairSchedule};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

const MAX_REJECTED_CLUSTERS: usize = 256;
const MAX_REJECTED_RAY_ENTRIES: usize = 65536;
pub(super) const MULTI_CLUSTER_RAY_OP_BUDGET: usize = 200_000;
pub(super) const MAX_GREEDY_CHAIN: usize = 32;

#[derive(Debug, Clone)]
pub struct ButterflyWorkspace {
    pub(super) model_id: u64,
    pub(super) disagree: Vec<u8>,
    pub(super) visit_stamp: Vec<u16>,
    pub(super) cur_visit_stamp: u16,
    pub(super) ray_stamp: Vec<u16>,
    pub(super) cur_ray_stamp: u16,
    pub(super) delta_r: Vec<f64>,
    pub(super) touched_rays: Vec<u32>,
    pub(super) cluster: Vec<u32>,
    pub(super) rej_vert_offsets: Vec<u32>,
    pub(super) rej_verts: Vec<u32>,
    pub(super) rej_ray_offsets: Vec<u32>,
    pub(super) rej_ray_idx: Vec<u32>,
    pub(super) rej_ray_val: Vec<f64>,
    pub(super) rej_d_reg: Vec<f64>,
    pub(super) rej_d_lin: Vec<f64>,
    pub(super) rej_norm_sq: Vec<f64>,
    pub(super) rej_g_cur: Vec<f64>,
    pub(super) rej_de_cur: Vec<f64>,
    pub(super) rej_used: Vec<u8>,
    pub(super) rej_in_subset: Vec<u8>,
    pub(super) rej_order: Vec<usize>,
    pub(super) cand_subset: Vec<usize>,
    pub(super) best_subset: Vec<usize>,
}

impl ButterflyWorkspace {
    pub fn new(model: &FactorizedIsing) -> Self {
        Self {
            model_id: model.model_id(),
            disagree: vec![0u8; model.num_vars],
            visit_stamp: vec![0u16; model.num_vars],
            cur_visit_stamp: 0,
            ray_stamp: vec![0u16; model.num_meas],
            cur_ray_stamp: 0,
            delta_r: vec![0.0_f64; model.num_meas],
            touched_rays: Vec::with_capacity(model.num_meas.min(4096)),
            cluster: Vec::with_capacity(model.num_vars.min(4096)),
            rej_vert_offsets: Vec::new(),
            rej_verts: Vec::new(),
            rej_ray_offsets: Vec::new(),
            rej_ray_idx: Vec::new(),
            rej_ray_val: Vec::new(),
            rej_d_reg: Vec::new(),
            rej_d_lin: Vec::new(),
            rej_norm_sq: Vec::new(),
            rej_g_cur: Vec::new(),
            rej_de_cur: Vec::new(),
            rej_used: Vec::new(),
            rej_in_subset: Vec::new(),
            rej_order: Vec::new(),
            cand_subset: Vec::new(),
            best_subset: Vec::new(),
        }
    }

    #[inline]
    pub fn model_id(&self) -> u64 {
        self.model_id
    }

    #[inline]
    pub(crate) fn assert_same_model(&self, model: &FactorizedIsing) {
        assert_eq!(
            self.model_id,
            model.model_id(),
            "ButterflyWorkspace model_id {} does not match FactorizedIsing model_id {}",
            self.model_id,
            model.model_id()
        );
    }

    #[inline]
    pub(super) fn next_visit_stamp(&mut self) {
        self.cur_visit_stamp = self.cur_visit_stamp.wrapping_add(1);
        if self.cur_visit_stamp == 0 {
            self.visit_stamp.fill(0);
            self.cur_visit_stamp = 1;
        }
    }

    #[inline]
    pub(super) fn next_ray_stamp(&mut self) {
        self.cur_ray_stamp = self.cur_ray_stamp.wrapping_add(1);
        if self.cur_ray_stamp == 0 {
            self.ray_stamp.fill(0);
            self.cur_ray_stamp = 1;
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FactorizedRgcxStats {
    pub total_pairs: usize,
    pub skipped_identical_pairs: usize,
    pub total_clusters: usize,
    pub exchanged_clusters: usize,
    pub total_energy_gain: f64,
}

impl FactorizedRgcxStats {
    #[inline]
    pub fn merge(&mut self, other: Self) {
        self.total_pairs += other.total_pairs;
        self.skipped_identical_pairs += other.skipped_identical_pairs;
        self.total_clusters += other.total_clusters;
        self.exchanged_clusters += other.exchanged_clusters;
        self.total_energy_gain += other.total_energy_gain;
    }
}


struct RecombineView<'a> {
    x: &'a mut [u8],
    res: &'a mut [f64],
    energy: &'a mut f64,
    cont: Option<&'a mut ContState>,
}

fn pair_recombine_factorized(
    model: &FactorizedIsing,
    ws: &mut ButterflyWorkspace,
    rep_a: &mut FactorizedReplica,
    rep_b: &mut FactorizedReplica,
) -> FactorizedRgcxStats {
    let stats = pair_recombine_views(
        model,
        ws,
        RecombineView {
            x: &mut rep_a.x,
            res: &mut rep_a.res,
            energy: &mut rep_a.energy,
            cont: Some(&mut rep_a.cont),
        },
        RecombineView {
            x: &mut rep_b.x,
            res: &mut rep_b.res,
            energy: &mut rep_b.energy,
            cont: Some(&mut rep_b.cont),
        },
    );
    if stats.exchanged_clusters > 0 {
        rep_a.res_dirty = true;
        rep_b.res_dirty = true;
        if rep_a.energy < rep_a.best_energy {
            rep_a.best_energy = rep_a.energy;
            rep_a.best_x.clone_from(&rep_a.x);
        }
        if rep_b.energy < rep_b.best_energy {
            rep_b.best_energy = rep_b.energy;
            rep_b.best_x.clone_from(&rep_b.x);
        }
    }
    stats
}

fn pair_recombine_views<'a>(
    model: &FactorizedIsing,
    ws: &mut ButterflyWorkspace,
    mut rep_a: RecombineView<'a>,
    mut rep_b: RecombineView<'a>,
) -> FactorizedRgcxStats {
    let n = model.num_vars;
    assert_eq!(rep_a.x.len(), n);
    assert_eq!(rep_b.x.len(), n);
    assert_eq!(rep_a.res.len(), model.num_meas);
    assert_eq!(rep_b.res.len(), model.num_meas);
    let mut d_count = 0usize;
    for i in 0..n {
        let diff = u8::from((rep_a.x[i] != 0) != (rep_b.x[i] != 0));
        ws.disagree[i] = diff;
        d_count += diff as usize;
    }
    if d_count == 0 {
        return FactorizedRgcxStats {
            total_pairs: 1,
            skipped_identical_pairs: 1,
            ..Default::default()
        };
    }

    let (t, u) = if *rep_a.energy <= *rep_b.energy {
        (&mut rep_a, &mut rep_b)
    } else {
        (&mut rep_b, &mut rep_a)
    };
    let best_before = *t.energy;
    let swap_threshold = -1e-12 * model.energy_scale.max(1e-30);

    ws.next_visit_stamp();
    let v_stamp = ws.cur_visit_stamp;

    ws.rej_vert_offsets.clear();
    ws.rej_vert_offsets.push(0);
    ws.rej_verts.clear();
    ws.rej_ray_offsets.clear();
    ws.rej_ray_offsets.push(0);
    ws.rej_ray_idx.clear();
    ws.rej_ray_val.clear();
    ws.rej_d_reg.clear();
    ws.rej_d_lin.clear();
    ws.rej_norm_sq.clear();
    ws.rej_g_cur.clear();
    ws.rej_de_cur.clear();
    ws.rej_used.clear();

    let mut num_clusters = 0usize;
    let mut exchanged_clusters = 0usize;
    let mut res_mutated_since_record = false;

    for start in 0..n {
        if ws.disagree[start] == 0 || ws.visit_stamp[start] == v_stamp {
            continue;
        }
        ws.visit_stamp[start] = v_stamp;
        ws.cluster.clear();
        ws.cluster.push(start as u32);
        let mut head = 0usize;
        while head < ws.cluster.len() {
            let i = ws.cluster[head] as usize;
            head += 1;
            let rlo = model.reg_offsets[i] as usize;
            let rhi = model.reg_offsets[i + 1] as usize;
            for &nbr in &model.reg_nbr[rlo..rhi] {
                let j = nbr as usize;
                if ws.disagree[j] != 0 && ws.visit_stamp[j] != v_stamp {
                    ws.visit_stamp[j] = v_stamp;
                    ws.cluster.push(j as u32);
                }
            }
        }

        num_clusters += 1;
        if ws.cluster.len() == d_count {
            continue;
        }

        let (de_t, d_reg_t, d_lin_t) = {
            let cluster_len = ws.cluster.len();
            ws.next_ray_stamp();
            let r_stamp = ws.cur_ray_stamp;
            ws.touched_rays.clear();

            let mu = model.mu;
            let mut d_reg = 0.0_f64;
            let mut d_lin = 0.0_f64;

            let linear = model.linear.as_deref();
            for c_idx in 0..cluster_len {
                let i = ws.cluster[c_idx] as usize;
                let xi = t.x[i] != 0;
                let dx = if xi { -1.0 } else { 1.0 };
                if let Some(lin_coeffs) = linear {
                    d_lin += lin_coeffs[i] * dx;
                }
                let mu_dx = mu * dx;

                let lo = model.col_offsets[i] as usize;
                let hi = model.col_offsets[i + 1] as usize;
                for idx in lo..hi {
                    let m = model.row_idx[idx] as usize;
                    let term = mu_dx * model.values[idx];
                    if ws.ray_stamp[m] != r_stamp {
                        ws.ray_stamp[m] = r_stamp;
                        ws.delta_r[m] = term;
                        ws.touched_rays.push(m as u32);
                    } else {
                        ws.delta_r[m] += term;
                    }
                }

                let rlo = model.reg_offsets[i] as usize;
                let rhi = model.reg_offsets[i + 1] as usize;
                for e in rlo..rhi {
                    let j = model.reg_nbr[e] as usize;
                    if ws.disagree[j] != 0 {
                        continue;
                    }
                    let w = model.reg_w[e];
                    if (t.x[j] != 0) == xi {
                        d_reg += w;
                    } else {
                        d_reg -= w;
                    }
                }
            }

            let mut d_data = 0.0_f64;
            for &m_u32 in &ws.touched_rays {
                let m = m_u32 as usize;
                let dr = ws.delta_r[m];
                d_data = dr.mul_add(t.res[m] + 0.5 * dr, d_data);
            }
            (d_data + d_reg + d_lin, d_reg, d_lin)
        };

        if de_t < swap_threshold {
            exchanged_clusters += 1;
            if !ws.rej_d_reg.is_empty() {
                res_mutated_since_record = true;
            }

            let mut d_data_u = 0.0_f64;
            for &m_u32 in &ws.touched_rays {
                let m = m_u32 as usize;
                let dr = ws.delta_r[m];
                t.res[m] += dr;
                let neg_dr = -dr;
                d_data_u = neg_dr.mul_add(u.res[m] + 0.5 * neg_dr, d_data_u);
                u.res[m] += neg_dr;
            }
            for &v in &ws.cluster {
                let i = v as usize;
                std::mem::swap(&mut t.x[i], &mut u.x[i]);
            }
            if let (Some(ct), Some(cu)) = (t.cont.as_deref_mut(), u.cont.as_deref_mut()) {
                ct.swap_cluster(cu, &ws.cluster);
            }
            *t.energy += de_t;
            *u.energy += d_data_u - d_reg_t - d_lin_t;
        } else if model.num_meas > 0
            && ws.rej_d_reg.len() < MAX_REJECTED_CLUSTERS
            && ws.rej_ray_idx.len() < MAX_REJECTED_RAY_ENTRIES
        {
            let mut nonzeros = 0usize;
            for &m_u32 in &ws.touched_rays {
                if ws.delta_r[m_u32 as usize] != 0.0 {
                    nonzeros += 1;
                }
            }
            if nonzeros > 0 && ws.rej_ray_idx.len() + nonzeros <= MAX_REJECTED_RAY_ENTRIES {
                ws.rej_verts.extend_from_slice(&ws.cluster);
                ws.rej_vert_offsets.push(ws.rej_verts.len() as u32);
                let mut dot_r = 0.0_f64;
                let mut norm_sq = 0.0_f64;
                for &m_u32 in &ws.touched_rays {
                    let m = m_u32 as usize;
                    let dr = ws.delta_r[m];
                    if dr != 0.0 {
                        ws.rej_ray_idx.push(m_u32);
                        ws.rej_ray_val.push(dr);
                        dot_r = dr.mul_add(t.res[m], dot_r);
                        norm_sq = dr.mul_add(dr, norm_sq);
                    }
                }
                ws.rej_ray_offsets.push(ws.rej_ray_idx.len() as u32);
                let g_t = d_reg_t + d_lin_t + dot_r;
                ws.rej_d_reg.push(d_reg_t);
                ws.rej_d_lin.push(d_lin_t);
                ws.rej_norm_sq.push(norm_sq);
                ws.rej_g_cur.push(g_t);
                ws.rej_de_cur.push(g_t + 0.5 * norm_sq);
                ws.rej_used.push(0);
            }
        }
    }

    let num_rej = ws.rej_d_reg.len();
    let remaining_unexchanged = num_clusters.saturating_sub(exchanged_clusters);
    if num_rej > 0 && (num_rej >= 2 || res_mutated_since_record) && remaining_unexchanged >= 2 {
        exchanged_clusters += recombine_rejected_clusters(
            ws,
            t,
            u,
            remaining_unexchanged,
            swap_threshold,
            res_mutated_since_record,
        );
    }

    let total_energy_gain = (best_before - (*t.energy).min(*u.energy)).max(0.0);

    FactorizedRgcxStats {
        total_pairs: 1,
        skipped_identical_pairs: 0,
        total_clusters: num_clusters,
        exchanged_clusters,
        total_energy_gain,
    }
}

fn commit_rejected_subset(
    ws: &mut ButterflyWorkspace,
    t: &mut RecombineView<'_>,
    u: &mut RecombineView<'_>,
    swap_threshold: f64,
) -> Option<bool> {
    ws.next_ray_stamp();
    let r_stamp = ws.cur_ray_stamp;
    ws.touched_rays.clear();
    let mut d_reg_s = 0.0_f64;
    let mut d_lin_s = 0.0_f64;
    for &k in &ws.best_subset {
        d_reg_s += ws.rej_d_reg[k];
        d_lin_s += ws.rej_d_lin[k];
        let rlo = ws.rej_ray_offsets[k] as usize;
        let rhi = ws.rej_ray_offsets[k + 1] as usize;
        for idx in rlo..rhi {
            let m = ws.rej_ray_idx[idx] as usize;
            let dr = ws.rej_ray_val[idx];
            if ws.ray_stamp[m] != r_stamp {
                ws.ray_stamp[m] = r_stamp;
                ws.delta_r[m] = dr;
                ws.touched_rays.push(m as u32);
            } else {
                ws.delta_r[m] += dr;
            }
        }
    }

    let mut d_data_t = 0.0_f64;
    let mut res_changed = false;
    for &m_u32 in &ws.touched_rays {
        let m = m_u32 as usize;
        let dr = ws.delta_r[m];
        if dr != 0.0 {
            res_changed = true;
            d_data_t = dr.mul_add(t.res[m] + 0.5 * dr, d_data_t);
        }
    }
    let exact_de_t = d_data_t + d_reg_s + d_lin_s;
    if exact_de_t >= swap_threshold {
        return None;
    }

    let mut d_data_u = 0.0_f64;
    if res_changed {
        for &m_u32 in &ws.touched_rays {
            let m = m_u32 as usize;
            let dr = ws.delta_r[m];
            if dr != 0.0 {
                t.res[m] += dr;
                let neg_dr = -dr;
                d_data_u = neg_dr.mul_add(u.res[m] + 0.5 * neg_dr, d_data_u);
                u.res[m] += neg_dr;
            }
        }
    }

    for &k in &ws.best_subset {
        ws.rej_used[k] = 1;
        let vlo = ws.rej_vert_offsets[k] as usize;
        let vhi = ws.rej_vert_offsets[k + 1] as usize;
        let verts = &ws.rej_verts[vlo..vhi];
        for &v in verts {
            let i = v as usize;
            std::mem::swap(&mut t.x[i], &mut u.x[i]);
        }
        if let (Some(ct), Some(cu)) = (t.cont.as_deref_mut(), u.cont.as_deref_mut()) {
            ct.swap_cluster(cu, verts);
        }
    }

    *t.energy += exact_de_t;
    *u.energy += d_data_u - d_reg_s - d_lin_s;
    Some(res_changed)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_greedy_cluster_seed(
    ws: &mut ButterflyWorkspace,
    seed: usize,
    max_subset_len: usize,
    sum_neg_g: f64,
    lb_eps: f64,
    best_de: &mut f64,
    total_ray_ops: &mut usize,
) {
    ws.cand_subset.clear();
    ws.cand_subset.push(seed);
    ws.rej_in_subset[seed] = 1;

    ws.next_ray_stamp();
    let s_stamp = ws.cur_ray_stamp;
    ws.touched_rays.clear();
    let slo = ws.rej_ray_offsets[seed] as usize;
    let shi = ws.rej_ray_offsets[seed + 1] as usize;
    for idx in slo..shi {
        let m = ws.rej_ray_idx[idx] as usize;
        ws.ray_stamp[m] = s_stamp;
        ws.delta_r[m] = ws.rej_ray_val[idx];
        ws.touched_rays.push(m as u32);
    }
    let mut cur_sum_g = ws.rej_g_cur[seed];
    let mut cur_norm_sq = ws.rej_norm_sq[seed];
    let mut cur_de = cur_sum_g + 0.5 * cur_norm_sq;
    let mut rem_neg_g = if cur_sum_g < 0.0 {
        sum_neg_g - cur_sum_g
    } else {
        sum_neg_g
    };
    *total_ray_ops += shi - slo;

    while ws.cand_subset.len() < max_subset_len && *total_ray_ops < MULTI_CLUSTER_RAY_OP_BUDGET {
        if cur_sum_g + rem_neg_g - lb_eps >= *best_de {
            break;
        }
        let mut pick_b: Option<usize> = None;
        let mut pick_de = f64::INFINITY;
        let mut pick_norm_sq = f64::INFINITY;
        for &b in &ws.rej_order {
            if ws.rej_in_subset[b] != 0 {
                continue;
            }
            let blo = ws.rej_ray_offsets[b] as usize;
            let bhi = ws.rej_ray_offsets[b + 1] as usize;
            *total_ray_ops += bhi - blo;
            let mut cand_norm_sq = cur_norm_sq;
            for idx in blo..bhi {
                let m = ws.rej_ray_idx[idx] as usize;
                let dr_b = ws.rej_ray_val[idx];
                if ws.ray_stamp[m] == s_stamp {
                    let old_r = ws.delta_r[m];
                    let new_r = old_r + dr_b;
                    cand_norm_sq = dr_b.mul_add(old_r + new_r, cand_norm_sq);
                } else {
                    cand_norm_sq = dr_b.mul_add(dr_b, cand_norm_sq);
                }
            }
            let cand_norm_sq = cand_norm_sq.max(0.0);
            let cand_de = cur_sum_g + ws.rej_g_cur[b] + 0.5 * cand_norm_sq;
            if cand_de < pick_de {
                pick_de = cand_de;
                pick_norm_sq = cand_norm_sq;
                pick_b = Some(b);
            }
            if *total_ray_ops >= MULTI_CLUSTER_RAY_OP_BUDGET {
                break;
            }
        }
        let Some(b) = pick_b else {
            break;
        };
        if pick_de >= cur_de && pick_norm_sq > cur_norm_sq + 1e-12 {
            break;
        }
        ws.cand_subset.push(b);
        ws.rej_in_subset[b] = 1;
        let gb = ws.rej_g_cur[b];
        cur_sum_g += gb;
        if gb < 0.0 {
            rem_neg_g -= gb;
        }
        let blo = ws.rej_ray_offsets[b] as usize;
        let bhi = ws.rej_ray_offsets[b + 1] as usize;
        *total_ray_ops += bhi - blo;
        for idx in blo..bhi {
            let m = ws.rej_ray_idx[idx] as usize;
            let dr_b = ws.rej_ray_val[idx];
            if ws.ray_stamp[m] != s_stamp {
                ws.ray_stamp[m] = s_stamp;
                ws.delta_r[m] = dr_b;
                ws.touched_rays.push(m as u32);
            } else {
                ws.delta_r[m] += dr_b;
            }
        }
        cur_norm_sq = pick_norm_sq;
        cur_de = cur_sum_g + 0.5 * cur_norm_sq;
        if cur_de < *best_de {
            *total_ray_ops += ws.touched_rays.len();
            let mut fresh_norm_sq = 0.0_f64;
            for &m_u32 in &ws.touched_rays {
                let r = ws.delta_r[m_u32 as usize];
                fresh_norm_sq = r.mul_add(r, fresh_norm_sq);
            }
            cur_norm_sq = fresh_norm_sq;
            cur_de = cur_sum_g + 0.5 * cur_norm_sq;
            if cur_de < *best_de {
                *best_de = cur_de;
                ws.best_subset.clear();
                ws.best_subset.extend_from_slice(&ws.cand_subset);
            }
        }
    }

    for &k in &ws.cand_subset {
        ws.rej_in_subset[k] = 0;
    }
}

fn recombine_rejected_clusters(
    ws: &mut ButterflyWorkspace,
    t: &mut RecombineView<'_>,
    u: &mut RecombineView<'_>,
    mut remaining_unexchanged: usize,
    swap_threshold: f64,
    mut need_refresh: bool,
) -> usize {
    let num_rej = ws.rej_d_reg.len();
    ws.rej_in_subset.clear();
    ws.rej_in_subset.resize(num_rej, 0);
    let mut added_exchanges = 0usize;
    let mut total_ray_ops = 0usize;

    loop {
        if remaining_unexchanged < 2 {
            break;
        }

        if need_refresh {
            for k in 0..num_rej {
                if ws.rej_used[k] != 0 {
                    continue;
                }
                let rlo = ws.rej_ray_offsets[k] as usize;
                let rhi = ws.rej_ray_offsets[k + 1] as usize;
                let mut dot_r = 0.0_f64;
                for idx in rlo..rhi {
                    let m = ws.rej_ray_idx[idx] as usize;
                    dot_r = ws.rej_ray_val[idx].mul_add(t.res[m], dot_r);
                }
                let g = ws.rej_d_reg[k] + ws.rej_d_lin[k] + dot_r;
                ws.rej_g_cur[k] = g;
                ws.rej_de_cur[k] = g + 0.5 * ws.rej_norm_sq[k];
            }
        }

        ws.rej_order.clear();
        let mut best_single: Option<(usize, f64)> = None;
        for k in 0..num_rej {
            if ws.rej_used[k] != 0 {
                continue;
            }
            ws.rej_order.push(k);
            let de = ws.rej_de_cur[k];
            if de < swap_threshold {
                match best_single {
                    None => best_single = Some((k, de)),
                    Some((_, cur_best)) if de < cur_best => best_single = Some((k, de)),
                    _ => {}
                }
            }
        }

        if let Some((best_k, _)) = best_single {
            ws.best_subset.clear();
            ws.best_subset.push(best_k);
            if let Some(res_changed) = commit_rejected_subset(ws, t, u, swap_threshold) {
                added_exchanges += 1;
                remaining_unexchanged -= 1;
                need_refresh = res_changed;
                continue;
            }
            break;
        }

        let active_count = ws.rej_order.len();
        if active_count < 2 || remaining_unexchanged < 3 {
            break;
        }
        if total_ray_ops >= MULTI_CLUSTER_RAY_OP_BUDGET {
            break;
        }

        ws.rej_order.sort_unstable_by(|&a, &b| {
            ws.rej_g_cur[a]
                .total_cmp(&ws.rej_g_cur[b])
                .then_with(|| a.cmp(&b))
        });

        let mut neg_count = 0usize;
        let mut sum_neg_g = 0.0_f64;
        for &k in &ws.rej_order {
            let gk = ws.rej_g_cur[k];
            if gk < 0.0 {
                neg_count += 1;
                sum_neg_g += gk;
            } else {
                break;
            }
        }
        if neg_count == 0 || sum_neg_g >= swap_threshold {
            break;
        }

        ws.best_subset.clear();
        let mut best_de = swap_threshold;

        for a_pos in 0..neg_count {
            let a = ws.rej_order[a_pos];
            let ga = ws.rej_g_cur[a];
            if a_pos + 1 < active_count && ga + ws.rej_g_cur[ws.rej_order[a_pos + 1]] >= best_de {
                break;
            }
            if total_ray_ops >= MULTI_CLUSTER_RAY_OP_BUDGET {
                break;
            }
            ws.next_ray_stamp();
            let r_stamp = ws.cur_ray_stamp;
            let alo = ws.rej_ray_offsets[a] as usize;
            let ahi = ws.rej_ray_offsets[a + 1] as usize;
            for idx in alo..ahi {
                let m = ws.rej_ray_idx[idx] as usize;
                ws.ray_stamp[m] = r_stamp;
                ws.delta_r[m] = ws.rej_ray_val[idx];
            }
            let norm_sq_a = ws.rej_norm_sq[a];
            total_ray_ops += ahi - alo;

            for b_pos in (a_pos + 1)..active_count {
                let b = ws.rej_order[b_pos];
                let sum_g = ga + ws.rej_g_cur[b];
                if sum_g >= best_de {
                    break;
                }
                let blo = ws.rej_ray_offsets[b] as usize;
                let bhi = ws.rej_ray_offsets[b + 1] as usize;
                total_ray_ops += bhi - blo;
                let mut pair_norm_sq = norm_sq_a;
                for idx in blo..bhi {
                    let m = ws.rej_ray_idx[idx] as usize;
                    let dr_b = ws.rej_ray_val[idx];
                    if ws.ray_stamp[m] == r_stamp {
                        let dr_a = ws.delta_r[m];
                        let s = dr_a + dr_b;
                        pair_norm_sq += s * s - dr_a * dr_a;
                    } else {
                        pair_norm_sq = dr_b.mul_add(dr_b, pair_norm_sq);
                    }
                }
                let pair_de = sum_g + 0.5 * pair_norm_sq.max(0.0);
                if pair_de < best_de {
                    best_de = pair_de;
                    ws.best_subset.clear();
                    ws.best_subset.push(a);
                    ws.best_subset.push(b);
                }
                if total_ray_ops >= MULTI_CLUSTER_RAY_OP_BUDGET {
                    break;
                }
            }
        }

        let max_subset_len = (remaining_unexchanged - 1)
            .min(active_count)
            .min(MAX_GREEDY_CHAIN);
        if max_subset_len >= 3 && total_ray_ops < MULTI_CLUSTER_RAY_OP_BUDGET {
            let max_seeds = if ws.best_subset.is_empty() {
                neg_count.min(16)
            } else {
                neg_count.min(8)
            };
            let lb_eps = 1e-12 * sum_neg_g.abs();
            for seed_pos in 0..max_seeds {
                if total_ray_ops >= MULTI_CLUSTER_RAY_OP_BUDGET {
                    break;
                }
                let seed = ws.rej_order[seed_pos];
                run_greedy_cluster_seed(
                    ws,
                    seed,
                    max_subset_len,
                    sum_neg_g,
                    lb_eps,
                    &mut best_de,
                    &mut total_ray_ops,
                );
            }
            if ws.best_subset.is_empty()
                && neg_count < active_count
                && total_ray_ops < MULTI_CLUSTER_RAY_OP_BUDGET
            {
                let mut bridge_seeds: Vec<(f64, usize)> = Vec::new();
                for &k in &ws.rej_order[neg_count..] {
                    if ws.rej_g_cur[k] + sum_neg_g - lb_eps < best_de {
                        bridge_seeds.push((ws.rej_norm_sq[k], k));
                    }
                }
                bridge_seeds.sort_unstable_by(|a, b| {
                    b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                });
                for &(_, seed) in bridge_seeds.iter().take(4) {
                    if total_ray_ops >= MULTI_CLUSTER_RAY_OP_BUDGET {
                        break;
                    }
                    run_greedy_cluster_seed(
                        ws,
                        seed,
                        max_subset_len,
                        sum_neg_g,
                        lb_eps,
                        &mut best_de,
                        &mut total_ray_ops,
                    );
                }
            }
        }

        if ws.best_subset.is_empty() {
            break;
        }
        let added = ws.best_subset.len();
        if let Some(res_changed) = commit_rejected_subset(ws, t, u, swap_threshold) {
            added_exchanges += added;
            remaining_unexchanged -= added;
            need_refresh = res_changed;
        } else {
            break;
        }
    }

    added_exchanges
}

pub fn butterfly2_recombine_binary_pair(
    model: &FactorizedIsing,
    ws: &mut ButterflyWorkspace,
    cand_a: &mut BinaryCandidate<'_>,
    cand_b: &mut BinaryCandidate<'_>,
) -> FactorizedRgcxStats {
    ws.assert_same_model(model);
    cand_a.assert_same_model(model);
    cand_b.assert_same_model(model);
    pair_recombine_views(
        model,
        ws,
        RecombineView {
            x: &mut cand_a.x,
            res: &mut cand_a.res,
            energy: &mut cand_a.energy,
            cont: None,
        },
        RecombineView {
            x: &mut cand_b.x,
            res: &mut cand_b.res,
            energy: &mut cand_b.energy,
            cont: None,
        },
    )
}

pub(super) enum FactorizedRgcxSchedule {
    Butterfly2 {
        rounds_down: Vec<Vec<(usize, usize)>>,
        rounds_up: Vec<Vec<(usize, usize)>>,
    },
    All {
        num_replicas: usize,
    },
}

impl FactorizedRgcxSchedule {
    pub(super) fn new(r: usize, schedule: PairSchedule) -> Self {
        match schedule {
            PairSchedule::Butterfly2 => Self::Butterfly2 {
                rounds_down: build_butterfly_rounds(r, true),
                rounds_up: build_butterfly_rounds(r, false),
            },
            PairSchedule::All => Self::All { num_replicas: r },
        }
    }
}

pub(super) fn run_rgcx_pass(
    model: &FactorizedIsing,
    replicas: &mut [FactorizedReplica],
    ws_pool: &BoundedScratchPool<ButterflyWorkspace>,
    schedule: &FactorizedRgcxSchedule,
    order: &mut Vec<usize>,
    parallel: bool,
) -> FactorizedRgcxStats {
    let r = replicas.len();
    if r < 2 {
        return FactorizedRgcxStats::default();
    }
    let stats = match schedule {
        FactorizedRgcxSchedule::Butterfly2 {
            rounds_down,
            rounds_up,
        } => {
            fill_sorted_order_by_energy(order, replicas);
            let mut stats =
                run_disjoint_rounds(model, replicas, ws_pool, order, rounds_down, parallel);
            fill_sorted_order_by_energy(order, replicas);
            let stats2 =
                run_disjoint_rounds(model, replicas, ws_pool, order, rounds_up, parallel);
            stats.merge(stats2);
            stats
        }
        FactorizedRgcxSchedule::All { num_replicas } => {
            fill_sorted_order_by_energy(order, replicas);
            let eff_r = (*num_replicas).min(r);
            run_all_pairs_streamed(model, replicas, ws_pool, order, eff_r, parallel)
        }
    };
    if stats.exchanged_clusters > 0 {
        let refresh_replica = |rep: &mut FactorizedReplica| {
            if rep.res_dirty {
                model.refresh_scalar_residual_raw(&rep.x, &mut rep.res);
                rep.energy = model.eval_binary_from_residual_raw(&rep.x, &rep.res).total;
                if rep.energy < rep.best_energy {
                    rep.best_energy = rep.energy;
                    rep.best_x.clone_from(&rep.x);
                }
                rep.res_dirty = false;
            }
        };
        if parallel {
            replicas.par_iter_mut().for_each(refresh_replica);
        } else {
            for rep in replicas.iter_mut() {
                refresh_replica(rep);
            }
        }
    }
    stats
}

pub(super) fn fill_sorted_order_by_energy(order: &mut Vec<usize>, replicas: &[FactorizedReplica]) {
    order.clear();
    order.extend(0..replicas.len());
    order.sort_unstable_by(|&a, &b| {
        replicas[a]
            .energy
            .total_cmp(&replicas[b].energy)
            .then_with(|| a.cmp(&b))
    });
}

pub(super) fn run_all_pairs_streamed(
    model: &FactorizedIsing,
    replicas: &mut [FactorizedReplica],
    ws_pool: &BoundedScratchPool<ButterflyWorkspace>,
    order: &[usize],
    eff_r: usize,
    parallel: bool,
) -> FactorizedRgcxStats {
    if eff_r < 2 {
        return FactorizedRgcxStats::default();
    }
    let max_diag = 2 * eff_r - 3;
    let mut round = Vec::with_capacity(eff_r / 2);
    let mut stats = FactorizedRgcxStats::default();
    if !parallel {
        let mut ws = ws_pool.checkout(|| ButterflyWorkspace::new(model));
        for diag in 1..=max_diag {
            fill_all_pairs_round(eff_r, diag, &mut round);
            for &(p, q) in &round {
                let ia = order[p];
                let ib = order[q];
                let ps = if ia < ib {
                    let (left, right) = replicas.split_at_mut(ib);
                    pair_recombine_factorized(model, &mut ws, &mut left[ia], &mut right[0])
                } else {
                    let (left, right) = replicas.split_at_mut(ia);
                    pair_recombine_factorized(model, &mut ws, &mut right[0], &mut left[ib])
                };
                stats.merge(ps);
            }
        }
        return stats;
    }

    let mut slots: Vec<Option<&mut FactorizedReplica>> = replicas.iter_mut().map(Some).collect();
    let mut active_pairs: Vec<(
        usize,
        usize,
        &mut FactorizedReplica,
        &mut FactorizedReplica,
        FactorizedRgcxStats,
    )> = Vec::with_capacity(slots.len() / 2);
    for diag in 1..=max_diag {
        fill_all_pairs_round(eff_r, diag, &mut round);
        run_disjoint_round_parallel(
            model,
            ws_pool,
            order,
            &round,
            &mut slots,
            &mut active_pairs,
            &mut stats,
        );
    }
    stats
}

pub(super) fn run_disjoint_round_parallel<'a>(
    model: &FactorizedIsing,
    ws_pool: &BoundedScratchPool<ButterflyWorkspace>,
    order: &[usize],
    round: &[(usize, usize)],
    slots: &mut [Option<&'a mut FactorizedReplica>],
    active_pairs: &mut Vec<(
        usize,
        usize,
        &'a mut FactorizedReplica,
        &'a mut FactorizedReplica,
        FactorizedRgcxStats,
    )>,
    stats: &mut FactorizedRgcxStats,
) {
    if round.is_empty() {
        return;
    }
    if round.len() == 1 {
        let (p, q) = round[0];
        let ia = order[p];
        let ib = order[q];
        let ra = slots[ia].take().expect("disjoint slot a");
        let rb = slots[ib].take().expect("disjoint slot b");
        let mut ws = ws_pool.checkout(|| ButterflyWorkspace::new(model));
        let ps = pair_recombine_factorized(model, &mut ws, ra, rb);
        stats.merge(ps);
        slots[ia] = Some(ra);
        slots[ib] = Some(rb);
    } else {
        active_pairs.clear();
        for &(p, q) in round {
            let ia = order[p];
            let ib = order[q];
            let ra = slots[ia].take().expect("disjoint slot a");
            let rb = slots[ib].take().expect("disjoint slot b");
            active_pairs.push((ia, ib, ra, rb, FactorizedRgcxStats::default()));
        }
        active_pairs.par_iter_mut().for_each_init(
            || ws_pool.checkout(|| ButterflyWorkspace::new(model)),
            |ws, (_, _, ra, rb, ps)| {
                *ps = pair_recombine_factorized(model, ws, ra, rb);
            },
        );
        for (ia, ib, ra, rb, ps) in active_pairs.drain(..) {
            stats.merge(ps);
            slots[ia] = Some(ra);
            slots[ib] = Some(rb);
        }
    }
}

pub(super) fn run_disjoint_rounds(
    model: &FactorizedIsing,
    replicas: &mut [FactorizedReplica],
    ws_pool: &BoundedScratchPool<ButterflyWorkspace>,
    order: &[usize],
    rounds: &[Vec<(usize, usize)>],
    parallel: bool,
) -> FactorizedRgcxStats {
    let mut stats = FactorizedRgcxStats::default();
    if !parallel {
        let mut ws = ws_pool.checkout(|| ButterflyWorkspace::new(model));
        for round in rounds {
            for &(p, q) in round {
                let ia = order[p];
                let ib = order[q];
                let ps = if ia < ib {
                    let (left, right) = replicas.split_at_mut(ib);
                    pair_recombine_factorized(model, &mut ws, &mut left[ia], &mut right[0])
                } else {
                    let (left, right) = replicas.split_at_mut(ia);
                    pair_recombine_factorized(model, &mut ws, &mut right[0], &mut left[ib])
                };
                stats.merge(ps);
            }
        }
        return stats;
    }

    let mut slots: Vec<Option<&mut FactorizedReplica>> = replicas.iter_mut().map(Some).collect();
    let mut active_pairs: Vec<(
        usize,
        usize,
        &mut FactorizedReplica,
        &mut FactorizedReplica,
        FactorizedRgcxStats,
    )> = Vec::with_capacity(slots.len() / 2);

    for round in rounds {
        run_disjoint_round_parallel(
            model,
            ws_pool,
            order,
            round,
            &mut slots,
            &mut active_pairs,
            &mut stats,
        );
    }

    stats
}

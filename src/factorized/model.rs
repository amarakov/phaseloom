use super::candidate::{BinaryCandidate, FactorizedEnergy, FactorizedEnergyBreakdown};
use super::exchange::ButterflyWorkspace;
use super::resources::{
    decompose_batch_count, estimate_factorized_working_set_bytes_with_rgcx_slots,
    FactorizedKernel, FactorizedPrecision,
};
use super::solve::FactorizedSolveConfig;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

static NEXT_FACTORIZED_MODEL_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone)]
pub(super) struct FactorizedF32Shadows {
    pub(super) values_f32: Vec<f32>,
    pub(super) col_norm_sq_f32: Vec<f32>,
    pub(super) ising_field_f32: Vec<f32>,
    pub(super) reg_w_half_f32: Vec<f32>,
}


#[derive(Debug, Clone)]
pub struct FactorizedIsing {
    pub(super) model_id: u64,
    pub(super) num_meas: usize,
    pub(super) num_vars: usize,
    pub(super) col_offsets: Vec<u32>,
    pub(super) row_idx: Vec<u32>,
    pub(super) values: Vec<f64>,
    pub(super) b: Vec<f64>,
    pub(super) b_norm: f64,
    pub(super) mu: f64,
    pub(super) col_norm_sq: Vec<f64>,
    pub(super) reg_edges: Vec<(u32, u32, f64)>,
    pub(super) reg_offsets: Vec<u32>,
    pub(super) reg_nbr: Vec<u32>,
    pub(super) reg_w: Vec<f64>,
    pub(super) linear: Option<Vec<f64>>,
    pub(super) ising_field: Vec<f64>,
    pub(super) ising_const: f64,
    pub(super) field_scale: f64,
    pub(super) energy_scale: f64,
    pub(super) min_reg_w: f64,
    pub(super) max_pos_reg_w: f64,
    pub(super) has_mixed_a_signs: bool,
    pub(super) f32_shadows: OnceLock<FactorizedF32Shadows>,
    pub(super) f32_ready: bool,
}

impl FactorizedIsing {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        num_meas: usize,
        num_vars: usize,
        mut col_offsets: Vec<u32>,
        mut row_idx: Vec<u32>,
        mut values: Vec<f64>,
        b: Vec<f64>,
        mu: f64,
        reg_edges_in: Vec<(u32, u32, f64)>,
        linear_in: Vec<f64>,
    ) -> Result<Self, String> {
        if !mu.is_finite() {
            return Err("mu must be finite".to_string());
        }
        let mu_sq = mu * mu;
        if !mu_sq.is_finite() {
            return Err("mu^2 must be finite".to_string());
        }
        if num_vars > u32::MAX as usize {
            return Err(format!("num_vars {} exceeds u32::MAX", num_vars));
        }
        if num_meas > u32::MAX as usize {
            return Err(format!("num_meas {} exceeds u32::MAX", num_meas));
        }
        if col_offsets.len() != num_vars + 1 {
            return Err(format!(
                "col_offsets length {} does not match num_vars + 1 ({})",
                col_offsets.len(),
                num_vars + 1
            ));
        }
        if col_offsets[0] != 0 {
            return Err("col_offsets[0] must be 0".to_string());
        }
        for w in col_offsets.windows(2) {
            if w[0] > w[1] {
                return Err("col_offsets must be non-decreasing".to_string());
            }
        }
        let nnz = col_offsets[num_vars] as usize;
        if row_idx.len() != nnz || values.len() != nnz {
            return Err(format!(
                "CSC lengths mismatch: col_offsets[N]={} row_idx={} values={}",
                nnz,
                row_idx.len(),
                values.len()
            ));
        }
        if b.len() != num_meas {
            return Err(format!(
                "b length {} does not match num_meas {}",
                b.len(),
                num_meas
            ));
        }
        for (m, &bm) in b.iter().enumerate() {
            if !bm.is_finite() {
                return Err(format!("non-finite b[{}]", m));
            }
        }
        for (k, (&r, &v)) in row_idx.iter().zip(values.iter()).enumerate() {
            if (r as usize) >= num_meas {
                return Err(format!(
                    "row_idx[{}]={} out of range 0..{}",
                    k, r, num_meas
                ));
            }
            if !v.is_finite() {
                return Err(format!("non-finite matrix entry at {}", k));
            }
        }

        let mut write_pos = 0usize;
        let mut prev_hi = 0usize;
        let mut col_buf: Vec<(u32, f64)> = Vec::new();
        for i in 0..num_vars {
            let lo = prev_hi;
            let hi = col_offsets[i + 1] as usize;
            prev_hi = hi;
            let col_len = hi - lo;
            if col_len == 0 {
                col_offsets[i + 1] = write_pos as u32;
                continue;
            }
            let mut already_canon = values[lo] != 0.0;
            if already_canon {
                let mut prev_r = row_idx[lo];
                for idx in (lo + 1)..hi {
                    let r = row_idx[idx];
                    let v = values[idx];
                    if r <= prev_r || v == 0.0 {
                        already_canon = false;
                        break;
                    }
                    prev_r = r;
                }
            }
            if already_canon {
                if write_pos != lo {
                    row_idx.copy_within(lo..hi, write_pos);
                    values.copy_within(lo..hi, write_pos);
                }
                write_pos += col_len;
            } else {
                col_buf.clear();
                for idx in lo..hi {
                    col_buf.push((row_idx[idx], values[idx]));
                }
                col_buf.sort_unstable_by_key(|&(r, _)| r);
                let mut cur_r: Option<u32> = None;
                let mut cur_v = 0.0_f64;
                for &(r, v) in &col_buf {
                    if cur_r == Some(r) {
                        cur_v += v;
                        if !cur_v.is_finite() {
                            return Err(format!(
                                "non-finite coalesced matrix entry at col {} row {}",
                                i, r
                            ));
                        }
                    } else {
                        if let Some(prev_r) = cur_r {
                            if cur_v != 0.0 {
                                row_idx[write_pos] = prev_r;
                                values[write_pos] = cur_v;
                                write_pos += 1;
                            }
                        }
                        cur_r = Some(r);
                        cur_v = v;
                    }
                }
                if let Some(prev_r) = cur_r {
                    if cur_v != 0.0 {
                        row_idx[write_pos] = prev_r;
                        values[write_pos] = cur_v;
                        write_pos += 1;
                    }
                }
            }
            col_offsets[i + 1] = write_pos as u32;
        }
        drop(col_buf);
        row_idx.truncate(write_pos);
        values.truncate(write_pos);
        if write_pos < nnz {
            row_idx.shrink_to_fit();
            values.shrink_to_fit();
        }

        let mut has_pos_a = false;
        let mut has_neg_a = false;
        let mut values_f32_ok = true;
        for &v in &values {
            if v > 0.0 {
                has_pos_a = true;
            } else if v < 0.0 {
                has_neg_a = true;
            }
            if !((v as f32).is_finite() && v.abs() <= 1e12) {
                values_f32_ok = false;
            }
        }
        let has_mixed_a_signs = has_pos_a && has_neg_a;

        let linear = if linear_in.is_empty() {
            None
        } else {
            if linear_in.len() != num_vars {
                return Err(format!(
                    "linear length {} does not match num_vars {}",
                    linear_in.len(),
                    num_vars
                ));
            }
            let mut any_nonzero = false;
            for (i, &ci) in linear_in.iter().enumerate() {
                if !ci.is_finite() {
                    return Err(format!("non-finite linear[{}]", i));
                }
                if ci != 0.0 {
                    any_nonzero = true;
                }
            }
            if any_nonzero {
                Some(linear_in)
            } else {
                None
            }
        };

        let mut reg_edges = reg_edges_in;
        for edge in &mut reg_edges {
            let (u, v, w) = *edge;
            if (u as usize) >= num_vars || (v as usize) >= num_vars {
                return Err(format!(
                    "regularizer edge ({}, {}) out of range 0..{}",
                    u, v, num_vars
                ));
            }
            if u == v {
                return Err(format!("self-loop in regularizer on vertex {}", u));
            }
            if !w.is_finite() {
                return Err(format!("non-finite regularizer weight on ({}, {})", u, v));
            }
            if u > v {
                *edge = (v, u, w);
            }
        }
        reg_edges.sort_unstable_by(|x, y| x.0.cmp(&y.0).then_with(|| x.1.cmp(&y.1)));

        let orig_reg_len = reg_edges.len();
        let mut write_e = 0usize;
        let mut read_e = 0usize;
        while read_e < orig_reg_len {
            let (u, v, mut w) = reg_edges[read_e];
            read_e += 1;
            while read_e < orig_reg_len && reg_edges[read_e].0 == u && reg_edges[read_e].1 == v {
                w += reg_edges[read_e].2;
                if !w.is_finite() {
                    return Err(format!(
                        "non-finite coalesced regularizer weight on ({}, {})",
                        u, v
                    ));
                }
                read_e += 1;
            }
            if w != 0.0 {
                reg_edges[write_e] = (u, v, w);
                write_e += 1;
            }
        }
        reg_edges.truncate(write_e);
        if write_e < orig_reg_len {
            reg_edges.shrink_to_fit();
        }

        let mut min_reg_w = 0.0_f64;
        let mut max_pos_reg_w = 0.0_f64;
        let mut reg_w_f32_ok = true;
        for &(_, _, w) in &reg_edges {
            if w < min_reg_w {
                min_reg_w = w;
            }
            if w > max_pos_reg_w {
                max_pos_reg_w = w;
            }
            if !(((0.5 * w) as f32).is_finite() && w.abs() <= 1e12) {
                reg_w_f32_ok = false;
            }
        }

        let mut reg_offsets = vec![0u32; num_vars + 1];
        for &(u, v, _) in &reg_edges {
            let du = &mut reg_offsets[u as usize + 1];
            *du = du
                .checked_add(1)
                .ok_or_else(|| "regularizer degree exceeds u32::MAX".to_string())?;
            let dv = &mut reg_offsets[v as usize + 1];
            *dv = dv
                .checked_add(1)
                .ok_or_else(|| "regularizer degree exceeds u32::MAX".to_string())?;
        }
        for i in 0..num_vars {
            reg_offsets[i + 1] = reg_offsets[i]
                .checked_add(reg_offsets[i + 1])
                .ok_or_else(|| "regularizer adjacency size exceeds u32::MAX".to_string())?;
        }
        let total_reg_half = reg_offsets[num_vars] as usize;
        let mut reg_nbr = vec![0u32; total_reg_half];
        let mut reg_w = vec![0.0_f64; total_reg_half];
        for &(u, v, w) in &reg_edges {
            let pu = reg_offsets[u as usize] as usize;
            reg_offsets[u as usize] = (pu + 1) as u32;
            reg_nbr[pu] = v;
            reg_w[pu] = w;
            let pv = reg_offsets[v as usize] as usize;
            reg_offsets[v as usize] = (pv + 1) as u32;
            reg_nbr[pv] = u;
            reg_w[pv] = w;
        }
        reg_offsets.copy_within(0..num_vars, 1);
        reg_offsets[0] = 0;
        #[cfg(debug_assertions)]
        for i in 0..num_vars {
            let lo = reg_offsets[i] as usize;
            let hi = reg_offsets[i + 1] as usize;
            for pair in reg_nbr[lo..hi].windows(2) {
                debug_assert!(pair[0] < pair[1]);
            }
        }

        let mut col_norm_sq = vec![0.0_f64; num_vars];
        let mut col_norm_sq_f32_ok = true;
        let mut a_ones = vec![0.0_f64; num_meas];
        for i in 0..num_vars {
            let lo = col_offsets[i] as usize;
            let hi = col_offsets[i + 1] as usize;
            let mut nsq = 0.0_f64;
            for idx in lo..hi {
                let m = row_idx[idx] as usize;
                let a = values[idx];
                nsq = a.mul_add(a, nsq);
                a_ones[m] += a;
            }
            if !nsq.is_finite() {
                return Err(format!("non-finite column squared norm at col {}", i));
            }
            if !((nsq as f32).is_finite() && nsq.abs() <= 1e12) {
                col_norm_sq_f32_ok = false;
            }
            col_norm_sq[i] = nsq;
        }
        for (m, &ao) in a_ones.iter().enumerate() {
            if !ao.is_finite() {
                return Err(format!("non-finite row sum (A*1)[{}]", m));
            }
        }

        let mut g = vec![0.0_f64; num_meas];
        let mut g_norm_sq = 0.0_f64;
        let mut b_norm_sq = 0.0_f64;
        for m in 0..num_meas {
            let gm = (0.5 * mu).mul_add(a_ones[m], -b[m]);
            if !gm.is_finite() {
                return Err(format!("non-finite shifted measurement g[{}]", m));
            }
            g[m] = gm;
            g_norm_sq = gm.mul_add(gm, g_norm_sq);
            b_norm_sq = b[m].mul_add(b[m], b_norm_sq);
        }
        if !g_norm_sq.is_finite() {
            return Err("non-finite g_norm_sq".to_string());
        }
        let b_norm = b_norm_sq.sqrt();
        if !b_norm.is_finite() {
            return Err("non-finite b_norm".to_string());
        }

        let mut ising_field = vec![0.0_f64; num_vars];
        let mut ising_field_f32_ok = true;
        let linear_slice = linear.as_deref();
        for i in 0..num_vars {
            let lo = col_offsets[i] as usize;
            let hi = col_offsets[i + 1] as usize;
            let mut dot_g = 0.0_f64;
            for idx in lo..hi {
                let m = row_idx[idx] as usize;
                dot_g = values[idx].mul_add(g[m], dot_g);
            }
            let hi_val = match linear_slice {
                Some(lin) => -0.5 * mu * dot_g - 0.5 * lin[i],
                None => -0.5 * mu * dot_g,
            };
            if !hi_val.is_finite() {
                return Err(format!("non-finite ising_field[{}]", i));
            }
            if !((hi_val as f32).is_finite() && hi_val.abs() <= 1e12) {
                ising_field_f32_ok = false;
            }
            ising_field[i] = hi_val;
        }

        let sum_d: f64 = col_norm_sq.iter().sum();
        let sum_reg_w: f64 = reg_edges.iter().map(|&(_, _, w)| w).sum();
        let sum_lin: f64 = linear_slice.map_or(0.0, |lin| lin.iter().sum());
        let ising_const =
            0.5 * g_norm_sq + 0.125 * mu_sq * sum_d + 0.5 * sum_reg_w + 0.5 * sum_lin;
        if !ising_const.is_finite() {
            return Err("non-finite ising_const".to_string());
        }

        let mut a_ones_norm_sq = 0.0_f64;
        let mut a_ones_dot_b = 0.0_f64;
        for m in 0..num_meas {
            a_ones_norm_sq = a_ones[m].mul_add(a_ones[m], a_ones_norm_sq);
            a_ones_dot_b = a_ones[m].mul_add(b[m], a_ones_dot_b);
        }
        let denom_x_bar = mu * a_ones_norm_sq;
        let x_bar =
            if denom_x_bar.is_finite() && denom_x_bar.abs() > 1e-30 && a_ones_dot_b.is_finite() {
                (a_ones_dot_b / denom_x_bar).clamp(0.0, 1.0)
            } else {
                0.5
            };
        let mut r_bar = g;
        for m in 0..num_meas {
            r_bar[m] = (mu * x_bar).mul_add(a_ones[m], -b[m]);
        }
        drop(a_ones);

        let mut median_buf: Vec<f64> = Vec::with_capacity(num_vars);
        for i in 0..num_vars {
            let lo = col_offsets[i] as usize;
            let hi = col_offsets[i + 1] as usize;
            let mut dot_r_bar = 0.0_f64;
            for idx in lo..hi {
                let m = row_idx[idx] as usize;
                dot_r_bar = values[idx].mul_add(r_bar[m], dot_r_bar);
            }
            let residual_field_i = match linear_slice {
                Some(lin) => -0.5 * (mu * dot_r_bar + lin[i]),
                None => -0.5 * (mu * dot_r_bar),
            };
            let rlo = reg_offsets[i] as usize;
            let rhi = reg_offsets[i + 1] as usize;
            let mut reg_abs = 0.0_f64;
            for &w in &reg_w[rlo..rhi] {
                reg_abs += w.abs();
            }
            let fm = 0.25 * mu_sq * col_norm_sq[i] + 0.5 * reg_abs + residual_field_i.abs();
            if fm.is_finite() && fm > 0.0 {
                median_buf.push(fm);
            }
        }
        drop(r_bar);
        let field_scale = median_positive(&mut median_buf).unwrap_or(1.0);
        median_buf.clear();
        for &nsq in &col_norm_sq {
            let de = 0.5 * mu_sq * nsq;
            if de.is_finite() && de > 0.0 {
                median_buf.push(de);
            }
        }
        let energy_scale = median_positive(&mut median_buf).unwrap_or(field_scale);
        drop(median_buf);

        let f32_ready = mu.is_finite()
            && mu.abs() <= 1e7
            && (-0.25 * mu_sq).is_finite()
            && ((-0.25 * mu_sq) as f32).is_finite()
            && field_scale.is_finite()
            && (1e-12..=1e12).contains(&field_scale)
            && values_f32_ok
            && col_norm_sq_f32_ok
            && ising_field_f32_ok
            && reg_w_f32_ok;

        Ok(Self {
            model_id: NEXT_FACTORIZED_MODEL_ID.fetch_add(1, Ordering::Relaxed),
            num_meas,
            num_vars,
            col_offsets,
            row_idx,
            values,
            b,
            b_norm,
            mu,
            col_norm_sq,
            reg_edges,
            reg_offsets,
            reg_nbr,
            reg_w,
            linear,
            ising_field,
            ising_const,
            field_scale,
            energy_scale,
            min_reg_w,
            max_pos_reg_w,
            has_mixed_a_signs,
            f32_shadows: OnceLock::new(),
            f32_ready,
        })
    }

    #[inline]
    pub(super) fn f32_shadows(&self) -> &FactorizedF32Shadows {
        self.f32_shadows.get_or_init(|| FactorizedF32Shadows {
            values_f32: self.values.iter().map(|&v| v as f32).collect(),
            col_norm_sq_f32: self.col_norm_sq.iter().map(|&d| d as f32).collect(),
            ising_field_f32: self.ising_field.iter().map(|&h| h as f32).collect(),
            reg_w_half_f32: self.reg_w.iter().map(|&w| (0.5 * w) as f32).collect(),
        })
    }

    #[inline]
    pub fn model_id(&self) -> u64 {
        self.model_id
    }

    #[inline]
    pub fn f32_shadows_initialized(&self) -> bool {
        self.f32_shadows.get().is_some()
    }

    #[inline]
    pub fn f32_ready(&self) -> bool {
        self.f32_ready
    }

    #[inline]
    pub fn num_meas(&self) -> usize {
        self.num_meas
    }

    #[inline]
    pub fn num_vars(&self) -> usize {
        self.num_vars
    }

    #[inline]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    #[inline]
    pub fn num_reg_edges(&self) -> usize {
        self.reg_edges.len()
    }

    #[inline]
    pub fn mu(&self) -> f64 {
        self.mu
    }

    #[inline]
    pub fn col_offsets(&self) -> &[u32] {
        &self.col_offsets
    }

    #[inline]
    pub fn row_idx(&self) -> &[u32] {
        &self.row_idx
    }

    #[inline]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    #[inline]
    pub fn b(&self) -> &[f64] {
        &self.b
    }

    #[inline]
    pub fn col_norm_sq(&self) -> &[f64] {
        &self.col_norm_sq
    }

    #[inline]
    pub fn reg_edges(&self) -> &[(u32, u32, f64)] {
        &self.reg_edges
    }

    #[inline]
    pub fn linear(&self) -> &[f64] {
        self.linear.as_deref().unwrap_or(&[])
    }

    #[inline]
    pub fn has_linear(&self) -> bool {
        self.linear.is_some()
    }

    #[inline]
    pub fn linear_coeff(&self, i: usize) -> f64 {
        match &self.linear {
            Some(lin) => lin[i],
            None => 0.0,
        }
    }

    pub fn estimate_working_set_bytes(
        &self,
        cfg: &FactorizedSolveConfig,
        scratch_slots: usize,
    ) -> usize {
        let replicas = cfg.replicas.max(1);
        if cfg.sweeps == 0 {
            return replicas
                .saturating_mul(
                    self.num_vars
                        .saturating_mul(2)
                        .saturating_add(self.num_meas.saturating_mul(8)),
                )
                .max(1);
        }
        let alpha_deg = cfg.alpha_deg.unwrap_or(45.0);
        let alpha_eff_f64 = alpha_deg.to_radians() / self.field_scale.max(1e-15);
        let use_f32_w8 = !cfg.exact_f64
            && self.f32_ready
            && alpha_eff_f64.is_finite()
            && alpha_eff_f64 <= 1e6
            && matches!(cfg.kernel, FactorizedKernel::S1 | FactorizedKernel::S3);
        let precision = if use_f32_w8 {
            FactorizedPrecision::F32
        } else {
            FactorizedPrecision::F64
        };
        let lanes = if use_f32_w8 { 8 } else { 1 };
        let rgcx_enabled = !cfg.no_rgcx && replicas >= 2;
        let max_work_threads = if use_f32_w8 && !rgcx_enabled && !cfg.quench {
            decompose_batch_count(replicas).max(1)
        } else {
            replicas
        };
        let effective_cores = cfg.cores.max(1).min(max_work_threads);
        let rgcx_ws_slots = if rgcx_enabled {
            effective_cores.min((replicas / 2).max(1)).max(1)
        } else {
            0
        };
        estimate_factorized_working_set_bytes_with_rgcx_slots(
            self.num_vars,
            self.num_meas,
            self.values.len(),
            self.reg_edges.len(),
            cfg.kernel,
            replicas,
            lanes,
            precision,
            rgcx_enabled,
            scratch_slots,
            rgcx_ws_slots,
        )
    }

    #[inline]
    pub fn ising_field(&self) -> &[f64] {
        &self.ising_field
    }

    #[inline]
    pub fn ising_const(&self) -> f64 {
        self.ising_const
    }

    #[inline]
    pub fn field_scale(&self) -> f64 {
        self.field_scale
    }

    #[inline]
    pub fn energy_scale(&self) -> f64 {
        self.energy_scale
    }

    pub fn compute_scalar_residual(&self, x: &[u8]) -> Vec<f64> {
        assert_eq!(x.len(), self.num_vars);
        let mut res = Vec::with_capacity(self.num_meas);
        for &bm in &self.b {
            res.push(-bm);
        }
        let mu = self.mu;
        for (i, &xi) in x.iter().enumerate() {
            if xi != 0 {
                let lo = self.col_offsets[i] as usize;
                let hi = self.col_offsets[i + 1] as usize;
                for idx in lo..hi {
                    let m = self.row_idx[idx] as usize;
                    res[m] = mu.mul_add(self.values[idx], res[m]);
                }
            }
        }
        res
    }

    pub(crate) fn refresh_scalar_residual_raw(&self, x: &[u8], res: &mut [f64]) {
        assert_eq!(x.len(), self.num_vars);
        assert_eq!(res.len(), self.num_meas);
        for (slot, &bm) in res.iter_mut().zip(self.b.iter()) {
            *slot = -bm;
        }
        let mu = self.mu;
        for (i, &xi) in x.iter().enumerate() {
            if xi != 0 {
                let lo = self.col_offsets[i] as usize;
                let hi = self.col_offsets[i + 1] as usize;
                for idx in lo..hi {
                    let m = self.row_idx[idx] as usize;
                    res[m] = mu.mul_add(self.values[idx], res[m]);
                }
            }
        }
    }

    pub fn eval_binary_from_residual(
        &self,
        cand: &BinaryCandidate<'_>,
    ) -> FactorizedEnergyBreakdown {
        cand.assert_same_model(self);
        self.eval_binary_from_residual_raw(&cand.x, &cand.res)
    }

    pub(crate) fn eval_binary_from_residual_raw(
        &self,
        x: &[u8],
        res: &[f64],
    ) -> FactorizedEnergyBreakdown {
        assert_eq!(x.len(), self.num_vars);
        assert_eq!(res.len(), self.num_meas);
        let mut res_sq = 0.0_f64;
        for &r in res {
            res_sq = r.mul_add(r, res_sq);
        }
        let data = 0.5 * res_sq;
        let mut reg = 0.0_f64;
        for &(u, v, w) in &self.reg_edges {
            if (x[u as usize] != 0) != (x[v as usize] != 0) {
                reg += w;
            }
        }
        let mut lin = 0.0_f64;
        if let Some(linear) = &self.linear {
            for (i, &ci) in linear.iter().enumerate() {
                if x[i] != 0 {
                    lin += ci;
                }
            }
        }
        let rel_residual = if self.b_norm > 1e-15 {
            res_sq.sqrt() / self.b_norm
        } else {
            res_sq.sqrt()
        };
        FactorizedEnergyBreakdown {
            total: data + reg + lin,
            data,
            reg,
            linear: lin,
            rel_residual,
        }
    }

    pub fn eval_binary(&self, x: &[u8]) -> f64 {
        let res = self.compute_scalar_residual(x);
        self.eval_binary_from_residual_raw(x, &res).total
    }

    #[inline]
    pub fn eval_binary_energy(&self, x: &[u8]) -> FactorizedEnergy {
        FactorizedEnergy(self.eval_binary(x))
    }

    pub fn eval_binary_breakdown(&self, x: &[u8]) -> FactorizedEnergyBreakdown {
        let res = self.compute_scalar_residual(x);
        self.eval_binary_from_residual_raw(x, &res)
    }

    #[inline]
    pub fn single_flip_delta(&self, cand: &BinaryCandidate<'_>, i: usize) -> f64 {
        cand.assert_same_model(self);
        self.single_flip_delta_raw(&cand.x, &cand.res, i)
    }

    #[inline]
    pub(crate) fn single_flip_delta_raw(&self, x: &[u8], res: &[f64], i: usize) -> f64 {
        let xi = x[i] != 0;
        let dx = if xi { -1.0 } else { 1.0 };
        let lo = self.col_offsets[i] as usize;
        let hi = self.col_offsets[i + 1] as usize;
        let mut dot_ra = 0.0_f64;
        for idx in lo..hi {
            let m = self.row_idx[idx] as usize;
            dot_ra = self.values[idx].mul_add(res[m], dot_ra);
        }
        let mu = self.mu;
        let d_data = dx * mu * dot_ra + 0.5 * mu * mu * self.col_norm_sq[i];
        let rlo = self.reg_offsets[i] as usize;
        let rhi = self.reg_offsets[i + 1] as usize;
        let mut d_reg = 0.0_f64;
        for e in rlo..rhi {
            let j = self.reg_nbr[e] as usize;
            let w = self.reg_w[e];
            if (x[j] != 0) == xi {
                d_reg += w;
            } else {
                d_reg -= w;
            }
        }
        d_data + d_reg + self.linear_coeff(i) * dx
    }

    #[inline]
    pub fn apply_single_flip(&self, cand: &mut BinaryCandidate<'_>, i: usize) {
        cand.assert_same_model(self);
        let de = self.single_flip_delta_raw(&cand.x, &cand.res, i);
        self.apply_single_flip_raw(&mut cand.x, &mut cand.res, i);
        cand.energy += de;
    }

    #[inline]
    pub(crate) fn apply_single_flip_raw(&self, x: &mut [u8], res: &mut [f64], i: usize) {
        let xi = x[i] != 0;
        let mu_dx = if xi { -self.mu } else { self.mu };
        x[i] = u8::from(!xi);
        let lo = self.col_offsets[i] as usize;
        let hi = self.col_offsets[i + 1] as usize;
        for idx in lo..hi {
            let m = self.row_idx[idx] as usize;
            res[m] = mu_dx.mul_add(self.values[idx], res[m]);
        }
    }

    #[inline]
    pub(super) fn linearized_flip_delta(&self, x: &[u8], res: &[f64], i: usize) -> f64 {
        let xi = x[i] != 0;
        let dx = if xi { -1.0 } else { 1.0 };
        let lo = self.col_offsets[i] as usize;
        let hi = self.col_offsets[i + 1] as usize;
        let mut dot_ra = 0.0_f64;
        for idx in lo..hi {
            let m = self.row_idx[idx] as usize;
            dot_ra = self.values[idx].mul_add(res[m], dot_ra);
        }
        let rlo = self.reg_offsets[i] as usize;
        let rhi = self.reg_offsets[i + 1] as usize;
        let mut d_reg = 0.0_f64;
        for e in rlo..rhi {
            let j = self.reg_nbr[e] as usize;
            let w = self.reg_w[e];
            if (x[j] != 0) == xi {
                d_reg += w;
            } else {
                d_reg -= w;
            }
        }
        dx * self.mu * dot_ra + d_reg + self.linear_coeff(i) * dx
    }

    #[inline]
    pub(super) fn pair_col_diff_norm_sq(&self, i: usize, dx_i: f64, j: usize, dx_j: f64) -> f64 {
        let mut pi = self.col_offsets[i] as usize;
        let hi_i = self.col_offsets[i + 1] as usize;
        let mut pj = self.col_offsets[j] as usize;
        let hi_j = self.col_offsets[j + 1] as usize;
        let mut acc = 0.0_f64;
        while pi < hi_i && pj < hi_j {
            let ri = self.row_idx[pi];
            let rj = self.row_idx[pj];
            if ri < rj {
                let v = self.values[pi];
                acc = v.mul_add(v, acc);
                pi += 1;
            } else if rj < ri {
                let v = self.values[pj];
                acc = v.mul_add(v, acc);
                pj += 1;
            } else {
                let s = dx_i * self.values[pi] + dx_j * self.values[pj];
                acc = s.mul_add(s, acc);
                pi += 1;
                pj += 1;
            }
        }
        while pi < hi_i {
            let v = self.values[pi];
            acc = v.mul_add(v, acc);
            pi += 1;
        }
        while pj < hi_j {
            let v = self.values[pj];
            acc = v.mul_add(v, acc);
            pj += 1;
        }
        acc
    }

    #[inline]
    pub(super) fn reg_edge_weight(&self, i: usize, j: usize) -> f64 {
        let deg_i = self.reg_offsets[i + 1] - self.reg_offsets[i];
        let deg_j = self.reg_offsets[j + 1] - self.reg_offsets[j];
        let (u, target) = if deg_i <= deg_j {
            (i, j as u32)
        } else {
            (j, i as u32)
        };
        let lo = self.reg_offsets[u] as usize;
        let hi = self.reg_offsets[u + 1] as usize;
        match self.reg_nbr[lo..hi].binary_search(&target) {
            Ok(pos) => self.reg_w[lo + pos],
            Err(_) => 0.0,
        }
    }

    #[inline]
    pub fn pair_flip_delta(&self, cand: &BinaryCandidate<'_>, i: usize, j: usize) -> f64 {
        cand.assert_same_model(self);
        self.pair_flip_delta_raw(&cand.x, &cand.res, i, j)
    }

    #[inline]
    pub(crate) fn pair_flip_delta_raw(&self, x: &[u8], res: &[f64], i: usize, j: usize) -> f64 {
        assert_ne!(i, j);
        let xi = x[i] != 0;
        let xj = x[j] != 0;
        let dx_i = if xi { -1.0 } else { 1.0 };
        let dx_j = if xj { -1.0 } else { 1.0 };
        let g_i = self.linearized_flip_delta(x, res, i);
        let g_j = self.linearized_flip_delta(x, res, j);
        let diff_nsq = self.pair_col_diff_norm_sq(i, dx_i, j, dx_j);
        let w_ij = self.reg_edge_weight(i, j);
        let reg_cross = if xi != xj { 2.0 * w_ij } else { -2.0 * w_ij };
        g_i + g_j + 0.5 * self.mu * self.mu * diff_nsq + reg_cross
    }

    #[inline]
    pub fn apply_pair_flip(&self, cand: &mut BinaryCandidate<'_>, i: usize, j: usize) {
        cand.assert_same_model(self);
        let de = self.pair_flip_delta_raw(&cand.x, &cand.res, i, j);
        self.apply_pair_flip_raw(&mut cand.x, &mut cand.res, i, j);
        cand.energy += de;
    }

    #[inline]
    pub(crate) fn apply_pair_flip_raw(&self, x: &mut [u8], res: &mut [f64], i: usize, j: usize) {
        assert_ne!(i, j);
        let xi = x[i] != 0;
        let xj = x[j] != 0;
        let mu_dxi = if xi { -self.mu } else { self.mu };
        let mu_dxj = if xj { -self.mu } else { self.mu };
        x[i] = u8::from(!xi);
        x[j] = u8::from(!xj);
        let mut pi = self.col_offsets[i] as usize;
        let hi_i = self.col_offsets[i + 1] as usize;
        let mut pj = self.col_offsets[j] as usize;
        let hi_j = self.col_offsets[j + 1] as usize;
        while pi < hi_i && pj < hi_j {
            let ri = self.row_idx[pi];
            let rj = self.row_idx[pj];
            if ri < rj {
                let m = ri as usize;
                res[m] = mu_dxi.mul_add(self.values[pi], res[m]);
                pi += 1;
            } else if rj < ri {
                let m = rj as usize;
                res[m] = mu_dxj.mul_add(self.values[pj], res[m]);
                pj += 1;
            } else {
                let delta = mu_dxi * self.values[pi] + mu_dxj * self.values[pj];
                if delta != 0.0 {
                    res[ri as usize] += delta;
                }
                pi += 1;
                pj += 1;
            }
        }
        while pi < hi_i {
            let m = self.row_idx[pi] as usize;
            res[m] = mu_dxi.mul_add(self.values[pi], res[m]);
            pi += 1;
        }
        while pj < hi_j {
            let m = self.row_idx[pj] as usize;
            res[m] = mu_dxj.mul_add(self.values[pj], res[m]);
            pj += 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eval_cluster_delta(
        &self,
        cand: &BinaryCandidate<'_>,
        cluster: &[u32],
        ws: &mut ButterflyWorkspace,
    ) -> f64 {
        cand.assert_same_model(self);
        self.eval_cluster_delta_raw(&cand.x, &cand.res, cluster, ws)
    }

    pub(crate) fn eval_cluster_delta_raw(
        &self,
        x: &[u8],
        res: &[f64],
        cluster: &[u32],
        ws: &mut ButterflyWorkspace,
    ) -> f64 {
        ws.assert_same_model(self);
        assert_eq!(x.len(), self.num_vars);
        assert_eq!(res.len(), self.num_meas);
        ws.next_visit_stamp();
        let m_stamp = ws.cur_visit_stamp;
        for &v in cluster {
            ws.visit_stamp[v as usize] = m_stamp;
        }
        let (de, _, _) = self.eval_cluster_delta_stamped(x, res, cluster, ws, m_stamp);
        de
    }

    pub(super) fn eval_cluster_delta_stamped(
        &self,
        x: &[u8],
        res: &[f64],
        cluster: &[u32],
        ws: &mut ButterflyWorkspace,
        member_stamp: u16,
    ) -> (f64, f64, f64) {
        ws.next_ray_stamp();
        let r_stamp = ws.cur_ray_stamp;
        ws.touched_rays.clear();

        let mu = self.mu;
        let mut d_reg = 0.0_f64;
        let mut d_lin = 0.0_f64;

        let linear = self.linear.as_deref();
        for &v in cluster {
            let i = v as usize;
            let xi = x[i] != 0;
            let dx = if xi { -1.0 } else { 1.0 };
            if let Some(lin_coeffs) = linear {
                d_lin += lin_coeffs[i] * dx;
            }
            let mu_dx = mu * dx;

            let lo = self.col_offsets[i] as usize;
            let hi = self.col_offsets[i + 1] as usize;
            for idx in lo..hi {
                let m = self.row_idx[idx] as usize;
                let term = mu_dx * self.values[idx];
                if ws.ray_stamp[m] != r_stamp {
                    ws.ray_stamp[m] = r_stamp;
                    ws.delta_r[m] = term;
                    ws.touched_rays.push(m as u32);
                } else {
                    ws.delta_r[m] += term;
                }
            }

            let rlo = self.reg_offsets[i] as usize;
            let rhi = self.reg_offsets[i + 1] as usize;
            for e in rlo..rhi {
                let j = self.reg_nbr[e] as usize;
                if ws.visit_stamp[j] == member_stamp {
                    continue;
                }
                let w = self.reg_w[e];
                if (x[j] != 0) == xi {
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
            d_data = dr.mul_add(res[m] + 0.5 * dr, d_data);
        }
        (d_data + d_reg + d_lin, d_reg, d_lin)
    }
}

pub(super) fn median_positive(vals: &mut [f64]) -> Option<f64> {
    if vals.is_empty() {
        return None;
    }
    let len = vals.len();
    let mid = len / 2;
    let (left, &mut upper, _) = vals.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let m = if len % 2 == 1 {
        upper
    } else {
        let lower = left
            .iter()
            .copied()
            .max_by(|a, b| a.total_cmp(b))
            .expect("non-empty lower partition for even median");
        0.5 * (lower + upper)
    };
    if m.is_finite() && m > 0.0 {
        Some(m)
    } else {
        None
    }
}

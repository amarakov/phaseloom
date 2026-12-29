use crate::rgcx::{build_butterfly_rounds, PairSchedule, ScratchPool};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal, Uniform};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::time::Instant;

pub const PLF_MAGIC: &[u8; 8] = b"PLFACT01";
const REFRESH_PERIOD: usize = 16;
const F32_REFRESH_PERIOD: usize = 8;
const MAX_PLF_ELEMS: u64 = 1_000_000_000;

#[cfg(target_arch = "aarch64")]
mod simd_f32 {
    use core::arch::aarch64::*;

    #[derive(Clone, Copy)]
    #[repr(C, align(32))]
    pub struct F32x8(pub float32x4_t, pub float32x4_t);

    unsafe impl Send for F32x8 {}
    unsafe impl Sync for F32x8 {}

    impl F32x8 {
        #[inline(always)]
        pub fn splat(x: f32) -> Self {
            unsafe {
                let v = vdupq_n_f32(x);
                Self(v, v)
            }
        }

        #[inline(always)]
        pub fn load(a: &[f32; 8]) -> Self {
            unsafe { Self(vld1q_f32(a.as_ptr()), vld1q_f32(a.as_ptr().add(4))) }
        }

        #[inline(always)]
        pub fn store(self, out: &mut [f32; 8]) {
            unsafe {
                vst1q_f32(out.as_mut_ptr(), self.0);
                vst1q_f32(out.as_mut_ptr().add(4), self.1);
            }
        }

        #[inline(always)]
        pub fn sub(self, rhs: Self) -> Self {
            unsafe { Self(vsubq_f32(self.0, rhs.0), vsubq_f32(self.1, rhs.1)) }
        }

        #[inline(always)]
        pub fn mul(self, rhs: Self) -> Self {
            unsafe { Self(vmulq_f32(self.0, rhs.0), vmulq_f32(self.1, rhs.1)) }
        }

        #[inline(always)]
        pub fn fma(self, a: Self, b: Self) -> Self {
            unsafe {
                Self(
                    vfmaq_f32(self.0, a.0, b.0),
                    vfmaq_f32(self.1, a.1, b.1),
                )
            }
        }

        #[inline(always)]
        pub fn fms(self, a: Self, b: Self) -> Self {
            unsafe {
                Self(
                    vfmsq_f32(self.0, a.0, b.0),
                    vfmsq_f32(self.1, a.1, b.1),
                )
            }
        }

        #[inline(always)]
        pub fn rsqrt_nr1(self) -> Self {
            unsafe {
                let e0 = vrsqrteq_f32(self.0);
                let r0 = vmulq_f32(e0, vrsqrtsq_f32(self.0, vmulq_f32(e0, e0)));
                let e1 = vrsqrteq_f32(self.1);
                let r1 = vmulq_f32(e1, vrsqrtsq_f32(self.1, vmulq_f32(e1, e1)));
                Self(r0, r1)
            }
        }

        #[inline(always)]
        pub fn select_gt(lhs: Self, rhs: Self, a: Self, b: Self) -> Self {
            unsafe {
                let m0 = vcgtq_f32(lhs.0, rhs.0);
                let m1 = vcgtq_f32(lhs.1, rhs.1);
                Self(vbslq_f32(m0, a.0, b.0), vbslq_f32(m1, a.1, b.1))
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
mod simd_f32 {
    #[derive(Clone, Copy)]
    #[repr(C, align(32))]
    pub struct F32x8(pub [f32; 8]);

    impl F32x8 {
        #[inline(always)]
        pub fn splat(x: f32) -> Self {
            Self([x; 8])
        }

        #[inline(always)]
        pub fn load(a: &[f32; 8]) -> Self {
            Self(*a)
        }

        #[inline(always)]
        pub fn store(self, out: &mut [f32; 8]) {
            *out = self.0;
        }

        #[inline(always)]
        pub fn sub(self, rhs: Self) -> Self {
            Self(std::array::from_fn(|k| self.0[k] - rhs.0[k]))
        }

        #[inline(always)]
        pub fn mul(self, rhs: Self) -> Self {
            Self(std::array::from_fn(|k| self.0[k] * rhs.0[k]))
        }

        #[inline(always)]
        pub fn fma(self, a: Self, b: Self) -> Self {
            Self(std::array::from_fn(|k| a.0[k].mul_add(b.0[k], self.0[k])))
        }

        #[inline(always)]
        pub fn fms(self, a: Self, b: Self) -> Self {
            Self(std::array::from_fn(|k| (-a.0[k]).mul_add(b.0[k], self.0[k])))
        }

        #[inline(always)]
        pub fn rsqrt_nr1(self) -> Self {
            Self(std::array::from_fn(|k| 1.0_f32 / self.0[k].sqrt()))
        }

        #[inline(always)]
        pub fn select_gt(lhs: Self, rhs: Self, a: Self, b: Self) -> Self {
            Self(std::array::from_fn(|k| {
                if lhs.0[k] > rhs.0[k] {
                    a.0[k]
                } else {
                    b.0[k]
                }
            }))
        }
    }
}

use simd_f32::F32x8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FactorizedKernel {
    S1,
    S3,
    Sa,
}

impl FactorizedKernel {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "s1" => Ok(Self::S1),
            "s3" => Ok(Self::S3),
            "sa" | "metropolis" => Ok(Self::Sa),
            other => Err(format!(
                "invalid factorized kernel '{}': expected s1, s3, or sa",
                other
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::S1 => "s1",
            Self::S3 => "s3",
            Self::Sa => "sa",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FactorizedEnergyBreakdown {
    pub total: f64,
    pub data: f64,
    pub reg: f64,
    pub linear: f64,
    pub rel_residual: f64,
}

#[derive(Debug, Clone)]
pub struct ExplicitIsingQubo {
    pub num_vars: usize,
    pub edges: Vec<(u32, u32, f64)>,
    pub fields: Vec<f64>,
    pub const_offset: f64,
}

impl ExplicitIsingQubo {
    pub fn eval_binary(&self, x: &[u8]) -> f64 {
        assert_eq!(x.len(), self.num_vars);
        let mut e = self.const_offset;
        for &(u, v, w) in &self.edges {
            let su = if x[u as usize] != 0 { 1.0 } else { -1.0 };
            let sv = if x[v as usize] != 0 { 1.0 } else { -1.0 };
            e += w * su * sv;
        }
        for (i, &h) in self.fields.iter().enumerate() {
            let si = if x[i] != 0 { 1.0 } else { -1.0 };
            e -= h * si;
        }
        e
    }

    pub fn local_field_s1(&self, u: &[[f64; 2]], i: usize) -> [f64; 2] {
        assert_eq!(u.len(), self.num_vars);
        assert!(i < self.num_vars);
        let mut f = [self.fields[i], 0.0];
        let target = i as u32;
        for &(a, b, w) in &self.edges {
            if a == target {
                let nb = u[b as usize];
                f[0] -= w * nb[0];
                f[1] -= w * nb[1];
            } else if b == target {
                let nb = u[a as usize];
                f[0] -= w * nb[0];
                f[1] -= w * nb[1];
            }
        }
        f
    }

    pub fn local_field_s3(&self, q: &[[f64; 4]], i: usize) -> [f64; 4] {
        assert_eq!(q.len(), self.num_vars);
        assert!(i < self.num_vars);
        let mut f = [self.fields[i], 0.0, 0.0, 0.0];
        let target = i as u32;
        for &(a, b, w) in &self.edges {
            if a == target {
                let nb = q[b as usize];
                for c in 0..4 {
                    f[c] -= w * nb[c];
                }
            } else if b == target {
                let nb = q[a as usize];
                for c in 0..4 {
                    f[c] -= w * nb[c];
                }
            }
        }
        f
    }
}

#[derive(Debug, Clone)]
pub struct FactorizedIsing {
    num_meas: usize,
    num_vars: usize,
    col_offsets: Vec<u32>,
    row_idx: Vec<u32>,
    values: Vec<f64>,
    b: Vec<f64>,
    b_norm: f64,
    mu: f64,
    col_norm_sq: Vec<f64>,
    reg_edges: Vec<(u32, u32, f64)>,
    reg_offsets: Vec<u32>,
    reg_nbr: Vec<u32>,
    reg_w: Vec<f64>,
    linear: Vec<f64>,
    ising_field: Vec<f64>,
    ising_const: f64,
    field_scale: f64,
    energy_scale: f64,
    min_reg_w: f64,
    max_pos_reg_w: f64,
    has_mixed_a_signs: bool,
    values_f32: Vec<f32>,
    col_norm_sq_f32: Vec<f32>,
    ising_field_f32: Vec<f32>,
    reg_w_half_f32: Vec<f32>,
    f32_ready: bool,
}

impl FactorizedIsing {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        num_meas: usize,
        num_vars: usize,
        col_offsets: Vec<u32>,
        row_idx: Vec<u32>,
        values: Vec<f64>,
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

        let mut canon_col_offsets = Vec::with_capacity(num_vars + 1);
        let mut canon_row_idx = Vec::with_capacity(nnz);
        let mut canon_values = Vec::with_capacity(nnz);
        canon_col_offsets.push(0u32);
        let mut col_buf: Vec<(u32, f64)> = Vec::new();
        for i in 0..num_vars {
            let lo = col_offsets[i] as usize;
            let hi = col_offsets[i + 1] as usize;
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
                            canon_row_idx.push(prev_r);
                            canon_values.push(cur_v);
                        }
                    }
                    cur_r = Some(r);
                    cur_v = v;
                }
            }
            if let Some(prev_r) = cur_r {
                if cur_v != 0.0 {
                    canon_row_idx.push(prev_r);
                    canon_values.push(cur_v);
                }
            }
            let off = u32::try_from(canon_row_idx.len())
                .map_err(|_| "coalesced CSC nnz exceeds u32::MAX".to_string())?;
            canon_col_offsets.push(off);
        }
        let col_offsets = canon_col_offsets;
        let row_idx = canon_row_idx;
        let values = canon_values;

        let mut has_pos_a = false;
        let mut has_neg_a = false;
        for &v in &values {
            if v > 0.0 {
                has_pos_a = true;
            } else if v < 0.0 {
                has_neg_a = true;
            }
        }
        let has_mixed_a_signs = has_pos_a && has_neg_a;

        let linear = if linear_in.is_empty() {
            vec![0.0; num_vars]
        } else {
            if linear_in.len() != num_vars {
                return Err(format!(
                    "linear length {} does not match num_vars {}",
                    linear_in.len(),
                    num_vars
                ));
            }
            for (i, &ci) in linear_in.iter().enumerate() {
                if !ci.is_finite() {
                    return Err(format!("non-finite linear[{}]", i));
                }
            }
            linear_in
        };

        let mut canon_edges: Vec<(u32, u32, f64)> = Vec::with_capacity(reg_edges_in.len());
        for (u, v, w) in reg_edges_in {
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
            let (a, b_v) = if u < v { (u, v) } else { (v, u) };
            canon_edges.push((a, b_v, w));
        }
        canon_edges.sort_unstable_by(|x, y| x.0.cmp(&y.0).then_with(|| x.1.cmp(&y.1)));

        let mut reg_edges: Vec<(u32, u32, f64)> = Vec::with_capacity(canon_edges.len());
        for (u, v, w) in canon_edges {
            if let Some(last) = reg_edges.last_mut() {
                if last.0 == u && last.1 == v {
                    last.2 += w;
                    if !last.2.is_finite() {
                        return Err(format!(
                            "non-finite coalesced regularizer weight on ({}, {})",
                            u, v
                        ));
                    }
                    continue;
                }
            }
            reg_edges.push((u, v, w));
        }
        reg_edges.retain(|&(_, _, w)| w != 0.0);

        let mut min_reg_w = 0.0_f64;
        let mut max_pos_reg_w = 0.0_f64;
        for &(_, _, w) in &reg_edges {
            if w < min_reg_w {
                min_reg_w = w;
            }
            if w > max_pos_reg_w {
                max_pos_reg_w = w;
            }
        }

        let mut degrees = vec![0u32; num_vars];
        for &(u, v, _) in &reg_edges {
            degrees[u as usize] = degrees[u as usize]
                .checked_add(1)
                .ok_or_else(|| "regularizer degree exceeds u32::MAX".to_string())?;
            degrees[v as usize] = degrees[v as usize]
                .checked_add(1)
                .ok_or_else(|| "regularizer degree exceeds u32::MAX".to_string())?;
        }
        let mut reg_offsets = vec![0u32; num_vars + 1];
        for i in 0..num_vars {
            reg_offsets[i + 1] = reg_offsets[i]
                .checked_add(degrees[i])
                .ok_or_else(|| "regularizer adjacency size exceeds u32::MAX".to_string())?;
        }
        let total_reg_half = reg_offsets[num_vars] as usize;
        let mut cursor = reg_offsets[..num_vars].to_vec();
        let mut reg_pairs = vec![(0u32, 0.0_f64); total_reg_half];
        for &(u, v, w) in &reg_edges {
            let pu = cursor[u as usize] as usize;
            cursor[u as usize] += 1;
            reg_pairs[pu] = (v, w);
            let pv = cursor[v as usize] as usize;
            cursor[v as usize] += 1;
            reg_pairs[pv] = (u, w);
        }
        for i in 0..num_vars {
            let lo = reg_offsets[i] as usize;
            let hi = reg_offsets[i + 1] as usize;
            reg_pairs[lo..hi].sort_unstable_by_key(|&(nbr, _)| nbr);
        }
        let mut reg_nbr = Vec::with_capacity(total_reg_half);
        let mut reg_w = Vec::with_capacity(total_reg_half);
        for (nbr, w) in reg_pairs {
            reg_nbr.push(nbr);
            reg_w.push(w);
        }

        let mut col_norm_sq = vec![0.0_f64; num_vars];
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
        for i in 0..num_vars {
            let lo = col_offsets[i] as usize;
            let hi = col_offsets[i + 1] as usize;
            let mut dot_g = 0.0_f64;
            for idx in lo..hi {
                let m = row_idx[idx] as usize;
                dot_g = values[idx].mul_add(g[m], dot_g);
            }
            let hi_val = -0.5 * mu * dot_g - 0.5 * linear[i];
            if !hi_val.is_finite() {
                return Err(format!("non-finite ising_field[{}]", i));
            }
            ising_field[i] = hi_val;
        }

        let sum_d: f64 = col_norm_sq.iter().sum();
        let sum_reg_w: f64 = reg_edges.iter().map(|&(_, _, w)| w).sum();
        let sum_lin: f64 = linear.iter().sum();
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
        let mut r_bar = vec![0.0_f64; num_meas];
        for m in 0..num_meas {
            r_bar[m] = (mu * x_bar).mul_add(a_ones[m], -b[m]);
        }

        let mut field_mags: Vec<f64> = Vec::with_capacity(num_vars);
        let mut diag_energies: Vec<f64> = Vec::with_capacity(num_vars);
        for i in 0..num_vars {
            let lo = col_offsets[i] as usize;
            let hi = col_offsets[i + 1] as usize;
            let mut dot_r_bar = 0.0_f64;
            for idx in lo..hi {
                let m = row_idx[idx] as usize;
                dot_r_bar = values[idx].mul_add(r_bar[m], dot_r_bar);
            }
            let residual_field_i = -0.5 * (mu * dot_r_bar + linear[i]);
            let rlo = reg_offsets[i] as usize;
            let rhi = reg_offsets[i + 1] as usize;
            let mut reg_abs = 0.0_f64;
            for &w in &reg_w[rlo..rhi] {
                reg_abs += w.abs();
            }
            let fm = 0.25 * mu_sq * col_norm_sq[i] + 0.5 * reg_abs + residual_field_i.abs();
            if fm.is_finite() && fm > 0.0 {
                field_mags.push(fm);
            }
            let de = 0.5 * mu_sq * col_norm_sq[i];
            if de.is_finite() && de > 0.0 {
                diag_energies.push(de);
            }
        }
        let field_scale = median_positive(&mut field_mags).unwrap_or(1.0);
        let energy_scale = if let Some(m) = median_positive(&mut diag_energies) {
            m
        } else {
            field_scale
        };

        let mut f32_ready = mu.is_finite()
            && mu.abs() <= 1e7
            && (-0.25 * mu_sq).is_finite()
            && ((-0.25 * mu_sq) as f32).is_finite()
            && field_scale.is_finite()
            && (1e-12..=1e12).contains(&field_scale);

        let mut values_f32 = Vec::with_capacity(values.len());
        for &v in &values {
            let vf = v as f32;
            if !vf.is_finite() || v.abs() > 1e12 {
                f32_ready = false;
            }
            values_f32.push(vf);
        }
        let mut col_norm_sq_f32 = Vec::with_capacity(col_norm_sq.len());
        for &d in &col_norm_sq {
            let df = d as f32;
            if !df.is_finite() || d.abs() > 1e12 {
                f32_ready = false;
            }
            col_norm_sq_f32.push(df);
        }
        let mut ising_field_f32 = Vec::with_capacity(ising_field.len());
        for &h in &ising_field {
            let hf = h as f32;
            if !hf.is_finite() || h.abs() > 1e12 {
                f32_ready = false;
            }
            ising_field_f32.push(hf);
        }
        let mut reg_w_half_f32 = Vec::with_capacity(reg_w.len());
        for &w in &reg_w {
            let wh = (0.5 * w) as f32;
            if !wh.is_finite() || w.abs() > 1e12 {
                f32_ready = false;
            }
            reg_w_half_f32.push(wh);
        }

        Ok(Self {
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
            values_f32,
            col_norm_sq_f32,
            ising_field_f32,
            reg_w_half_f32,
            f32_ready,
        })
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
        &self.linear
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

    pub fn refresh_scalar_residual(&self, x: &[u8], res: &mut [f64]) {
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

    pub fn eval_binary_from_residual(&self, x: &[u8], res: &[f64]) -> FactorizedEnergyBreakdown {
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
        for (i, &ci) in self.linear.iter().enumerate() {
            if x[i] != 0 {
                lin += ci;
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
        self.eval_binary_from_residual(x, &res).total
    }

    pub fn eval_binary_breakdown(&self, x: &[u8]) -> FactorizedEnergyBreakdown {
        let res = self.compute_scalar_residual(x);
        self.eval_binary_from_residual(x, &res)
    }

    #[inline]
    pub fn single_flip_delta(&self, x: &[u8], res: &[f64], i: usize) -> f64 {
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
        d_data + d_reg + self.linear[i] * dx
    }

    #[inline]
    pub fn apply_single_flip(&self, x: &mut [u8], res: &mut [f64], i: usize) {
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
    fn linearized_flip_delta(&self, x: &[u8], res: &[f64], i: usize) -> f64 {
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
        dx * self.mu * dot_ra + d_reg + self.linear[i] * dx
    }

    #[inline]
    fn pair_col_diff_norm_sq(&self, i: usize, dx_i: f64, j: usize, dx_j: f64) -> f64 {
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
    fn reg_edge_weight(&self, i: usize, j: usize) -> f64 {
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
    pub fn pair_flip_delta(&self, x: &[u8], res: &[f64], i: usize, j: usize) -> f64 {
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
    pub fn apply_pair_flip(&self, x: &mut [u8], res: &mut [f64], i: usize, j: usize) {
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

    #[inline]
    fn update_g_after_reg_flip(
        &self,
        x: &[u8],
        g_live: &mut [f64],
        flipped: usize,
        old_val: bool,
    ) {
        let rlo = self.reg_offsets[flipped] as usize;
        let rhi = self.reg_offsets[flipped + 1] as usize;
        for e in rlo..rhi {
            let v = self.reg_nbr[e] as usize;
            let w = self.reg_w[e];
            if (x[v] != 0) == old_val {
                g_live[v] -= 2.0 * w;
            } else {
                g_live[v] += 2.0 * w;
            }
        }
    }

    fn swap_quench_pass(&self, x: &mut [u8], res: &mut [f64], threshold: f64) -> usize {
        let n = self.num_vars;
        let mut g_live = vec![0.0_f64; n];
        let mut ones: Vec<(f64, usize)> = Vec::new();
        let mut zeros: Vec<(f64, usize)> = Vec::new();
        for (i, slot) in g_live.iter_mut().enumerate() {
            let gi = self.linearized_flip_delta(x, res, i);
            *slot = gi;
            if x[i] != 0 {
                ones.push((gi, i));
            } else {
                zeros.push((gi, i));
            }
        }

        let avg_deg = (self.values.len() / n.max(1)).max(1);
        let cand_cap = if avg_deg <= 4 {
            256
        } else if avg_deg <= 32 {
            128
        } else {
            64
        };

        let cmp = |a: &(f64, usize), b: &(f64, usize)| {
            a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
        };
        if ones.len() > cand_cap {
            ones.select_nth_unstable_by(cand_cap, cmp);
            ones.truncate(cand_cap);
        }
        ones.sort_unstable_by(cmp);
        if zeros.len() > cand_cap {
            zeros.select_nth_unstable_by(cand_cap, cmp);
            zeros.truncate(cand_cap);
        }
        zeros.sort_unstable_by(cmp);

        let half_mu_sq = 0.5 * self.mu * self.mu;
        let opp_reg_lb = 2.0 * self.min_reg_w;
        let mut used = vec![false; n];
        let mut swap_flips = 0usize;

        if !ones.is_empty() && !zeros.is_empty() {
            let mut g_clean_sorted = true;
            for (a_pos, &(_, i)) in ones.iter().enumerate() {
                if used[i] {
                    continue;
                }
                let gi = g_live[i];
                if g_clean_sorted && gi + zeros[0].0 + opp_reg_lb >= threshold {
                    break;
                }
                let mut best_j: Option<usize> = None;
                let mut best_de = threshold;
                let mut best_diff_nsq = 0.0_f64;
                for &(_, j) in &zeros {
                    if used[j] {
                        continue;
                    }
                    let gj = g_live[j];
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
                        best_j = Some(j);
                        best_diff_nsq = diff_nsq;
                    }
                }
                if let Some(j) = best_j {
                    let exact_de = self.pair_flip_delta(x, res, i, j);
                    if exact_de < threshold {
                        self.apply_pair_flip(x, res, i, j);
                        used[i] = true;
                        used[j] = true;
                        swap_flips += 2;
                        g_clean_sorted = false;
                        if best_diff_nsq == 0.0 {
                            self.update_g_after_reg_flip(x, &mut g_live, i, true);
                            self.update_g_after_reg_flip(x, &mut g_live, j, false);
                        } else {
                            for &(_, u) in ones.iter().skip(a_pos + 1) {
                                if !used[u] {
                                    g_live[u] = self.linearized_flip_delta(x, res, u);
                                }
                            }
                            for &(_, v) in &zeros {
                                if !used[v] {
                                    g_live[v] = self.linearized_flip_delta(x, res, v);
                                }
                            }
                        }
                    }
                }
            }
        }

        if self.has_mixed_a_signs {
            let same_reg_lb = -2.0 * self.max_pos_reg_w;
            for (group, dx_sign, old_val) in [(&ones, -1.0_f64, true), (&zeros, 1.0_f64, false)] {
                if group.len() < 2 {
                    continue;
                }
                let mut g_clean_sorted = swap_flips == 0;
                if swap_flips > 0 {
                    for &(_, u) in group {
                        if !used[u] {
                            g_live[u] = self.linearized_flip_delta(x, res, u);
                        }
                    }
                }
                for (a_pos, &(_, i)) in group.iter().enumerate() {
                    if used[i] {
                        continue;
                    }
                    let gi = g_live[i];
                    if g_clean_sorted
                        && a_pos + 1 < group.len()
                        && gi + group[a_pos + 1].0 + same_reg_lb >= threshold
                    {
                        break;
                    }
                    let mut best_j: Option<usize> = None;
                    let mut best_de = threshold;
                    let mut best_diff_nsq = 0.0_f64;
                    for &(_, j) in group.iter().skip(a_pos + 1) {
                        if used[j] {
                            continue;
                        }
                        let gj = g_live[j];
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
                            best_j = Some(j);
                            best_diff_nsq = diff_nsq;
                        }
                    }
                    if let Some(j) = best_j {
                        let exact_de = self.pair_flip_delta(x, res, i, j);
                        if exact_de < threshold {
                            self.apply_pair_flip(x, res, i, j);
                            used[i] = true;
                            used[j] = true;
                            swap_flips += 2;
                            g_clean_sorted = false;
                            if best_diff_nsq == 0.0 {
                                self.update_g_after_reg_flip(x, &mut g_live, i, old_val);
                                self.update_g_after_reg_flip(x, &mut g_live, j, old_val);
                            } else {
                                for &(_, u) in group.iter().skip(a_pos + 1) {
                                    if !used[u] {
                                        g_live[u] = self.linearized_flip_delta(x, res, u);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if swap_flips > 0 {
            self.refresh_scalar_residual(x, res);
        }
        swap_flips
    }

    pub fn quench_binary(
        &self,
        x: &mut [u8],
        res: &mut [f64],
        max_passes: usize,
    ) -> (f64, usize) {
        assert_eq!(x.len(), self.num_vars);
        assert_eq!(res.len(), self.num_meas);
        let threshold = -1e-12 * self.energy_scale.max(1e-30);
        let mut total_flips = 0usize;
        let mut passes_used = 0usize;
        while passes_used < max_passes {
            let mut pass_flips = 0usize;
            for i in 0..self.num_vars {
                let de = self.single_flip_delta(x, res, i);
                if de < threshold {
                    self.apply_single_flip(x, res, i);
                    pass_flips += 1;
                }
            }
            passes_used += 1;
            total_flips += pass_flips;
            if passes_used % REFRESH_PERIOD == 0 {
                self.refresh_scalar_residual(x, res);
            }
            if pass_flips == 0 {
                if self.num_meas == 0 || self.mu == 0.0 || self.num_vars < 2 {
                    break;
                }
                let swap_flips = self.swap_quench_pass(x, res, threshold);
                if swap_flips == 0 {
                    break;
                }
                total_flips += swap_flips;
            }
        }
        self.refresh_scalar_residual(x, res);
        let energy = self.eval_binary_from_residual(x, res).total;
        (energy, total_flips)
    }

    pub fn compute_ray_residual_s1(&self, u: &[[f64; 2]]) -> Vec<[f64; 2]> {
        assert_eq!(u.len(), self.num_vars);
        let mut ray_res = vec![[0.0_f64; 2]; self.num_meas];
        self.refresh_ray_residual_s1(u, &mut ray_res);
        ray_res
    }

    pub fn refresh_ray_residual_s1(&self, u: &[[f64; 2]], ray_res: &mut [[f64; 2]]) {
        assert_eq!(u.len(), self.num_vars);
        assert_eq!(ray_res.len(), self.num_meas);
        ray_res.fill([0.0; 2]);
        for (i, ui) in u.iter().enumerate() {
            let lo = self.col_offsets[i] as usize;
            let hi = self.col_offsets[i + 1] as usize;
            let u0 = ui[0];
            let u1 = ui[1];
            for idx in lo..hi {
                let m = self.row_idx[idx] as usize;
                let a = self.values[idx];
                ray_res[m][0] = a.mul_add(u0, ray_res[m][0]);
                ray_res[m][1] = a.mul_add(u1, ray_res[m][1]);
            }
        }
    }

    #[inline]
    pub fn local_field_s1(
        &self,
        u: &[[f64; 2]],
        ray_res: &[[f64; 2]],
        i: usize,
    ) -> [f64; 2] {
        let lo = self.col_offsets[i] as usize;
        let hi = self.col_offsets[i + 1] as usize;
        let mut dot0 = 0.0_f64;
        let mut dot1 = 0.0_f64;
        for idx in lo..hi {
            let m = self.row_idx[idx] as usize;
            let a = self.values[idx];
            let rm = ray_res[m];
            dot0 = a.mul_add(rm[0], dot0);
            dot1 = a.mul_add(rm[1], dot1);
        }
        let coeff = -0.25 * self.mu * self.mu;
        let di = self.col_norm_sq[i];
        let ui = u[i];
        let mut f0 = coeff * (dot0 - di * ui[0]) + self.ising_field[i];
        let mut f1 = coeff * (dot1 - di * ui[1]);
        let rlo = self.reg_offsets[i] as usize;
        let rhi = self.reg_offsets[i + 1] as usize;
        for e in rlo..rhi {
            let j = self.reg_nbr[e] as usize;
            let w_half = 0.5 * self.reg_w[e];
            let uj = u[j];
            f0 = w_half.mul_add(uj[0], f0);
            f1 = w_half.mul_add(uj[1], f1);
        }
        [f0, f1]
    }

    #[inline]
    pub fn local_field_fixed_s1(
        &self,
        u: &[[f64; 2]],
        ray_res: &[[f64; 2]],
        i: usize,
    ) -> [f64; 2] {
        let lo = self.col_offsets[i] as usize;
        let hi = self.col_offsets[i + 1] as usize;
        let mut dot0 = 0.0_f64;
        let mut dot1 = 0.0_f64;
        for idx in lo..hi {
            let m = self.row_idx[idx] as usize;
            let a = self.values[idx];
            let rm = ray_res[m];
            dot0 = a.mul_add(rm[0], dot0);
            dot1 = a.mul_add(rm[1], dot1);
        }
        let coeff = -0.25 * self.mu * self.mu;
        let di = self.col_norm_sq[i];
        let ui = u[i];
        let mut f0 = coeff * (dot0 - di * ui[0]) + self.ising_field[i];
        let mut f1 = coeff * dot1;
        let rlo = self.reg_offsets[i] as usize;
        let rhi = self.reg_offsets[i + 1] as usize;
        for e in rlo..rhi {
            let j = self.reg_nbr[e] as usize;
            let w_half = 0.5 * self.reg_w[e];
            let uj = u[j];
            f0 = w_half.mul_add(uj[0], f0);
            f1 = w_half.mul_add(uj[1], f1);
        }
        [f0, f1]
    }

    pub fn eval_fixed_potential_s1(&self, u: &[[f64; 2]]) -> f64 {
        assert_eq!(u.len(), self.num_vars);
        let mut r0 = Vec::with_capacity(self.num_meas);
        for &bm in &self.b {
            r0.push(-bm);
        }
        let mut r1 = vec![0.0_f64; self.num_meas];
        let mu = self.mu;
        let mut diag_u0_sq = 0.0_f64;
        let mut lin = 0.0_f64;
        for (i, ui) in u.iter().enumerate() {
            let x0 = 0.5 * (1.0 + ui[0]);
            let mu_x0 = mu * x0;
            let u1 = ui[1];
            diag_u0_sq = self.col_norm_sq[i].mul_add(ui[0] * ui[0], diag_u0_sq);
            lin = self.linear[i].mul_add(x0, lin);
            let lo = self.col_offsets[i] as usize;
            let hi = self.col_offsets[i + 1] as usize;
            for idx in lo..hi {
                let m = self.row_idx[idx] as usize;
                let a = self.values[idx];
                r0[m] = a.mul_add(mu_x0, r0[m]);
                r1[m] = a.mul_add(u1, r1[m]);
            }
        }
        let mut r0_sq = 0.0_f64;
        let mut r1_sq = 0.0_f64;
        for (&a, &b) in r0.iter().zip(r1.iter()) {
            r0_sq = a.mul_add(a, r0_sq);
            r1_sq = b.mul_add(b, r1_sq);
        }
        let mut reg = 0.0_f64;
        for &(a, b, w) in &self.reg_edges {
            let ua = u[a as usize];
            let ub = u[b as usize];
            let dot = ua[0].mul_add(ub[0], ua[1] * ub[1]);
            reg += 0.5 * w * (1.0 - dot);
        }
        0.5 * r0_sq - 0.125 * mu * mu * diag_u0_sq + 0.125 * mu * mu * r1_sq + reg + lin
    }

    pub fn compute_ray_residual_s3(&self, q: &[[f64; 4]]) -> Vec<[f64; 4]> {
        assert_eq!(q.len(), self.num_vars);
        let mut ray_res = vec![[0.0_f64; 4]; self.num_meas];
        self.refresh_ray_residual_s3(q, &mut ray_res);
        ray_res
    }

    pub fn refresh_ray_residual_s3(&self, q: &[[f64; 4]], ray_res: &mut [[f64; 4]]) {
        assert_eq!(q.len(), self.num_vars);
        assert_eq!(ray_res.len(), self.num_meas);
        ray_res.fill([0.0; 4]);
        for (i, qi) in q.iter().enumerate() {
            let lo = self.col_offsets[i] as usize;
            let hi = self.col_offsets[i + 1] as usize;
            let q0 = qi[0];
            let q1 = qi[1];
            let q2 = qi[2];
            let q3 = qi[3];
            for idx in lo..hi {
                let m = self.row_idx[idx] as usize;
                let a = self.values[idx];
                let rm = &mut ray_res[m];
                rm[0] = a.mul_add(q0, rm[0]);
                rm[1] = a.mul_add(q1, rm[1]);
                rm[2] = a.mul_add(q2, rm[2]);
                rm[3] = a.mul_add(q3, rm[3]);
            }
        }
    }

    #[inline]
    pub fn local_field_s3(
        &self,
        q: &[[f64; 4]],
        ray_res: &[[f64; 4]],
        i: usize,
    ) -> [f64; 4] {
        let lo = self.col_offsets[i] as usize;
        let hi = self.col_offsets[i + 1] as usize;
        let mut d0 = 0.0_f64;
        let mut d1 = 0.0_f64;
        let mut d2 = 0.0_f64;
        let mut d3 = 0.0_f64;
        for idx in lo..hi {
            let m = self.row_idx[idx] as usize;
            let a = self.values[idx];
            let rm = ray_res[m];
            d0 = a.mul_add(rm[0], d0);
            d1 = a.mul_add(rm[1], d1);
            d2 = a.mul_add(rm[2], d2);
            d3 = a.mul_add(rm[3], d3);
        }
        let coeff = -0.25 * self.mu * self.mu;
        let di = self.col_norm_sq[i];
        let qi = q[i];
        let mut f0 = coeff * (d0 - di * qi[0]) + self.ising_field[i];
        let mut f1 = coeff * (d1 - di * qi[1]);
        let mut f2 = coeff * (d2 - di * qi[2]);
        let mut f3 = coeff * (d3 - di * qi[3]);
        let rlo = self.reg_offsets[i] as usize;
        let rhi = self.reg_offsets[i + 1] as usize;
        for e in rlo..rhi {
            let j = self.reg_nbr[e] as usize;
            let w_half = 0.5 * self.reg_w[e];
            let qj = q[j];
            f0 = w_half.mul_add(qj[0], f0);
            f1 = w_half.mul_add(qj[1], f1);
            f2 = w_half.mul_add(qj[2], f2);
            f3 = w_half.mul_add(qj[3], f3);
        }
        [f0, f1, f2, f3]
    }

    #[inline]
    pub fn local_field_fixed_s3(
        &self,
        q: &[[f64; 4]],
        ray_res: &[[f64; 4]],
        i: usize,
    ) -> [f64; 4] {
        let lo = self.col_offsets[i] as usize;
        let hi = self.col_offsets[i + 1] as usize;
        let mut d0 = 0.0_f64;
        let mut d1 = 0.0_f64;
        let mut d2 = 0.0_f64;
        let mut d3 = 0.0_f64;
        for idx in lo..hi {
            let m = self.row_idx[idx] as usize;
            let a = self.values[idx];
            let rm = ray_res[m];
            d0 = a.mul_add(rm[0], d0);
            d1 = a.mul_add(rm[1], d1);
            d2 = a.mul_add(rm[2], d2);
            d3 = a.mul_add(rm[3], d3);
        }
        let coeff = -0.25 * self.mu * self.mu;
        let di = self.col_norm_sq[i];
        let qi = q[i];
        let mut f0 = coeff * (d0 - di * qi[0]) + self.ising_field[i];
        let mut f1 = coeff * d1;
        let mut f2 = coeff * d2;
        let mut f3 = coeff * d3;
        let rlo = self.reg_offsets[i] as usize;
        let rhi = self.reg_offsets[i + 1] as usize;
        for e in rlo..rhi {
            let j = self.reg_nbr[e] as usize;
            let w_half = 0.5 * self.reg_w[e];
            let qj = q[j];
            f0 = w_half.mul_add(qj[0], f0);
            f1 = w_half.mul_add(qj[1], f1);
            f2 = w_half.mul_add(qj[2], f2);
            f3 = w_half.mul_add(qj[3], f3);
        }
        [f0, f1, f2, f3]
    }

    pub fn eval_fixed_potential_s3(&self, q: &[[f64; 4]]) -> f64 {
        assert_eq!(q.len(), self.num_vars);
        let mut r0 = Vec::with_capacity(self.num_meas);
        for &bm in &self.b {
            r0.push(-bm);
        }
        let mut r_perp = vec![[0.0_f64; 3]; self.num_meas];
        let mu = self.mu;
        let mut diag_q0_sq = 0.0_f64;
        let mut lin = 0.0_f64;
        for (i, qi) in q.iter().enumerate() {
            let x0 = 0.5 * (1.0 + qi[0]);
            let mu_x0 = mu * x0;
            diag_q0_sq = self.col_norm_sq[i].mul_add(qi[0] * qi[0], diag_q0_sq);
            lin = self.linear[i].mul_add(x0, lin);
            let lo = self.col_offsets[i] as usize;
            let hi = self.col_offsets[i + 1] as usize;
            for idx in lo..hi {
                let m = self.row_idx[idx] as usize;
                let a = self.values[idx];
                r0[m] = a.mul_add(mu_x0, r0[m]);
                let rp = &mut r_perp[m];
                rp[0] = a.mul_add(qi[1], rp[0]);
                rp[1] = a.mul_add(qi[2], rp[1]);
                rp[2] = a.mul_add(qi[3], rp[2]);
            }
        }
        let mut r0_sq = 0.0_f64;
        let mut rp_sq = 0.0_f64;
        for (&a, rp) in r0.iter().zip(r_perp.iter()) {
            r0_sq = a.mul_add(a, r0_sq);
            rp_sq = rp[0].mul_add(rp[0], rp_sq);
            rp_sq = rp[1].mul_add(rp[1], rp_sq);
            rp_sq = rp[2].mul_add(rp[2], rp_sq);
        }
        let mut reg = 0.0_f64;
        for &(a, b, w) in &self.reg_edges {
            let qa = q[a as usize];
            let qb = q[b as usize];
            let dot = qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3];
            reg += 0.5 * w * (1.0 - dot);
        }
        0.5 * r0_sq - 0.125 * mu * mu * diag_q0_sq + 0.125 * mu * mu * rp_sq + reg + lin
    }

    pub fn eval_cluster_delta(
        &self,
        x: &[u8],
        res: &[f64],
        cluster: &[u32],
        ws: &mut ButterflyWorkspace,
    ) -> f64 {
        assert_eq!(x.len(), self.num_vars);
        assert_eq!(res.len(), self.num_meas);
        ws.next_member_stamp();
        let m_stamp = ws.cur_member_stamp;
        for &v in cluster {
            ws.member_stamp[v as usize] = m_stamp;
        }
        let (de, _, _) = self.eval_cluster_delta_stamped(x, res, cluster, ws, m_stamp);
        de
    }

    fn eval_cluster_delta_stamped(
        &self,
        x: &[u8],
        res: &[f64],
        cluster: &[u32],
        ws: &mut ButterflyWorkspace,
        member_stamp: u32,
    ) -> (f64, f64, f64) {
        ws.next_ray_stamp();
        let r_stamp = ws.cur_ray_stamp;
        ws.touched_rays.clear();

        let mu = self.mu;
        let mut d_reg = 0.0_f64;
        let mut d_lin = 0.0_f64;

        for &v in cluster {
            let i = v as usize;
            let xi = x[i] != 0;
            let dx = if xi { -1.0 } else { 1.0 };
            d_lin += self.linear[i] * dx;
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
                if ws.member_stamp[j] == member_stamp {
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

    pub fn to_explicit_ising_qubo(&self) -> ExplicitIsingQubo {
        let n = self.num_vars;
        let mut row_entries: Vec<Vec<(u32, f64)>> = vec![Vec::new(); self.num_meas];
        for col in 0..n {
            let lo = self.col_offsets[col] as usize;
            let hi = self.col_offsets[col + 1] as usize;
            for idx in lo..hi {
                row_entries[self.row_idx[idx] as usize].push((col as u32, self.values[idx]));
            }
        }

        let mut raw_pairs: Vec<(u32, u32, f64)> = Vec::new();
        let scale = 0.25 * self.mu * self.mu;
        for entries in &row_entries {
            let k = entries.len();
            for p in 0..k {
                let (u, au) = entries[p];
                for &(v, av) in entries.iter().take(k).skip(p + 1) {
                    let (a, b) = if u < v { (u, v) } else { (v, u) };
                    raw_pairs.push((a, b, scale * au * av));
                }
            }
        }
        for &(u, v, w) in &self.reg_edges {
            raw_pairs.push((u, v, -0.5 * w));
        }
        raw_pairs.sort_unstable_by(|x, y| x.0.cmp(&y.0).then_with(|| x.1.cmp(&y.1)));

        let mut edges: Vec<(u32, u32, f64)> = Vec::new();
        for (u, v, w) in raw_pairs {
            if let Some(last) = edges.last_mut() {
                if last.0 == u && last.1 == v {
                    last.2 += w;
                    continue;
                }
            }
            edges.push((u, v, w));
        }
        edges.retain(|&(_, _, w)| w.abs() > 0.0);

        ExplicitIsingQubo {
            num_vars: n,
            edges,
            fields: self.ising_field.clone(),
            const_offset: self.ising_const,
        }
    }

    pub fn write_plf_file(&self, path: &Path) -> Result<(), String> {
        let file = File::create(path)
            .map_err(|e| format!("failed to create '{}': {}", path.display(), e))?;
        let mut w = BufWriter::new(file);
        let has_linear = self.linear.iter().any(|&c| c != 0.0);
        w.write_all(PLF_MAGIC)
            .map_err(|e| format!("failed to write header magic: {}", e))?;
        w.write_all(&(self.num_meas as u64).to_le_bytes())
            .map_err(|e| format!("write error: {}", e))?;
        w.write_all(&(self.num_vars as u64).to_le_bytes())
            .map_err(|e| format!("write error: {}", e))?;
        w.write_all(&(self.values.len() as u64).to_le_bytes())
            .map_err(|e| format!("write error: {}", e))?;
        w.write_all(&(self.reg_edges.len() as u64).to_le_bytes())
            .map_err(|e| format!("write error: {}", e))?;
        w.write_all(&(u64::from(has_linear)).to_le_bytes())
            .map_err(|e| format!("write error: {}", e))?;
        w.write_all(&self.mu.to_le_bytes())
            .map_err(|e| format!("write error: {}", e))?;

        write_u32_slice(&mut w, &self.col_offsets)?;
        write_u32_slice(&mut w, &self.row_idx)?;
        write_f64_slice(&mut w, &self.values)?;
        write_f64_slice(&mut w, &self.b)?;

        let reg_u: Vec<u32> = self.reg_edges.iter().map(|e| e.0).collect();
        let reg_v: Vec<u32> = self.reg_edges.iter().map(|e| e.1).collect();
        let reg_w: Vec<f64> = self.reg_edges.iter().map(|e| e.2).collect();
        write_u32_slice(&mut w, &reg_u)?;
        write_u32_slice(&mut w, &reg_v)?;
        write_f64_slice(&mut w, &reg_w)?;

        if has_linear {
            write_f64_slice(&mut w, &self.linear)?;
        }
        w.flush()
            .map_err(|e| format!("failed to flush '{}': {}", path.display(), e))?;
        Ok(())
    }

    pub fn load_plf_file(path: &Path) -> Result<Self, String> {
        let file = File::open(path)
            .map_err(|e| format!("failed to open '{}': {}", path.display(), e))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("failed to stat '{}': {}", path.display(), e))?
            .len();
        if file_len < 56 {
            return Err(format!(
                "PLF file '{}' too small ({} bytes < 56-byte header)",
                path.display(),
                file_len
            ));
        }
        let mut r = BufReader::new(file);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)
            .map_err(|e| format!("failed to read PLF magic from '{}': {}", path.display(), e))?;
        if &magic != PLF_MAGIC {
            return Err(format!("invalid PLF magic in '{}'", path.display()));
        }
        let num_meas_u64 = read_u64_le(&mut r)?;
        let num_vars_u64 = read_u64_le(&mut r)?;
        let nnz_u64 = read_u64_le(&mut r)?;
        let num_reg_u64 = read_u64_le(&mut r)?;
        let has_linear_u64 = read_u64_le(&mut r)?;
        let mu = read_f64_le(&mut r)?;

        if !mu.is_finite() {
            return Err("non-finite mu in PLF header".to_string());
        }
        if num_meas_u64 > MAX_PLF_ELEMS
            || num_vars_u64 > MAX_PLF_ELEMS
            || nnz_u64 > MAX_PLF_ELEMS
            || num_reg_u64 > MAX_PLF_ELEMS
        {
            return Err("PLF header dimensions exceed safety bound".to_string());
        }
        if has_linear_u64 > 1 {
            return Err(format!(
                "invalid PLF has_linear flag: {}",
                has_linear_u64
            ));
        }

        let expected_len = checked_plf_expected_len(
            num_meas_u64,
            num_vars_u64,
            nnz_u64,
            num_reg_u64,
            has_linear_u64,
        )?;
        if file_len != expected_len {
            return Err(format!(
                "PLF file '{}' size {} does not match expected {} bytes",
                path.display(),
                file_len,
                expected_len
            ));
        }

        let num_meas = usize::try_from(num_meas_u64)
            .map_err(|_| "PLF num_meas exceeds usize".to_string())?;
        let num_vars = usize::try_from(num_vars_u64)
            .map_err(|_| "PLF num_vars exceeds usize".to_string())?;
        let nnz =
            usize::try_from(nnz_u64).map_err(|_| "PLF nnz exceeds usize".to_string())?;
        let num_reg = usize::try_from(num_reg_u64)
            .map_err(|_| "PLF num_reg exceeds usize".to_string())?;
        let col_offsets_len = num_vars
            .checked_add(1)
            .ok_or_else(|| "PLF col_offsets length overflow".to_string())?;

        let col_offsets = read_u32_vec(&mut r, col_offsets_len)?;
        let row_idx = read_u32_vec(&mut r, nnz)?;
        let values = read_f64_vec(&mut r, nnz)?;
        let b = read_f64_vec(&mut r, num_meas)?;
        let reg_u = read_u32_vec(&mut r, num_reg)?;
        let reg_v = read_u32_vec(&mut r, num_reg)?;
        let reg_w = read_f64_vec(&mut r, num_reg)?;

        let mut reg_edges = Vec::with_capacity(num_reg);
        for k in 0..num_reg {
            reg_edges.push((reg_u[k], reg_v[k], reg_w[k]));
        }
        let linear = if has_linear_u64 == 1 {
            read_f64_vec(&mut r, num_vars)?
        } else {
            Vec::new()
        };
        let mut trailing = [0u8; 1];
        if r.read(&mut trailing)
            .map_err(|e| format!("failed to verify PLF EOF: {}", e))?
            != 0
        {
            return Err(format!("trailing garbage bytes in '{}'", path.display()));
        }

        Self::new(
            num_meas,
            num_vars,
            col_offsets,
            row_idx,
            values,
            b,
            mu,
            reg_edges,
            linear,
        )
    }
}

fn median_positive(vals: &mut [f64]) -> Option<f64> {
    if vals.is_empty() {
        return None;
    }
    vals.sort_unstable_by(|a, b| a.total_cmp(b));
    let mid = vals.len() / 2;
    let m = if vals.len() % 2 == 1 {
        vals[mid]
    } else {
        0.5 * (vals[mid - 1] + vals[mid])
    };
    if m.is_finite() && m > 0.0 {
        Some(m)
    } else {
        None
    }
}

fn write_u32_slice(w: &mut impl Write, data: &[u32]) -> Result<(), String> {
    let mut buf = Vec::with_capacity(data.len().min(65536) * 4);
    for chunk in data.chunks(65536) {
        buf.clear();
        for &v in chunk {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        w.write_all(&buf)
            .map_err(|e| format!("failed to write u32 payload: {}", e))?;
    }
    Ok(())
}

fn write_f64_slice(w: &mut impl Write, data: &[f64]) -> Result<(), String> {
    let mut buf = Vec::with_capacity(data.len().min(65536) * 8);
    for chunk in data.chunks(65536) {
        buf.clear();
        for &v in chunk {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        w.write_all(&buf)
            .map_err(|e| format!("failed to write f64 payload: {}", e))?;
    }
    Ok(())
}

fn read_u64_le(r: &mut impl Read) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)
        .map_err(|e| format!("failed to read u64: {}", e))?;
    Ok(u64::from_le_bytes(b))
}

fn read_f64_le(r: &mut impl Read) -> Result<f64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)
        .map_err(|e| format!("failed to read f64: {}", e))?;
    Ok(f64::from_le_bytes(b))
}

fn checked_plf_expected_len(
    num_meas: u64,
    num_vars: u64,
    nnz: u64,
    num_reg: u64,
    has_linear: u64,
) -> Result<u64, String> {
    let add_term = |acc: u64, count: u64, elem_bytes: u64| -> Result<u64, String> {
        let bytes = count
            .checked_mul(elem_bytes)
            .ok_or_else(|| "PLF expected byte length overflow".to_string())?;
        acc.checked_add(bytes)
            .ok_or_else(|| "PLF expected byte length overflow".to_string())
    };
    let col_off_len = num_vars
        .checked_add(1)
        .ok_or_else(|| "PLF col_offsets length overflow".to_string())?;
    let mut total = 56u64;
    total = add_term(total, col_off_len, 4)?;
    total = add_term(total, nnz, 4)?;
    total = add_term(total, nnz, 8)?;
    total = add_term(total, num_meas, 8)?;
    total = add_term(total, num_reg, 4)?;
    total = add_term(total, num_reg, 4)?;
    total = add_term(total, num_reg, 8)?;
    if has_linear == 1 {
        total = add_term(total, num_vars, 8)?;
    }
    Ok(total)
}

fn read_u32_vec(r: &mut impl Read, count: usize) -> Result<Vec<u32>, String> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(count);
    let max_elems = 16384usize;
    let mut buf = vec![0u8; count.min(max_elems) * 4];
    let mut remaining = count;
    while remaining > 0 {
        let chunk_elems = remaining.min(max_elems);
        let byte_len = chunk_elems * 4;
        r.read_exact(&mut buf[..byte_len])
            .map_err(|e| format!("failed to read u32 vector of len {}: {}", count, e))?;
        for chunk in buf[..byte_len].chunks_exact(4) {
            out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        remaining -= chunk_elems;
    }
    Ok(out)
}

fn read_f64_vec(r: &mut impl Read, count: usize) -> Result<Vec<f64>, String> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(count);
    let max_elems = 8192usize;
    let mut buf = vec![0u8; count.min(max_elems) * 8];
    let mut remaining = count;
    while remaining > 0 {
        let chunk_elems = remaining.min(max_elems);
        let byte_len = chunk_elems * 8;
        r.read_exact(&mut buf[..byte_len])
            .map_err(|e| format!("failed to read f64 vector of len {}: {}", count, e))?;
        for chunk in buf[..byte_len].chunks_exact(8) {
            out.push(f64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]));
        }
        remaining -= chunk_elems;
    }
    Ok(out)
}

const MAX_REJECTED_CLUSTERS: usize = 256;
const MAX_REJECTED_RAY_ENTRIES: usize = 65536;
const MULTI_CLUSTER_RAY_OP_BUDGET: usize = 200_000;
const MAX_GREEDY_CHAIN: usize = 32;

#[derive(Debug, Clone)]
pub struct ButterflyWorkspace {
    disagree: Vec<u8>,
    visit_stamp: Vec<u32>,
    cur_visit_stamp: u32,
    member_stamp: Vec<u32>,
    cur_member_stamp: u32,
    ray_stamp: Vec<u32>,
    cur_ray_stamp: u32,
    delta_r: Vec<f64>,
    touched_rays: Vec<u32>,
    cluster: Vec<u32>,
    rej_vert_offsets: Vec<u32>,
    rej_verts: Vec<u32>,
    rej_ray_offsets: Vec<u32>,
    rej_ray_idx: Vec<u32>,
    rej_ray_val: Vec<f64>,
    rej_d_reg: Vec<f64>,
    rej_d_lin: Vec<f64>,
    rej_norm_sq: Vec<f64>,
    rej_g_cur: Vec<f64>,
    rej_de_cur: Vec<f64>,
    rej_used: Vec<u8>,
    rej_in_subset: Vec<u8>,
    rej_order: Vec<usize>,
    cand_subset: Vec<usize>,
    best_subset: Vec<usize>,
}

impl ButterflyWorkspace {
    pub fn new(model: &FactorizedIsing) -> Self {
        Self {
            disagree: vec![0u8; model.num_vars],
            visit_stamp: vec![0u32; model.num_vars],
            cur_visit_stamp: 0,
            member_stamp: vec![0u32; model.num_vars],
            cur_member_stamp: 0,
            ray_stamp: vec![0u32; model.num_meas],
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
    fn next_visit_stamp(&mut self) {
        self.cur_visit_stamp = self.cur_visit_stamp.wrapping_add(1);
        if self.cur_visit_stamp == 0 {
            self.visit_stamp.fill(0);
            self.cur_visit_stamp = 1;
        }
    }

    #[inline]
    fn next_member_stamp(&mut self) {
        self.cur_member_stamp = self.cur_member_stamp.wrapping_add(1);
        if self.cur_member_stamp == 0 {
            self.member_stamp.fill(0);
            self.cur_member_stamp = 1;
        }
    }

    #[inline]
    fn next_ray_stamp(&mut self) {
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

#[derive(Debug, Clone)]
enum ContState {
    None,
    S1 {
        u: Vec<[f64; 2]>,
        ray_res: Vec<[f64; 2]>,
        dirty: bool,
    },
    S3 {
        q: Vec<[f64; 4]>,
        ray_res: Vec<[f64; 4]>,
        dirty: bool,
    },
}

impl ContState {
    fn swap_cluster(&mut self, other: &mut Self, cluster: &[u32]) {
        match (self, other) {
            (
                ContState::S1 {
                    u: ua,
                    dirty: da,
                    ..
                },
                ContState::S1 {
                    u: ub,
                    dirty: db,
                    ..
                },
            ) => {
                for &v in cluster {
                    let idx = v as usize;
                    std::mem::swap(&mut ua[idx], &mut ub[idx]);
                }
                *da = true;
                *db = true;
            }
            (
                ContState::S3 {
                    q: qa,
                    dirty: da,
                    ..
                },
                ContState::S3 {
                    q: qb,
                    dirty: db,
                    ..
                },
            ) => {
                for &v in cluster {
                    let idx = v as usize;
                    std::mem::swap(&mut qa[idx], &mut qb[idx]);
                }
                *da = true;
                *db = true;
            }
            _ => {}
        }
    }
}

struct FactorizedReplica {
    x: Vec<u8>,
    res: Vec<f64>,
    energy: f64,
    best_x: Vec<u8>,
    best_energy: f64,
    order: Vec<u32>,
    rng: ChaCha8Rng,
    cont: ContState,
    sweep_idx: usize,
    res_dirty: bool,
}

impl FactorizedReplica {
    fn new(
        model: &FactorizedIsing,
        kernel: FactorizedKernel,
        seed: u64,
        init_ray_res: bool,
    ) -> Self {
        let n = model.num_vars;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let order: Vec<u32> = (0..n as u32).collect();
        let (x, cont) = match kernel {
            FactorizedKernel::S1 => {
                let dist = Uniform::new(0.0_f64, 2.0 * std::f64::consts::PI)
                    .expect("valid uniform range");
                let mut u = Vec::with_capacity(n);
                let mut x = Vec::with_capacity(n);
                for _ in 0..n {
                    let ang = dist.sample(&mut rng);
                    let (s, c) = ang.sin_cos();
                    u.push([c, s]);
                    x.push(u8::from(c >= 0.0));
                }
                let ray_res = if init_ray_res {
                    model.compute_ray_residual_s1(&u)
                } else {
                    Vec::new()
                };
                (
                    x,
                    ContState::S1 {
                        u,
                        ray_res,
                        dirty: !init_ray_res,
                    },
                )
            }
            FactorizedKernel::S3 => {
                let mut q = Vec::with_capacity(n);
                let mut x = Vec::with_capacity(n);
                for _ in 0..n {
                    let v = random_unit_4d(&mut rng);
                    x.push(u8::from(v[0] >= 0.0));
                    q.push(v);
                }
                let ray_res = if init_ray_res {
                    model.compute_ray_residual_s3(&q)
                } else {
                    Vec::new()
                };
                (
                    x,
                    ContState::S3 {
                        q,
                        ray_res,
                        dirty: !init_ray_res,
                    },
                )
            }
            FactorizedKernel::Sa => {
                let mut x = Vec::with_capacity(n);
                for _ in 0..n {
                    x.push(u8::from(rng.random::<bool>()));
                }
                (x, ContState::None)
            }
        };
        let res = model.compute_scalar_residual(&x);
        let energy = model.eval_binary_from_residual(&x, &res).total;
        let best_x = x.clone();
        Self {
            x,
            res,
            energy,
            best_x,
            best_energy: energy,
            order,
            rng,
            cont,
            sweep_idx: 0,
            res_dirty: false,
        }
    }

    fn shuffle_order(&mut self) {
        let n = self.order.len();
        for i in (1..n).rev() {
            let j = self.rng.random_range(0..=i);
            self.order.swap(i, j);
        }
    }

    fn step_s1_sweeps(&mut self, model: &FactorizedIsing, num_sweeps: usize, alpha_rad: f64) {
        if let ContState::S1 {
            u,
            ray_res,
            dirty,
        } = &mut self.cont
        {
            if ray_res.len() != model.num_meas {
                ray_res.resize(model.num_meas, [0.0; 2]);
                *dirty = true;
            }
            if *dirty {
                model.refresh_ray_residual_s1(u, ray_res);
                *dirty = false;
            }
            let alpha_eff = alpha_rad / model.field_scale.max(1e-15);
            let n = model.num_vars;
            for step_pos in 0..num_sweeps {
                let len = self.order.len();
                for i in (1..len).rev() {
                    let j = self.rng.random_range(0..=i);
                    self.order.swap(i, j);
                }
                for &idx_u32 in &self.order {
                    let i = idx_u32 as usize;
                    let old_u = u[i];
                    let f = model.local_field_fixed_s1(u, ray_res, i);
                    let f_dot_u = f[0].mul_add(old_u[0], f[1] * old_u[1]);
                    let tau = old_u[0].mul_add(f[1], -old_u[1] * f[0]);
                    let abs_tau = tau.abs();
                    let new_u = if abs_tau <= 1e-15 {
                        if f_dot_u < 0.0 {
                            let fnrm = f[0].hypot(f[1]);
                            if fnrm > 1e-15 {
                                [f[0] / fnrm, f[1] / fnrm]
                            } else {
                                continue;
                            }
                        } else {
                            continue;
                        }
                    } else {
                        let phi = abs_tau.atan2(f_dot_u);
                        let desired = alpha_eff * abs_tau;
                        if desired >= phi - 1e-12 {
                            let fnrm = f[0].hypot(f[1]);
                            if fnrm > 1e-15 {
                                [f[0] / fnrm, f[1] / fnrm]
                            } else {
                                continue;
                            }
                        } else {
                            let dtheta = if tau > 0.0 { desired } else { -desired };
                            let (st, ct) = dtheta.sin_cos();
                            let nu0 = old_u[0].mul_add(ct, -old_u[1] * st);
                            let nu1 = old_u[0].mul_add(st, old_u[1] * ct);
                            let inv = 1.0 / nu0.hypot(nu1).max(1e-15);
                            [nu0 * inv, nu1 * inv]
                        }
                    };
                    let du0 = new_u[0] - old_u[0];
                    let du1 = new_u[1] - old_u[1];
                    u[i] = new_u;
                    let lo = model.col_offsets[i] as usize;
                    let hi = model.col_offsets[i + 1] as usize;
                    for k in lo..hi {
                        let m = model.row_idx[k] as usize;
                        let a = model.values[k];
                        ray_res[m][0] = a.mul_add(du0, ray_res[m][0]);
                        ray_res[m][1] = a.mul_add(du1, ray_res[m][1]);
                    }
                }
                self.sweep_idx += 1;
                if self.sweep_idx % REFRESH_PERIOD == 0 || step_pos + 1 == num_sweeps {
                    for slot in u.iter_mut() {
                        let inv = 1.0 / slot[0].hypot(slot[1]).max(1e-15);
                        slot[0] *= inv;
                        slot[1] *= inv;
                    }
                    model.refresh_ray_residual_s1(u, ray_res);
                }
            }
            for (xi, ui) in self.x.iter_mut().zip(u.iter()).take(n) {
                *xi = u8::from(ui[0] >= 0.0);
            }
            model.refresh_scalar_residual(&self.x, &mut self.res);
            self.energy = model.eval_binary_from_residual(&self.x, &self.res).total;
            if self.energy < self.best_energy {
                self.best_energy = self.energy;
                self.best_x.clone_from(&self.x);
            }
        }
    }

    fn step_s3_sweeps(&mut self, model: &FactorizedIsing, num_sweeps: usize, alpha_rad: f64) {
        if let ContState::S3 {
            q,
            ray_res,
            dirty,
        } = &mut self.cont
        {
            if ray_res.len() != model.num_meas {
                ray_res.resize(model.num_meas, [0.0; 4]);
                *dirty = true;
            }
            if *dirty {
                model.refresh_ray_residual_s3(q, ray_res);
                *dirty = false;
            }
            let alpha_eff = alpha_rad / model.field_scale.max(1e-15);
            let n = model.num_vars;
            for step_pos in 0..num_sweeps {
                let len = self.order.len();
                for i in (1..len).rev() {
                    let j = self.rng.random_range(0..=i);
                    self.order.swap(i, j);
                }
                for &idx_u32 in &self.order {
                    let i = idx_u32 as usize;
                    let old_q = q[i];
                    let f = model.local_field_fixed_s3(q, ray_res, i);
                    let f_dot_q = f[0] * old_q[0]
                        + f[1] * old_q[1]
                        + f[2] * old_q[2]
                        + f[3] * old_q[3];
                    let t0 = f[0] - f_dot_q * old_q[0];
                    let t1 = f[1] - f_dot_q * old_q[1];
                    let t2 = f[2] - f_dot_q * old_q[2];
                    let t3 = f[3] - f_dot_q * old_q[3];
                    let t_nsq = t0 * t0 + t1 * t1 + t2 * t2 + t3 * t3;
                    let new_q = if t_nsq <= 1e-30 {
                        if f_dot_q < 0.0 {
                            let f_norm =
                                (f[0] * f[0] + f[1] * f[1] + f[2] * f[2] + f[3] * f[3]).sqrt();
                            if f_norm > 1e-15 {
                                let inv = 1.0 / f_norm;
                                [f[0] * inv, f[1] * inv, f[2] * inv, f[3] * inv]
                            } else {
                                continue;
                            }
                        } else {
                            continue;
                        }
                    } else {
                        let t_norm = t_nsq.sqrt();
                        let phi = t_norm.atan2(f_dot_q);
                        let desired = alpha_eff * t_norm;
                        if desired >= phi - 1e-12 {
                            let f_norm = (f_dot_q * f_dot_q + t_nsq).sqrt();
                            if f_norm > 1e-15 {
                                let inv = 1.0 / f_norm;
                                [f[0] * inv, f[1] * inv, f[2] * inv, f[3] * inv]
                            } else {
                                continue;
                            }
                        } else {
                            let (st, ct) = desired.sin_cos();
                            let scale = st / t_norm;
                            let n0 = ct.mul_add(old_q[0], scale * t0);
                            let n1 = ct.mul_add(old_q[1], scale * t1);
                            let n2 = ct.mul_add(old_q[2], scale * t2);
                            let n3 = ct.mul_add(old_q[3], scale * t3);
                            let inv = 1.0
                                / (n0 * n0 + n1 * n1 + n2 * n2 + n3 * n3)
                                    .sqrt()
                                    .max(1e-15);
                            [n0 * inv, n1 * inv, n2 * inv, n3 * inv]
                        }
                    };
                    let dq0 = new_q[0] - old_q[0];
                    let dq1 = new_q[1] - old_q[1];
                    let dq2 = new_q[2] - old_q[2];
                    let dq3 = new_q[3] - old_q[3];
                    q[i] = new_q;
                    let lo = model.col_offsets[i] as usize;
                    let hi = model.col_offsets[i + 1] as usize;
                    for k in lo..hi {
                        let m = model.row_idx[k] as usize;
                        let a = model.values[k];
                        let rm = &mut ray_res[m];
                        rm[0] = a.mul_add(dq0, rm[0]);
                        rm[1] = a.mul_add(dq1, rm[1]);
                        rm[2] = a.mul_add(dq2, rm[2]);
                        rm[3] = a.mul_add(dq3, rm[3]);
                    }
                }
                self.sweep_idx += 1;
                if self.sweep_idx % REFRESH_PERIOD == 0 || step_pos + 1 == num_sweeps {
                    for slot in q.iter_mut() {
                        let inv = 1.0
                            / (slot[0] * slot[0]
                                + slot[1] * slot[1]
                                + slot[2] * slot[2]
                                + slot[3] * slot[3])
                            .sqrt()
                            .max(1e-15);
                        slot[0] *= inv;
                        slot[1] *= inv;
                        slot[2] *= inv;
                        slot[3] *= inv;
                    }
                    model.refresh_ray_residual_s3(q, ray_res);
                }
            }
            for (xi, qi) in self.x.iter_mut().zip(q.iter()).take(n) {
                *xi = u8::from(qi[0] >= 0.0);
            }
            model.refresh_scalar_residual(&self.x, &mut self.res);
            self.energy = model.eval_binary_from_residual(&self.x, &self.res).total;
            if self.energy < self.best_energy {
                self.best_energy = self.energy;
                self.best_x.clone_from(&self.x);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_sa_sweeps(
        &mut self,
        model: &FactorizedIsing,
        num_sweeps: usize,
        start_sweep: usize,
        total_sweeps: usize,
        t_init: f64,
        t_final: f64,
        time_frac_range: Option<(f64, f64)>,
    ) {
        let denom = total_sweeps.saturating_sub(1).max(1) as f64;
        let ratio = (t_final / t_init.max(1e-15)).clamp(1e-12, 1.0);
        for local_sw in 0..num_sweeps {
            let sweep_frac = ((start_sweep + local_sw) as f64 / denom).clamp(0.0, 1.0);
            let time_frac = match time_frac_range {
                Some((start_f, end_f)) => {
                    let s = start_f.clamp(0.0, 1.0);
                    let e = end_f.clamp(s, 1.0);
                    if num_sweeps <= 1 {
                        e
                    } else {
                        let alpha = (local_sw as f64) / ((num_sweeps - 1) as f64);
                        (s + alpha * (e - s)).clamp(0.0, 1.0)
                    }
                }
                None => 0.0,
            };
            let frac = sweep_frac.max(time_frac);
            let temp = (t_init * ratio.powf(frac)).max(1e-12);
            let inv_t = 1.0 / temp;
            self.shuffle_order();
            let mut cur_e = self.energy;
            for k in 0..self.order.len() {
                let i = self.order[k] as usize;
                let de = model.single_flip_delta(&self.x, &self.res, i);
                let accept = if de <= 0.0 {
                    true
                } else {
                    let u: f64 = self.rng.random();
                    u < (-de * inv_t).exp()
                };
                if accept {
                    model.apply_single_flip(&mut self.x, &mut self.res, i);
                    cur_e += de;
                }
            }
            self.sweep_idx += 1;
            if self.sweep_idx % REFRESH_PERIOD == 0 || local_sw + 1 == num_sweeps {
                model.refresh_scalar_residual(&self.x, &mut self.res);
                cur_e = model.eval_binary_from_residual(&self.x, &self.res).total;
            }
            self.energy = cur_e;
            if cur_e < self.best_energy {
                self.best_energy = cur_e;
                self.best_x.clone_from(&self.x);
            }
        }
    }
}

fn random_unit_4d(rng: &mut ChaCha8Rng) -> [f64; 4] {
    loop {
        let x0: f64 = StandardNormal.sample(rng);
        let x1: f64 = StandardNormal.sample(rng);
        let x2: f64 = StandardNormal.sample(rng);
        let x3: f64 = StandardNormal.sample(rng);
        let n2 = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        if n2 > 1e-24 && n2.is_finite() {
            let inv = 1.0 / n2.sqrt();
            return [x0 * inv, x1 * inv, x2 * inv, x3 * inv];
        }
    }
}

fn derive_factorized_batch_seed(run_seed: u64, batch_idx: usize) -> u64 {
    run_seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((batch_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        ^ 0x517C_C1B7_2722_0A95
}

pub struct FactorizedBatchS1F32 {
    u: Vec<[F32x8; 2]>,
    ray_res: Vec<[F32x8; 2]>,
    ray_res_f64: Vec<[[f64; 8]; 2]>,
    order: Vec<u32>,
    rng: ChaCha8Rng,
    sweep_idx: usize,
    active_lanes: usize,
}

impl FactorizedBatchS1F32 {
    pub fn new(num_vars: usize, num_meas: usize, active_lanes: usize, batch_seed: u64) -> Self {
        assert!((1..=8).contains(&active_lanes));
        Self {
            u: vec![[F32x8::splat(1.0), F32x8::splat(0.0)]; num_vars],
            ray_res: vec![[F32x8::splat(0.0); 2]; num_meas],
            ray_res_f64: vec![[[0.0_f64; 8]; 2]; num_meas],
            order: (0..num_vars as u32).collect(),
            rng: ChaCha8Rng::seed_from_u64(batch_seed),
            sweep_idx: 0,
            active_lanes,
        }
    }

    pub fn pack_from_slices(&mut self, model: &FactorizedIsing, u_lanes: &[&[[f64; 2]]]) {
        let count = u_lanes.len().min(self.active_lanes);
        assert!(count > 0);
        let n = model.num_vars;
        assert_eq!(self.u.len(), n);
        for slice in u_lanes.iter().take(count) {
            assert_eq!(slice.len(), n);
        }
        for (i, slot) in self.u.iter_mut().enumerate() {
            let mut a0 = [1.0_f32; 8];
            let mut a1 = [0.0_f32; 8];
            for l in 0..count {
                a0[l] = u_lanes[l][i][0] as f32;
                a1[l] = u_lanes[l][i][1] as f32;
            }
            slot[0] = F32x8::load(&a0);
            slot[1] = F32x8::load(&a1);
        }
        self.refresh_ray_residual_f64(model);
    }

    pub fn unpack_into_slices(&self, u_lanes: &mut [&mut [[f64; 2]]]) {
        let count = u_lanes.len().min(self.active_lanes);
        let n = self.u.len();
        for slice in u_lanes.iter().take(count) {
            assert_eq!(slice.len(), n);
        }
        for (i, node) in self.u.iter().enumerate() {
            let mut a0 = [0.0_f32; 8];
            let mut a1 = [0.0_f32; 8];
            node[0].store(&mut a0);
            node[1].store(&mut a1);
            for l in 0..count {
                u_lanes[l][i] = [f64::from(a0[l]), f64::from(a1[l])];
            }
        }
    }

    pub fn refresh_ray_residual_f64(&mut self, model: &FactorizedIsing) {
        assert_eq!(self.u.len(), model.num_vars);
        assert_eq!(self.ray_res.len(), model.num_meas);
        for slot in &mut self.ray_res_f64 {
            *slot = [[0.0_f64; 8]; 2];
        }
        for (i, node) in self.u.iter_mut().enumerate() {
            let mut a0 = [0.0_f32; 8];
            let mut a1 = [0.0_f32; 8];
            node[0].store(&mut a0);
            node[1].store(&mut a1);
            let mut u0_64 = [0.0_f64; 8];
            let mut u1_64 = [0.0_f64; 8];
            for l in 0..8 {
                let x0 = f64::from(a0[l]);
                let x1 = f64::from(a1[l]);
                let nrm = x0.hypot(x1);
                if nrm > 1e-15 {
                    let inv = 1.0 / nrm;
                    u0_64[l] = x0 * inv;
                    u1_64[l] = x1 * inv;
                    a0[l] = u0_64[l] as f32;
                    a1[l] = u1_64[l] as f32;
                } else {
                    u0_64[l] = 1.0;
                    u1_64[l] = 0.0;
                    a0[l] = 1.0;
                    a1[l] = 0.0;
                }
            }
            node[0] = F32x8::load(&a0);
            node[1] = F32x8::load(&a1);
            let lo = model.col_offsets[i] as usize;
            let hi = model.col_offsets[i + 1] as usize;
            for k in lo..hi {
                let m = model.row_idx[k] as usize;
                let a = model.values[k];
                let rm = &mut self.ray_res_f64[m];
                for l in 0..8 {
                    rm[0][l] = a.mul_add(u0_64[l], rm[0][l]);
                    rm[1][l] = a.mul_add(u1_64[l], rm[1][l]);
                }
            }
        }
        for (dst, src) in self.ray_res.iter_mut().zip(self.ray_res_f64.iter()) {
            let mut b0 = [0.0_f32; 8];
            let mut b1 = [0.0_f32; 8];
            for l in 0..8 {
                b0[l] = src[0][l] as f32;
                b1[l] = src[1][l] as f32;
            }
            dst[0] = F32x8::load(&b0);
            dst[1] = F32x8::load(&b1);
        }
    }

    pub fn local_field_lanes(&self, model: &FactorizedIsing, i: usize) -> [[f32; 2]; 8] {
        let zero = F32x8::splat(0.0);
        let coeff_v = F32x8::splat((-0.25 * model.mu * model.mu) as f32);
        let old_u = self.u[i];
        let lo = model.col_offsets[i] as usize;
        let hi = model.col_offsets[i + 1] as usize;
        let mut dot0 = zero;
        let mut dot1 = zero;
        for k in lo..hi {
            let m = model.row_idx[k] as usize;
            let a = F32x8::splat(model.values_f32[k]);
            let rm = self.ray_res[m];
            dot0 = dot0.fma(a, rm[0]);
            dot1 = dot1.fma(a, rm[1]);
        }
        let di = F32x8::splat(model.col_norm_sq_f32[i]);
        let h_i = F32x8::splat(model.ising_field_f32[i]);
        let mut f0 = h_i.fma(coeff_v, dot0.fms(di, old_u[0]));
        let mut f1 = coeff_v.mul(dot1);
        let rlo = model.reg_offsets[i] as usize;
        let rhi = model.reg_offsets[i + 1] as usize;
        for e in rlo..rhi {
            let j = model.reg_nbr[e] as usize;
            let wh = F32x8::splat(model.reg_w_half_f32[e]);
            let uj = self.u[j];
            f0 = f0.fma(wh, uj[0]);
            f1 = f1.fma(wh, uj[1]);
        }
        let mut out0 = [0.0_f32; 8];
        let mut out1 = [0.0_f32; 8];
        f0.store(&mut out0);
        f1.store(&mut out1);
        let mut res = [[0.0_f32; 2]; 8];
        for l in 0..8 {
            res[l] = [out0[l], out1[l]];
        }
        res
    }

    pub fn step_sweeps(&mut self, model: &FactorizedIsing, num_sweeps: usize, alpha_rad: f64) {
        assert_eq!(self.u.len(), model.num_vars);
        assert_eq!(self.ray_res.len(), model.num_meas);
        if num_sweeps == 0 {
            return;
        }
        let coeff_v = F32x8::splat((-0.25 * model.mu * model.mu) as f32);
        let alpha_eff = (alpha_rad / model.field_scale.max(1e-15)) as f32;
        let alpha_eff_v = F32x8::splat(alpha_eff);
        let inv_alpha_eff_v = F32x8::splat(if alpha_eff > 1e-30 {
            1.0_f32 / alpha_eff
        } else {
            f32::INFINITY
        });
        let one_v = F32x8::splat(1.0);
        let zero_v = F32x8::splat(0.0);
        let eps_sq_v = F32x8::splat(1e-12);

        for local_sw in 0..num_sweeps {
            let len = self.order.len();
            for i in (1..len).rev() {
                let j = self.rng.random_range(0..=i);
                self.order.swap(i, j);
            }

            for &idx_u32 in &self.order {
                let i = idx_u32 as usize;
                let old_u = self.u[i];
                let lo = model.col_offsets[i] as usize;
                let hi = model.col_offsets[i + 1] as usize;
                let mut dot0 = zero_v;
                let mut dot1 = zero_v;
                for k in lo..hi {
                    let m = model.row_idx[k] as usize;
                    let a = F32x8::splat(model.values_f32[k]);
                    let rm = self.ray_res[m];
                    dot0 = dot0.fma(a, rm[0]);
                    dot1 = dot1.fma(a, rm[1]);
                }
                let di = F32x8::splat(model.col_norm_sq_f32[i]);
                let h_i = F32x8::splat(model.ising_field_f32[i]);
                let mut f0 = h_i.fma(coeff_v, dot0.fms(di, old_u[0]));
                let mut f1 = coeff_v.mul(dot1);
                let rlo = model.reg_offsets[i] as usize;
                let rhi = model.reg_offsets[i + 1] as usize;
                for e in rlo..rhi {
                    let j = model.reg_nbr[e] as usize;
                    let wh = F32x8::splat(model.reg_w_half_f32[e]);
                    let uj = self.u[j];
                    f0 = f0.fma(wh, uj[0]);
                    f1 = f1.fma(wh, uj[1]);
                }

                let f_dot_u = f0.mul(old_u[0]).fma(f1, old_u[1]);
                let t0 = f0.fms(f_dot_u, old_u[0]);
                let t1 = f1.fms(f_dot_u, old_u[1]);
                let t_nsq = t0.mul(t0).fma(t1, t1);
                let p0 = old_u[0].fma(alpha_eff_v, t0);
                let p1 = old_u[1].fma(alpha_eff_v, t1);
                let anti0 = F32x8::select_gt(
                    zero_v,
                    f_dot_u,
                    F32x8::select_gt(eps_sq_v, t_nsq, f0, p0),
                    p0,
                );
                let anti1 = F32x8::select_gt(
                    zero_v,
                    f_dot_u,
                    F32x8::select_gt(eps_sq_v, t_nsq, f1, p1),
                    p1,
                );
                let w0 = F32x8::select_gt(f_dot_u, inv_alpha_eff_v, f0, anti0);
                let w1 = F32x8::select_gt(f_dot_u, inv_alpha_eff_v, f1, anti1);
                let nsq = w0.mul(w0).fma(w1, w1);
                let safe_nsq = F32x8::select_gt(nsq, eps_sq_v, nsq, one_v);
                let inv = safe_nsq.rsqrt_nr1();
                let nu0 = F32x8::select_gt(nsq, eps_sq_v, w0.mul(inv), old_u[0]);
                let nu1 = F32x8::select_gt(nsq, eps_sq_v, w1.mul(inv), old_u[1]);
                let du0 = nu0.sub(old_u[0]);
                let du1 = nu1.sub(old_u[1]);
                self.u[i] = [nu0, nu1];
                for k in lo..hi {
                    let m = model.row_idx[k] as usize;
                    let a = F32x8::splat(model.values_f32[k]);
                    let rm = &mut self.ray_res[m];
                    rm[0] = rm[0].fma(a, du0);
                    rm[1] = rm[1].fma(a, du1);
                }
            }

            self.sweep_idx += 1;
            if self.sweep_idx % F32_REFRESH_PERIOD == 0 || local_sw + 1 == num_sweeps {
                self.refresh_ray_residual_f64(model);
            }
        }
    }
}

pub struct FactorizedBatchS3F32 {
    q: Vec<[F32x8; 4]>,
    ray_res: Vec<[F32x8; 4]>,
    ray_res_f64: Vec<[[f64; 8]; 4]>,
    order: Vec<u32>,
    rng: ChaCha8Rng,
    sweep_idx: usize,
    active_lanes: usize,
}

impl FactorizedBatchS3F32 {
    pub fn new(num_vars: usize, num_meas: usize, active_lanes: usize, batch_seed: u64) -> Self {
        assert!((1..=8).contains(&active_lanes));
        let zero = F32x8::splat(0.0);
        Self {
            q: vec![[F32x8::splat(1.0), zero, zero, zero]; num_vars],
            ray_res: vec![[zero; 4]; num_meas],
            ray_res_f64: vec![[[0.0_f64; 8]; 4]; num_meas],
            order: (0..num_vars as u32).collect(),
            rng: ChaCha8Rng::seed_from_u64(batch_seed),
            sweep_idx: 0,
            active_lanes,
        }
    }

    pub fn pack_from_slices(&mut self, model: &FactorizedIsing, q_lanes: &[&[[f64; 4]]]) {
        let count = q_lanes.len().min(self.active_lanes);
        assert!(count > 0);
        let n = model.num_vars;
        assert_eq!(self.q.len(), n);
        for slice in q_lanes.iter().take(count) {
            assert_eq!(slice.len(), n);
        }
        for (i, slot) in self.q.iter_mut().enumerate() {
            let mut a0 = [1.0_f32; 8];
            let mut a1 = [0.0_f32; 8];
            let mut a2 = [0.0_f32; 8];
            let mut a3 = [0.0_f32; 8];
            for l in 0..count {
                a0[l] = q_lanes[l][i][0] as f32;
                a1[l] = q_lanes[l][i][1] as f32;
                a2[l] = q_lanes[l][i][2] as f32;
                a3[l] = q_lanes[l][i][3] as f32;
            }
            slot[0] = F32x8::load(&a0);
            slot[1] = F32x8::load(&a1);
            slot[2] = F32x8::load(&a2);
            slot[3] = F32x8::load(&a3);
        }
        self.refresh_ray_residual_f64(model);
    }

    pub fn unpack_into_slices(&self, q_lanes: &mut [&mut [[f64; 4]]]) {
        let count = q_lanes.len().min(self.active_lanes);
        let n = self.q.len();
        for slice in q_lanes.iter().take(count) {
            assert_eq!(slice.len(), n);
        }
        for (i, node) in self.q.iter().enumerate() {
            let mut a0 = [0.0_f32; 8];
            let mut a1 = [0.0_f32; 8];
            let mut a2 = [0.0_f32; 8];
            let mut a3 = [0.0_f32; 8];
            node[0].store(&mut a0);
            node[1].store(&mut a1);
            node[2].store(&mut a2);
            node[3].store(&mut a3);
            for l in 0..count {
                q_lanes[l][i] = [
                    f64::from(a0[l]),
                    f64::from(a1[l]),
                    f64::from(a2[l]),
                    f64::from(a3[l]),
                ];
            }
        }
    }

    pub fn refresh_ray_residual_f64(&mut self, model: &FactorizedIsing) {
        assert_eq!(self.q.len(), model.num_vars);
        assert_eq!(self.ray_res.len(), model.num_meas);
        for slot in &mut self.ray_res_f64 {
            *slot = [[0.0_f64; 8]; 4];
        }
        for (i, node) in self.q.iter_mut().enumerate() {
            let mut a = [[0.0_f32; 8]; 4];
            for c in 0..4 {
                node[c].store(&mut a[c]);
            }
            let mut q64 = [[0.0_f64; 8]; 4];
            for l in 0..8 {
                let x0 = f64::from(a[0][l]);
                let x1 = f64::from(a[1][l]);
                let x2 = f64::from(a[2][l]);
                let x3 = f64::from(a[3][l]);
                let nrm = (x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3).sqrt();
                if nrm > 1e-15 {
                    let inv = 1.0 / nrm;
                    q64[0][l] = x0 * inv;
                    q64[1][l] = x1 * inv;
                    q64[2][l] = x2 * inv;
                    q64[3][l] = x3 * inv;
                    a[0][l] = q64[0][l] as f32;
                    a[1][l] = q64[1][l] as f32;
                    a[2][l] = q64[2][l] as f32;
                    a[3][l] = q64[3][l] as f32;
                } else {
                    q64[0][l] = 1.0;
                    q64[1][l] = 0.0;
                    q64[2][l] = 0.0;
                    q64[3][l] = 0.0;
                    a[0][l] = 1.0;
                    a[1][l] = 0.0;
                    a[2][l] = 0.0;
                    a[3][l] = 0.0;
                }
            }
            for c in 0..4 {
                node[c] = F32x8::load(&a[c]);
            }
            let lo = model.col_offsets[i] as usize;
            let hi = model.col_offsets[i + 1] as usize;
            for k in lo..hi {
                let m = model.row_idx[k] as usize;
                let av = model.values[k];
                let rm = &mut self.ray_res_f64[m];
                for c in 0..4 {
                    for l in 0..8 {
                        rm[c][l] = av.mul_add(q64[c][l], rm[c][l]);
                    }
                }
            }
        }
        for (dst, src) in self.ray_res.iter_mut().zip(self.ray_res_f64.iter()) {
            for (dst_c, src_c) in dst.iter_mut().zip(src.iter()) {
                let b: [f32; 8] = std::array::from_fn(|l| src_c[l] as f32);
                *dst_c = F32x8::load(&b);
            }
        }
    }

    pub fn local_field_lanes(&self, model: &FactorizedIsing, i: usize) -> [[f32; 4]; 8] {
        let zero = F32x8::splat(0.0);
        let coeff_v = F32x8::splat((-0.25 * model.mu * model.mu) as f32);
        let old_q = self.q[i];
        let lo = model.col_offsets[i] as usize;
        let hi = model.col_offsets[i + 1] as usize;
        let mut d0 = zero;
        let mut d1 = zero;
        let mut d2 = zero;
        let mut d3 = zero;
        for k in lo..hi {
            let m = model.row_idx[k] as usize;
            let a = F32x8::splat(model.values_f32[k]);
            let rm = self.ray_res[m];
            d0 = d0.fma(a, rm[0]);
            d1 = d1.fma(a, rm[1]);
            d2 = d2.fma(a, rm[2]);
            d3 = d3.fma(a, rm[3]);
        }
        let di = F32x8::splat(model.col_norm_sq_f32[i]);
        let h_i = F32x8::splat(model.ising_field_f32[i]);
        let mut f0 = h_i.fma(coeff_v, d0.fms(di, old_q[0]));
        let mut f1 = coeff_v.mul(d1);
        let mut f2 = coeff_v.mul(d2);
        let mut f3 = coeff_v.mul(d3);
        let rlo = model.reg_offsets[i] as usize;
        let rhi = model.reg_offsets[i + 1] as usize;
        for e in rlo..rhi {
            let j = model.reg_nbr[e] as usize;
            let wh = F32x8::splat(model.reg_w_half_f32[e]);
            let qj = self.q[j];
            f0 = f0.fma(wh, qj[0]);
            f1 = f1.fma(wh, qj[1]);
            f2 = f2.fma(wh, qj[2]);
            f3 = f3.fma(wh, qj[3]);
        }
        let mut o0 = [0.0_f32; 8];
        let mut o1 = [0.0_f32; 8];
        let mut o2 = [0.0_f32; 8];
        let mut o3 = [0.0_f32; 8];
        f0.store(&mut o0);
        f1.store(&mut o1);
        f2.store(&mut o2);
        f3.store(&mut o3);
        let mut res = [[0.0_f32; 4]; 8];
        for l in 0..8 {
            res[l] = [o0[l], o1[l], o2[l], o3[l]];
        }
        res
    }

    pub fn step_sweeps(&mut self, model: &FactorizedIsing, num_sweeps: usize, alpha_rad: f64) {
        assert_eq!(self.q.len(), model.num_vars);
        assert_eq!(self.ray_res.len(), model.num_meas);
        if num_sweeps == 0 {
            return;
        }
        let coeff_v = F32x8::splat((-0.25 * model.mu * model.mu) as f32);
        let alpha_eff = (alpha_rad / model.field_scale.max(1e-15)) as f32;
        let alpha_eff_v = F32x8::splat(alpha_eff);
        let inv_alpha_eff_v = F32x8::splat(if alpha_eff > 1e-30 {
            1.0_f32 / alpha_eff
        } else {
            f32::INFINITY
        });
        let one_v = F32x8::splat(1.0);
        let zero_v = F32x8::splat(0.0);
        let eps_sq_v = F32x8::splat(1e-12);

        for local_sw in 0..num_sweeps {
            let len = self.order.len();
            for i in (1..len).rev() {
                let j = self.rng.random_range(0..=i);
                self.order.swap(i, j);
            }

            for &idx_u32 in &self.order {
                let i = idx_u32 as usize;
                let old_q = self.q[i];
                let lo = model.col_offsets[i] as usize;
                let hi = model.col_offsets[i + 1] as usize;
                let mut d0 = zero_v;
                let mut d1 = zero_v;
                let mut d2 = zero_v;
                let mut d3 = zero_v;
                for k in lo..hi {
                    let m = model.row_idx[k] as usize;
                    let a = F32x8::splat(model.values_f32[k]);
                    let rm = self.ray_res[m];
                    d0 = d0.fma(a, rm[0]);
                    d1 = d1.fma(a, rm[1]);
                    d2 = d2.fma(a, rm[2]);
                    d3 = d3.fma(a, rm[3]);
                }
                let di = F32x8::splat(model.col_norm_sq_f32[i]);
                let h_i = F32x8::splat(model.ising_field_f32[i]);
                let mut f0 = h_i.fma(coeff_v, d0.fms(di, old_q[0]));
                let mut f1 = coeff_v.mul(d1);
                let mut f2 = coeff_v.mul(d2);
                let mut f3 = coeff_v.mul(d3);
                let rlo = model.reg_offsets[i] as usize;
                let rhi = model.reg_offsets[i + 1] as usize;
                for e in rlo..rhi {
                    let j = model.reg_nbr[e] as usize;
                    let wh = F32x8::splat(model.reg_w_half_f32[e]);
                    let qj = self.q[j];
                    f0 = f0.fma(wh, qj[0]);
                    f1 = f1.fma(wh, qj[1]);
                    f2 = f2.fma(wh, qj[2]);
                    f3 = f3.fma(wh, qj[3]);
                }

                let f_dot_q = f0
                    .mul(old_q[0])
                    .fma(f1, old_q[1])
                    .fma(f2, old_q[2])
                    .fma(f3, old_q[3]);
                let t0 = f0.fms(f_dot_q, old_q[0]);
                let t1 = f1.fms(f_dot_q, old_q[1]);
                let t2 = f2.fms(f_dot_q, old_q[2]);
                let t3 = f3.fms(f_dot_q, old_q[3]);
                let t_nsq = t0.mul(t0).fma(t1, t1).fma(t2, t2).fma(t3, t3);

                let p0 = old_q[0].fma(alpha_eff_v, t0);
                let p1 = old_q[1].fma(alpha_eff_v, t1);
                let p2 = old_q[2].fma(alpha_eff_v, t2);
                let p3 = old_q[3].fma(alpha_eff_v, t3);

                let a0 = F32x8::select_gt(
                    zero_v,
                    f_dot_q,
                    F32x8::select_gt(eps_sq_v, t_nsq, f0, p0),
                    p0,
                );
                let a1 = F32x8::select_gt(
                    zero_v,
                    f_dot_q,
                    F32x8::select_gt(eps_sq_v, t_nsq, f1, p1),
                    p1,
                );
                let a2 = F32x8::select_gt(
                    zero_v,
                    f_dot_q,
                    F32x8::select_gt(eps_sq_v, t_nsq, f2, p2),
                    p2,
                );
                let a3 = F32x8::select_gt(
                    zero_v,
                    f_dot_q,
                    F32x8::select_gt(eps_sq_v, t_nsq, f3, p3),
                    p3,
                );

                let w0 = F32x8::select_gt(f_dot_q, inv_alpha_eff_v, f0, a0);
                let w1 = F32x8::select_gt(f_dot_q, inv_alpha_eff_v, f1, a1);
                let w2 = F32x8::select_gt(f_dot_q, inv_alpha_eff_v, f2, a2);
                let w3 = F32x8::select_gt(f_dot_q, inv_alpha_eff_v, f3, a3);

                let nsq = w0.mul(w0).fma(w1, w1).fma(w2, w2).fma(w3, w3);
                let safe_nsq = F32x8::select_gt(nsq, eps_sq_v, nsq, one_v);
                let inv = safe_nsq.rsqrt_nr1();
                let nq0 = F32x8::select_gt(nsq, eps_sq_v, w0.mul(inv), old_q[0]);
                let nq1 = F32x8::select_gt(nsq, eps_sq_v, w1.mul(inv), old_q[1]);
                let nq2 = F32x8::select_gt(nsq, eps_sq_v, w2.mul(inv), old_q[2]);
                let nq3 = F32x8::select_gt(nsq, eps_sq_v, w3.mul(inv), old_q[3]);

                let dq0 = nq0.sub(old_q[0]);
                let dq1 = nq1.sub(old_q[1]);
                let dq2 = nq2.sub(old_q[2]);
                let dq3 = nq3.sub(old_q[3]);
                self.q[i] = [nq0, nq1, nq2, nq3];
                for k in lo..hi {
                    let m = model.row_idx[k] as usize;
                    let a = F32x8::splat(model.values_f32[k]);
                    let rm = &mut self.ray_res[m];
                    rm[0] = rm[0].fma(a, dq0);
                    rm[1] = rm[1].fma(a, dq1);
                    rm[2] = rm[2].fma(a, dq2);
                    rm[3] = rm[3].fma(a, dq3);
                }
            }

            self.sweep_idx += 1;
            if self.sweep_idx % F32_REFRESH_PERIOD == 0 || local_sw + 1 == num_sweeps {
                self.refresh_ray_residual_f64(model);
            }
        }
    }
}

fn pack_s1_batch_from_replicas(
    model: &FactorizedIsing,
    batch: &mut FactorizedBatchS1F32,
    rep_chunk: &mut [FactorizedReplica],
) {
    let mut slices: Vec<&[[f64; 2]]> = Vec::with_capacity(rep_chunk.len());
    for rep in rep_chunk.iter() {
        if let ContState::S1 { u, .. } = &rep.cont {
            slices.push(u.as_slice());
        }
    }
    batch.pack_from_slices(model, &slices);
    for rep in rep_chunk.iter_mut() {
        if let ContState::S1 { dirty, .. } = &mut rep.cont {
            *dirty = false;
        }
    }
}

fn unpack_s1_batch_into_replicas(
    model: &FactorizedIsing,
    batch: &FactorizedBatchS1F32,
    rep_chunk: &mut [FactorizedReplica],
) {
    let n = model.num_vars;
    {
        let mut dst: Vec<&mut [[f64; 2]]> = Vec::with_capacity(rep_chunk.len());
        for rep in rep_chunk.iter_mut() {
            if let ContState::S1 { u, .. } = &mut rep.cont {
                dst.push(u.as_mut_slice());
            }
        }
        batch.unpack_into_slices(&mut dst);
    }
    for rep in rep_chunk.iter_mut() {
        if let ContState::S1 { u, .. } = &rep.cont {
            for (xi, ui) in rep.x.iter_mut().zip(u.iter()).take(n) {
                *xi = u8::from(ui[0] >= 0.0);
            }
        }
        model.refresh_scalar_residual(&rep.x, &mut rep.res);
        rep.energy = model.eval_binary_from_residual(&rep.x, &rep.res).total;
        if rep.energy < rep.best_energy {
            rep.best_energy = rep.energy;
            rep.best_x.clone_from(&rep.x);
        }
    }
}

fn pack_s3_batch_from_replicas(
    model: &FactorizedIsing,
    batch: &mut FactorizedBatchS3F32,
    rep_chunk: &mut [FactorizedReplica],
) {
    let mut slices: Vec<&[[f64; 4]]> = Vec::with_capacity(rep_chunk.len());
    for rep in rep_chunk.iter() {
        if let ContState::S3 { q, .. } = &rep.cont {
            slices.push(q.as_slice());
        }
    }
    batch.pack_from_slices(model, &slices);
    for rep in rep_chunk.iter_mut() {
        if let ContState::S3 { dirty, .. } = &mut rep.cont {
            *dirty = false;
        }
    }
}

fn unpack_s3_batch_into_replicas(
    model: &FactorizedIsing,
    batch: &FactorizedBatchS3F32,
    rep_chunk: &mut [FactorizedReplica],
) {
    let n = model.num_vars;
    {
        let mut dst: Vec<&mut [[f64; 4]]> = Vec::with_capacity(rep_chunk.len());
        for rep in rep_chunk.iter_mut() {
            if let ContState::S3 { q, .. } = &mut rep.cont {
                dst.push(q.as_mut_slice());
            }
        }
        batch.unpack_into_slices(&mut dst);
    }
    for rep in rep_chunk.iter_mut() {
        if let ContState::S3 { q, .. } = &rep.cont {
            for (xi, qi) in rep.x.iter_mut().zip(q.iter()).take(n) {
                *xi = u8::from(qi[0] >= 0.0);
            }
        }
        model.refresh_scalar_residual(&rep.x, &mut rep.res);
        rep.energy = model.eval_binary_from_residual(&rep.x, &rep.res).total;
        if rep.energy < rep.best_energy {
            rep.best_energy = rep.energy;
            rep.best_x.clone_from(&rep.x);
        }
    }
}

fn pair_recombine_factorized(
    model: &FactorizedIsing,
    ws: &mut ButterflyWorkspace,
    rep_a: &mut FactorizedReplica,
    rep_b: &mut FactorizedReplica,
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

    let (t, u) = if rep_a.energy <= rep_b.energy {
        (rep_a, rep_b)
    } else {
        (rep_b, rep_a)
    };
    let best_before = t.energy;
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
        ws.next_member_stamp();
        let m_stamp = ws.cur_member_stamp;
        ws.visit_stamp[start] = v_stamp;
        ws.member_stamp[start] = m_stamp;
        ws.cluster.clear();
        ws.cluster.push(start as u32);
        let mut head = 0usize;
        while head < ws.cluster.len() {
            let i = ws.cluster[head] as usize;
            head += 1;
            let rlo = model.reg_offsets[i] as usize;
            let rhi = model.reg_offsets[i + 1] as usize;
            for e in rlo..rhi {
                let j = model.reg_nbr[e] as usize;
                if ws.disagree[j] != 0 && ws.visit_stamp[j] != v_stamp {
                    ws.visit_stamp[j] = v_stamp;
                    ws.member_stamp[j] = m_stamp;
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

            for c_idx in 0..cluster_len {
                let i = ws.cluster[c_idx] as usize;
                let xi = t.x[i] != 0;
                let dx = if xi { -1.0 } else { 1.0 };
                d_lin += model.linear[i] * dx;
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
                    if ws.member_stamp[j] == m_stamp {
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
            t.cont.swap_cluster(&mut u.cont, &ws.cluster);
            t.energy += de_t;
            u.energy += d_data_u - d_reg_t - d_lin_t;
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

    if exchanged_clusters > 0 {
        t.res_dirty = true;
        u.res_dirty = true;
        if t.energy < t.best_energy {
            t.best_energy = t.energy;
            t.best_x.clone_from(&t.x);
        }
        if u.energy < u.best_energy {
            u.best_energy = u.energy;
            u.best_x.clone_from(&u.x);
        }
    }

    let total_energy_gain = (best_before - t.energy.min(u.energy)).max(0.0);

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
    t: &mut FactorizedReplica,
    u: &mut FactorizedReplica,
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
        t.cont.swap_cluster(&mut u.cont, verts);
    }

    t.energy += exact_de_t;
    u.energy += d_data_u - d_reg_s - d_lin_s;
    Some(res_changed)
}

#[allow(clippy::too_many_arguments)]
fn run_greedy_cluster_seed(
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
                    cand_norm_sq += new_r * new_r - old_r * old_r;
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

    for &k in &ws.cand_subset {
        ws.rej_in_subset[k] = 0;
    }
}

fn recombine_rejected_clusters(
    ws: &mut ButterflyWorkspace,
    t: &mut FactorizedReplica,
    u: &mut FactorizedReplica,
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

#[allow(clippy::too_many_arguments)]
pub fn butterfly2_recombine_binary_pair(
    model: &FactorizedIsing,
    ws: &mut ButterflyWorkspace,
    x_a: &mut [u8],
    res_a: &mut [f64],
    e_a: &mut f64,
    x_b: &mut [u8],
    res_b: &mut [f64],
    e_b: &mut f64,
) -> FactorizedRgcxStats {
    assert_eq!(x_a.len(), model.num_vars);
    assert_eq!(x_b.len(), model.num_vars);
    assert_eq!(res_a.len(), model.num_meas);
    assert_eq!(res_b.len(), model.num_meas);
    let mut ra = FactorizedReplica {
        x: x_a.to_vec(),
        res: res_a.to_vec(),
        energy: *e_a,
        best_x: x_a.to_vec(),
        best_energy: *e_a,
        order: Vec::new(),
        rng: ChaCha8Rng::seed_from_u64(0),
        cont: ContState::None,
        sweep_idx: 0,
        res_dirty: false,
    };
    let mut rb = FactorizedReplica {
        x: x_b.to_vec(),
        res: res_b.to_vec(),
        energy: *e_b,
        best_x: x_b.to_vec(),
        best_energy: *e_b,
        order: Vec::new(),
        rng: ChaCha8Rng::seed_from_u64(0),
        cont: ContState::None,
        sweep_idx: 0,
        res_dirty: false,
    };
    let stats = pair_recombine_factorized(model, ws, &mut ra, &mut rb);
    x_a.copy_from_slice(&ra.x);
    res_a.copy_from_slice(&ra.res);
    *e_a = ra.energy;
    x_b.copy_from_slice(&rb.x);
    res_b.copy_from_slice(&rb.res);
    *e_b = rb.energy;
    stats
}

fn run_rgcx_pass(
    model: &FactorizedIsing,
    replicas: &mut Vec<FactorizedReplica>,
    ws_pool: &ScratchPool<ButterflyWorkspace>,
    schedule: PairSchedule,
    parallel: bool,
) -> FactorizedRgcxStats {
    let r = replicas.len();
    if r < 2 {
        return FactorizedRgcxStats::default();
    }
    let stats = match schedule {
        PairSchedule::Butterfly2 => {
            let rounds_down = build_butterfly_rounds(r, true);
            let order_down = sorted_order_by_energy(replicas);
            let mut stats =
                run_disjoint_rounds(model, replicas, ws_pool, &order_down, &rounds_down, parallel);
            let rounds_up = build_butterfly_rounds(r, false);
            let order_up = sorted_order_by_energy(replicas);
            let stats2 =
                run_disjoint_rounds(model, replicas, ws_pool, &order_up, &rounds_up, parallel);
            stats.merge(stats2);
            stats
        }
        PairSchedule::All => {
            let order = sorted_order_by_energy(replicas);
            let mut rounds = Vec::new();
            let max_diag = 2 * r - 3;
            for diag in 1..=max_diag {
                let p_min = diag.saturating_sub(r - 1);
                let p_max = ((diag - 1) / 2).min(r - 2);
                if p_min > p_max {
                    continue;
                }
                let mut round = Vec::with_capacity(p_max - p_min + 1);
                for p in p_min..=p_max {
                    round.push((p, diag - p));
                }
                rounds.push(round);
            }
            run_disjoint_rounds(model, replicas, ws_pool, &order, &rounds, parallel)
        }
    };
    if stats.exchanged_clusters > 0 {
        let refresh_replica = |rep: &mut FactorizedReplica| {
            if rep.res_dirty {
                model.refresh_scalar_residual(&rep.x, &mut rep.res);
                rep.energy = model.eval_binary_from_residual(&rep.x, &rep.res).total;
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

fn sorted_order_by_energy(replicas: &[FactorizedReplica]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..replicas.len()).collect();
    order.sort_unstable_by(|&a, &b| {
        replicas[a]
            .energy
            .total_cmp(&replicas[b].energy)
            .then_with(|| a.cmp(&b))
    });
    order
}

fn run_disjoint_rounds(
    model: &FactorizedIsing,
    replicas: &mut Vec<FactorizedReplica>,
    ws_pool: &ScratchPool<ButterflyWorkspace>,
    order: &[usize],
    rounds: &[Vec<(usize, usize)>],
    parallel: bool,
) -> FactorizedRgcxStats {
    let mut stats = FactorizedRgcxStats::default();
    let mut slots: Vec<Option<FactorizedReplica>> = replicas.drain(..).map(Some).collect();
    let mut active_pairs: Vec<(
        usize,
        usize,
        FactorizedReplica,
        FactorizedReplica,
        FactorizedRgcxStats,
    )> = Vec::with_capacity(slots.len() / 2);

    for round in rounds {
        if round.is_empty() {
            continue;
        }
        if !parallel || round.len() == 1 {
            let mut ws = ws_pool.checkout(|| ButterflyWorkspace::new(model));
            for &(p, q) in round {
                let ia = order[p];
                let ib = order[q];
                let mut ra = slots[ia].take().expect("disjoint slot a");
                let mut rb = slots[ib].take().expect("disjoint slot b");
                let ps = pair_recombine_factorized(model, &mut ws, &mut ra, &mut rb);
                stats.merge(ps);
                slots[ia] = Some(ra);
                slots[ib] = Some(rb);
            }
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

    replicas.extend(slots.into_iter().map(|s| s.expect("slot restored")));
    stats
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FactorizedSolveConfig {
    pub kernel: FactorizedKernel,
    pub replicas: usize,
    pub sweeps: usize,
    pub warmup: usize,
    pub interval: usize,
    pub alpha_deg: Option<f64>,
    pub temperature: Option<f64>,
    pub temp_final: Option<f64>,
    pub quench: bool,
    pub no_rgcx: bool,
    pub pair_schedule: PairSchedule,
    pub time_limit_s: Option<f64>,
    pub seed: u64,
    pub cores: usize,
    #[serde(default)]
    pub exact_f64: bool,
}

impl Default for FactorizedSolveConfig {
    fn default() -> Self {
        Self {
            kernel: FactorizedKernel::S1,
            replicas: 16,
            sweeps: 128,
            warmup: 32,
            interval: 32,
            alpha_deg: None,
            temperature: None,
            temp_final: None,
            quench: false,
            no_rgcx: false,
            pair_schedule: PairSchedule::Butterfly2,
            time_limit_s: None,
            seed: 1,
            cores: 1,
            exact_f64: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FactorizedSolveResult {
    pub kernel: FactorizedKernel,
    pub replicas: usize,
    pub sweeps_executed: usize,
    pub rgcx_enabled: bool,
    pub pair_schedule: PairSchedule,
    pub quench: bool,
    pub seed: u64,
    pub cores: usize,
    pub alpha_deg_used: f64,
    pub f32_simd_used: bool,
    pub temp_init_used: f64,
    pub temp_final_used: f64,
    pub num_vars: usize,
    pub num_meas: usize,
    pub nnz_a: usize,
    pub num_reg_edges: usize,
    pub best_energy: f64,
    pub best_data_energy: f64,
    pub best_reg_energy: f64,
    pub best_linear_energy: f64,
    pub best_rel_residual: f64,
    pub wall_s: f64,
    pub dynamics_s: f64,
    pub rgcx_s: f64,
    pub quench_s: f64,
    pub rgcx_passes: usize,
    pub rgcx_stats: FactorizedRgcxStats,
    pub quench_flips: usize,
    #[serde(skip_serializing)]
    pub best_x: Vec<u8>,
}

pub fn solve_factorized(
    model: &FactorizedIsing,
    cfg: &FactorizedSolveConfig,
) -> Result<FactorizedSolveResult, String> {
    if cfg.replicas == 0 {
        return Err("replicas must be >= 1".to_string());
    }
    if let Some(limit) = cfg.time_limit_s {
        if !limit.is_finite() || limit <= 0.0 {
            return Err("time_limit_s must be finite and > 0".to_string());
        }
    }
    let effective_cores = cfg.cores.max(1).min(cfg.replicas.max(1));
    let alpha_deg = cfg.alpha_deg.unwrap_or(45.0);
    if !alpha_deg.is_finite() || alpha_deg <= 0.0 {
        return Err("alpha must be finite and > 0".to_string());
    }
    let alpha_rad = alpha_deg.to_radians();

    let t_init = cfg
        .temperature
        .unwrap_or_else(|| 2.0 * model.energy_scale.max(1e-12));
    let t_final = cfg
        .temp_final
        .unwrap_or_else(|| (0.005 * model.energy_scale.max(1e-12)).min(t_init));
    if !t_init.is_finite() || t_init <= 0.0 || !t_final.is_finite() || t_final <= 0.0 {
        return Err("temperatures must be finite and > 0".to_string());
    }
    let t_final = t_final.min(t_init);

    let alpha_eff_f64 = alpha_rad / model.field_scale.max(1e-15);
    let use_f32_w8 = !cfg.exact_f64
        && model.f32_ready
        && alpha_eff_f64.is_finite()
        && alpha_eff_f64 <= 1e6
        && matches!(cfg.kernel, FactorizedKernel::S1 | FactorizedKernel::S3);

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(effective_cores)
        .build()
        .map_err(|e| format!("failed to build rayon thread pool: {}", e))?;

    let t_start = Instant::now();
    let parallel = effective_cores > 1 && cfg.replicas > 1;
    let rgcx_enabled = !cfg.no_rgcx && cfg.replicas >= 2;

    let (
        best_x,
        sweeps_executed,
        dynamics_s,
        rgcx_s,
        quench_s,
        rgcx_passes,
        rgcx_stats,
        quench_flips,
    ) = pool.install(|| {
        let seeds: Vec<u64> = (0..cfg.replicas)
            .map(|r| {
                cfg.seed
                    .wrapping_add((r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            })
            .collect();

        let init_ray_res = !use_f32_w8;
        let mut replicas: Vec<FactorizedReplica> = if parallel {
            seeds
                .par_iter()
                .map(|&s| FactorizedReplica::new(model, cfg.kernel, s, init_ray_res))
                .collect()
        } else {
            seeds
                .iter()
                .map(|&s| FactorizedReplica::new(model, cfg.kernel, s, init_ray_res))
                .collect()
        };

        let num_batches = cfg.replicas.div_ceil(8);
        let mut s1_batches: Vec<FactorizedBatchS1F32> =
            if use_f32_w8 && cfg.kernel == FactorizedKernel::S1 {
                (0..num_batches)
                    .map(|b| {
                        let active = (cfg.replicas - b * 8).min(8);
                        FactorizedBatchS1F32::new(
                            model.num_vars,
                            model.num_meas,
                            active,
                            derive_factorized_batch_seed(cfg.seed, b),
                        )
                    })
                    .collect()
            } else {
                Vec::new()
            };
        let mut s3_batches: Vec<FactorizedBatchS3F32> =
            if use_f32_w8 && cfg.kernel == FactorizedKernel::S3 {
                (0..num_batches)
                    .map(|b| {
                        let active = (cfg.replicas - b * 8).min(8);
                        FactorizedBatchS3F32::new(
                            model.num_vars,
                            model.num_meas,
                            active,
                            derive_factorized_batch_seed(cfg.seed, b),
                        )
                    })
                    .collect()
            } else {
                Vec::new()
            };

        let num_ws = if parallel {
            effective_cores.min((cfg.replicas / 2).max(1)).max(1)
        } else {
            1
        };
        let ws_pool = ScratchPool::new(
            (0..num_ws)
                .map(|_| ButterflyWorkspace::new(model))
                .collect(),
        );

        let mut best_energy = f64::INFINITY;
        let mut best_x = vec![0u8; model.num_vars];
        for rep in &replicas {
            if rep.best_energy < best_energy {
                best_energy = rep.best_energy;
                best_x.clone_from(&rep.best_x);
            }
        }

        let mut sweep = 0usize;
        let mut first_chunk = true;
        let mut dynamics_s = 0.0_f64;
        let mut rgcx_s = 0.0_f64;
        let mut rgcx_passes = 0usize;
        let mut rgcx_stats = FactorizedRgcxStats::default();
        let interval = cfg.interval.max(1);
        let warmup = cfg.warmup;

        while sweep < cfg.sweeps {
            if let Some(limit) = cfg.time_limit_s {
                if sweep > 0 && t_start.elapsed().as_secs_f64() >= limit {
                    break;
                }
            }
            let remaining = cfg.sweeps - sweep;
            let step_len = if first_chunk {
                first_chunk = false;
                if rgcx_enabled {
                    warmup.max(interval).min(remaining)
                } else if cfg.time_limit_s.is_some() {
                    interval.min(remaining)
                } else {
                    remaining
                }
            } else {
                interval.min(remaining)
            };

            let time_frac_range = cfg.time_limit_s.and_then(|limit| {
                if sweep == 0 {
                    None
                } else {
                    let elapsed = t_start.elapsed().as_secs_f64();
                    let sec_per_sweep = elapsed / (sweep as f64);
                    let start_f = (elapsed / limit).clamp(0.0, 1.0);
                    let end_f = ((elapsed + (step_len as f64) * sec_per_sweep) / limit)
                        .clamp(start_f, 1.0);
                    Some((start_f, end_f))
                }
            });

            let t_dyn = Instant::now();
            match cfg.kernel {
                FactorizedKernel::S1 => {
                    if use_f32_w8 {
                        let run_batch = |(batch, rep_chunk): (
                            &mut FactorizedBatchS1F32,
                            &mut [FactorizedReplica],
                        )| {
                            let need_pack = rep_chunk.iter().any(|rep| {
                                matches!(rep.cont, ContState::S1 { dirty: true, .. })
                            });
                            if need_pack {
                                pack_s1_batch_from_replicas(model, batch, rep_chunk);
                            }
                            batch.step_sweeps(model, step_len, alpha_rad);
                            unpack_s1_batch_into_replicas(model, batch, rep_chunk);
                        };
                        if parallel && s1_batches.len() > 1 {
                            s1_batches
                                .par_iter_mut()
                                .zip(replicas.par_chunks_mut(8))
                                .for_each(run_batch);
                        } else {
                            for pair in s1_batches.iter_mut().zip(replicas.chunks_mut(8)) {
                                run_batch(pair);
                            }
                        }
                    } else if parallel {
                        replicas.par_iter_mut().for_each(|rep| {
                            rep.step_s1_sweeps(model, step_len, alpha_rad);
                        });
                    } else {
                        for rep in &mut replicas {
                            rep.step_s1_sweeps(model, step_len, alpha_rad);
                        }
                    }
                }
                FactorizedKernel::S3 => {
                    if use_f32_w8 {
                        let run_batch = |(batch, rep_chunk): (
                            &mut FactorizedBatchS3F32,
                            &mut [FactorizedReplica],
                        )| {
                            let need_pack = rep_chunk.iter().any(|rep| {
                                matches!(rep.cont, ContState::S3 { dirty: true, .. })
                            });
                            if need_pack {
                                pack_s3_batch_from_replicas(model, batch, rep_chunk);
                            }
                            batch.step_sweeps(model, step_len, alpha_rad);
                            unpack_s3_batch_into_replicas(model, batch, rep_chunk);
                        };
                        if parallel && s3_batches.len() > 1 {
                            s3_batches
                                .par_iter_mut()
                                .zip(replicas.par_chunks_mut(8))
                                .for_each(run_batch);
                        } else {
                            for pair in s3_batches.iter_mut().zip(replicas.chunks_mut(8)) {
                                run_batch(pair);
                            }
                        }
                    } else if parallel {
                        replicas.par_iter_mut().for_each(|rep| {
                            rep.step_s3_sweeps(model, step_len, alpha_rad);
                        });
                    } else {
                        for rep in &mut replicas {
                            rep.step_s3_sweeps(model, step_len, alpha_rad);
                        }
                    }
                }
                FactorizedKernel::Sa => {
                    if parallel {
                        replicas.par_iter_mut().for_each(|rep| {
                            rep.step_sa_sweeps(
                                model,
                                step_len,
                                sweep,
                                cfg.sweeps,
                                t_init,
                                t_final,
                                time_frac_range,
                            );
                        });
                    } else {
                        for rep in &mut replicas {
                            rep.step_sa_sweeps(
                                model,
                                step_len,
                                sweep,
                                cfg.sweeps,
                                t_init,
                                t_final,
                                time_frac_range,
                            );
                        }
                    }
                }
            }
            dynamics_s += t_dyn.elapsed().as_secs_f64();
            sweep += step_len;

            for rep in &replicas {
                if rep.best_energy < best_energy {
                    best_energy = rep.best_energy;
                    best_x.clone_from(&rep.best_x);
                }
            }

            if rgcx_enabled {
                let t_r = Instant::now();
                let pass_st =
                    run_rgcx_pass(model, &mut replicas, &ws_pool, cfg.pair_schedule, parallel);
                rgcx_s += t_r.elapsed().as_secs_f64();
                rgcx_passes += 1;
                rgcx_stats.merge(pass_st);

                for rep in &replicas {
                    if rep.best_energy < best_energy {
                        best_energy = rep.best_energy;
                        best_x.clone_from(&rep.best_x);
                    }
                }
            }
        }

        let mut quench_s = 0.0_f64;
        let mut quench_flips = 0usize;
        if cfg.quench {
            let t_q = Instant::now();
            let q_results: Vec<(f64, usize, Vec<u8>)> = if parallel {
                replicas
                    .par_iter_mut()
                    .map(|rep| {
                        let mut xq = rep.x.clone();
                        let mut rq = model.compute_scalar_residual(&xq);
                        let (eq, flips) = model.quench_binary(&mut xq, &mut rq, 16);
                        (eq, flips, xq)
                    })
                    .collect()
            } else {
                replicas
                    .iter_mut()
                    .map(|rep| {
                        let mut xq = rep.x.clone();
                        let mut rq = model.compute_scalar_residual(&xq);
                        let (eq, flips) = model.quench_binary(&mut xq, &mut rq, 16);
                        (eq, flips, xq)
                    })
                    .collect()
            };
            for (eq, flips, xq) in q_results {
                quench_flips += flips;
                if eq < best_energy {
                    best_energy = eq;
                    best_x = xq;
                }
            }
            let mut best_xq = best_x.clone();
            let mut best_res = model.compute_scalar_residual(&best_xq);
            let (eq_b, flips_b) = model.quench_binary(&mut best_xq, &mut best_res, 16);
            quench_flips += flips_b;
            if eq_b < best_energy {
                best_x = best_xq;
            }
            quench_s = t_q.elapsed().as_secs_f64();
        }

        (
            best_x,
            sweep,
            dynamics_s,
            rgcx_s,
            quench_s,
            rgcx_passes,
            rgcx_stats,
            quench_flips,
        )
    });

    let wall_s = t_start.elapsed().as_secs_f64();
    let breakdown = model.eval_binary_breakdown(&best_x);

    Ok(FactorizedSolveResult {
        kernel: cfg.kernel,
        replicas: cfg.replicas,
        sweeps_executed,
        rgcx_enabled,
        pair_schedule: cfg.pair_schedule,
        quench: cfg.quench,
        seed: cfg.seed,
        cores: effective_cores,
        alpha_deg_used: alpha_deg,
        f32_simd_used: use_f32_w8,
        temp_init_used: t_init,
        temp_final_used: t_final,
        num_vars: model.num_vars,
        num_meas: model.num_meas,
        nnz_a: model.values.len(),
        num_reg_edges: model.reg_edges.len(),
        best_energy: breakdown.total,
        best_data_energy: breakdown.data,
        best_reg_energy: breakdown.reg,
        best_linear_energy: breakdown.linear,
        best_rel_residual: breakdown.rel_residual,
        wall_s,
        dynamics_s,
        rgcx_s,
        quench_s,
        rgcx_passes,
        rgcx_stats,
        quench_flips,
        best_x,
    })
}

pub fn format_binary_spins(x: &[u8]) -> String {
    let mut s = String::with_capacity(x.len());
    for &b in x {
        s.push(if b != 0 { '1' } else { '0' });
    }
    s
}

use super::model::FactorizedIsing;

impl FactorizedIsing {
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
        let linear = self.linear.as_deref();
        for (i, ui) in u.iter().enumerate() {
            let x0 = 0.5 * (1.0 + ui[0]);
            let mu_x0 = mu * x0;
            let u1 = ui[1];
            diag_u0_sq = self.col_norm_sq[i].mul_add(ui[0] * ui[0], diag_u0_sq);
            if let Some(lin_coeffs) = linear {
                lin = lin_coeffs[i].mul_add(x0, lin);
            }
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
        let linear = self.linear.as_deref();
        for (i, qi) in q.iter().enumerate() {
            let x0 = 0.5 * (1.0 + qi[0]);
            let mu_x0 = mu * x0;
            diag_q0_sq = self.col_norm_sq[i].mul_add(qi[0] * qi[0], diag_q0_sq);
            if let Some(lin_coeffs) = linear {
                lin = lin_coeffs[i].mul_add(x0, lin);
            }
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
}

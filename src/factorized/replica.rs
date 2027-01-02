use super::model::FactorizedIsing;
use super::resources::FactorizedKernel;
use super::REFRESH_PERIOD;
use crate::kernels::s3::random_unit_4d;
use rand::distr::{Distribution, Uniform};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::ops::{Deref, DerefMut};
use std::sync::{Condvar, Mutex};

struct BoundedScratchState<T> {
    free: Vec<T>,
    in_use: usize,
}

pub(super) struct BoundedScratchPool<T> {
    state: Mutex<BoundedScratchState<T>>,
    cv: Condvar,
    max_slots: usize,
}

pub(super) struct BoundedScratchGuard<'a, T> {
    pool: &'a BoundedScratchPool<T>,
    item: Option<T>,
}

impl<T> BoundedScratchPool<T> {
    pub(super) fn new(max_slots: usize) -> Self {
        Self {
            state: Mutex::new(BoundedScratchState {
                free: Vec::new(),
                in_use: 0,
            }),
            cv: Condvar::new(),
            max_slots: max_slots.max(1),
        }
    }

    pub(super) fn checkout(&self, fallback: impl FnOnce() -> T) -> BoundedScratchGuard<'_, T> {
        let existing = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(item) = st.free.pop() {
                    st.in_use += 1;
                    break Some(item);
                }
                if st.in_use < self.max_slots {
                    st.in_use += 1;
                    break None;
                }
                st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        };
        let item = match existing {
            Some(item) => item,
            None => match std::panic::catch_unwind(std::panic::AssertUnwindSafe(fallback)) {
                Ok(item) => item,
                Err(payload) => {
                    let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    st.in_use -= 1;
                    self.cv.notify_one();
                    std::panic::resume_unwind(payload);
                }
            },
        };
        BoundedScratchGuard {
            pool: self,
            item: Some(item),
        }
    }

    pub(super) fn clear(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.free.clear();
        st.free.shrink_to_fit();
    }

    #[cfg(test)]
    pub(super) fn free_len(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .free
            .len()
    }
}

impl<T> Deref for BoundedScratchGuard<'_, T> {
    type Target = T;
    fn deref(&self) -> &Self::Target {
        self.item.as_ref().expect("bounded scratch guard occupied")
    }
}

impl<T> DerefMut for BoundedScratchGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.item.as_mut().expect("bounded scratch guard occupied")
    }
}

impl<T> Drop for BoundedScratchGuard<'_, T> {
    fn drop(&mut self) {
        let item = self.item.take();
        let mut st = self.pool.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(item) = item {
            if st.free.len() < self.pool.max_slots {
                st.free.push(item);
            }
        }
        st.in_use -= 1;
        self.pool.cv.notify_one();
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) enum ReplicaContInit {
    None,
    F64,
    F32,
}

#[derive(Debug, Clone)]
pub(super) enum ContState {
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
    S1F32 {
        u: Vec<[f32; 2]>,
        dirty: bool,
    },
    S3F32 {
        q: Vec<[f32; 4]>,
        dirty: bool,
    },
}

impl ContState {
    pub(super) fn swap_cluster(&mut self, other: &mut Self, cluster: &[u32]) {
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
            (
                ContState::S1F32 { u: ua, dirty: da },
                ContState::S1F32 { u: ub, dirty: db },
            ) => {
                for &v in cluster {
                    let idx = v as usize;
                    std::mem::swap(&mut ua[idx], &mut ub[idx]);
                }
                *da = true;
                *db = true;
            }
            (
                ContState::S3F32 { q: qa, dirty: da },
                ContState::S3F32 { q: qb, dirty: db },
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

pub(super) struct FactorizedReplica {
    pub(super) x: Vec<u8>,
    pub(super) res: Vec<f64>,
    pub(super) energy: f64,
    pub(super) best_x: Vec<u8>,
    pub(super) best_energy: f64,
    pub(super) order: Vec<u32>,
    pub(super) rng: ChaCha8Rng,
    pub(super) cont: ContState,
    pub(super) sweep_idx: usize,
    pub(super) res_dirty: bool,
}

impl FactorizedReplica {
    pub(super) fn new(
        model: &FactorizedIsing,
        kernel: FactorizedKernel,
        seed: u64,
        cont_init: ReplicaContInit,
        alloc_order: bool,
    ) -> Self {
        let n = model.num_vars;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let order: Vec<u32> = if alloc_order {
            (0..n as u32).collect()
        } else {
            Vec::new()
        };
        let (x, cont) = match kernel {
            FactorizedKernel::S1 => {
                let dist = Uniform::new(0.0_f64, 2.0 * std::f64::consts::PI)
                    .expect("valid uniform range");
                match cont_init {
                    ReplicaContInit::None => {
                        let mut x = Vec::with_capacity(n);
                        for _ in 0..n {
                            let ang = dist.sample(&mut rng);
                            let (_, c) = ang.sin_cos();
                            x.push(u8::from(c >= 0.0));
                        }
                        (x, ContState::None)
                    }
                    ReplicaContInit::F32 => {
                        let mut u = Vec::with_capacity(n);
                        let mut x = Vec::with_capacity(n);
                        for _ in 0..n {
                            let ang = dist.sample(&mut rng);
                            let (s, c) = ang.sin_cos();
                            u.push([c as f32, s as f32]);
                            x.push(u8::from(c >= 0.0));
                        }
                        (x, ContState::S1F32 { u, dirty: true })
                    }
                    ReplicaContInit::F64 => {
                        let mut u = Vec::with_capacity(n);
                        let mut x = Vec::with_capacity(n);
                        for _ in 0..n {
                            let ang = dist.sample(&mut rng);
                            let (s, c) = ang.sin_cos();
                            u.push([c, s]);
                            x.push(u8::from(c >= 0.0));
                        }
                        let ray_res = model.compute_ray_residual_s1(&u);
                        (
                            x,
                            ContState::S1 {
                                u,
                                ray_res,
                                dirty: false,
                            },
                        )
                    }
                }
            }
            FactorizedKernel::S3 => match cont_init {
                ReplicaContInit::None => {
                    let mut x = Vec::with_capacity(n);
                    for _ in 0..n {
                        let v = random_unit_4d(&mut rng);
                        x.push(u8::from(v[0] >= 0.0));
                    }
                    (x, ContState::None)
                }
                ReplicaContInit::F32 => {
                    let mut q = Vec::with_capacity(n);
                    let mut x = Vec::with_capacity(n);
                    for _ in 0..n {
                        let v = random_unit_4d(&mut rng);
                        x.push(u8::from(v[0] >= 0.0));
                        q.push([v[0] as f32, v[1] as f32, v[2] as f32, v[3] as f32]);
                    }
                    (x, ContState::S3F32 { q, dirty: true })
                }
                ReplicaContInit::F64 => {
                    let mut q = Vec::with_capacity(n);
                    let mut x = Vec::with_capacity(n);
                    for _ in 0..n {
                        let v = random_unit_4d(&mut rng);
                        x.push(u8::from(v[0] >= 0.0));
                        q.push(v);
                    }
                    let ray_res = model.compute_ray_residual_s3(&q);
                    (
                        x,
                        ContState::S3 {
                            q,
                            ray_res,
                            dirty: false,
                        },
                    )
                }
            },
            FactorizedKernel::Sa => {
                let mut x = Vec::with_capacity(n);
                for _ in 0..n {
                    x.push(u8::from(rng.random::<bool>()));
                }
                (x, ContState::None)
            }
        };
        let res = model.compute_scalar_residual(&x);
        let energy = model.eval_binary_from_residual_raw(&x, &res).total;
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

    pub(super) fn step_s1_sweeps(&mut self, model: &FactorizedIsing, num_sweeps: usize, alpha_rad: f64) {
        if num_sweeps == 0 {
            return;
        }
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
                if step_pos + 1 == num_sweeps {
                    for slot in u.iter_mut() {
                        let inv = 1.0 / slot[0].hypot(slot[1]).max(1e-15);
                        slot[0] *= inv;
                        slot[1] *= inv;
                    }
                    *dirty = true;
                } else if self.sweep_idx % REFRESH_PERIOD == 0 {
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
            model.refresh_scalar_residual_raw(&self.x, &mut self.res);
            self.energy = model.eval_binary_from_residual_raw(&self.x, &self.res).total;
            if self.energy < self.best_energy {
                self.best_energy = self.energy;
                self.best_x.clone_from(&self.x);
            }
        }
    }

    pub(super) fn step_s3_sweeps(&mut self, model: &FactorizedIsing, num_sweeps: usize, alpha_rad: f64) {
        if num_sweeps == 0 {
            return;
        }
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
                if step_pos + 1 == num_sweeps {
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
                    *dirty = true;
                } else if self.sweep_idx % REFRESH_PERIOD == 0 {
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
            model.refresh_scalar_residual_raw(&self.x, &mut self.res);
            self.energy = model.eval_binary_from_residual_raw(&self.x, &self.res).total;
            if self.energy < self.best_energy {
                self.best_energy = self.energy;
                self.best_x.clone_from(&self.x);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_sa_sweeps(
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
                let de = model.single_flip_delta_raw(&self.x, &self.res, i);
                let accept = if de <= 0.0 {
                    true
                } else {
                    let u: f64 = self.rng.random();
                    u < (-de * inv_t).exp()
                };
                if accept {
                    model.apply_single_flip_raw(&mut self.x, &mut self.res, i);
                    cur_e += de;
                }
            }
            self.sweep_idx += 1;
            if self.sweep_idx % REFRESH_PERIOD == 0 || local_sw + 1 == num_sweeps {
                model.refresh_scalar_residual_raw(&self.x, &mut self.res);
                cur_e = model.eval_binary_from_residual_raw(&self.x, &self.res).total;
            }
            self.energy = cur_e;
            if cur_e < self.best_energy {
                self.best_energy = cur_e;
                self.best_x.clone_from(&self.x);
            }
        }
    }
}

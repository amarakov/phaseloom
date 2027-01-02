use super::model::FactorizedIsing;
use super::resources::plan_residual_scratch;
use super::replica::{BoundedScratchPool, ContState, FactorizedReplica};
use super::simd::{F32x1, F32x2, F32x4, F32x8, FactorizedVecF32};
use super::{F32_REFRESH_PERIOD, FACTORIZED_RESIDUAL_BLOCK_ROWS};
use crate::kernels::s3::random_unit_4d;
use rand::distr::{Distribution, Uniform};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

pub(super) fn derive_factorized_batch_seed(run_seed: u64, batch_idx: usize) -> u64 {
    run_seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((batch_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        ^ 0x517C_C1B7_2722_0A95
}

pub(super) struct ResidualBlockScratch<const C: usize> {
    pub(super) buf: Vec<f64>,
    pub(super) lane_cap: usize,
    pub(super) col_cursor: Vec<u32>,
    pub(super) bucket_head: Vec<u32>,
    pub(super) bucket_next: Vec<u32>,
    pub(super) active_cols: Vec<u32>,
    pub(super) block_rows: usize,
}

#[inline]
fn load_node_f64<V: FactorizedVecF32, const C: usize, const W: usize>(
    node: &[V; C],
    active: usize,
) -> [[f64; W]; C] {
    let mut out = [[0.0_f64; W]; C];
    let mut a = [0.0_f32; W];
    for c in 0..C {
        node[c].store_slice(&mut a);
        for l in 0..active {
            out[c][l] = f64::from(a[l]);
        }
    }
    out
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn accumulate_col_slice<const C: usize, const W: usize>(
    model: &FactorizedIsing,
    buf: &mut [f64],
    lane_cap: usize,
    row_start: usize,
    lo: usize,
    hi: usize,
    q64: &[[f64; W]; C],
    active: usize,
) {
    let row_stride = C * lane_cap;
    if active == W {
        for k in lo..hi {
            let m = model.row_idx[k] as usize - row_start;
            let av = model.values[k];
            let base = m * row_stride;
            for (c, qc) in q64.iter().enumerate() {
                let off = base + c * lane_cap;
                for (l, &qv) in qc.iter().enumerate() {
                    buf[off + l] = av.mul_add(qv, buf[off + l]);
                }
            }
        }
    } else {
        for k in lo..hi {
            let m = model.row_idx[k] as usize - row_start;
            let av = model.values[k];
            let base = m * row_stride;
            for (c, qc) in q64.iter().enumerate() {
                let off = base + c * lane_cap;
                for (l, &qv) in qc.iter().take(active).enumerate() {
                    buf[off + l] = av.mul_add(qv, buf[off + l]);
                }
            }
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn accumulate_col_until<const C: usize, const W: usize>(
    model: &FactorizedIsing,
    buf: &mut [f64],
    lane_cap: usize,
    row_start: usize,
    row_end: usize,
    mut k: usize,
    hi: usize,
    q64: &[[f64; W]; C],
    active: usize,
) -> usize {
    let row_stride = C * lane_cap;
    if active == W {
        while k < hi {
            let r = model.row_idx[k] as usize;
            if r >= row_end {
                break;
            }
            let av = model.values[k];
            let base = (r - row_start) * row_stride;
            for (c, qc) in q64.iter().enumerate() {
                let off = base + c * lane_cap;
                for (l, &qv) in qc.iter().enumerate() {
                    buf[off + l] = av.mul_add(qv, buf[off + l]);
                }
            }
            k += 1;
        }
    } else {
        while k < hi {
            let r = model.row_idx[k] as usize;
            if r >= row_end {
                break;
            }
            let av = model.values[k];
            let base = (r - row_start) * row_stride;
            for (c, qc) in q64.iter().enumerate() {
                let off = base + c * lane_cap;
                for (l, &qv) in qc.iter().take(active).enumerate() {
                    buf[off + l] = av.mul_add(qv, buf[off + l]);
                }
            }
            k += 1;
        }
    }
    k
}

#[inline]
fn flush_block_to_f32<V: FactorizedVecF32, const C: usize, const W: usize>(
    buf: &[f64],
    lane_cap: usize,
    dst_rows: &mut [[V; C]],
    active: usize,
) {
    let row_stride = C * lane_cap;
    for (row_idx, dst) in dst_rows.iter_mut().enumerate() {
        let base = row_idx * row_stride;
        for (c, dst_c) in dst.iter_mut().enumerate() {
            let off = base + c * lane_cap;
            let mut b = [0.0_f32; W];
            for l in 0..active {
                b[l] = buf[off + l] as f32;
            }
            *dst_c = V::load_slice(&b);
        }
    }
}

impl<const C: usize> ResidualBlockScratch<C> {
    #[cfg(test)]
    pub(super) fn new(num_meas: usize, num_vars: usize) -> Self {
        Self::new_with_block_rows_and_lanes(
            num_meas,
            num_vars,
            FACTORIZED_RESIDUAL_BLOCK_ROWS,
            8,
        )
    }

    pub(super) fn new_with_lane_cap(num_meas: usize, num_vars: usize, lane_cap: usize) -> Self {
        Self::new_with_block_rows_and_lanes(
            num_meas,
            num_vars,
            FACTORIZED_RESIDUAL_BLOCK_ROWS,
            lane_cap,
        )
    }

    #[cfg(test)]
    pub(super) fn new_with_block_rows(num_meas: usize, num_vars: usize, block_rows_cap: usize) -> Self {
        Self::new_with_block_rows_and_lanes(num_meas, num_vars, block_rows_cap, 8)
    }

    fn new_with_block_rows_and_lanes(
        num_meas: usize,
        num_vars: usize,
        block_rows_cap: usize,
        lane_cap: usize,
    ) -> Self {
        let lc = lane_cap.clamp(1, 8);
        let cap = block_rows_cap.max(1);
        let elem_bytes = C.saturating_mul(lc.saturating_mul(8));
        let plan = plan_residual_scratch(num_meas, num_vars, elem_bytes, cap);
        let buf = if plan.buf_rows == 0 {
            Vec::new()
        } else {
            vec![0.0_f64; plan.buf_rows.saturating_mul(C).saturating_mul(lc)]
        };
        let col_cursor = if plan.use_cursor {
            Vec::with_capacity(num_vars)
        } else {
            Vec::new()
        };
        let bucket_head = if plan.use_buckets {
            vec![u32::MAX; plan.num_blocks]
        } else {
            Vec::new()
        };
        let bucket_next = if plan.use_buckets {
            vec![u32::MAX; num_vars]
        } else {
            Vec::new()
        };
        Self {
            buf,
            lane_cap: lc,
            col_cursor,
            bucket_head,
            bucket_next,
            active_cols: Vec::new(),
            block_rows: cap,
        }
    }

    #[cfg(test)]
    pub(super) fn new_cursorless_with_block_rows(num_meas: usize, block_rows_cap: usize) -> Self {
        let lc = 8usize;
        let cap = block_rows_cap.max(1);
        let block_rows = num_meas.min(cap);
        let buf = if block_rows == 0 {
            Vec::new()
        } else {
            vec![0.0_f64; block_rows.saturating_mul(C).saturating_mul(lc)]
        };
        Self {
            buf,
            lane_cap: lc,
            col_cursor: Vec::new(),
            bucket_head: Vec::new(),
            bucket_next: Vec::new(),
            active_cols: Vec::new(),
            block_rows: cap,
        }
    }

    pub(super) fn rebuild<V: FactorizedVecF32, const W: usize>(
        &mut self,
        model: &FactorizedIsing,
        state: &[[V; C]],
        ray_res: &mut [[V; C]],
        active: usize,
    ) {
        assert_eq!(V::LANES, W);
        assert!(active <= W && active <= self.lane_cap);
        assert_eq!(state.len(), model.num_vars);
        assert_eq!(ray_res.len(), model.num_meas);
        let num_meas = model.num_meas;
        let num_vars = model.num_vars;
        if num_meas == 0 {
            return;
        }
        let lc = self.lane_cap;
        let row_stride = C * lc;
        let block_rows = self.block_rows.max(1);
        let needed_buf = num_meas.min(block_rows).saturating_mul(row_stride);
        assert!(
            self.buf.len() >= needed_buf,
            "residual scratch buffer len {} < required {}",
            self.buf.len(),
            needed_buf
        );
        if num_meas <= block_rows {
            let buf = &mut self.buf[..num_meas * row_stride];
            buf.fill(0.0_f64);
            for (i, node) in state.iter().enumerate() {
                let lo = model.col_offsets[i] as usize;
                let hi = model.col_offsets[i + 1] as usize;
                if lo == hi {
                    continue;
                }
                let q64 = load_node_f64::<V, C, W>(node, active);
                accumulate_col_slice(model, buf, lc, 0, lo, hi, &q64, active);
            }
            flush_block_to_f32::<V, C, W>(buf, lc, &mut ray_res[..num_meas], active);
            return;
        }

        let num_blocks = num_meas.div_ceil(block_rows);
        if self.col_cursor.capacity() >= num_vars && num_vars <= u32::MAX as usize {
            self.col_cursor.clear();
            self.col_cursor
                .extend_from_slice(&model.col_offsets[..num_vars]);
            if !self.bucket_head.is_empty()
                && self.bucket_head.len() >= num_blocks
                && self.bucket_next.len() >= num_vars
                && num_vars < u32::MAX as usize
            {
                let head = &mut self.bucket_head[..num_blocks];
                let next = &mut self.bucket_next[..num_vars];
                let active_cols = &mut self.active_cols;
                let col_cursor = &mut self.col_cursor[..num_vars];
                head.fill(u32::MAX);
                for i in (0..num_vars).rev() {
                    let k = col_cursor[i] as usize;
                    let hi = model.col_offsets[i + 1] as usize;
                    if k < hi {
                        let b = (model.row_idx[k] as usize) / block_rows;
                        next[i] = head[b];
                        head[b] = i as u32;
                    }
                }
                for block in 0..num_blocks {
                    let row_start = block * block_rows;
                    let row_end = row_start.saturating_add(block_rows).min(num_meas);
                    let row_len = row_end - row_start;
                    active_cols.clear();
                    let mut cur = head[block];
                    head[block] = u32::MAX;
                    let mut prev = 0u32;
                    let mut first = true;
                    let mut sorted = true;
                    while cur != u32::MAX {
                        if !first && cur < prev {
                            sorted = false;
                        }
                        first = false;
                        prev = cur;
                        active_cols.push(cur);
                        let nxt = next[cur as usize];
                        next[cur as usize] = u32::MAX;
                        cur = nxt;
                    }
                    if active_cols.is_empty() {
                        ray_res[row_start..row_end].fill([V::splat(0.0); C]);
                        continue;
                    }
                    if !sorted {
                        active_cols.sort_unstable();
                    }
                    let buf = &mut self.buf[..row_len * row_stride];
                    buf.fill(0.0_f64);
                    for &i_u32 in active_cols.iter() {
                        let i = i_u32 as usize;
                        let lo = col_cursor[i] as usize;
                        let hi = model.col_offsets[i + 1] as usize;
                        if lo >= hi || (model.row_idx[lo] as usize) >= row_end {
                            continue;
                        }
                        let q64 = load_node_f64::<V, C, W>(&state[i], active);
                        let new_lo = accumulate_col_until(
                            model, buf, lc, row_start, row_end, lo, hi, &q64, active,
                        );
                        col_cursor[i] = new_lo as u32;
                        if new_lo < hi {
                            let nb = (model.row_idx[new_lo] as usize) / block_rows;
                            next[i] = head[nb];
                            head[nb] = i_u32;
                        }
                    }
                    flush_block_to_f32::<V, C, W>(buf, lc, &mut ray_res[row_start..row_end], active);
                }
                return;
            }

            let col_cursor = &mut self.col_cursor[..num_vars];
            for block in 0..num_blocks {
                let row_start = block * block_rows;
                let row_end = row_start.saturating_add(block_rows).min(num_meas);
                let row_len = row_end - row_start;
                let buf = &mut self.buf[..row_len * row_stride];
                buf.fill(0.0_f64);
                for i in 0..num_vars {
                    let lo = col_cursor[i] as usize;
                    let hi = model.col_offsets[i + 1] as usize;
                    if lo >= hi || (model.row_idx[lo] as usize) >= row_end {
                        continue;
                    }
                    let q64 = load_node_f64::<V, C, W>(&state[i], active);
                    let new_lo = accumulate_col_until(
                        model, buf, lc, row_start, row_end, lo, hi, &q64, active,
                    );
                    col_cursor[i] = new_lo as u32;
                }
                flush_block_to_f32::<V, C, W>(buf, lc, &mut ray_res[row_start..row_end], active);
            }
            return;
        }

        for block in 0..num_blocks {
            let row_start = block * block_rows;
            let row_end = row_start.saturating_add(block_rows).min(num_meas);
            let row_len = row_end - row_start;
            let buf = &mut self.buf[..row_len * row_stride];
            buf.fill(0.0_f64);
            for i in 0..num_vars {
                let col_lo = model.col_offsets[i] as usize;
                let col_hi = model.col_offsets[i + 1] as usize;
                if col_lo == col_hi {
                    continue;
                }
                let lo = col_lo
                    + model.row_idx[col_lo..col_hi]
                        .partition_point(|&r| (r as usize) < row_start);
                if lo >= col_hi || (model.row_idx[lo] as usize) >= row_end {
                    continue;
                }
                let q64 = load_node_f64::<V, C, W>(&state[i], active);
                accumulate_col_until(model, buf, lc, row_start, row_end, lo, col_hi, &q64, active);
            }
            flush_block_to_f32::<V, C, W>(buf, lc, &mut ray_res[row_start..row_end], active);
        }
    }
}

pub struct FactorizedBatchS1<V: FactorizedVecF32, const W: usize> {
    pub(super) model_id: u64,
    pub(super) u: Vec<[V; 2]>,
    pub(super) ray_res: Vec<[V; 2]>,
    pub(super) order: Vec<u32>,
    pub(super) rng: ChaCha8Rng,
    pub(super) sweep_idx: usize,
    pub(super) active_lanes: usize,
    pub(super) ray_res_stale: bool,
}

pub type FactorizedBatchS1F32W1 = FactorizedBatchS1<F32x1, 1>;
pub type FactorizedBatchS1F32W2 = FactorizedBatchS1<F32x2, 2>;
pub type FactorizedBatchS1F32W4 = FactorizedBatchS1<F32x4, 4>;
pub type FactorizedBatchS1F32 = FactorizedBatchS1<F32x8, 8>;

impl<V: FactorizedVecF32, const W: usize> FactorizedBatchS1<V, W> {
    pub fn new(model: &FactorizedIsing, active_lanes: usize, batch_seed: u64) -> Self {
        assert_eq!(V::LANES, W);
        assert!((1..=W).contains(&active_lanes));
        Self {
            model_id: model.model_id(),
            u: vec![[V::splat(1.0), V::splat(0.0)]; model.num_vars],
            ray_res: vec![[V::splat(0.0); 2]; model.num_meas],
            order: (0..model.num_vars as u32).collect(),
            rng: ChaCha8Rng::seed_from_u64(batch_seed),
            sweep_idx: 0,
            active_lanes,
            ray_res_stale: true,
        }
    }

    #[inline]
    pub fn model_id(&self) -> u64 {
        self.model_id
    }

    #[inline]
    fn assert_model(&self, model: &FactorizedIsing) {
        assert_eq!(
            self.model_id,
            model.model_id(),
            "FactorizedBatchS1 model_id {} does not match FactorizedIsing model_id {}",
            self.model_id,
            model.model_id()
        );
    }

    pub fn pack_from_slices(&mut self, model: &FactorizedIsing, u_lanes: &[&[[f64; 2]]]) {
        self.assert_model(model);
        let count = u_lanes.len().min(self.active_lanes);
        assert!(count > 0);
        let n = model.num_vars;
        assert_eq!(self.u.len(), n);
        for slice in u_lanes.iter().take(count) {
            assert_eq!(slice.len(), n);
        }
        for (i, slot) in self.u.iter_mut().enumerate() {
            let mut a0 = [1.0_f32; W];
            let mut a1 = [0.0_f32; W];
            for l in 0..count {
                a0[l] = u_lanes[l][i][0] as f32;
                a1[l] = u_lanes[l][i][1] as f32;
            }
            slot[0] = V::load_slice(&a0);
            slot[1] = V::load_slice(&a1);
        }
        self.refresh_ray_residual_f64(model);
    }

    pub(super) fn pack_from_f32_slices_with_scratch(
        &mut self,
        model: &FactorizedIsing,
        u_lanes: &[&[[f32; 2]]],
        scratch: &mut ResidualBlockScratch<2>,
    ) {
        self.assert_model(model);
        let count = u_lanes.len().min(self.active_lanes);
        assert!(count > 0);
        let n = model.num_vars;
        assert_eq!(self.u.len(), n);
        for slice in u_lanes.iter().take(count) {
            assert_eq!(slice.len(), n);
        }
        for (i, slot) in self.u.iter_mut().enumerate() {
            let mut a0 = [1.0_f32; W];
            let mut a1 = [0.0_f32; W];
            for l in 0..count {
                a0[l] = u_lanes[l][i][0];
                a1[l] = u_lanes[l][i][1];
            }
            slot[0] = V::load_slice(&a0);
            slot[1] = V::load_slice(&a1);
        }
        self.refresh_ray_residual_f64_with_scratch(model, scratch);
    }

    pub fn unpack_into_slices(&self, u_lanes: &mut [&mut [[f64; 2]]]) {
        let count = u_lanes.len().min(self.active_lanes);
        let n = self.u.len();
        for slice in u_lanes.iter().take(count) {
            assert_eq!(slice.len(), n);
        }
        for (i, node) in self.u.iter().enumerate() {
            let mut a0 = [0.0_f32; W];
            let mut a1 = [0.0_f32; W];
            node[0].store_slice(&mut a0);
            node[1].store_slice(&mut a1);
            for l in 0..count {
                u_lanes[l][i] = [f64::from(a0[l]), f64::from(a1[l])];
            }
        }
    }

    fn unpack_into_f32_slices(&self, u_lanes: &mut [&mut [[f32; 2]]]) {
        let count = u_lanes.len().min(self.active_lanes);
        let n = self.u.len();
        for slice in u_lanes.iter().take(count) {
            assert_eq!(slice.len(), n);
        }
        for (i, node) in self.u.iter().enumerate() {
            let mut a0 = [0.0_f32; W];
            let mut a1 = [0.0_f32; W];
            node[0].store_slice(&mut a0);
            node[1].store_slice(&mut a1);
            for l in 0..count {
                u_lanes[l][i] = [a0[l], a1[l]];
            }
        }
    }

    fn normalize_state_f64(&mut self) {
        let active = self.active_lanes;
        for node in &mut self.u {
            let mut a0 = [0.0_f32; W];
            let mut a1 = [0.0_f32; W];
            node[0].store_slice(&mut a0);
            node[1].store_slice(&mut a1);
            for l in 0..active {
                let x0 = f64::from(a0[l]);
                let x1 = f64::from(a1[l]);
                let nrm = x0.hypot(x1);
                if nrm > 1e-15 {
                    let inv = 1.0 / nrm;
                    a0[l] = (x0 * inv) as f32;
                    a1[l] = (x1 * inv) as f32;
                } else {
                    a0[l] = 1.0;
                    a1[l] = 0.0;
                }
            }
            a0[active..].fill(1.0);
            a1[active..].fill(0.0);
            node[0] = V::load_slice(&a0);
            node[1] = V::load_slice(&a1);
        }
    }

    fn rebuild_ray_residual_f64_with_scratch(
        &mut self,
        model: &FactorizedIsing,
        scratch: &mut ResidualBlockScratch<2>,
    ) {
        scratch.rebuild::<V, W>(model, &self.u, &mut self.ray_res, self.active_lanes);
        self.ray_res_stale = false;
    }

    fn refresh_ray_residual_f64_with_scratch(
        &mut self,
        model: &FactorizedIsing,
        scratch: &mut ResidualBlockScratch<2>,
    ) {
        self.normalize_state_f64();
        self.rebuild_ray_residual_f64_with_scratch(model, scratch);
    }

    #[inline]
    pub fn ray_res_stale(&self) -> bool {
        self.ray_res_stale
    }

    pub fn refresh_ray_residual_f64(&mut self, model: &FactorizedIsing) {
        self.assert_model(model);
        let mut scratch = ResidualBlockScratch::<2>::new_with_lane_cap(model.num_meas, model.num_vars, W);
        self.refresh_ray_residual_f64_with_scratch(model, &mut scratch);
    }

    pub fn local_field_lanes(&self, model: &FactorizedIsing, i: usize) -> [[f32; 2]; 8] {
        self.assert_model(model);
        assert!(
            !self.ray_res_stale,
            "ray_res is stale; call pack_from_slices or refresh_ray_residual_f64 first"
        );
        let shadows = model.f32_shadows();
        let zero = V::splat(0.0);
        let coeff_v = V::splat((-0.25 * model.mu * model.mu) as f32);
        let old_u = self.u[i];
        let lo = model.col_offsets[i] as usize;
        let hi = model.col_offsets[i + 1] as usize;
        let mut dot0 = zero;
        let mut dot1 = zero;
        for k in lo..hi {
            let m = model.row_idx[k] as usize;
            let a = V::splat(shadows.values_f32[k]);
            let rm = self.ray_res[m];
            dot0 = dot0.fma(a, rm[0]);
            dot1 = dot1.fma(a, rm[1]);
        }
        let di = V::splat(shadows.col_norm_sq_f32[i]);
        let h_i = V::splat(shadows.ising_field_f32[i]);
        let mut f0 = h_i.fma(coeff_v, dot0.fms(di, old_u[0]));
        let mut f1 = coeff_v.mul(dot1);
        let rlo = model.reg_offsets[i] as usize;
        let rhi = model.reg_offsets[i + 1] as usize;
        for e in rlo..rhi {
            let j = model.reg_nbr[e] as usize;
            let wh = V::splat(shadows.reg_w_half_f32[e]);
            let uj = self.u[j];
            f0 = f0.fma(wh, uj[0]);
            f1 = f1.fma(wh, uj[1]);
        }
        let mut out0 = [0.0_f32; W];
        let mut out1 = [0.0_f32; W];
        f0.store_slice(&mut out0);
        f1.store_slice(&mut out1);
        let mut res = [[0.0_f32; 2]; 8];
        for l in 0..self.active_lanes {
            res[l] = [out0[l], out1[l]];
        }
        res
    }

    pub fn step_sweeps(&mut self, model: &FactorizedIsing, num_sweeps: usize, alpha_rad: f64) {
        self.assert_model(model);
        let scratch_pool = BoundedScratchPool::new(1);
        self.step_sweeps_with_pool(model, num_sweeps, alpha_rad, &scratch_pool, W);
        if num_sweeps > 0 && self.ray_res_stale {
            let mut scratch = scratch_pool.checkout(|| {
                ResidualBlockScratch::<2>::new_with_lane_cap(model.num_meas, model.num_vars, W)
            });
            self.rebuild_ray_residual_f64_with_scratch(model, &mut scratch);
        }
    }

    pub(super) fn step_sweeps_with_pool(
        &mut self,
        model: &FactorizedIsing,
        num_sweeps: usize,
        alpha_rad: f64,
        scratch_pool: &BoundedScratchPool<ResidualBlockScratch<2>>,
        lane_cap: usize,
    ) {
        self.assert_model(model);
        assert_eq!(self.u.len(), model.num_vars);
        assert_eq!(self.ray_res.len(), model.num_meas);
        if num_sweeps == 0 {
            return;
        }
        if self.ray_res_stale {
            let mut scratch = scratch_pool.checkout(|| {
                ResidualBlockScratch::<2>::new_with_lane_cap(
                    model.num_meas,
                    model.num_vars,
                    lane_cap,
                )
            });
            self.rebuild_ray_residual_f64_with_scratch(model, &mut scratch);
        }
        let shadows = model.f32_shadows();
        let coeff_v = V::splat((-0.25 * model.mu * model.mu) as f32);
        let alpha_eff = (alpha_rad / model.field_scale.max(1e-15)) as f32;
        let alpha_eff_v = V::splat(alpha_eff);
        let inv_alpha_eff_v = V::splat(if alpha_eff > 1e-30 {
            1.0_f32 / alpha_eff
        } else {
            f32::INFINITY
        });
        let one_v = V::splat(1.0);
        let zero_v = V::splat(0.0);
        let eps_sq_v = V::splat(1e-12);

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
                    let a = V::splat(shadows.values_f32[k]);
                    let rm = self.ray_res[m];
                    dot0 = dot0.fma(a, rm[0]);
                    dot1 = dot1.fma(a, rm[1]);
                }
                let di = V::splat(shadows.col_norm_sq_f32[i]);
                let h_i = V::splat(shadows.ising_field_f32[i]);
                let mut f0 = h_i.fma(coeff_v, dot0.fms(di, old_u[0]));
                let mut f1 = coeff_v.mul(dot1);
                let rlo = model.reg_offsets[i] as usize;
                let rhi = model.reg_offsets[i + 1] as usize;
                for e in rlo..rhi {
                    let j = model.reg_nbr[e] as usize;
                    let wh = V::splat(shadows.reg_w_half_f32[e]);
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
                let anti0 = V::select_gt(
                    zero_v,
                    f_dot_u,
                    V::select_gt(eps_sq_v, t_nsq, f0, p0),
                    p0,
                );
                let anti1 = V::select_gt(
                    zero_v,
                    f_dot_u,
                    V::select_gt(eps_sq_v, t_nsq, f1, p1),
                    p1,
                );
                let w0 = V::select_gt(f_dot_u, inv_alpha_eff_v, f0, anti0);
                let w1 = V::select_gt(f_dot_u, inv_alpha_eff_v, f1, anti1);
                let nsq = w0.mul(w0).fma(w1, w1);
                let safe_nsq = V::select_gt(nsq, eps_sq_v, nsq, one_v);
                let inv = safe_nsq.rsqrt_nr1();
                let nu0 = V::select_gt(nsq, eps_sq_v, w0.mul(inv), old_u[0]);
                let nu1 = V::select_gt(nsq, eps_sq_v, w1.mul(inv), old_u[1]);
                let du0 = nu0.sub(old_u[0]);
                let du1 = nu1.sub(old_u[1]);
                self.u[i] = [nu0, nu1];
                for k in lo..hi {
                    let m = model.row_idx[k] as usize;
                    let a = V::splat(shadows.values_f32[k]);
                    let rm = &mut self.ray_res[m];
                    rm[0] = rm[0].fma(a, du0);
                    rm[1] = rm[1].fma(a, du1);
                }
            }

            self.sweep_idx += 1;
            if local_sw + 1 == num_sweeps {
                self.normalize_state_f64();
                self.ray_res_stale = true;
            } else if self.sweep_idx % F32_REFRESH_PERIOD == 0 {
                let mut scratch = scratch_pool.checkout(|| {
                    ResidualBlockScratch::<2>::new_with_lane_cap(
                        model.num_meas,
                        model.num_vars,
                        lane_cap,
                    )
                });
                self.refresh_ray_residual_f64_with_scratch(model, &mut scratch);
            }
        }
    }
}

pub struct FactorizedBatchS3<V: FactorizedVecF32, const W: usize> {
    pub(super) model_id: u64,
    pub(super) q: Vec<[V; 4]>,
    pub(super) ray_res: Vec<[V; 4]>,
    pub(super) order: Vec<u32>,
    pub(super) rng: ChaCha8Rng,
    pub(super) sweep_idx: usize,
    pub(super) active_lanes: usize,
    pub(super) ray_res_stale: bool,
}

pub type FactorizedBatchS3F32W1 = FactorizedBatchS3<F32x1, 1>;
pub type FactorizedBatchS3F32W2 = FactorizedBatchS3<F32x2, 2>;
pub type FactorizedBatchS3F32W4 = FactorizedBatchS3<F32x4, 4>;
pub type FactorizedBatchS3F32 = FactorizedBatchS3<F32x8, 8>;

impl<V: FactorizedVecF32, const W: usize> FactorizedBatchS3<V, W> {
    pub fn new(model: &FactorizedIsing, active_lanes: usize, batch_seed: u64) -> Self {
        assert_eq!(V::LANES, W);
        assert!((1..=W).contains(&active_lanes));
        let zero = V::splat(0.0);
        Self {
            model_id: model.model_id(),
            q: vec![[V::splat(1.0), zero, zero, zero]; model.num_vars],
            ray_res: vec![[zero; 4]; model.num_meas],
            order: (0..model.num_vars as u32).collect(),
            rng: ChaCha8Rng::seed_from_u64(batch_seed),
            sweep_idx: 0,
            active_lanes,
            ray_res_stale: true,
        }
    }

    #[inline]
    pub fn model_id(&self) -> u64 {
        self.model_id
    }

    #[inline]
    fn assert_model(&self, model: &FactorizedIsing) {
        assert_eq!(
            self.model_id,
            model.model_id(),
            "FactorizedBatchS3 model_id {} does not match FactorizedIsing model_id {}",
            self.model_id,
            model.model_id()
        );
    }

    pub fn pack_from_slices(&mut self, model: &FactorizedIsing, q_lanes: &[&[[f64; 4]]]) {
        self.assert_model(model);
        let count = q_lanes.len().min(self.active_lanes);
        assert!(count > 0);
        let n = model.num_vars;
        assert_eq!(self.q.len(), n);
        for slice in q_lanes.iter().take(count) {
            assert_eq!(slice.len(), n);
        }
        for (i, slot) in self.q.iter_mut().enumerate() {
            let mut a0 = [1.0_f32; W];
            let mut a1 = [0.0_f32; W];
            let mut a2 = [0.0_f32; W];
            let mut a3 = [0.0_f32; W];
            for l in 0..count {
                a0[l] = q_lanes[l][i][0] as f32;
                a1[l] = q_lanes[l][i][1] as f32;
                a2[l] = q_lanes[l][i][2] as f32;
                a3[l] = q_lanes[l][i][3] as f32;
            }
            slot[0] = V::load_slice(&a0);
            slot[1] = V::load_slice(&a1);
            slot[2] = V::load_slice(&a2);
            slot[3] = V::load_slice(&a3);
        }
        self.refresh_ray_residual_f64(model);
    }

    pub(super) fn pack_from_f32_slices_with_scratch(
        &mut self,
        model: &FactorizedIsing,
        q_lanes: &[&[[f32; 4]]],
        scratch: &mut ResidualBlockScratch<4>,
    ) {
        self.assert_model(model);
        let count = q_lanes.len().min(self.active_lanes);
        assert!(count > 0);
        let n = model.num_vars;
        assert_eq!(self.q.len(), n);
        for slice in q_lanes.iter().take(count) {
            assert_eq!(slice.len(), n);
        }
        for (i, slot) in self.q.iter_mut().enumerate() {
            let mut a0 = [1.0_f32; W];
            let mut a1 = [0.0_f32; W];
            let mut a2 = [0.0_f32; W];
            let mut a3 = [0.0_f32; W];
            for l in 0..count {
                a0[l] = q_lanes[l][i][0];
                a1[l] = q_lanes[l][i][1];
                a2[l] = q_lanes[l][i][2];
                a3[l] = q_lanes[l][i][3];
            }
            slot[0] = V::load_slice(&a0);
            slot[1] = V::load_slice(&a1);
            slot[2] = V::load_slice(&a2);
            slot[3] = V::load_slice(&a3);
        }
        self.refresh_ray_residual_f64_with_scratch(model, scratch);
    }

    pub fn unpack_into_slices(&self, q_lanes: &mut [&mut [[f64; 4]]]) {
        let count = q_lanes.len().min(self.active_lanes);
        let n = self.q.len();
        for slice in q_lanes.iter().take(count) {
            assert_eq!(slice.len(), n);
        }
        for (i, node) in self.q.iter().enumerate() {
            let mut a0 = [0.0_f32; W];
            let mut a1 = [0.0_f32; W];
            let mut a2 = [0.0_f32; W];
            let mut a3 = [0.0_f32; W];
            node[0].store_slice(&mut a0);
            node[1].store_slice(&mut a1);
            node[2].store_slice(&mut a2);
            node[3].store_slice(&mut a3);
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

    fn unpack_into_f32_slices(&self, q_lanes: &mut [&mut [[f32; 4]]]) {
        let count = q_lanes.len().min(self.active_lanes);
        let n = self.q.len();
        for slice in q_lanes.iter().take(count) {
            assert_eq!(slice.len(), n);
        }
        for (i, node) in self.q.iter().enumerate() {
            let mut a0 = [0.0_f32; W];
            let mut a1 = [0.0_f32; W];
            let mut a2 = [0.0_f32; W];
            let mut a3 = [0.0_f32; W];
            node[0].store_slice(&mut a0);
            node[1].store_slice(&mut a1);
            node[2].store_slice(&mut a2);
            node[3].store_slice(&mut a3);
            for l in 0..count {
                q_lanes[l][i] = [a0[l], a1[l], a2[l], a3[l]];
            }
        }
    }

    fn normalize_state_f64(&mut self) {
        let active = self.active_lanes;
        for node in &mut self.q {
            let mut a = [[0.0_f32; W]; 4];
            for c in 0..4 {
                node[c].store_slice(&mut a[c]);
            }
            for l in 0..active {
                let x0 = f64::from(a[0][l]);
                let x1 = f64::from(a[1][l]);
                let x2 = f64::from(a[2][l]);
                let x3 = f64::from(a[3][l]);
                let nrm = (x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3).sqrt();
                if nrm > 1e-15 {
                    let inv = 1.0 / nrm;
                    a[0][l] = (x0 * inv) as f32;
                    a[1][l] = (x1 * inv) as f32;
                    a[2][l] = (x2 * inv) as f32;
                    a[3][l] = (x3 * inv) as f32;
                } else {
                    a[0][l] = 1.0;
                    a[1][l] = 0.0;
                    a[2][l] = 0.0;
                    a[3][l] = 0.0;
                }
            }
            a[0][active..].fill(1.0);
            a[1][active..].fill(0.0);
            a[2][active..].fill(0.0);
            a[3][active..].fill(0.0);
            for c in 0..4 {
                node[c] = V::load_slice(&a[c]);
            }
        }
    }

    fn rebuild_ray_residual_f64_with_scratch(
        &mut self,
        model: &FactorizedIsing,
        scratch: &mut ResidualBlockScratch<4>,
    ) {
        scratch.rebuild::<V, W>(model, &self.q, &mut self.ray_res, self.active_lanes);
        self.ray_res_stale = false;
    }

    fn refresh_ray_residual_f64_with_scratch(
        &mut self,
        model: &FactorizedIsing,
        scratch: &mut ResidualBlockScratch<4>,
    ) {
        self.normalize_state_f64();
        self.rebuild_ray_residual_f64_with_scratch(model, scratch);
    }

    #[inline]
    pub fn ray_res_stale(&self) -> bool {
        self.ray_res_stale
    }

    pub fn refresh_ray_residual_f64(&mut self, model: &FactorizedIsing) {
        self.assert_model(model);
        let mut scratch = ResidualBlockScratch::<4>::new_with_lane_cap(model.num_meas, model.num_vars, W);
        self.refresh_ray_residual_f64_with_scratch(model, &mut scratch);
    }

    pub fn local_field_lanes(&self, model: &FactorizedIsing, i: usize) -> [[f32; 4]; 8] {
        self.assert_model(model);
        assert!(
            !self.ray_res_stale,
            "ray_res is stale; call pack_from_slices or refresh_ray_residual_f64 first"
        );
        let shadows = model.f32_shadows();
        let zero = V::splat(0.0);
        let coeff_v = V::splat((-0.25 * model.mu * model.mu) as f32);
        let old_q = self.q[i];
        let lo = model.col_offsets[i] as usize;
        let hi = model.col_offsets[i + 1] as usize;
        let mut d0 = zero;
        let mut d1 = zero;
        let mut d2 = zero;
        let mut d3 = zero;
        for k in lo..hi {
            let m = model.row_idx[k] as usize;
            let a = V::splat(shadows.values_f32[k]);
            let rm = self.ray_res[m];
            d0 = d0.fma(a, rm[0]);
            d1 = d1.fma(a, rm[1]);
            d2 = d2.fma(a, rm[2]);
            d3 = d3.fma(a, rm[3]);
        }
        let di = V::splat(shadows.col_norm_sq_f32[i]);
        let h_i = V::splat(shadows.ising_field_f32[i]);
        let mut f0 = h_i.fma(coeff_v, d0.fms(di, old_q[0]));
        let mut f1 = coeff_v.mul(d1);
        let mut f2 = coeff_v.mul(d2);
        let mut f3 = coeff_v.mul(d3);
        let rlo = model.reg_offsets[i] as usize;
        let rhi = model.reg_offsets[i + 1] as usize;
        for e in rlo..rhi {
            let j = model.reg_nbr[e] as usize;
            let wh = V::splat(shadows.reg_w_half_f32[e]);
            let qj = self.q[j];
            f0 = f0.fma(wh, qj[0]);
            f1 = f1.fma(wh, qj[1]);
            f2 = f2.fma(wh, qj[2]);
            f3 = f3.fma(wh, qj[3]);
        }
        let mut o0 = [0.0_f32; W];
        let mut o1 = [0.0_f32; W];
        let mut o2 = [0.0_f32; W];
        let mut o3 = [0.0_f32; W];
        f0.store_slice(&mut o0);
        f1.store_slice(&mut o1);
        f2.store_slice(&mut o2);
        f3.store_slice(&mut o3);
        let mut res = [[0.0_f32; 4]; 8];
        for l in 0..self.active_lanes {
            res[l] = [o0[l], o1[l], o2[l], o3[l]];
        }
        res
    }

    pub fn step_sweeps(&mut self, model: &FactorizedIsing, num_sweeps: usize, alpha_rad: f64) {
        self.assert_model(model);
        let scratch_pool = BoundedScratchPool::new(1);
        self.step_sweeps_with_pool(model, num_sweeps, alpha_rad, &scratch_pool, W);
        if num_sweeps > 0 && self.ray_res_stale {
            let mut scratch = scratch_pool.checkout(|| {
                ResidualBlockScratch::<4>::new_with_lane_cap(model.num_meas, model.num_vars, W)
            });
            self.rebuild_ray_residual_f64_with_scratch(model, &mut scratch);
        }
    }

    pub(super) fn step_sweeps_with_pool(
        &mut self,
        model: &FactorizedIsing,
        num_sweeps: usize,
        alpha_rad: f64,
        scratch_pool: &BoundedScratchPool<ResidualBlockScratch<4>>,
        lane_cap: usize,
    ) {
        self.assert_model(model);
        assert_eq!(self.q.len(), model.num_vars);
        assert_eq!(self.ray_res.len(), model.num_meas);
        if num_sweeps == 0 {
            return;
        }
        if self.ray_res_stale {
            let mut scratch = scratch_pool.checkout(|| {
                ResidualBlockScratch::<4>::new_with_lane_cap(
                    model.num_meas,
                    model.num_vars,
                    lane_cap,
                )
            });
            self.rebuild_ray_residual_f64_with_scratch(model, &mut scratch);
        }
        let shadows = model.f32_shadows();
        let coeff_v = V::splat((-0.25 * model.mu * model.mu) as f32);
        let alpha_eff = (alpha_rad / model.field_scale.max(1e-15)) as f32;
        let alpha_eff_v = V::splat(alpha_eff);
        let inv_alpha_eff_v = V::splat(if alpha_eff > 1e-30 {
            1.0_f32 / alpha_eff
        } else {
            f32::INFINITY
        });
        let one_v = V::splat(1.0);
        let zero_v = V::splat(0.0);
        let eps_sq_v = V::splat(1e-12);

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
                    let a = V::splat(shadows.values_f32[k]);
                    let rm = self.ray_res[m];
                    d0 = d0.fma(a, rm[0]);
                    d1 = d1.fma(a, rm[1]);
                    d2 = d2.fma(a, rm[2]);
                    d3 = d3.fma(a, rm[3]);
                }
                let di = V::splat(shadows.col_norm_sq_f32[i]);
                let h_i = V::splat(shadows.ising_field_f32[i]);
                let mut f0 = h_i.fma(coeff_v, d0.fms(di, old_q[0]));
                let mut f1 = coeff_v.mul(d1);
                let mut f2 = coeff_v.mul(d2);
                let mut f3 = coeff_v.mul(d3);
                let rlo = model.reg_offsets[i] as usize;
                let rhi = model.reg_offsets[i + 1] as usize;
                for e in rlo..rhi {
                    let j = model.reg_nbr[e] as usize;
                    let wh = V::splat(shadows.reg_w_half_f32[e]);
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

                let a0 = V::select_gt(
                    zero_v,
                    f_dot_q,
                    V::select_gt(eps_sq_v, t_nsq, f0, p0),
                    p0,
                );
                let a1 = V::select_gt(
                    zero_v,
                    f_dot_q,
                    V::select_gt(eps_sq_v, t_nsq, f1, p1),
                    p1,
                );
                let a2 = V::select_gt(
                    zero_v,
                    f_dot_q,
                    V::select_gt(eps_sq_v, t_nsq, f2, p2),
                    p2,
                );
                let a3 = V::select_gt(
                    zero_v,
                    f_dot_q,
                    V::select_gt(eps_sq_v, t_nsq, f3, p3),
                    p3,
                );

                let w0 = V::select_gt(f_dot_q, inv_alpha_eff_v, f0, a0);
                let w1 = V::select_gt(f_dot_q, inv_alpha_eff_v, f1, a1);
                let w2 = V::select_gt(f_dot_q, inv_alpha_eff_v, f2, a2);
                let w3 = V::select_gt(f_dot_q, inv_alpha_eff_v, f3, a3);

                let nsq = w0.mul(w0).fma(w1, w1).fma(w2, w2).fma(w3, w3);
                let safe_nsq = V::select_gt(nsq, eps_sq_v, nsq, one_v);
                let inv = safe_nsq.rsqrt_nr1();
                let nq0 = V::select_gt(nsq, eps_sq_v, w0.mul(inv), old_q[0]);
                let nq1 = V::select_gt(nsq, eps_sq_v, w1.mul(inv), old_q[1]);
                let nq2 = V::select_gt(nsq, eps_sq_v, w2.mul(inv), old_q[2]);
                let nq3 = V::select_gt(nsq, eps_sq_v, w3.mul(inv), old_q[3]);

                let dq0 = nq0.sub(old_q[0]);
                let dq1 = nq1.sub(old_q[1]);
                let dq2 = nq2.sub(old_q[2]);
                let dq3 = nq3.sub(old_q[3]);
                self.q[i] = [nq0, nq1, nq2, nq3];
                for k in lo..hi {
                    let m = model.row_idx[k] as usize;
                    let a = V::splat(shadows.values_f32[k]);
                    let rm = &mut self.ray_res[m];
                    rm[0] = rm[0].fma(a, dq0);
                    rm[1] = rm[1].fma(a, dq1);
                    rm[2] = rm[2].fma(a, dq2);
                    rm[3] = rm[3].fma(a, dq3);
                }
            }

            self.sweep_idx += 1;
            if local_sw + 1 == num_sweeps {
                self.normalize_state_f64();
                self.ray_res_stale = true;
            } else if self.sweep_idx % F32_REFRESH_PERIOD == 0 {
                let mut scratch = scratch_pool.checkout(|| {
                    ResidualBlockScratch::<4>::new_with_lane_cap(
                        model.num_meas,
                        model.num_vars,
                        lane_cap,
                    )
                });
                self.refresh_ray_residual_f64_with_scratch(model, &mut scratch);
            }
        }
    }
}

pub(super) enum AdaptiveBatchS1 {
    W1(FactorizedBatchS1F32W1),
    W2(FactorizedBatchS1F32W2),
    W4(FactorizedBatchS1F32W4),
    W8(FactorizedBatchS1F32),
}

impl AdaptiveBatchS1 {
    pub(super) fn new_with_width(
        model: &FactorizedIsing,
        width: usize,
        batch_seed: u64,
    ) -> Self {
        match width {
            1 => Self::W1(FactorizedBatchS1F32W1::new(model, 1, batch_seed)),
            2 => Self::W2(FactorizedBatchS1F32W2::new(model, 2, batch_seed)),
            4 => Self::W4(FactorizedBatchS1F32W4::new(model, 4, batch_seed)),
            8 => Self::W8(FactorizedBatchS1F32::new(model, 8, batch_seed)),
            _ => unreachable!("unsupported factorized S1 batch width {}", width),
        }
    }

    pub(super) fn init_no_rgcx(
        model: &FactorizedIsing,
        width: usize,
        batch_seed: u64,
        lane_seeds: &[u64],
    ) -> (Self, Vec<FactorizedReplica>) {
        match width {
            1 => {
                let (b, r) = init_s1_batch_no_rgcx_w::<F32x1, 1>(model, 1, batch_seed, lane_seeds);
                (Self::W1(b), r)
            }
            2 => {
                let (b, r) = init_s1_batch_no_rgcx_w::<F32x2, 2>(model, 2, batch_seed, lane_seeds);
                (Self::W2(b), r)
            }
            4 => {
                let (b, r) = init_s1_batch_no_rgcx_w::<F32x4, 4>(model, 4, batch_seed, lane_seeds);
                (Self::W4(b), r)
            }
            8 => {
                let (b, r) = init_s1_batch_no_rgcx_w::<F32x8, 8>(model, 8, batch_seed, lane_seeds);
                (Self::W8(b), r)
            }
            _ => unreachable!("unsupported factorized S1 batch width {}", width),
        }
    }

    pub(super) fn step_rgcx(
        &mut self,
        model: &FactorizedIsing,
        rep_chunk: &mut [FactorizedReplica],
        step_len: usize,
        alpha_rad: f64,
        pool: &BoundedScratchPool<ResidualBlockScratch<2>>,
        lane_cap: usize,
    ) {
        let need_pack = rep_chunk
            .iter()
            .any(|rep| matches!(rep.cont, ContState::S1F32 { dirty: true, .. }));
        match self {
            Self::W1(b) => {
                if need_pack {
                    let mut scratch = pool.checkout(|| {
                        ResidualBlockScratch::<2>::new_with_lane_cap(
                            model.num_meas,
                            model.num_vars,
                            lane_cap,
                        )
                    });
                    pack_s1_batch_from_replicas_w(model, b, rep_chunk, &mut scratch);
                }
                b.step_sweeps_with_pool(model, step_len, alpha_rad, pool, lane_cap);
                unpack_s1_batch_into_replicas_w(model, b, rep_chunk);
            }
            Self::W2(b) => {
                if need_pack {
                    let mut scratch = pool.checkout(|| {
                        ResidualBlockScratch::<2>::new_with_lane_cap(
                            model.num_meas,
                            model.num_vars,
                            lane_cap,
                        )
                    });
                    pack_s1_batch_from_replicas_w(model, b, rep_chunk, &mut scratch);
                }
                b.step_sweeps_with_pool(model, step_len, alpha_rad, pool, lane_cap);
                unpack_s1_batch_into_replicas_w(model, b, rep_chunk);
            }
            Self::W4(b) => {
                if need_pack {
                    let mut scratch = pool.checkout(|| {
                        ResidualBlockScratch::<2>::new_with_lane_cap(
                            model.num_meas,
                            model.num_vars,
                            lane_cap,
                        )
                    });
                    pack_s1_batch_from_replicas_w(model, b, rep_chunk, &mut scratch);
                }
                b.step_sweeps_with_pool(model, step_len, alpha_rad, pool, lane_cap);
                unpack_s1_batch_into_replicas_w(model, b, rep_chunk);
            }
            Self::W8(b) => {
                if need_pack {
                    let mut scratch = pool.checkout(|| {
                        ResidualBlockScratch::<2>::new_with_lane_cap(
                            model.num_meas,
                            model.num_vars,
                            lane_cap,
                        )
                    });
                    pack_s1_batch_from_replicas_w(model, b, rep_chunk, &mut scratch);
                }
                b.step_sweeps_with_pool(model, step_len, alpha_rad, pool, lane_cap);
                unpack_s1_batch_into_replicas_w(model, b, rep_chunk);
            }
        }
    }

    pub(super) fn step_no_rgcx(
        &mut self,
        model: &FactorizedIsing,
        rep_chunk: &mut [FactorizedReplica],
        step_len: usize,
        alpha_rad: f64,
        pool: &BoundedScratchPool<ResidualBlockScratch<2>>,
        lane_cap: usize,
    ) {
        match self {
            Self::W1(b) => {
                b.step_sweeps_with_pool(model, step_len, alpha_rad, pool, lane_cap);
                unpack_s1_batch_binary_into_replicas_w(model, b, rep_chunk);
            }
            Self::W2(b) => {
                b.step_sweeps_with_pool(model, step_len, alpha_rad, pool, lane_cap);
                unpack_s1_batch_binary_into_replicas_w(model, b, rep_chunk);
            }
            Self::W4(b) => {
                b.step_sweeps_with_pool(model, step_len, alpha_rad, pool, lane_cap);
                unpack_s1_batch_binary_into_replicas_w(model, b, rep_chunk);
            }
            Self::W8(b) => {
                b.step_sweeps_with_pool(model, step_len, alpha_rad, pool, lane_cap);
                unpack_s1_batch_binary_into_replicas_w(model, b, rep_chunk);
            }
        }
    }
}

pub(super) enum AdaptiveBatchS3 {
    W1(FactorizedBatchS3F32W1),
    W2(FactorizedBatchS3F32W2),
    W4(FactorizedBatchS3F32W4),
    W8(FactorizedBatchS3F32),
}

impl AdaptiveBatchS3 {
    pub(super) fn new_with_width(
        model: &FactorizedIsing,
        width: usize,
        batch_seed: u64,
    ) -> Self {
        match width {
            1 => Self::W1(FactorizedBatchS3F32W1::new(model, 1, batch_seed)),
            2 => Self::W2(FactorizedBatchS3F32W2::new(model, 2, batch_seed)),
            4 => Self::W4(FactorizedBatchS3F32W4::new(model, 4, batch_seed)),
            8 => Self::W8(FactorizedBatchS3F32::new(model, 8, batch_seed)),
            _ => unreachable!("unsupported factorized S3 batch width {}", width),
        }
    }

    pub(super) fn init_no_rgcx(
        model: &FactorizedIsing,
        width: usize,
        batch_seed: u64,
        lane_seeds: &[u64],
    ) -> (Self, Vec<FactorizedReplica>) {
        match width {
            1 => {
                let (b, r) = init_s3_batch_no_rgcx_w::<F32x1, 1>(model, 1, batch_seed, lane_seeds);
                (Self::W1(b), r)
            }
            2 => {
                let (b, r) = init_s3_batch_no_rgcx_w::<F32x2, 2>(model, 2, batch_seed, lane_seeds);
                (Self::W2(b), r)
            }
            4 => {
                let (b, r) = init_s3_batch_no_rgcx_w::<F32x4, 4>(model, 4, batch_seed, lane_seeds);
                (Self::W4(b), r)
            }
            8 => {
                let (b, r) = init_s3_batch_no_rgcx_w::<F32x8, 8>(model, 8, batch_seed, lane_seeds);
                (Self::W8(b), r)
            }
            _ => unreachable!("unsupported factorized S3 batch width {}", width),
        }
    }

    pub(super) fn step_rgcx(
        &mut self,
        model: &FactorizedIsing,
        rep_chunk: &mut [FactorizedReplica],
        step_len: usize,
        alpha_rad: f64,
        pool: &BoundedScratchPool<ResidualBlockScratch<4>>,
        lane_cap: usize,
    ) {
        let need_pack = rep_chunk
            .iter()
            .any(|rep| matches!(rep.cont, ContState::S3F32 { dirty: true, .. }));
        match self {
            Self::W1(b) => {
                if need_pack {
                    let mut scratch = pool.checkout(|| {
                        ResidualBlockScratch::<4>::new_with_lane_cap(
                            model.num_meas,
                            model.num_vars,
                            lane_cap,
                        )
                    });
                    pack_s3_batch_from_replicas_w(model, b, rep_chunk, &mut scratch);
                }
                b.step_sweeps_with_pool(model, step_len, alpha_rad, pool, lane_cap);
                unpack_s3_batch_into_replicas_w(model, b, rep_chunk);
            }
            Self::W2(b) => {
                if need_pack {
                    let mut scratch = pool.checkout(|| {
                        ResidualBlockScratch::<4>::new_with_lane_cap(
                            model.num_meas,
                            model.num_vars,
                            lane_cap,
                        )
                    });
                    pack_s3_batch_from_replicas_w(model, b, rep_chunk, &mut scratch);
                }
                b.step_sweeps_with_pool(model, step_len, alpha_rad, pool, lane_cap);
                unpack_s3_batch_into_replicas_w(model, b, rep_chunk);
            }
            Self::W4(b) => {
                if need_pack {
                    let mut scratch = pool.checkout(|| {
                        ResidualBlockScratch::<4>::new_with_lane_cap(
                            model.num_meas,
                            model.num_vars,
                            lane_cap,
                        )
                    });
                    pack_s3_batch_from_replicas_w(model, b, rep_chunk, &mut scratch);
                }
                b.step_sweeps_with_pool(model, step_len, alpha_rad, pool, lane_cap);
                unpack_s3_batch_into_replicas_w(model, b, rep_chunk);
            }
            Self::W8(b) => {
                if need_pack {
                    let mut scratch = pool.checkout(|| {
                        ResidualBlockScratch::<4>::new_with_lane_cap(
                            model.num_meas,
                            model.num_vars,
                            lane_cap,
                        )
                    });
                    pack_s3_batch_from_replicas_w(model, b, rep_chunk, &mut scratch);
                }
                b.step_sweeps_with_pool(model, step_len, alpha_rad, pool, lane_cap);
                unpack_s3_batch_into_replicas_w(model, b, rep_chunk);
            }
        }
    }

    pub(super) fn step_no_rgcx(
        &mut self,
        model: &FactorizedIsing,
        rep_chunk: &mut [FactorizedReplica],
        step_len: usize,
        alpha_rad: f64,
        pool: &BoundedScratchPool<ResidualBlockScratch<4>>,
        lane_cap: usize,
    ) {
        match self {
            Self::W1(b) => {
                b.step_sweeps_with_pool(model, step_len, alpha_rad, pool, lane_cap);
                unpack_s3_batch_binary_into_replicas_w(model, b, rep_chunk);
            }
            Self::W2(b) => {
                b.step_sweeps_with_pool(model, step_len, alpha_rad, pool, lane_cap);
                unpack_s3_batch_binary_into_replicas_w(model, b, rep_chunk);
            }
            Self::W4(b) => {
                b.step_sweeps_with_pool(model, step_len, alpha_rad, pool, lane_cap);
                unpack_s3_batch_binary_into_replicas_w(model, b, rep_chunk);
            }
            Self::W8(b) => {
                b.step_sweeps_with_pool(model, step_len, alpha_rad, pool, lane_cap);
                unpack_s3_batch_binary_into_replicas_w(model, b, rep_chunk);
            }
        }
    }
}

pub(super) fn init_s1_batch_no_rgcx_w<V: FactorizedVecF32, const W: usize>(
    model: &FactorizedIsing,
    active: usize,
    batch_seed: u64,
    lane_seeds: &[u64],
) -> (FactorizedBatchS1<V, W>, Vec<FactorizedReplica>) {
    let n = model.num_vars;
    let mut batch = FactorizedBatchS1::<V, W>::new(model, active, batch_seed);
    let dist = Uniform::new(0.0_f64, 2.0 * std::f64::consts::PI).expect("valid uniform range");
    let mut lane_rngs: Vec<ChaCha8Rng> = lane_seeds
        .iter()
        .take(active)
        .map(|&s| ChaCha8Rng::seed_from_u64(s))
        .collect();
    let mut xs: Vec<Vec<u8>> = (0..active).map(|_| vec![0u8; n]).collect();
    for (i, slot) in batch.u.iter_mut().enumerate() {
        let mut a0 = [1.0_f32; W];
        let mut a1 = [0.0_f32; W];
        for l in 0..active {
            let ang = dist.sample(&mut lane_rngs[l]);
            let (s, c) = ang.sin_cos();
            a0[l] = c as f32;
            a1[l] = s as f32;
            xs[l][i] = u8::from(c >= 0.0);
        }
        slot[0] = V::load_slice(&a0);
        slot[1] = V::load_slice(&a1);
    }
    batch.normalize_state_f64();
    batch.ray_res_stale = true;
    let reps = xs
        .into_iter()
        .zip(lane_rngs)
        .map(|(x, rng)| {
            let res = model.compute_scalar_residual(&x);
            let energy = model.eval_binary_from_residual_raw(&x, &res).total;
            let best_x = x.clone();
            FactorizedReplica {
                x,
                res,
                energy,
                best_x,
                best_energy: energy,
                order: Vec::new(),
                rng,
                cont: ContState::None,
                sweep_idx: 0,
                res_dirty: false,
            }
        })
        .collect();
    (batch, reps)
}

pub(super) fn init_s3_batch_no_rgcx_w<V: FactorizedVecF32, const W: usize>(
    model: &FactorizedIsing,
    active: usize,
    batch_seed: u64,
    lane_seeds: &[u64],
) -> (FactorizedBatchS3<V, W>, Vec<FactorizedReplica>) {
    let n = model.num_vars;
    let mut batch = FactorizedBatchS3::<V, W>::new(model, active, batch_seed);
    let mut lane_rngs: Vec<ChaCha8Rng> = lane_seeds
        .iter()
        .take(active)
        .map(|&s| ChaCha8Rng::seed_from_u64(s))
        .collect();
    let mut xs: Vec<Vec<u8>> = (0..active).map(|_| vec![0u8; n]).collect();
    for (i, slot) in batch.q.iter_mut().enumerate() {
        let mut a0 = [1.0_f32; W];
        let mut a1 = [0.0_f32; W];
        let mut a2 = [0.0_f32; W];
        let mut a3 = [0.0_f32; W];
        for l in 0..active {
            let v = random_unit_4d(&mut lane_rngs[l]);
            a0[l] = v[0] as f32;
            a1[l] = v[1] as f32;
            a2[l] = v[2] as f32;
            a3[l] = v[3] as f32;
            xs[l][i] = u8::from(v[0] >= 0.0);
        }
        slot[0] = V::load_slice(&a0);
        slot[1] = V::load_slice(&a1);
        slot[2] = V::load_slice(&a2);
        slot[3] = V::load_slice(&a3);
    }
    batch.normalize_state_f64();
    batch.ray_res_stale = true;
    let reps = xs
        .into_iter()
        .zip(lane_rngs)
        .map(|(x, rng)| {
            let res = model.compute_scalar_residual(&x);
            let energy = model.eval_binary_from_residual_raw(&x, &res).total;
            let best_x = x.clone();
            FactorizedReplica {
                x,
                res,
                energy,
                best_x,
                best_energy: energy,
                order: Vec::new(),
                rng,
                cont: ContState::None,
                sweep_idx: 0,
                res_dirty: false,
            }
        })
        .collect();
    (batch, reps)
}

pub(super) fn pack_s1_batch_from_replicas_w<V: FactorizedVecF32, const W: usize>(
    model: &FactorizedIsing,
    batch: &mut FactorizedBatchS1<V, W>,
    rep_chunk: &mut [FactorizedReplica],
    scratch: &mut ResidualBlockScratch<2>,
) {
    let mut slices: Vec<&[[f32; 2]]> = Vec::with_capacity(rep_chunk.len());
    for rep in rep_chunk.iter() {
        if let ContState::S1F32 { u, .. } = &rep.cont {
            slices.push(u.as_slice());
        }
    }
    batch.pack_from_f32_slices_with_scratch(model, &slices, scratch);
    for rep in rep_chunk.iter_mut() {
        if let ContState::S1F32 { dirty, .. } = &mut rep.cont {
            *dirty = false;
        }
    }
}

pub(super) fn unpack_s1_batch_into_replicas_w<V: FactorizedVecF32, const W: usize>(
    model: &FactorizedIsing,
    batch: &FactorizedBatchS1<V, W>,
    rep_chunk: &mut [FactorizedReplica],
) {
    let n = model.num_vars;
    {
        let mut dst: Vec<&mut [[f32; 2]]> = Vec::with_capacity(rep_chunk.len());
        for rep in rep_chunk.iter_mut() {
            if let ContState::S1F32 { u, .. } = &mut rep.cont {
                dst.push(u.as_mut_slice());
            }
        }
        batch.unpack_into_f32_slices(&mut dst);
    }
    for rep in rep_chunk.iter_mut() {
        if let ContState::S1F32 { u, .. } = &rep.cont {
            for (xi, ui) in rep.x.iter_mut().zip(u.iter()).take(n) {
                *xi = u8::from(ui[0] >= 0.0);
            }
        }
        model.refresh_scalar_residual_raw(&rep.x, &mut rep.res);
        rep.energy = model.eval_binary_from_residual_raw(&rep.x, &rep.res).total;
        if rep.energy < rep.best_energy {
            rep.best_energy = rep.energy;
            rep.best_x.clone_from(&rep.x);
        }
    }
}

pub(super) fn unpack_s1_batch_binary_into_replicas_w<V: FactorizedVecF32, const W: usize>(
    model: &FactorizedIsing,
    batch: &FactorizedBatchS1<V, W>,
    rep_chunk: &mut [FactorizedReplica],
) {
    let count = rep_chunk.len().min(batch.active_lanes);
    for (i, node) in batch.u.iter().enumerate() {
        let mut a0 = [0.0_f32; W];
        node[0].store_slice(&mut a0);
        for (l, rep) in rep_chunk.iter_mut().take(count).enumerate() {
            rep.x[i] = u8::from(a0[l] >= 0.0);
        }
    }
    for rep in rep_chunk.iter_mut().take(count) {
        model.refresh_scalar_residual_raw(&rep.x, &mut rep.res);
        rep.energy = model.eval_binary_from_residual_raw(&rep.x, &rep.res).total;
        if rep.energy < rep.best_energy {
            rep.best_energy = rep.energy;
            rep.best_x.clone_from(&rep.x);
        }
    }
}

pub(super) fn pack_s3_batch_from_replicas_w<V: FactorizedVecF32, const W: usize>(
    model: &FactorizedIsing,
    batch: &mut FactorizedBatchS3<V, W>,
    rep_chunk: &mut [FactorizedReplica],
    scratch: &mut ResidualBlockScratch<4>,
) {
    let mut slices: Vec<&[[f32; 4]]> = Vec::with_capacity(rep_chunk.len());
    for rep in rep_chunk.iter() {
        if let ContState::S3F32 { q, .. } = &rep.cont {
            slices.push(q.as_slice());
        }
    }
    batch.pack_from_f32_slices_with_scratch(model, &slices, scratch);
    for rep in rep_chunk.iter_mut() {
        if let ContState::S3F32 { dirty, .. } = &mut rep.cont {
            *dirty = false;
        }
    }
}

pub(super) fn unpack_s3_batch_into_replicas_w<V: FactorizedVecF32, const W: usize>(
    model: &FactorizedIsing,
    batch: &FactorizedBatchS3<V, W>,
    rep_chunk: &mut [FactorizedReplica],
) {
    let n = model.num_vars;
    {
        let mut dst: Vec<&mut [[f32; 4]]> = Vec::with_capacity(rep_chunk.len());
        for rep in rep_chunk.iter_mut() {
            if let ContState::S3F32 { q, .. } = &mut rep.cont {
                dst.push(q.as_mut_slice());
            }
        }
        batch.unpack_into_f32_slices(&mut dst);
    }
    for rep in rep_chunk.iter_mut() {
        if let ContState::S3F32 { q, .. } = &rep.cont {
            for (xi, qi) in rep.x.iter_mut().zip(q.iter()).take(n) {
                *xi = u8::from(qi[0] >= 0.0);
            }
        }
        model.refresh_scalar_residual_raw(&rep.x, &mut rep.res);
        rep.energy = model.eval_binary_from_residual_raw(&rep.x, &rep.res).total;
        if rep.energy < rep.best_energy {
            rep.best_energy = rep.energy;
            rep.best_x.clone_from(&rep.x);
        }
    }
}

pub(super) fn unpack_s3_batch_binary_into_replicas_w<V: FactorizedVecF32, const W: usize>(
    model: &FactorizedIsing,
    batch: &FactorizedBatchS3<V, W>,
    rep_chunk: &mut [FactorizedReplica],
) {
    let count = rep_chunk.len().min(batch.active_lanes);
    for (i, node) in batch.q.iter().enumerate() {
        let mut a0 = [0.0_f32; W];
        node[0].store_slice(&mut a0);
        for (l, rep) in rep_chunk.iter_mut().take(count).enumerate() {
            rep.x[i] = u8::from(a0[l] >= 0.0);
        }
    }
    for rep in rep_chunk.iter_mut().take(count) {
        model.refresh_scalar_residual_raw(&rep.x, &mut rep.res);
        rep.energy = model.eval_binary_from_residual_raw(&rep.x, &rep.res).total;
        if rep.energy < rep.best_energy {
            rep.best_energy = rep.energy;
            rep.best_x.clone_from(&rep.x);
        }
    }
}

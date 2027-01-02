use crate::rgcx::{build_butterfly_rounds, PairSchedule};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal, Uniform};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::BinaryHeap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::ops::{Deref, DerefMut};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Instant;

static NEXT_FACTORIZED_MODEL_ID: AtomicU64 = AtomicU64::new(1);

pub const PLF_MAGIC: &[u8; 8] = b"PLFACT01";
const REFRESH_PERIOD: usize = 16;
const F32_REFRESH_PERIOD: usize = 8;
const MAX_PLF_ELEMS: u64 = 1_000_000_000;
pub const FACTORIZED_RAM_BUDGET_BYTES: usize = 4 * 1024 * 1024 * 1024;
pub const FACTORIZED_RESIDUAL_BLOCK_ROWS: usize = 65_536;
const F64_SCRATCH_RAM_BUDGET_BYTES: usize = 512 * 1024 * 1024;
const MAX_RESIDUAL_CURSOR_BYTES: usize = F64_SCRATCH_RAM_BUDGET_BYTES / 2;
const MAX_LINEAR_CURSOR_BLOCKS: usize = 32;
const SCRATCH_MUTEX_RELEASE_THRESHOLD: usize = 16_384;

#[cfg(target_arch = "aarch64")]
mod simd_f32 {
    use core::arch::aarch64::*;

    pub trait FactorizedVecF32: Copy + Send + Sync {
        const LANES: usize;
        type LaneArray: AsRef<[f32]> + AsMut<[f32]> + Default + Copy;
        fn splat(x: f32) -> Self;
        fn load_slice(a: &[f32]) -> Self;
        fn store_slice(self, out: &mut [f32]);
        fn sub(self, rhs: Self) -> Self;
        fn mul(self, rhs: Self) -> Self;
        fn fma(self, a: Self, b: Self) -> Self;
        fn fms(self, a: Self, b: Self) -> Self;
        fn rsqrt_nr1(self) -> Self;
        fn select_gt(lhs: Self, rhs: Self, a: Self, b: Self) -> Self;
    }

    #[derive(Clone, Copy)]
    #[repr(transparent)]
    pub struct F32x1(pub f32);

    impl FactorizedVecF32 for F32x1 {
        const LANES: usize = 1;
        type LaneArray = [f32; 1];

        #[inline(always)]
        fn splat(x: f32) -> Self {
            Self(x)
        }

        #[inline(always)]
        fn load_slice(a: &[f32]) -> Self {
            Self(a[0])
        }

        #[inline(always)]
        fn store_slice(self, out: &mut [f32]) {
            out[0] = self.0;
        }

        #[inline(always)]
        fn sub(self, rhs: Self) -> Self {
            Self(self.0 - rhs.0)
        }

        #[inline(always)]
        fn mul(self, rhs: Self) -> Self {
            Self(self.0 * rhs.0)
        }

        #[inline(always)]
        fn fma(self, a: Self, b: Self) -> Self {
            Self(a.0.mul_add(b.0, self.0))
        }

        #[inline(always)]
        fn fms(self, a: Self, b: Self) -> Self {
            Self((-a.0).mul_add(b.0, self.0))
        }

        #[inline(always)]
        fn rsqrt_nr1(self) -> Self {
            unsafe {
                let v = vdup_n_f32(self.0);
                let e = vrsqrte_f32(v);
                let r = vmul_f32(e, vrsqrts_f32(v, vmul_f32(e, e)));
                Self(vget_lane_f32::<0>(r))
            }
        }

        #[inline(always)]
        fn select_gt(lhs: Self, rhs: Self, a: Self, b: Self) -> Self {
            if lhs.0 > rhs.0 {
                a
            } else {
                b
            }
        }
    }

    #[derive(Clone, Copy)]
    #[repr(transparent)]
    pub struct F32x2(pub float32x2_t);

    unsafe impl Send for F32x2 {}
    unsafe impl Sync for F32x2 {}

    impl FactorizedVecF32 for F32x2 {
        const LANES: usize = 2;
        type LaneArray = [f32; 2];

        #[inline(always)]
        fn splat(x: f32) -> Self {
            unsafe { Self(vdup_n_f32(x)) }
        }

        #[inline(always)]
        fn load_slice(a: &[f32]) -> Self {
            assert!(a.len() >= 2);
            unsafe { Self(vld1_f32(a.as_ptr())) }
        }

        #[inline(always)]
        fn store_slice(self, out: &mut [f32]) {
            assert!(out.len() >= 2);
            unsafe { vst1_f32(out.as_mut_ptr(), self.0) }
        }

        #[inline(always)]
        fn sub(self, rhs: Self) -> Self {
            unsafe { Self(vsub_f32(self.0, rhs.0)) }
        }

        #[inline(always)]
        fn mul(self, rhs: Self) -> Self {
            unsafe { Self(vmul_f32(self.0, rhs.0)) }
        }

        #[inline(always)]
        fn fma(self, a: Self, b: Self) -> Self {
            unsafe { Self(vfma_f32(self.0, a.0, b.0)) }
        }

        #[inline(always)]
        fn fms(self, a: Self, b: Self) -> Self {
            unsafe { Self(vfms_f32(self.0, a.0, b.0)) }
        }

        #[inline(always)]
        fn rsqrt_nr1(self) -> Self {
            unsafe {
                let e = vrsqrte_f32(self.0);
                Self(vmul_f32(e, vrsqrts_f32(self.0, vmul_f32(e, e))))
            }
        }

        #[inline(always)]
        fn select_gt(lhs: Self, rhs: Self, a: Self, b: Self) -> Self {
            unsafe {
                let m = vcgt_f32(lhs.0, rhs.0);
                Self(vbsl_f32(m, a.0, b.0))
            }
        }
    }

    #[derive(Clone, Copy)]
    #[repr(transparent)]
    pub struct F32x4(pub float32x4_t);

    unsafe impl Send for F32x4 {}
    unsafe impl Sync for F32x4 {}

    impl FactorizedVecF32 for F32x4 {
        const LANES: usize = 4;
        type LaneArray = [f32; 4];

        #[inline(always)]
        fn splat(x: f32) -> Self {
            unsafe { Self(vdupq_n_f32(x)) }
        }

        #[inline(always)]
        fn load_slice(a: &[f32]) -> Self {
            assert!(a.len() >= 4);
            unsafe { Self(vld1q_f32(a.as_ptr())) }
        }

        #[inline(always)]
        fn store_slice(self, out: &mut [f32]) {
            assert!(out.len() >= 4);
            unsafe { vst1q_f32(out.as_mut_ptr(), self.0) }
        }

        #[inline(always)]
        fn sub(self, rhs: Self) -> Self {
            unsafe { Self(vsubq_f32(self.0, rhs.0)) }
        }

        #[inline(always)]
        fn mul(self, rhs: Self) -> Self {
            unsafe { Self(vmulq_f32(self.0, rhs.0)) }
        }

        #[inline(always)]
        fn fma(self, a: Self, b: Self) -> Self {
            unsafe { Self(vfmaq_f32(self.0, a.0, b.0)) }
        }

        #[inline(always)]
        fn fms(self, a: Self, b: Self) -> Self {
            unsafe { Self(vfmsq_f32(self.0, a.0, b.0)) }
        }

        #[inline(always)]
        fn rsqrt_nr1(self) -> Self {
            unsafe {
                let e = vrsqrteq_f32(self.0);
                Self(vmulq_f32(e, vrsqrtsq_f32(self.0, vmulq_f32(e, e))))
            }
        }

        #[inline(always)]
        fn select_gt(lhs: Self, rhs: Self, a: Self, b: Self) -> Self {
            unsafe {
                let m = vcgtq_f32(lhs.0, rhs.0);
                Self(vbslq_f32(m, a.0, b.0))
            }
        }
    }

    #[derive(Clone, Copy)]
    #[repr(C, align(32))]
    pub struct F32x8(pub float32x4_t, pub float32x4_t);

    unsafe impl Send for F32x8 {}
    unsafe impl Sync for F32x8 {}

    impl FactorizedVecF32 for F32x8 {
        const LANES: usize = 8;
        type LaneArray = [f32; 8];

        #[inline(always)]
        fn splat(x: f32) -> Self {
            unsafe {
                let v = vdupq_n_f32(x);
                Self(v, v)
            }
        }

        #[inline(always)]
        fn load_slice(a: &[f32]) -> Self {
            assert!(a.len() >= 8);
            unsafe { Self(vld1q_f32(a.as_ptr()), vld1q_f32(a.as_ptr().add(4))) }
        }

        #[inline(always)]
        fn store_slice(self, out: &mut [f32]) {
            assert!(out.len() >= 8);
            unsafe {
                vst1q_f32(out.as_mut_ptr(), self.0);
                vst1q_f32(out.as_mut_ptr().add(4), self.1);
            }
        }

        #[inline(always)]
        fn sub(self, rhs: Self) -> Self {
            unsafe { Self(vsubq_f32(self.0, rhs.0), vsubq_f32(self.1, rhs.1)) }
        }

        #[inline(always)]
        fn mul(self, rhs: Self) -> Self {
            unsafe { Self(vmulq_f32(self.0, rhs.0), vmulq_f32(self.1, rhs.1)) }
        }

        #[inline(always)]
        fn fma(self, a: Self, b: Self) -> Self {
            unsafe {
                Self(
                    vfmaq_f32(self.0, a.0, b.0),
                    vfmaq_f32(self.1, a.1, b.1),
                )
            }
        }

        #[inline(always)]
        fn fms(self, a: Self, b: Self) -> Self {
            unsafe {
                Self(
                    vfmsq_f32(self.0, a.0, b.0),
                    vfmsq_f32(self.1, a.1, b.1),
                )
            }
        }

        #[inline(always)]
        fn rsqrt_nr1(self) -> Self {
            unsafe {
                let e0 = vrsqrteq_f32(self.0);
                let r0 = vmulq_f32(e0, vrsqrtsq_f32(self.0, vmulq_f32(e0, e0)));
                let e1 = vrsqrteq_f32(self.1);
                let r1 = vmulq_f32(e1, vrsqrtsq_f32(self.1, vmulq_f32(e1, e1)));
                Self(r0, r1)
            }
        }

        #[inline(always)]
        fn select_gt(lhs: Self, rhs: Self, a: Self, b: Self) -> Self {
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
    pub trait FactorizedVecF32: Copy + Send + Sync {
        const LANES: usize;
        type LaneArray: AsRef<[f32]> + AsMut<[f32]> + Default + Copy;
        fn splat(x: f32) -> Self;
        fn load_slice(a: &[f32]) -> Self;
        fn store_slice(self, out: &mut [f32]);
        fn sub(self, rhs: Self) -> Self;
        fn mul(self, rhs: Self) -> Self;
        fn fma(self, a: Self, b: Self) -> Self;
        fn fms(self, a: Self, b: Self) -> Self;
        fn rsqrt_nr1(self) -> Self;
        fn select_gt(lhs: Self, rhs: Self, a: Self, b: Self) -> Self;
    }

    #[derive(Clone, Copy)]
    #[repr(transparent)]
    pub struct F32x1(pub f32);

    impl FactorizedVecF32 for F32x1 {
        const LANES: usize = 1;
        type LaneArray = [f32; 1];

        #[inline(always)]
        fn splat(x: f32) -> Self {
            Self(x)
        }

        #[inline(always)]
        fn load_slice(a: &[f32]) -> Self {
            Self(a[0])
        }

        #[inline(always)]
        fn store_slice(self, out: &mut [f32]) {
            out[0] = self.0;
        }

        #[inline(always)]
        fn sub(self, rhs: Self) -> Self {
            Self(self.0 - rhs.0)
        }

        #[inline(always)]
        fn mul(self, rhs: Self) -> Self {
            Self(self.0 * rhs.0)
        }

        #[inline(always)]
        fn fma(self, a: Self, b: Self) -> Self {
            Self(a.0.mul_add(b.0, self.0))
        }

        #[inline(always)]
        fn fms(self, a: Self, b: Self) -> Self {
            Self((-a.0).mul_add(b.0, self.0))
        }

        #[inline(always)]
        fn rsqrt_nr1(self) -> Self {
            Self(1.0_f32 / self.0.sqrt())
        }

        #[inline(always)]
        fn select_gt(lhs: Self, rhs: Self, a: Self, b: Self) -> Self {
            if lhs.0 > rhs.0 {
                a
            } else {
                b
            }
        }
    }

    #[derive(Clone, Copy)]
    #[repr(C, align(8))]
    pub struct F32x2(pub [f32; 2]);

    impl FactorizedVecF32 for F32x2 {
        const LANES: usize = 2;
        type LaneArray = [f32; 2];

        #[inline(always)]
        fn splat(x: f32) -> Self {
            Self([x; 2])
        }

        #[inline(always)]
        fn load_slice(a: &[f32]) -> Self {
            Self([a[0], a[1]])
        }

        #[inline(always)]
        fn store_slice(self, out: &mut [f32]) {
            out[0] = self.0[0];
            out[1] = self.0[1];
        }

        #[inline(always)]
        fn sub(self, rhs: Self) -> Self {
            Self(std::array::from_fn(|k| self.0[k] - rhs.0[k]))
        }

        #[inline(always)]
        fn mul(self, rhs: Self) -> Self {
            Self(std::array::from_fn(|k| self.0[k] * rhs.0[k]))
        }

        #[inline(always)]
        fn fma(self, a: Self, b: Self) -> Self {
            Self(std::array::from_fn(|k| a.0[k].mul_add(b.0[k], self.0[k])))
        }

        #[inline(always)]
        fn fms(self, a: Self, b: Self) -> Self {
            Self(std::array::from_fn(|k| (-a.0[k]).mul_add(b.0[k], self.0[k])))
        }

        #[inline(always)]
        fn rsqrt_nr1(self) -> Self {
            Self(std::array::from_fn(|k| 1.0_f32 / self.0[k].sqrt()))
        }

        #[inline(always)]
        fn select_gt(lhs: Self, rhs: Self, a: Self, b: Self) -> Self {
            Self(std::array::from_fn(|k| {
                if lhs.0[k] > rhs.0[k] {
                    a.0[k]
                } else {
                    b.0[k]
                }
            }))
        }
    }

    #[derive(Clone, Copy)]
    #[repr(C, align(16))]
    pub struct F32x4(pub [f32; 4]);

    impl FactorizedVecF32 for F32x4 {
        const LANES: usize = 4;
        type LaneArray = [f32; 4];

        #[inline(always)]
        fn splat(x: f32) -> Self {
            Self([x; 4])
        }

        #[inline(always)]
        fn load_slice(a: &[f32]) -> Self {
            Self([a[0], a[1], a[2], a[3]])
        }

        #[inline(always)]
        fn store_slice(self, out: &mut [f32]) {
            out[..4].copy_from_slice(&self.0);
        }

        #[inline(always)]
        fn sub(self, rhs: Self) -> Self {
            Self(std::array::from_fn(|k| self.0[k] - rhs.0[k]))
        }

        #[inline(always)]
        fn mul(self, rhs: Self) -> Self {
            Self(std::array::from_fn(|k| self.0[k] * rhs.0[k]))
        }

        #[inline(always)]
        fn fma(self, a: Self, b: Self) -> Self {
            Self(std::array::from_fn(|k| a.0[k].mul_add(b.0[k], self.0[k])))
        }

        #[inline(always)]
        fn fms(self, a: Self, b: Self) -> Self {
            Self(std::array::from_fn(|k| (-a.0[k]).mul_add(b.0[k], self.0[k])))
        }

        #[inline(always)]
        fn rsqrt_nr1(self) -> Self {
            Self(std::array::from_fn(|k| 1.0_f32 / self.0[k].sqrt()))
        }

        #[inline(always)]
        fn select_gt(lhs: Self, rhs: Self, a: Self, b: Self) -> Self {
            Self(std::array::from_fn(|k| {
                if lhs.0[k] > rhs.0[k] {
                    a.0[k]
                } else {
                    b.0[k]
                }
            }))
        }
    }

    #[derive(Clone, Copy)]
    #[repr(C, align(32))]
    pub struct F32x8(pub [f32; 8]);

    impl FactorizedVecF32 for F32x8 {
        const LANES: usize = 8;
        type LaneArray = [f32; 8];

        #[inline(always)]
        fn splat(x: f32) -> Self {
            Self([x; 8])
        }

        #[inline(always)]
        fn load_slice(a: &[f32]) -> Self {
            Self([a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]])
        }

        #[inline(always)]
        fn store_slice(self, out: &mut [f32]) {
            out[..8].copy_from_slice(&self.0);
        }

        #[inline(always)]
        fn sub(self, rhs: Self) -> Self {
            Self(std::array::from_fn(|k| self.0[k] - rhs.0[k]))
        }

        #[inline(always)]
        fn mul(self, rhs: Self) -> Self {
            Self(std::array::from_fn(|k| self.0[k] * rhs.0[k]))
        }

        #[inline(always)]
        fn fma(self, a: Self, b: Self) -> Self {
            Self(std::array::from_fn(|k| a.0[k].mul_add(b.0[k], self.0[k])))
        }

        #[inline(always)]
        fn fms(self, a: Self, b: Self) -> Self {
            Self(std::array::from_fn(|k| (-a.0[k]).mul_add(b.0[k], self.0[k])))
        }

        #[inline(always)]
        fn rsqrt_nr1(self) -> Self {
            Self(std::array::from_fn(|k| 1.0_f32 / self.0[k].sqrt()))
        }

        #[inline(always)]
        fn select_gt(lhs: Self, rhs: Self, a: Self, b: Self) -> Self {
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

pub use simd_f32::{F32x1, F32x2, F32x4, F32x8, FactorizedVecF32};

fn decompose_batch_specs(replicas: usize) -> Vec<(usize, usize)> {
    let mut specs = Vec::new();
    let mut start = 0usize;
    let n8 = replicas / 8;
    for _ in 0..n8 {
        specs.push((start, 8));
        start += 8;
    }
    let rem = replicas & 7;
    if (rem & 4) != 0 {
        specs.push((start, 4));
        start += 4;
    }
    if (rem & 2) != 0 {
        specs.push((start, 2));
        start += 2;
    }
    if (rem & 1) != 0 {
        specs.push((start, 1));
    }
    specs
}

fn decompose_batch_count(replicas: usize) -> usize {
    let n8 = replicas / 8;
    let rem = replicas & 7;
    n8 + usize::from((rem & 4) != 0)
        + usize::from((rem & 2) != 0)
        + usize::from((rem & 1) != 0)
}

fn max_decomposed_batch_width(replicas: usize) -> usize {
    if replicas >= 8 {
        8
    } else if replicas >= 4 {
        4
    } else if replicas >= 2 {
        2
    } else {
        1
    }
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FactorizedPrecision {
    F32,
    F64,
}

struct ResidualScratchPlan {
    buf_rows: usize,
    use_cursor: bool,
    use_buckets: bool,
    num_blocks: usize,
}

fn plan_residual_scratch(
    num_meas: usize,
    num_vars: usize,
    elem_bytes: usize,
    block_rows_cap: usize,
) -> ResidualScratchPlan {
    if num_meas == 0 {
        return ResidualScratchPlan {
            buf_rows: 0,
            use_cursor: false,
            use_buckets: false,
            num_blocks: 0,
        };
    }
    let cap = block_rows_cap.max(1);
    let buf_rows = num_meas.min(cap);
    if num_meas <= cap {
        return ResidualScratchPlan {
            buf_rows,
            use_cursor: false,
            use_buckets: false,
            num_blocks: 1,
        };
    }
    let buf_bytes = buf_rows.saturating_mul(elem_bytes);
    let num_blocks = num_meas.div_ceil(cap);
    let u32_bytes = std::mem::size_of::<u32>();
    let cursor_bytes = num_vars.saturating_mul(u32_bytes);
    let use_cursor = num_vars <= u32::MAX as usize
        && cursor_bytes <= MAX_RESIDUAL_CURSOR_BYTES
        && buf_bytes.saturating_add(cursor_bytes) <= F64_SCRATCH_RAM_BUDGET_BYTES;
    let bucket_meta_bytes = num_blocks
        .saturating_add(num_vars.saturating_mul(2))
        .saturating_mul(u32_bytes);
    let total_bucket_meta = cursor_bytes.saturating_add(bucket_meta_bytes);
    let use_buckets = use_cursor
        && num_blocks > MAX_LINEAR_CURSOR_BLOCKS
        && num_vars < u32::MAX as usize
        && total_bucket_meta <= MAX_RESIDUAL_CURSOR_BYTES
        && buf_bytes.saturating_add(total_bucket_meta) <= F64_SCRATCH_RAM_BUDGET_BYTES;
    ResidualScratchPlan {
        buf_rows,
        use_cursor,
        use_buckets,
        num_blocks,
    }
}

pub fn factorized_residual_scratch_slot_bytes(
    num_meas: usize,
    num_vars: usize,
    elem_bytes: usize,
    block_rows_cap: usize,
) -> usize {
    let plan = plan_residual_scratch(num_meas, num_vars, elem_bytes, block_rows_cap);
    if plan.buf_rows == 0 {
        return 0;
    }
    let u32_bytes = std::mem::size_of::<u32>();
    let buf_bytes = plan.buf_rows.saturating_mul(elem_bytes);
    let cursor_bytes = if plan.use_cursor {
        num_vars.saturating_mul(u32_bytes)
    } else {
        0
    };
    let bucket_bytes = if plan.use_buckets {
        plan.num_blocks
            .saturating_add(num_vars.saturating_mul(2))
            .saturating_mul(u32_bytes)
    } else {
        0
    };
    buf_bytes
        .saturating_add(cursor_bytes)
        .saturating_add(bucket_bytes)
}

#[allow(clippy::too_many_arguments)]
pub fn estimate_factorized_working_set_bytes(
    num_vars: usize,
    num_meas: usize,
    nnz: usize,
    num_reg_edges: usize,
    kernel: FactorizedKernel,
    replicas: usize,
    lanes: usize,
    precision: FactorizedPrecision,
    rgcx_enabled: bool,
    scratch_slots: usize,
) -> usize {
    let r = replicas.max(1);
    let rgcx_ws_slots = if rgcx_enabled && r >= 2 {
        scratch_slots.max(1).min((r / 2).max(1))
    } else {
        0
    };
    estimate_factorized_working_set_bytes_with_rgcx_slots(
        num_vars,
        num_meas,
        nnz,
        num_reg_edges,
        kernel,
        replicas,
        lanes,
        precision,
        rgcx_enabled,
        scratch_slots,
        rgcx_ws_slots,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn estimate_factorized_working_set_bytes_with_rgcx_slots(
    num_vars: usize,
    num_meas: usize,
    nnz: usize,
    num_reg_edges: usize,
    kernel: FactorizedKernel,
    replicas: usize,
    lanes: usize,
    precision: FactorizedPrecision,
    rgcx_enabled: bool,
    scratch_slots: usize,
    rgcx_ws_slots: usize,
) -> usize {
    let r = replicas.max(1);
    let use_f32 = precision == FactorizedPrecision::F32
        && matches!(kernel, FactorizedKernel::S1 | FactorizedKernel::S3);
    let rep_base_bytes = r.saturating_mul(
        num_vars
            .saturating_mul(2)
            .saturating_add(num_meas.saturating_mul(8)),
    );
    let dynamics_bytes = if use_f32 {
        let comp = if kernel == FactorizedKernel::S1 {
            2usize
        } else {
            4usize
        };
        let (num_batches, total_lanes, max_batch_width) = if lanes == 8 {
            (
                decompose_batch_count(r),
                r,
                max_decomposed_batch_width(r),
            )
        } else {
            let batch_width = lanes.clamp(1, 8);
            let nb = r.div_ceil(batch_width);
            (nb, nb.saturating_mul(batch_width), batch_width)
        };
        let state_bytes = total_lanes
            .saturating_mul(num_vars.saturating_add(num_meas))
            .saturating_mul(comp.saturating_mul(4));
        let order_bytes = num_batches.saturating_mul(num_vars.saturating_mul(4));
        let batches_bytes = state_bytes.saturating_add(order_bytes);
        let rep_cont_bytes = if rgcx_enabled {
            r.saturating_mul(num_vars.saturating_mul(comp.saturating_mul(4)))
        } else {
            0
        };
        let f64_elem_bytes = comp.saturating_mul(max_batch_width.saturating_mul(8));
        let scratch_slot = factorized_residual_scratch_slot_bytes(
            num_meas,
            num_vars,
            f64_elem_bytes,
            FACTORIZED_RESIDUAL_BLOCK_ROWS,
        );
        let scratch_bytes = scratch_slots.max(1).saturating_mul(scratch_slot);
        let shadows_bytes = nnz
            .saturating_mul(4)
            .saturating_add(num_vars.saturating_mul(8))
            .saturating_add(num_reg_edges.saturating_mul(8));
        batches_bytes
            .saturating_add(rep_cont_bytes)
            .saturating_add(scratch_bytes)
            .saturating_add(shadows_bytes)
    } else {
        let per_rep = match kernel {
            FactorizedKernel::S1 => num_vars
                .saturating_mul(20)
                .saturating_add(num_meas.saturating_mul(16)),
            FactorizedKernel::S3 => num_vars
                .saturating_mul(36)
                .saturating_add(num_meas.saturating_mul(32)),
            FactorizedKernel::Sa => num_vars.saturating_mul(4),
        };
        r.saturating_mul(per_rep)
    };
    let rgcx_bytes = if rgcx_enabled && r >= 2 {
        let order_bytes = r.saturating_mul(std::mem::size_of::<usize>());
        let one_ws = num_vars
            .saturating_mul(7)
            .saturating_add(num_meas.saturating_mul(14));
        let ws_count = rgcx_ws_slots.max(1).min((r / 2).max(1));
        order_bytes.saturating_add(ws_count.saturating_mul(one_ws))
    } else {
        0
    };
    rep_base_bytes
        .saturating_add(dynamics_bytes)
        .saturating_add(rgcx_bytes)
        .max(1)
}

pub fn check_factorized_ram_budget(
    estimated_bytes: usize,
    budget_bytes: usize,
    allow_oversized: bool,
) -> Result<usize, String> {
    if estimated_bytes == 0 {
        return Err("factorized working set estimate must be >= 1 byte".to_string());
    }
    let max_concurrent = budget_bytes / estimated_bytes;
    if max_concurrent == 0 {
        if allow_oversized {
            return Ok(1);
        }
        return Err(format!(
            "factorized estimated working set ({:.1} MiB) exceeds RAM budget ({:.1} MiB); reduce problem size/replicas or allow oversized solve to override",
            (estimated_bytes as f64) / (1024.0 * 1024.0),
            (budget_bytes as f64) / (1024.0 * 1024.0),
        ));
    }
    Ok(max_concurrent)
}

#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Default, Serialize, Deserialize)]
#[repr(transparent)]
#[serde(transparent)]
pub struct FactorizedEnergy(pub f64);

impl FactorizedEnergy {
    #[inline]
    pub const fn raw(self) -> f64 {
        self.0
    }
}

impl std::fmt::Display for FactorizedEnergy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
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

impl FactorizedEnergyBreakdown {
    #[inline]
    pub fn total_energy(&self) -> FactorizedEnergy {
        FactorizedEnergy(self.total)
    }
}

#[derive(Debug, Clone)]
pub struct ExplicitIsingQubo {
    pub num_vars: usize,
    pub edges: Vec<(u32, u32, f64)>,
    pub fields: Vec<f64>,
    pub const_offset: f64,
}

impl ExplicitIsingQubo {
    pub fn from_graph(graph: &crate::graph::Graph) -> Self {
        let num_vars = graph.num_nodes();
        let edges = graph
            .edges()
            .iter()
            .map(|&(u, v, w)| (u, v, w as f64))
            .collect();
        let mut fields = vec![0.0f64; num_vars];
        for (i, &h) in graph.fields().iter().enumerate() {
            fields[i] = -(h as f64);
        }
        Self {
            num_vars,
            edges,
            fields,
            const_offset: 0.0,
        }
    }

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

    #[inline]
    pub fn eval_binary_energy(&self, x: &[u8]) -> FactorizedEnergy {
        FactorizedEnergy(self.eval_binary(x))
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
struct FactorizedF32Shadows {
    values_f32: Vec<f32>,
    col_norm_sq_f32: Vec<f32>,
    ising_field_f32: Vec<f32>,
    reg_w_half_f32: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct BinaryCandidate<'a> {
    model: &'a FactorizedIsing,
    x: Vec<u8>,
    res: Vec<f64>,
    energy: f64,
}

impl<'a> BinaryCandidate<'a> {
    pub fn new(model: &'a FactorizedIsing, mut x: Vec<u8>) -> Result<Self, String> {
        if x.len() != model.num_vars {
            return Err(format!(
                "candidate x len {} != model num_vars {}",
                x.len(),
                model.num_vars
            ));
        }
        for bit in &mut x {
            *bit = u8::from(*bit != 0);
        }
        let res = model.compute_scalar_residual(&x);
        let energy = model.eval_binary_from_residual_raw(&x, &res).total;
        Ok(Self {
            model,
            x,
            res,
            energy,
        })
    }

    pub fn from_parts_checked(
        model: &'a FactorizedIsing,
        x: Vec<u8>,
        res: Vec<f64>,
        energy: f64,
    ) -> Result<Self, String> {
        if x.len() != model.num_vars {
            return Err(format!(
                "candidate x len {} != model num_vars {}",
                x.len(),
                model.num_vars
            ));
        }
        if res.len() != model.num_meas {
            return Err(format!(
                "candidate residual len {} != model num_meas {}",
                res.len(),
                model.num_meas
            ));
        }
        if x.iter().any(|&v| v > 1) {
            return Err("candidate x entries must be 0 or 1".to_string());
        }
        let expected_res = model.compute_scalar_residual(&x);
        let expected_energy = model.eval_binary_from_residual_raw(&x, &expected_res).total;
        if !expected_energy.is_finite() {
            return Err("expected energy is non-finite".to_string());
        }
        for (m, (&got, &exp)) in res.iter().zip(expected_res.iter()).enumerate() {
            if !exp.is_finite() {
                return Err(format!("expected residual at m={} is non-finite", m));
            }
            let res_tol = 1e-9 * exp.abs().max(model.b_norm).max(1.0);
            let res_diff = (got - exp).abs();
            if !got.is_finite() || !res_tol.is_finite() || !res_diff.is_finite() || res_diff > res_tol {
                return Err(format!(
                    "stale residual at m={}: got {} expected {}",
                    m, got, exp
                ));
            }
        }
        let energy_tol = 1e-9 * expected_energy.abs().max(model.energy_scale).max(1.0);
        let energy_diff = (energy - expected_energy).abs();
        if !energy.is_finite()
            || !energy_tol.is_finite()
            || !energy_diff.is_finite()
            || energy_diff > energy_tol
        {
            return Err(format!(
                "stale energy: got {} expected {}",
                energy, expected_energy
            ));
        }
        Ok(Self {
            model,
            x,
            res,
            energy,
        })
    }

    #[inline]
    pub fn model(&self) -> &'a FactorizedIsing {
        self.model
    }

    #[inline]
    pub fn model_id(&self) -> u64 {
        self.model.model_id()
    }

    #[inline]
    pub fn x(&self) -> &[u8] {
        &self.x
    }

    #[inline]
    pub fn residual(&self) -> &[f64] {
        &self.res
    }

    #[inline]
    pub fn energy(&self) -> f64 {
        self.energy
    }

    #[inline]
    pub fn typed_energy(&self) -> FactorizedEnergy {
        FactorizedEnergy(self.energy)
    }

    #[inline]
    pub fn into_parts(self) -> (Vec<u8>, Vec<f64>, f64) {
        (self.x, self.res, self.energy)
    }

    #[inline]
    pub fn refresh(&mut self) {
        self.model
            .refresh_scalar_residual_raw(&self.x, &mut self.res);
        self.energy = self
            .model
            .eval_binary_from_residual_raw(&self.x, &self.res)
            .total;
    }

    #[inline]
    pub fn eval_breakdown(&self) -> FactorizedEnergyBreakdown {
        self.model
            .eval_binary_from_residual_raw(&self.x, &self.res)
    }

    #[inline]
    pub fn single_flip_delta(&self, i: usize) -> f64 {
        self.model.single_flip_delta_raw(&self.x, &self.res, i)
    }

    #[inline]
    pub fn apply_single_flip(&mut self, i: usize) -> f64 {
        let de = self.model.single_flip_delta_raw(&self.x, &self.res, i);
        self.model
            .apply_single_flip_raw(&mut self.x, &mut self.res, i);
        self.energy += de;
        de
    }

    #[inline]
    pub fn pair_flip_delta(&self, i: usize, j: usize) -> f64 {
        self.model.pair_flip_delta_raw(&self.x, &self.res, i, j)
    }

    #[inline]
    pub fn apply_pair_flip(&mut self, i: usize, j: usize) -> f64 {
        let de = self.model.pair_flip_delta_raw(&self.x, &self.res, i, j);
        self.model
            .apply_pair_flip_raw(&mut self.x, &mut self.res, i, j);
        self.energy += de;
        de
    }

    #[inline]
    pub fn quench(&mut self, max_passes: usize) -> usize {
        let (energy, flips) =
            self.model
                .quench_binary_raw(&mut self.x, &mut self.res, max_passes);
        self.energy = energy;
        flips
    }

    #[inline]
    pub fn eval_cluster_delta(&self, cluster: &[u32], ws: &mut ButterflyWorkspace) -> f64 {
        self.model
            .eval_cluster_delta_raw(&self.x, &self.res, cluster, ws)
    }

    #[inline]
    pub fn assert_same_model(&self, model: &FactorizedIsing) {
        assert_eq!(
            self.model_id(),
            model.model_id(),
            "BinaryCandidate model_id {} does not match FactorizedIsing model_id {}",
            self.model_id(),
            model.model_id()
        );
    }
}

#[derive(Debug, Clone)]
pub struct FactorizedIsing {
    model_id: u64,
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
    linear: Option<Vec<f64>>,
    ising_field: Vec<f64>,
    ising_const: f64,
    field_scale: f64,
    energy_scale: f64,
    min_reg_w: f64,
    max_pos_reg_w: f64,
    has_mixed_a_signs: bool,
    f32_shadows: OnceLock<FactorizedF32Shadows>,
    f32_ready: bool,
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
    fn f32_shadows(&self) -> &FactorizedF32Shadows {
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
        dx * self.mu * dot_ra + d_reg + self.linear_coeff(i) * dx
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
    #[inline]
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

    fn quench_binary_with_scratch(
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

    fn eval_cluster_delta_stamped(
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
        let has_linear = self.linear.is_some();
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

        if let Some(linear) = &self.linear {
            write_f64_slice(&mut w, linear)?;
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
        drop(reg_u);
        drop(reg_v);
        drop(reg_w);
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
        drop(r);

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

#[derive(Clone, Copy)]
struct CandEntry {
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

struct SwapQuenchScratch {
    ones_heap: BinaryHeap<CandEntry>,
    zeros_heap: BinaryHeap<CandEntry>,
    ones: Vec<(f64, usize)>,
    zeros: Vec<(f64, usize)>,
    g_ones: Vec<f64>,
    g_zeros: Vec<f64>,
    used_ones: Vec<bool>,
    used_zeros: Vec<bool>,
    cand_by_vid: Vec<(u32, u16)>,
}

impl SwapQuenchScratch {
    fn new() -> Self {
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

const MAX_REJECTED_CLUSTERS: usize = 256;
const MAX_REJECTED_RAY_ENTRIES: usize = 65536;
const MULTI_CLUSTER_RAY_OP_BUDGET: usize = 200_000;
const MAX_GREEDY_CHAIN: usize = 32;

#[derive(Debug, Clone)]
pub struct ButterflyWorkspace {
    model_id: u64,
    disagree: Vec<u8>,
    visit_stamp: Vec<u16>,
    cur_visit_stamp: u16,
    ray_stamp: Vec<u16>,
    cur_ray_stamp: u16,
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
    fn next_visit_stamp(&mut self) {
        self.cur_visit_stamp = self.cur_visit_stamp.wrapping_add(1);
        if self.cur_visit_stamp == 0 {
            self.visit_stamp.fill(0);
            self.cur_visit_stamp = 1;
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

struct BoundedScratchState<T> {
    free: Vec<T>,
    in_use: usize,
}

struct BoundedScratchPool<T> {
    state: Mutex<BoundedScratchState<T>>,
    cv: Condvar,
    max_slots: usize,
}

struct BoundedScratchGuard<'a, T> {
    pool: &'a BoundedScratchPool<T>,
    item: Option<T>,
}

impl<T> BoundedScratchPool<T> {
    fn new(max_slots: usize) -> Self {
        Self {
            state: Mutex::new(BoundedScratchState {
                free: Vec::new(),
                in_use: 0,
            }),
            cv: Condvar::new(),
            max_slots: max_slots.max(1),
        }
    }

    fn checkout(&self, fallback: impl FnOnce() -> T) -> BoundedScratchGuard<'_, T> {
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

    fn clear(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.free.clear();
        st.free.shrink_to_fit();
    }

    #[cfg(test)]
    fn free_len(&self) -> usize {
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
enum ReplicaContInit {
    None,
    F64 { init_ray_res: bool },
    F32,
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
                    ReplicaContInit::F64 { init_ray_res } => {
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
                ReplicaContInit::F64 { init_ray_res } => {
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

    fn step_s1_sweeps(&mut self, model: &FactorizedIsing, num_sweeps: usize, alpha_rad: f64) {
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

    fn step_s3_sweeps(&mut self, model: &FactorizedIsing, num_sweeps: usize, alpha_rad: f64) {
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

struct ResidualBlockScratch<const C: usize> {
    buf: Vec<f64>,
    lane_cap: usize,
    col_cursor: Vec<u32>,
    bucket_head: Vec<u32>,
    bucket_next: Vec<u32>,
    active_cols: Vec<u32>,
    block_rows: usize,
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
    fn new(num_meas: usize, num_vars: usize) -> Self {
        Self::new_with_block_rows_and_lanes(
            num_meas,
            num_vars,
            FACTORIZED_RESIDUAL_BLOCK_ROWS,
            8,
        )
    }

    fn new_with_lane_cap(num_meas: usize, num_vars: usize, lane_cap: usize) -> Self {
        Self::new_with_block_rows_and_lanes(
            num_meas,
            num_vars,
            FACTORIZED_RESIDUAL_BLOCK_ROWS,
            lane_cap,
        )
    }

    #[cfg(test)]
    fn new_with_block_rows(num_meas: usize, num_vars: usize, block_rows_cap: usize) -> Self {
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
    fn new_cursorless_with_block_rows(num_meas: usize, block_rows_cap: usize) -> Self {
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

    fn rebuild<V: FactorizedVecF32, const W: usize>(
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
    model_id: u64,
    u: Vec<[V; 2]>,
    ray_res: Vec<[V; 2]>,
    order: Vec<u32>,
    rng: ChaCha8Rng,
    sweep_idx: usize,
    active_lanes: usize,
    ray_res_stale: bool,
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

    fn pack_from_f32_slices_with_scratch(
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

    fn step_sweeps_with_pool(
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
    model_id: u64,
    q: Vec<[V; 4]>,
    ray_res: Vec<[V; 4]>,
    order: Vec<u32>,
    rng: ChaCha8Rng,
    sweep_idx: usize,
    active_lanes: usize,
    ray_res_stale: bool,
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

    fn pack_from_f32_slices_with_scratch(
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

    fn step_sweeps_with_pool(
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

enum AdaptiveBatchS1 {
    W1(FactorizedBatchS1F32W1),
    W2(FactorizedBatchS1F32W2),
    W4(FactorizedBatchS1F32W4),
    W8(FactorizedBatchS1F32),
}

impl AdaptiveBatchS1 {
    fn new_with_width(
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

    fn init_no_rgcx(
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

    fn step_rgcx(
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

    fn step_no_rgcx(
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

enum AdaptiveBatchS3 {
    W1(FactorizedBatchS3F32W1),
    W2(FactorizedBatchS3F32W2),
    W4(FactorizedBatchS3F32W4),
    W8(FactorizedBatchS3F32),
}

impl AdaptiveBatchS3 {
    fn new_with_width(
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

    fn init_no_rgcx(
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

    fn step_rgcx(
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

    fn step_no_rgcx(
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

fn init_s1_batch_no_rgcx_w<V: FactorizedVecF32, const W: usize>(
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

fn init_s3_batch_no_rgcx_w<V: FactorizedVecF32, const W: usize>(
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

fn pack_s1_batch_from_replicas_w<V: FactorizedVecF32, const W: usize>(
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

fn unpack_s1_batch_into_replicas_w<V: FactorizedVecF32, const W: usize>(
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

fn unpack_s1_batch_binary_into_replicas_w<V: FactorizedVecF32, const W: usize>(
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

fn pack_s3_batch_from_replicas_w<V: FactorizedVecF32, const W: usize>(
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

fn unpack_s3_batch_into_replicas_w<V: FactorizedVecF32, const W: usize>(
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

fn unpack_s3_batch_binary_into_replicas_w<V: FactorizedVecF32, const W: usize>(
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

enum FactorizedRgcxSchedule {
    Butterfly2 {
        rounds_down: Vec<Vec<(usize, usize)>>,
        rounds_up: Vec<Vec<(usize, usize)>>,
    },
    All {
        num_replicas: usize,
    },
}

impl FactorizedRgcxSchedule {
    fn new(r: usize, schedule: PairSchedule) -> Self {
        match schedule {
            PairSchedule::Butterfly2 => Self::Butterfly2 {
                rounds_down: build_butterfly_rounds(r, true),
                rounds_up: build_butterfly_rounds(r, false),
            },
            PairSchedule::All => Self::All { num_replicas: r },
        }
    }
}

fn fill_all_pairs_round(r: usize, diag: usize, round: &mut Vec<(usize, usize)>) {
    round.clear();
    let p_min = diag.saturating_sub(r - 1);
    let p_max = ((diag - 1) / 2).min(r - 2);
    if p_min > p_max {
        return;
    }
    for p in p_min..=p_max {
        round.push((p, diag - p));
    }
}

fn run_rgcx_pass(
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

fn fill_sorted_order_by_energy(order: &mut Vec<usize>, replicas: &[FactorizedReplica]) {
    order.clear();
    order.extend(0..replicas.len());
    order.sort_unstable_by(|&a, &b| {
        replicas[a]
            .energy
            .total_cmp(&replicas[b].energy)
            .then_with(|| a.cmp(&b))
    });
}

fn run_all_pairs_streamed(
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

fn run_disjoint_round_parallel<'a>(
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

fn run_disjoint_rounds(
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

impl FactorizedSolveResult {
    #[inline]
    pub fn best_factorized_energy(&self) -> FactorizedEnergy {
        FactorizedEnergy(self.best_energy)
    }
}

fn update_global_best(
    replicas: &[FactorizedReplica],
    best_energy: &mut f64,
    best_x: &mut Vec<u8>,
) {
    let mut best_idx: Option<usize> = None;
    for (idx, rep) in replicas.iter().enumerate() {
        if rep.best_energy < *best_energy {
            *best_energy = rep.best_energy;
            best_idx = Some(idx);
        }
    }
    if best_idx.is_none() && best_x.is_empty() && !replicas.is_empty() {
        *best_energy = replicas[0].best_energy;
        best_idx = Some(0);
    }
    if let Some(idx) = best_idx {
        best_x.clone_from(&replicas[idx].best_x);
    }
}

pub fn solve_factorized(
    model: &FactorizedIsing,
    cfg: &FactorizedSolveConfig,
) -> Result<FactorizedSolveResult, String> {
    solve_factorized_with_ram_budget(model, cfg, FACTORIZED_RAM_BUDGET_BYTES, false)
}

pub fn solve_factorized_with_ram_budget(
    model: &FactorizedIsing,
    cfg: &FactorizedSolveConfig,
    budget_bytes: usize,
    allow_oversized: bool,
) -> Result<FactorizedSolveResult, String> {
    if cfg.replicas == 0 {
        return Err("replicas must be >= 1".to_string());
    }
    if let Some(limit) = cfg.time_limit_s {
        if !limit.is_finite() || limit <= 0.0 {
            return Err("time_limit_s must be finite and > 0".to_string());
        }
    }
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

    let t_start = Instant::now();
    let rgcx_enabled = !cfg.no_rgcx && cfg.replicas >= 2;
    let batch_specs = decompose_batch_specs(cfg.replicas);
    let num_batches = batch_specs.len();
    let max_work_threads = if cfg.sweeps > 0 && use_f32_w8 && !rgcx_enabled && !cfg.quench {
        num_batches.max(1)
    } else {
        cfg.replicas.max(1)
    };
    let effective_cores = cfg.cores.max(1).min(max_work_threads);
    let need_pool = effective_cores > 1 && cfg.replicas > 1;
    let max_batch_w = max_decomposed_batch_width(cfg.replicas);
    let f64_scratch_max_slots = |elem_bytes: usize| -> usize {
        let max_par = effective_cores.min(num_batches).max(1);
        let slot_bytes = factorized_residual_scratch_slot_bytes(
            model.num_meas,
            model.num_vars,
            elem_bytes,
            FACTORIZED_RESIDUAL_BLOCK_ROWS,
        );
        F64_SCRATCH_RAM_BUDGET_BYTES
            .checked_div(slot_bytes)
            .map_or(max_par, |slots| slots.clamp(1, max_par))
    };
    let s1_scratch_slots = f64_scratch_max_slots(2 * max_batch_w * 8);
    let s3_scratch_slots = f64_scratch_max_slots(4 * max_batch_w * 8);
    let admission_slots = match cfg.kernel {
        FactorizedKernel::S1 => s1_scratch_slots,
        FactorizedKernel::S3 => s3_scratch_slots,
        FactorizedKernel::Sa => effective_cores,
    };
    let rgcx_ws_slots = if rgcx_enabled && cfg.sweeps > 0 {
        effective_cores.min((cfg.replicas / 2).max(1)).max(1)
    } else {
        0
    };
    let estimated_ws_bytes = model.estimate_working_set_bytes(cfg, admission_slots);
    check_factorized_ram_budget(estimated_ws_bytes, budget_bytes, allow_oversized)?;

    if use_f32_w8 && cfg.sweeps > 0 {
        let _ = model.f32_shadows();
    }

    let run_solve = || {
        let seeds: Vec<u64> = (0..cfg.replicas)
            .map(|r| {
                cfg.seed
                    .wrapping_add((r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            })
            .collect();

        let mut s1_batches: Vec<AdaptiveBatchS1> = Vec::new();
        let mut s3_batches: Vec<AdaptiveBatchS3> = Vec::new();
        let mut replicas: Vec<FactorizedReplica> = if cfg.sweeps == 0 {
            if need_pool {
                seeds
                    .par_iter()
                    .map(|&s| {
                        FactorizedReplica::new(
                            model,
                            cfg.kernel,
                            s,
                            ReplicaContInit::None,
                            false,
                        )
                    })
                    .collect()
            } else {
                seeds
                    .iter()
                    .map(|&s| {
                        FactorizedReplica::new(
                            model,
                            cfg.kernel,
                            s,
                            ReplicaContInit::None,
                            false,
                        )
                    })
                    .collect()
            }
        } else if use_f32_w8 && !rgcx_enabled {
            match cfg.kernel {
                FactorizedKernel::S1 => {
                    let batch_inits: Vec<(AdaptiveBatchS1, Vec<FactorizedReplica>)> =
                        if need_pool && num_batches > 1 {
                            batch_specs
                                .par_iter()
                                .map(|&(start, width)| {
                                    AdaptiveBatchS1::init_no_rgcx(
                                        model,
                                        width,
                                        derive_factorized_batch_seed(cfg.seed, start / 8),
                                        &seeds[start..start + width],
                                    )
                                })
                                .collect()
                        } else {
                            batch_specs
                                .iter()
                                .map(|&(start, width)| {
                                    AdaptiveBatchS1::init_no_rgcx(
                                        model,
                                        width,
                                        derive_factorized_batch_seed(cfg.seed, start / 8),
                                        &seeds[start..start + width],
                                    )
                                })
                                .collect()
                        };
                    let mut reps = Vec::with_capacity(cfg.replicas);
                    s1_batches.reserve(num_batches);
                    for (batch, mut chunk) in batch_inits {
                        s1_batches.push(batch);
                        reps.append(&mut chunk);
                    }
                    reps
                }
                FactorizedKernel::S3 => {
                    let batch_inits: Vec<(AdaptiveBatchS3, Vec<FactorizedReplica>)> =
                        if need_pool && num_batches > 1 {
                            batch_specs
                                .par_iter()
                                .map(|&(start, width)| {
                                    AdaptiveBatchS3::init_no_rgcx(
                                        model,
                                        width,
                                        derive_factorized_batch_seed(cfg.seed, start / 8),
                                        &seeds[start..start + width],
                                    )
                                })
                                .collect()
                        } else {
                            batch_specs
                                .iter()
                                .map(|&(start, width)| {
                                    AdaptiveBatchS3::init_no_rgcx(
                                        model,
                                        width,
                                        derive_factorized_batch_seed(cfg.seed, start / 8),
                                        &seeds[start..start + width],
                                    )
                                })
                                .collect()
                        };
                    let mut reps = Vec::with_capacity(cfg.replicas);
                    s3_batches.reserve(num_batches);
                    for (batch, mut chunk) in batch_inits {
                        s3_batches.push(batch);
                        reps.append(&mut chunk);
                    }
                    reps
                }
                FactorizedKernel::Sa => unreachable!(),
            }
        } else {
            let cont_init = if use_f32_w8 {
                ReplicaContInit::F32
            } else {
                ReplicaContInit::F64 { init_ray_res: true }
            };
            let alloc_order = !use_f32_w8;
            let reps = if need_pool {
                seeds
                    .par_iter()
                    .map(|&s| FactorizedReplica::new(model, cfg.kernel, s, cont_init, alloc_order))
                    .collect()
            } else {
                seeds
                    .iter()
                    .map(|&s| FactorizedReplica::new(model, cfg.kernel, s, cont_init, alloc_order))
                    .collect()
            };
            if use_f32_w8 && cfg.kernel == FactorizedKernel::S1 {
                s1_batches = batch_specs
                    .iter()
                    .map(|&(start, width)| {
                        AdaptiveBatchS1::new_with_width(
                            model,
                            width,
                            derive_factorized_batch_seed(cfg.seed, start / 8),
                        )
                    })
                    .collect();
            } else if use_f32_w8 && cfg.kernel == FactorizedKernel::S3 {
                s3_batches = batch_specs
                    .iter()
                    .map(|&(start, width)| {
                        AdaptiveBatchS3::new_with_width(
                            model,
                            width,
                            derive_factorized_batch_seed(cfg.seed, start / 8),
                        )
                    })
                    .collect();
            }
            reps
        };

        let s1_f64_scratch: BoundedScratchPool<ResidualBlockScratch<2>> =
            BoundedScratchPool::new(s1_scratch_slots);
        let s3_f64_scratch: BoundedScratchPool<ResidualBlockScratch<4>> =
            BoundedScratchPool::new(s3_scratch_slots);
        let large_scratch_release = use_f32_w8
            && (model.num_meas >= SCRATCH_MUTEX_RELEASE_THRESHOLD
                || model.num_vars >= SCRATCH_MUTEX_RELEASE_THRESHOLD);

        let mut ws_pool: Option<BoundedScratchPool<ButterflyWorkspace>> = None;
        let rgcx_schedule: Option<FactorizedRgcxSchedule> = if rgcx_enabled && cfg.sweeps > 0 {
            Some(FactorizedRgcxSchedule::new(cfg.replicas, cfg.pair_schedule))
        } else {
            None
        };
        let mut rgcx_order: Vec<usize> = if rgcx_enabled && cfg.sweeps > 0 {
            Vec::with_capacity(cfg.replicas)
        } else {
            Vec::new()
        };

        let mut best_energy = f64::INFINITY;
        let mut best_x = Vec::new();
        update_global_best(&replicas, &mut best_energy, &mut best_x);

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
                        let mut rem = replicas.as_mut_slice();
                        let mut rep_slices: Vec<&mut [FactorizedReplica]> =
                            Vec::with_capacity(s1_batches.len());
                        for &(_, width) in &batch_specs {
                            let (head, tail) = rem.split_at_mut(width);
                            rep_slices.push(head);
                            rem = tail;
                        }
                        let run_batch = |(batch, rep_chunk): (
                            &mut AdaptiveBatchS1,
                            &mut &mut [FactorizedReplica],
                        )| {
                            if rgcx_enabled {
                                batch.step_rgcx(
                                    model,
                                    rep_chunk,
                                    step_len,
                                    alpha_rad,
                                    &s1_f64_scratch,
                                    max_batch_w,
                                );
                            } else {
                                batch.step_no_rgcx(
                                    model,
                                    rep_chunk,
                                    step_len,
                                    alpha_rad,
                                    &s1_f64_scratch,
                                    max_batch_w,
                                );
                            }
                        };
                        if need_pool && s1_batches.len() > 1 {
                            s1_batches
                                .par_iter_mut()
                                .zip(rep_slices.par_iter_mut())
                                .for_each(run_batch);
                        } else {
                            for pair in s1_batches.iter_mut().zip(rep_slices.iter_mut()) {
                                run_batch(pair);
                            }
                        }
                    } else if need_pool {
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
                        let mut rem = replicas.as_mut_slice();
                        let mut rep_slices: Vec<&mut [FactorizedReplica]> =
                            Vec::with_capacity(s3_batches.len());
                        for &(_, width) in &batch_specs {
                            let (head, tail) = rem.split_at_mut(width);
                            rep_slices.push(head);
                            rem = tail;
                        }
                        let run_batch = |(batch, rep_chunk): (
                            &mut AdaptiveBatchS3,
                            &mut &mut [FactorizedReplica],
                        )| {
                            if rgcx_enabled {
                                batch.step_rgcx(
                                    model,
                                    rep_chunk,
                                    step_len,
                                    alpha_rad,
                                    &s3_f64_scratch,
                                    max_batch_w,
                                );
                            } else {
                                batch.step_no_rgcx(
                                    model,
                                    rep_chunk,
                                    step_len,
                                    alpha_rad,
                                    &s3_f64_scratch,
                                    max_batch_w,
                                );
                            }
                        };
                        if need_pool && s3_batches.len() > 1 {
                            s3_batches
                                .par_iter_mut()
                                .zip(rep_slices.par_iter_mut())
                                .for_each(run_batch);
                        } else {
                            for pair in s3_batches.iter_mut().zip(rep_slices.iter_mut()) {
                                run_batch(pair);
                            }
                        }
                    } else if need_pool {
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
                    if need_pool {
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

            update_global_best(&replicas, &mut best_energy, &mut best_x);

            let final_sweep = sweep >= cfg.sweeps;
            if final_sweep {
                s1_batches.clear();
                s1_batches.shrink_to_fit();
                s3_batches.clear();
                s3_batches.shrink_to_fit();
                s1_f64_scratch.clear();
                s3_f64_scratch.clear();
                for rep in &mut replicas {
                    rep.cont = ContState::None;
                    rep.order = Vec::new();
                }
            }

            if let Some(schedule_ref) = &rgcx_schedule {
                if large_scratch_release && !final_sweep {
                    s1_f64_scratch.clear();
                    s3_f64_scratch.clear();
                }
                let ws_pool_ref = ws_pool
                    .get_or_insert_with(|| BoundedScratchPool::new(rgcx_ws_slots.max(1)));
                let t_r = Instant::now();
                let pass_st = run_rgcx_pass(
                    model,
                    &mut replicas,
                    ws_pool_ref,
                    schedule_ref,
                    &mut rgcx_order,
                    need_pool,
                );
                rgcx_s += t_r.elapsed().as_secs_f64();
                rgcx_passes += 1;
                rgcx_stats.merge(pass_st);
                if large_scratch_release || final_sweep {
                    ws_pool = None;
                }

                update_global_best(&replicas, &mut best_energy, &mut best_x);
            }
        }

        drop(s1_batches);
        drop(s3_batches);
        drop(s1_f64_scratch);
        drop(s3_f64_scratch);
        drop(ws_pool);
        drop(rgcx_schedule);
        drop(rgcx_order);

        let mut quench_s = 0.0_f64;
        let mut quench_flips = 0usize;
        if cfg.quench {
            for rep in &mut replicas {
                rep.cont = ContState::None;
                rep.order = Vec::new();
                rep.best_x = Vec::new();
            }
            let t_q = Instant::now();
            let q_results: Vec<(f64, usize)> = if need_pool {
                replicas
                    .par_iter_mut()
                    .map_init(SwapQuenchScratch::new, |swap_scratch, rep| {
                        model.quench_binary_with_scratch(&mut rep.x, &mut rep.res, 16, swap_scratch)
                    })
                    .collect()
            } else {
                let mut swap_scratch = SwapQuenchScratch::new();
                replicas
                    .iter_mut()
                    .map(|rep| {
                        model.quench_binary_with_scratch(
                            &mut rep.x,
                            &mut rep.res,
                            16,
                            &mut swap_scratch,
                        )
                    })
                    .collect()
            };
            let mut best_rep_idx: Option<usize> = None;
            for (idx, (eq, flips)) in q_results.into_iter().enumerate() {
                quench_flips += flips;
                if eq < best_energy {
                    best_energy = eq;
                    best_rep_idx = Some(idx);
                }
            }
            let mut best_res = if let Some(idx) = best_rep_idx {
                best_x = std::mem::take(&mut replicas[idx].x);
                std::mem::take(&mut replicas[idx].res)
            } else {
                let mut res = replicas
                    .pop()
                    .map(|r| r.res)
                    .unwrap_or_else(|| vec![0.0_f64; model.num_meas]);
                model.refresh_scalar_residual_raw(&best_x, &mut res);
                res
            };
            drop(replicas);
            let mut best_xq = best_x.clone();
            let mut swap_scratch = SwapQuenchScratch::new();
            let (eq_b, flips_b) = model.quench_binary_with_scratch(
                &mut best_xq,
                &mut best_res,
                16,
                &mut swap_scratch,
            );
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
    };

    let (
        best_x,
        sweeps_executed,
        dynamics_s,
        rgcx_s,
        quench_s,
        rgcx_passes,
        rgcx_stats,
        quench_flips,
    ) = if need_pool {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(effective_cores)
            .build()
            .map_err(|e| format!("failed to build rayon thread pool: {}", e))?;
        pool.install(run_solve)
    } else {
        run_solve()
    };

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

#[cfg(test)]
mod tests {
    use super::*;

    fn build_small_test_model(n: usize, m: usize, seed: u64) -> FactorizedIsing {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut col_offsets = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::new();
        let mut values = Vec::new();
        col_offsets.push(0u32);
        for _ in 0..n {
            let k = rng.random_range(1..=4.min(m));
            let mut rows = Vec::with_capacity(k);
            while rows.len() < k {
                let r = rng.random_range(0..m) as u32;
                if !rows.contains(&r) {
                    rows.push(r);
                }
            }
            rows.sort_unstable();
            for r in rows {
                row_idx.push(r);
                values.push(rng.random_range(0.2_f64..1.4_f64));
            }
            col_offsets.push(row_idx.len() as u32);
        }
        let b: Vec<f64> = (0..m).map(|_| rng.random_range(0.5..4.0)).collect();
        let mut reg_edges = Vec::new();
        for i in 0..n.saturating_sub(1) {
            reg_edges.push((i as u32, (i + 1) as u32, 0.35));
        }
        let linear: Vec<f64> = (0..n).map(|_| rng.random_range(-0.5..0.5)).collect();
        FactorizedIsing::new(m, n, col_offsets, row_idx, values, b, 0.8, reg_edges, linear)
            .expect("valid test model")
    }

    #[test]
    fn batch_lazy_refresh_and_scratch_pool_bounds() {
        let model = build_small_test_model(24, 16, 1001);
        let n = model.num_vars();
        let m = model.num_meas();

        let mut b_s1 = FactorizedBatchS1F32::new(&model, 3, 42);
        assert!(b_s1.ray_res_stale());
        let u_init: Vec<Vec<[f32; 2]>> = (0..3).map(|_| vec![[0.6_f32, 0.8_f32]; n]).collect();
        let u_refs: Vec<&[[f32; 2]]> = u_init.iter().map(|v| v.as_slice()).collect();
        let mut scratch_s1 = ResidualBlockScratch::<2>::new(m, n);
        b_s1.pack_from_f32_slices_with_scratch(&model, &u_refs, &mut scratch_s1);
        assert!(!b_s1.ray_res_stale());

        let pool_zero = BoundedScratchPool::new(1);
        b_s1.step_sweeps_with_pool(&model, 4, 25.0_f64.to_radians(), &pool_zero, 8);
        assert!(b_s1.ray_res_stale());
        assert_eq!(pool_zero.free_len(), 0);

        let pool_one = BoundedScratchPool::new(1);
        b_s1.step_sweeps_with_pool(&model, 4, 25.0_f64.to_radians(), &pool_one, 8);
        assert!(b_s1.ray_res_stale());
        assert_eq!(pool_one.free_len(), 1);

        let mut b_s3 = FactorizedBatchS3F32::new(&model, 5, 43);
        assert!(b_s3.ray_res_stale());
        let q_init: Vec<Vec<[f32; 4]>> = (0..5)
            .map(|_| vec![[0.5_f32, 0.5_f32, 0.5_f32, 0.5_f32]; n])
            .collect();
        let q_refs: Vec<&[[f32; 4]]> = q_init.iter().map(|v| v.as_slice()).collect();
        let mut scratch_s3 = ResidualBlockScratch::<4>::new(m, n);
        b_s3.pack_from_f32_slices_with_scratch(&model, &q_refs, &mut scratch_s3);
        assert!(!b_s3.ray_res_stale());

        let pool_s3_zero = BoundedScratchPool::new(1);
        b_s3.step_sweeps_with_pool(&model, 4, 25.0_f64.to_radians(), &pool_s3_zero, 8);
        assert!(b_s3.ray_res_stale());
        assert_eq!(pool_s3_zero.free_len(), 0);

        let pool_s3_reuse = BoundedScratchPool::new(1);
        b_s3.step_sweeps_with_pool(&model, 16, 25.0_f64.to_radians(), &pool_s3_reuse, 8);
        assert!(b_s3.ray_res_stale());
        assert_eq!(pool_s3_reuse.free_len(), 1);
    }

    #[test]
    fn bounded_scratch_pool_enforces_max_slots_under_rayon_contention() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let pool = BoundedScratchPool::<usize>::new(2);
        let active = AtomicUsize::new(0);
        let peak_active = AtomicUsize::new(0);
        let total_allocs = AtomicUsize::new(0);
        let completed = AtomicUsize::new(0);

        let tp = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .expect("build test thread pool");
        tp.install(|| {
            (0..64usize).into_par_iter().for_each(|task_id| {
                let mut guard = pool.checkout(|| total_allocs.fetch_add(1, Ordering::SeqCst));
                let cur = active.fetch_add(1, Ordering::SeqCst) + 1;
                let mut prev = peak_active.load(Ordering::SeqCst);
                while cur > prev {
                    match peak_active.compare_exchange_weak(
                        prev,
                        cur,
                        Ordering::SeqCst,
                        Ordering::SeqCst,
                    ) {
                        Ok(_) => break,
                        Err(actual) => prev = actual,
                    }
                }
                assert!(cur <= 2);
                *guard = task_id;
                for _ in 0..8 {
                    std::thread::yield_now();
                }
                active.fetch_sub(1, Ordering::SeqCst);
                completed.fetch_add(1, Ordering::SeqCst);
            });
        });

        assert_eq!(completed.load(Ordering::SeqCst), 64);
        assert!(peak_active.load(Ordering::SeqCst) <= 2);
        assert!(total_allocs.load(Ordering::SeqCst) <= 2);
        assert!(pool.free_len() <= 2);

        pool.clear();
        assert_eq!(pool.free_len(), 0);
        {
            let guard = pool.checkout(|| 77usize);
            assert_eq!(*guard, 77);
        }
        assert_eq!(pool.free_len(), 1);
    }

    #[test]
    fn replica_memory_variants_omit_order_and_cont_when_appropriate() {
        let model = build_small_test_model(32, 20, 2002);

        let rep_s1_f32 =
            FactorizedReplica::new(&model, FactorizedKernel::S1, 1, ReplicaContInit::F32, false);
        assert_eq!(rep_s1_f32.order.capacity(), 0);
        assert!(matches!(rep_s1_f32.cont, ContState::S1F32 { .. }));

        let rep_s3_f32 =
            FactorizedReplica::new(&model, FactorizedKernel::S3, 2, ReplicaContInit::F32, false);
        assert_eq!(rep_s3_f32.order.capacity(), 0);
        assert!(matches!(rep_s3_f32.cont, ContState::S3F32 { .. }));

        let rep_s1_f64 = FactorizedReplica::new(
            &model,
            FactorizedKernel::S1,
            3,
            ReplicaContInit::F64 {
                init_ray_res: false,
            },
            true,
        );
        assert_eq!(rep_s1_f64.order.len(), 32);
        assert!(matches!(rep_s1_f64.cont, ContState::S1 { .. }));

        let rep_zero_s1 =
            FactorizedReplica::new(&model, FactorizedKernel::S1, 4, ReplicaContInit::None, false);
        assert_eq!(rep_zero_s1.order.capacity(), 0);
        assert!(matches!(rep_zero_s1.cont, ContState::None));

        let rep_zero_s3 =
            FactorizedReplica::new(&model, FactorizedKernel::S3, 5, ReplicaContInit::None, false);
        assert_eq!(rep_zero_s3.order.capacity(), 0);
        assert!(matches!(rep_zero_s3.cont, ContState::None));

        let seeds = [10u64, 20, 30];
        let (_b1, reps_s1) = init_s1_batch_no_rgcx_w::<F32x8, 8>(&model, 3, 99, &seeds);
        assert_eq!(reps_s1.len(), 3);
        for rep in &reps_s1 {
            assert_eq!(rep.order.capacity(), 0);
            assert!(matches!(rep.cont, ContState::None));
        }

        let (_b3, reps_s3) = init_s3_batch_no_rgcx_w::<F32x8, 8>(&model, 3, 100, &seeds);
        assert_eq!(reps_s3.len(), 3);
        for rep in &reps_s3 {
            assert_eq!(rep.order.capacity(), 0);
            assert!(matches!(rep.cont, ContState::None));
        }
    }

    #[test]
    fn butterfly_workspace_u16_stamps_handle_wraparound() {
        let model = build_small_test_model(32, 24, 3003);
        let mut ws = ButterflyWorkspace::new(&model);
        assert_eq!(std::mem::size_of_val(&ws.cur_visit_stamp), 2);
        assert_eq!(std::mem::size_of_val(&ws.cur_ray_stamp), 2);

        ws.visit_stamp.fill(u16::MAX);
        ws.cur_visit_stamp = u16::MAX;
        ws.ray_stamp.fill(u16::MAX);
        ws.cur_ray_stamp = u16::MAX;

        let mut rng = ChaCha8Rng::seed_from_u64(3004);
        let n = model.num_vars();
        let x: Vec<u8> = (0..n).map(|_| u8::from(rng.random::<bool>())).collect();
        let cand = BinaryCandidate::new(&model, x.clone()).unwrap();
        let e0 = model.eval_binary(&x);
        let cluster = vec![0u32, 1, 2, 7, 15, 22];
        let pred = model.eval_cluster_delta(&cand, &cluster, &mut ws);
        let mut x2 = x.clone();
        for &v in &cluster {
            x2[v as usize] ^= 1;
        }
        let exact = model.eval_binary(&x2) - e0;
        assert!((pred - exact).abs() < 1e-10);
        assert_eq!(ws.cur_visit_stamp, 1);
        assert_eq!(ws.cur_ray_stamp, 1);

        ws.visit_stamp.fill(u16::MAX);
        ws.cur_visit_stamp = u16::MAX;
        ws.ray_stamp.fill(u16::MAX);
        ws.cur_ray_stamp = u16::MAX;
        let xa = x.clone();
        let mut xb = x;
        for (idx, bit) in xb.iter_mut().enumerate() {
            if idx % 3 == 0 {
                *bit ^= 1;
            }
        }
        let mut cand_a = BinaryCandidate::new(&model, xa).unwrap();
        let mut cand_b = BinaryCandidate::new(&model, xb).unwrap();
        let _ = butterfly2_recombine_binary_pair(&model, &mut ws, &mut cand_a, &mut cand_b);
        assert!((cand_a.energy() - model.eval_binary(cand_a.x())).abs() < 1e-10);
        assert!((cand_b.energy() - model.eval_binary(cand_b.x())).abs() < 1e-10);
    }

    #[test]
    fn swap_quench_scratch_stays_bounded_and_reusable() {
        let n = 600usize;
        let col_offsets: Vec<u32> = (0..=(n as u32)).collect();
        let row_idx = vec![0u32; n];
        let values = vec![1.0_f64; n];
        let mu = 100.0_f64;
        let b = vec![mu * ((n / 2) as f64)];
        let mut reg_edges = Vec::new();
        for i in 0..(n / 2 - 1) {
            reg_edges.push((i as u32, (i + 1) as u32, 2.0));
            reg_edges.push(((n / 2 + i) as u32, (n / 2 + i + 1) as u32, 2.0));
        }
        let model =
            FactorizedIsing::new(1, n, col_offsets, row_idx, values, b, mu, reg_edges, Vec::new())
                .expect("valid 600-var balanced model");

        let mut x = vec![0u8; n];
        for slot in x.iter_mut().take(n / 2) {
            *slot = 1;
        }
        for k in 0..8 {
            x[k * 10 + 1] = 0;
            x[n / 2 + k * 10 + 1] = 1;
        }
        let mut res = model.compute_scalar_residual(&x);
        let e_before = model.eval_binary(&x);

        let mut scratch = SwapQuenchScratch::new();
        let (e_after, flips) = model.quench_binary_with_scratch(&mut x, &mut res, 16, &mut scratch);
        assert!(flips >= 16);
        assert!(e_after < e_before);
        assert!((e_after - model.eval_binary(&x)).abs() < 1e-9);
        assert!(scratch.ones.len() <= 256);
        assert!(scratch.zeros.len() <= 256);
        assert!(scratch.ones.capacity() <= 256);
        assert!(scratch.zeros.capacity() <= 256);
        assert!(scratch.g_ones.capacity() <= 256);
        assert!(scratch.g_zeros.capacity() <= 256);
        assert!(scratch.used_ones.capacity() <= 256);
        assert!(scratch.used_zeros.capacity() <= 256);
        assert!(scratch.cand_by_vid.capacity() <= 512);

        let cap_ones_before = scratch.ones.capacity();
        let cap_zeros_before = scratch.zeros.capacity();
        let (e_second, flips_second) =
            model.quench_binary_with_scratch(&mut x, &mut res, 4, &mut scratch);
        assert_eq!(flips_second, 0);
        assert!((e_second - e_after).abs() < 1e-12);
        assert_eq!(scratch.ones.capacity(), cap_ones_before);
        assert_eq!(scratch.zeros.capacity(), cap_zeros_before);
    }

    #[test]
    fn greedy_cluster_seed_respects_ray_op_budget() {
        let num_meas = 2000usize;
        let num_vars = 64usize;
        let col_offsets = vec![0u32; num_vars + 1];
        let model = FactorizedIsing::new(
            num_meas,
            num_vars,
            col_offsets,
            Vec::new(),
            Vec::new(),
            vec![0.0; num_meas],
            1.0,
            Vec::new(),
            Vec::new(),
        )
        .expect("valid budget test model");
        let mut ws = ButterflyWorkspace::new(&model);
        let num_rej = 64usize;
        let rays_per_cluster = 1000usize;
        ws.rej_ray_offsets.push(0);
        for k in 0..num_rej {
            for r in 0..rays_per_cluster {
                let m = ((k * 13 + r) % num_meas) as u32;
                let sign = if (k + r) % 2 == 0 { 1.0 } else { -1.0 };
                ws.rej_ray_idx.push(m);
                ws.rej_ray_val.push(sign);
            }
            ws.rej_ray_offsets.push(ws.rej_ray_idx.len() as u32);
            ws.rej_d_reg.push(0.0);
            ws.rej_d_lin.push(0.0);
            ws.rej_norm_sq.push(rays_per_cluster as f64);
            ws.rej_g_cur.push(-200.0);
            ws.rej_de_cur.push(300.0);
            ws.rej_used.push(0);
            ws.rej_in_subset.push(0);
            ws.rej_order.push(k);
        }

        let mut best_de = -1e-9;
        let mut total_ray_ops = 0usize;
        run_greedy_cluster_seed(
            &mut ws,
            0,
            MAX_GREEDY_CHAIN,
            -200.0 * (num_rej as f64),
            1e-9,
            &mut best_de,
            &mut total_ray_ops,
        );
        assert!(total_ray_ops <= MULTI_CLUSTER_RAY_OP_BUDGET + 2 * rays_per_cluster + num_meas);
        assert!(ws.rej_in_subset.iter().all(|&v| v == 0));
    }

    #[test]
    fn greedy_cluster_seed_exact_recheck_guards_extreme_mu_cancellation() {
        let model = FactorizedIsing::new(
            2,
            4,
            vec![0, 0, 0, 0, 0],
            Vec::new(),
            Vec::new(),
            vec![0.0, 0.0],
            1.0,
            Vec::new(),
            Vec::new(),
        )
        .expect("valid extreme cancellation model");
        let mut ws = ButterflyWorkspace::new(&model);
        let big = 1.0e8_f64;
        ws.rej_ray_offsets = vec![0, 2, 4, 6];
        ws.rej_ray_idx = vec![0, 1, 0, 1, 0, 1];
        ws.rej_ray_val = vec![big, 1.0, -big, -1.0, 0.0, 3.0];
        ws.rej_d_reg = vec![0.0; 3];
        ws.rej_d_lin = vec![0.0; 3];
        ws.rej_norm_sq = vec![big * big + 1.0, big * big + 1.0, 9.0];
        ws.rej_g_cur = vec![-5.0, -5.0, -1.0];
        ws.rej_de_cur = vec![
            -5.0 + 0.5 * (big * big + 1.0),
            -5.0 + 0.5 * (big * big + 1.0),
            3.5,
        ];
        ws.rej_used = vec![0; 3];
        ws.rej_in_subset = vec![0; 3];
        ws.rej_order = vec![0, 1, 2];

        let mut best_de = -1e-9;
        let mut total_ray_ops = 0usize;
        run_greedy_cluster_seed(
            &mut ws,
            0,
            3,
            -11.0,
            1e-9,
            &mut best_de,
            &mut total_ray_ops,
        );
        assert_eq!(ws.best_subset, vec![0, 1]);
        assert!((best_de - (-10.0)).abs() < 1e-9);
        assert!(total_ray_ops > 0);
    }

    fn assert_ray_res_bits_eq<const C: usize>(a: &[[F32x8; C]], b: &[[F32x8; C]]) {
        assert_eq!(a.len(), b.len());
        for (row_idx, (ra, rb)) in a.iter().zip(b.iter()).enumerate() {
            for c in 0..C {
                let mut ba = [0.0_f32; 8];
                let mut bb = [0.0_f32; 8];
                ra[c].store_slice(&mut ba);
                rb[c].store_slice(&mut bb);
                for l in 0..8 {
                    assert_eq!(
                        ba[l].to_bits(),
                        bb[l].to_bits(),
                        "mismatch at row {} comp {} lane {}: {} vs {}",
                        row_idx,
                        c,
                        l,
                        ba[l],
                        bb[l]
                    );
                }
            }
        }
    }

    #[test]
    fn blocked_residual_rebuild_bit_exact_across_all_paths() {
        let m = 260usize;
        let n = 40usize;
        let mut rng = ChaCha8Rng::seed_from_u64(47_001);
        let mut col_offsets = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::new();
        let mut values = Vec::new();
        col_offsets.push(0u32);
        for col in 0..n {
            if col % 9 == 0 {
                col_offsets.push(row_idx.len() as u32);
                continue;
            }
            let k = rng.random_range(1..=14);
            let mut rows = Vec::with_capacity(k);
            while rows.len() < k {
                let r = rng.random_range(0..m) as u32;
                if (21..28).contains(&r) {
                    continue;
                }
                if !rows.contains(&r) {
                    rows.push(r);
                }
            }
            rows.sort_unstable();
            for r in rows {
                row_idx.push(r);
                values.push(rng.random_range(-2.5_f64..2.5_f64));
            }
            col_offsets.push(row_idx.len() as u32);
        }
        let b: Vec<f64> = (0..m).map(|_| rng.random_range(-3.0..3.0)).collect();
        let model = FactorizedIsing::new(
            m,
            n,
            col_offsets,
            row_idx,
            values,
            b,
            0.75,
            Vec::new(),
            Vec::new(),
        )
        .expect("valid tiled test model");

        for active in [5usize, 8usize] {
            let mut bs1 = FactorizedBatchS1F32::new(&model, active, 47_002);
            for slot in &mut bs1.u {
                let mut a0 = [1.0_f32; 8];
                let mut a1 = [0.0_f32; 8];
                for l in 0..active {
                    let ang = rng.random_range(0.0_f64..std::f64::consts::TAU);
                    let (s, c) = ang.sin_cos();
                    a0[l] = c as f32;
                    a1[l] = s as f32;
                }
                slot[0] = F32x8::load_slice(&a0);
                slot[1] = F32x8::load_slice(&a1);
            }
            let mut ref_res = vec![[F32x8::splat(0.0); 2]; m];
            let mut s_full = ResidualBlockScratch::<2>::new_with_block_rows(m, n, m);
            s_full.rebuild::<F32x8, 8>(&model, &bs1.u, &mut ref_res, active);

            let mut lin_res = vec![[F32x8::splat(0.0); 2]; m];
            let mut s_lin = ResidualBlockScratch::<2>::new_with_block_rows(m, n, 17);
            assert!(s_lin.col_cursor.capacity() > 0);
            assert!(s_lin.bucket_head.is_empty());
            s_lin.rebuild::<F32x8, 8>(&model, &bs1.u, &mut lin_res, active);
            assert_ray_res_bits_eq(&ref_res, &lin_res);

            let mut bkt_res = vec![[F32x8::splat(0.0); 2]; m];
            let mut s_bkt = ResidualBlockScratch::<2>::new_with_block_rows(m, n, 7);
            assert!(!s_bkt.bucket_head.is_empty());
            s_bkt.rebuild::<F32x8, 8>(&model, &bs1.u, &mut bkt_res, active);
            assert_ray_res_bits_eq(&ref_res, &bkt_res);

            let mut bkt_res_2 = vec![[F32x8::splat(0.0); 2]; m];
            s_bkt.rebuild::<F32x8, 8>(&model, &bs1.u, &mut bkt_res_2, active);
            assert_ray_res_bits_eq(&ref_res, &bkt_res_2);

            let mut curless_res = vec![[F32x8::splat(0.0); 2]; m];
            let mut s_curless = ResidualBlockScratch::<2>::new_cursorless_with_block_rows(m, 7);
            s_curless.rebuild::<F32x8, 8>(&model, &bs1.u, &mut curless_res, active);
            assert_ray_res_bits_eq(&ref_res, &curless_res);

            let mut bs3 = FactorizedBatchS3F32::new(&model, active, 47_003);
            for slot in &mut bs3.q {
                let mut a = [[0.0_f32; 8]; 4];
                a[0].fill(1.0);
                for l in 0..active {
                    let v = random_unit_4d(&mut rng);
                    for (ac, &vc) in a.iter_mut().zip(v.iter()) {
                        ac[l] = vc as f32;
                    }
                }
                for c in 0..4 {
                    slot[c] = F32x8::load_slice(&a[c]);
                }
            }
            let mut ref3 = vec![[F32x8::splat(0.0); 4]; m];
            let mut s3_full = ResidualBlockScratch::<4>::new_with_block_rows(m, n, m);
            s3_full.rebuild::<F32x8, 8>(&model, &bs3.q, &mut ref3, active);

            let mut lin3 = vec![[F32x8::splat(0.0); 4]; m];
            let mut s3_lin = ResidualBlockScratch::<4>::new_with_block_rows(m, n, 17);
            assert!(s3_lin.bucket_head.is_empty());
            s3_lin.rebuild::<F32x8, 8>(&model, &bs3.q, &mut lin3, active);
            assert_ray_res_bits_eq(&ref3, &lin3);

            let mut bkt3 = vec![[F32x8::splat(0.0); 4]; m];
            let mut s3_bkt = ResidualBlockScratch::<4>::new_with_block_rows(m, n, 7);
            assert!(!s3_bkt.bucket_head.is_empty());
            s3_bkt.rebuild::<F32x8, 8>(&model, &bs3.q, &mut bkt3, active);
            assert_ray_res_bits_eq(&ref3, &bkt3);

            let mut curless3 = vec![[F32x8::splat(0.0); 4]; m];
            let mut s3_curless = ResidualBlockScratch::<4>::new_cursorless_with_block_rows(m, 7);
            s3_curless.rebuild::<F32x8, 8>(&model, &bs3.q, &mut curless3, active);
            assert_ray_res_bits_eq(&ref3, &curless3);
        }
    }

    #[test]
    fn median_positive_matches_sorted_reference() {
        let mut rng = ChaCha8Rng::seed_from_u64(47_010);
        assert_eq!(median_positive(&mut []), None);
        assert_eq!(median_positive(&mut [0.0]), None);
        assert_eq!(median_positive(&mut [-3.0, -1.0]), None);
        for len in [1usize, 2, 3, 4, 5, 6, 7, 16, 17, 64, 65] {
            for _ in 0..8 {
                let mut v1: Vec<f64> = (0..len)
                    .map(|k| {
                        if k % 5 == 0 {
                            1.5
                        } else {
                            rng.random_range(0.01..100.0)
                        }
                    })
                    .collect();
                let mut v2 = v1.clone();
                v2.sort_unstable_by(|a, b| a.total_cmp(b));
                let mid = len / 2;
                let expected = if len % 2 == 1 {
                    v2[mid]
                } else {
                    0.5 * (v2[mid - 1] + v2[mid])
                };
                assert_eq!(
                    median_positive(&mut v1).map(f64::to_bits),
                    Some(expected.to_bits())
                );
            }
        }
    }

    #[test]
    fn all_pairs_streamed_matches_reference_rounds() {
        for r in 0..=32usize {
            let mut expected = Vec::new();
            if r >= 2 {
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
                    expected.push(round);
                }
            }
            let mut actual = Vec::new();
            let mut buf = Vec::with_capacity(r / 2);
            if r >= 2 {
                let max_diag = 2 * r - 3;
                for diag in 1..=max_diag {
                    fill_all_pairs_round(r, diag, &mut buf);
                    if !buf.is_empty() {
                        actual.push(buf.clone());
                    }
                }
            }
            assert_eq!(actual, expected);
            assert!(buf.capacity() <= r / 2 + 1);
        }
    }

    #[test]
    fn sparse_linear_and_inplace_reg_csr_and_f32_ready() {
        let model_empty = FactorizedIsing::new(
            2,
            4,
            vec![0, 1, 2, 3, 4],
            vec![0, 0, 1, 1],
            vec![1.0, 2.0, -1.0, 3.0],
            vec![0.5, -0.5],
            0.5,
            vec![(3, 0, 1.0), (0, 3, 0.5), (2, 1, -0.25)],
            Vec::new(),
        )
        .expect("empty linear model");
        assert!(!model_empty.has_linear());
        assert!(model_empty.linear().is_empty());
        assert!(model_empty.f32_ready());
        assert_eq!(model_empty.reg_offsets, vec![0, 1, 2, 3, 4]);
        assert_eq!(model_empty.reg_nbr, vec![3, 2, 1, 0]);
        assert_eq!(model_empty.reg_w, vec![1.5, -0.25, -0.25, 1.5]);

        let model_zeros = FactorizedIsing::new(
            2,
            4,
            vec![0, 1, 2, 3, 4],
            vec![0, 0, 1, 1],
            vec![1.0, 2.0, -1.0, 3.0],
            vec![0.5, -0.5],
            0.5,
            vec![(0, 3, 1.5), (1, 2, -0.25)],
            vec![0.0; 4],
        )
        .expect("all-zero linear model");
        assert!(!model_zeros.has_linear());
        assert!(model_zeros.linear().is_empty());
        assert_eq!(model_empty.ising_field, model_zeros.ising_field);
        assert_eq!(model_empty.ising_const, model_zeros.ising_const);

        let model_nz = FactorizedIsing::new(
            2,
            4,
            vec![0, 1, 2, 3, 4],
            vec![0, 0, 1, 1],
            vec![1.0, 2.0, -1.0, 3.0],
            vec![0.5, -0.5],
            0.5,
            vec![(0, 3, 1.5), (1, 2, -0.25)],
            vec![0.0, 0.25, 0.0, -0.5],
        )
        .expect("nonzero linear model");
        assert!(model_nz.has_linear());
        assert_eq!(model_nz.linear(), &[0.0, 0.25, 0.0, -0.5]);

        let bad_val = FactorizedIsing::new(
            1,
            2,
            vec![0, 1, 2],
            vec![0, 0],
            vec![1.0e13, 1.0],
            vec![0.0],
            1.0,
            Vec::new(),
            Vec::new(),
        )
        .expect("bad val model");
        assert!(!bad_val.f32_ready());

        let bad_reg = FactorizedIsing::new(
            1,
            2,
            vec![0, 1, 2],
            vec![0, 0],
            vec![1.0, 1.0],
            vec![0.0],
            1.0,
            vec![(0, 1, 2.0e12)],
            Vec::new(),
        )
        .expect("bad reg model");
        assert!(!bad_reg.f32_ready());

        let bad_field = FactorizedIsing::new(
            1,
            2,
            vec![0, 1, 2],
            vec![0, 0],
            vec![1.0, 1.0],
            vec![0.0],
            1.0,
            Vec::new(),
            vec![4.0e12, 0.0],
        )
        .expect("bad field model");
        assert!(!bad_field.f32_ready());
    }

    #[test]
    fn shared_scratch_pool_single_allocation_and_w8_reference_parity_matrix() {
        let m_big = 3_000_000usize;
        let n_big = 65_000_000usize;
        for r in [15usize, 23usize] {
            let max_w = max_decomposed_batch_width(r);
            assert_eq!(max_w, 8);
            let num_batches = decompose_batch_count(r);
            let slot_s3 = factorized_residual_scratch_slot_bytes(
                m_big,
                n_big,
                4 * max_w * 8,
                FACTORIZED_RESIDUAL_BLOCK_ROWS,
            );
            let max_par = 4usize.min(num_batches).max(1);
            let slots = F64_SCRATCH_RAM_BUDGET_BYTES
                .checked_div(slot_s3)
                .map_or(max_par, |s| s.clamp(1, max_par));
            assert_eq!(slots, 1);
            assert!(slots * slot_s3 <= F64_SCRATCH_RAM_BUDGET_BYTES);
            let ws_c1 = estimate_factorized_working_set_bytes(
                n_big,
                m_big,
                n_big,
                0,
                FactorizedKernel::S3,
                r,
                8,
                FactorizedPrecision::F32,
                false,
                slots,
            );
            let ws_c4 = estimate_factorized_working_set_bytes(
                n_big,
                m_big,
                n_big,
                0,
                FactorizedKernel::S3,
                r,
                8,
                FactorizedPrecision::F32,
                false,
                slots,
            );
            assert_eq!(ws_c1, ws_c4);
        }

        let s_w1 = ResidualBlockScratch::<2>::new_with_lane_cap(1024, 256, 1);
        let s_w8 = ResidualBlockScratch::<2>::new_with_lane_cap(1024, 256, 8);
        assert_eq!(s_w1.buf.len(), 1024 * 2);
        assert_eq!(s_w8.buf.len(), 1024 * 2 * 8);

        let model = build_small_test_model(32, 24, 44_777);
        let alpha_deg = 25.0_f64;
        let alpha_rad = alpha_deg.to_radians();
        for kernel in [FactorizedKernel::S1, FactorizedKernel::S3] {
            for no_rgcx in [true, false] {
                for r in 1usize..=15usize {
                    let cfg = FactorizedSolveConfig {
                        kernel,
                        replicas: r,
                        sweeps: 24,
                        warmup: 8,
                        interval: 8,
                        alpha_deg: Some(alpha_deg),
                        temperature: None,
                        temp_final: None,
                        quench: false,
                        no_rgcx,
                        pair_schedule: PairSchedule::Butterfly2,
                        time_limit_s: None,
                        seed: 44_888,
                        cores: 1,
                        exact_f64: false,
                    };
                    let adaptive = solve_factorized(&model, &cfg).expect("adaptive solve");

                    let seeds: Vec<u64> = (0..r)
                        .map(|idx| {
                            cfg.seed
                                .wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                        })
                        .collect();
                    let rgcx_enabled = !no_rgcx && r >= 2;
                    let ref_specs: Vec<(usize, usize)> = if rgcx_enabled {
                        decompose_batch_specs(r)
                    } else {
                        let nb_w8 = r.div_ceil(8);
                        (0..nb_w8)
                            .map(|b| (b * 8, (r - b * 8).min(8)))
                            .collect()
                    };
                    let s1_pool = BoundedScratchPool::<ResidualBlockScratch<2>>::new(1);
                    let s3_pool = BoundedScratchPool::<ResidualBlockScratch<4>>::new(1);
                    let mut ref_s1 = Vec::new();
                    let mut ref_s3 = Vec::new();
                    let mut ref_reps: Vec<FactorizedReplica> = if !rgcx_enabled {
                        let mut reps = Vec::with_capacity(r);
                        for &(start, active) in &ref_specs {
                            if kernel == FactorizedKernel::S1 {
                                let (batch, mut chunk) = init_s1_batch_no_rgcx_w::<F32x8, 8>(
                                    &model,
                                    active,
                                    derive_factorized_batch_seed(cfg.seed, start / 8),
                                    &seeds[start..start + active],
                                );
                                ref_s1.push(batch);
                                reps.append(&mut chunk);
                            } else {
                                let (batch, mut chunk) = init_s3_batch_no_rgcx_w::<F32x8, 8>(
                                    &model,
                                    active,
                                    derive_factorized_batch_seed(cfg.seed, start / 8),
                                    &seeds[start..start + active],
                                );
                                ref_s3.push(batch);
                                reps.append(&mut chunk);
                            }
                        }
                        reps
                    } else {
                        let reps: Vec<FactorizedReplica> = seeds
                            .iter()
                            .map(|&s| {
                                FactorizedReplica::new(
                                    &model,
                                    kernel,
                                    s,
                                    ReplicaContInit::F32,
                                    false,
                                )
                            })
                            .collect();
                        for &(start, active) in &ref_specs {
                            if kernel == FactorizedKernel::S1 {
                                ref_s1.push(FactorizedBatchS1F32::new(
                                    &model,
                                    active,
                                    derive_factorized_batch_seed(cfg.seed, start / 8),
                                ));
                            } else {
                                ref_s3.push(FactorizedBatchS3F32::new(
                                    &model,
                                    active,
                                    derive_factorized_batch_seed(cfg.seed, start / 8),
                                ));
                            }
                        }
                        reps
                    };

                    let schedule = if rgcx_enabled {
                        Some(FactorizedRgcxSchedule::new(r, cfg.pair_schedule))
                    } else {
                        None
                    };
                    let ws_pool = BoundedScratchPool::new(1);
                    let mut rgcx_order = Vec::with_capacity(r);
                    let mut best_energy = f64::INFINITY;
                    let mut best_x = Vec::new();
                    let mut ref_stats = FactorizedRgcxStats::default();
                    update_global_best(&ref_reps, &mut best_energy, &mut best_x);
                    let mut sweep = 0usize;
                    let mut first = true;
                    while sweep < cfg.sweeps {
                        let step_len = if first {
                            first = false;
                            if rgcx_enabled {
                                cfg.warmup.max(cfg.interval).min(cfg.sweeps - sweep)
                            } else {
                                cfg.sweeps - sweep
                            }
                        } else {
                            cfg.interval.min(cfg.sweeps - sweep)
                        };
                        let mut rem = ref_reps.as_mut_slice();
                        let mut ref_slices: Vec<&mut [FactorizedReplica]> =
                            Vec::with_capacity(ref_specs.len());
                        for &(_, width) in &ref_specs {
                            let (head, tail) = rem.split_at_mut(width);
                            ref_slices.push(head);
                            rem = tail;
                        }
                        if kernel == FactorizedKernel::S1 {
                            for (batch, chunk) in ref_s1.iter_mut().zip(ref_slices.iter_mut()) {
                                if rgcx_enabled {
                                    let need_pack = chunk.iter().any(|rep| {
                                        matches!(rep.cont, ContState::S1F32 { dirty: true, .. })
                                    });
                                    if need_pack {
                                        let mut sc = s1_pool.checkout(|| {
                                            ResidualBlockScratch::<2>::new(
                                                model.num_meas,
                                                model.num_vars,
                                            )
                                        });
                                        pack_s1_batch_from_replicas_w(
                                            &model, batch, chunk, &mut sc,
                                        );
                                    }
                                    batch.step_sweeps_with_pool(
                                        &model, step_len, alpha_rad, &s1_pool, 8,
                                    );
                                    unpack_s1_batch_into_replicas_w(&model, batch, chunk);
                                } else {
                                    batch.step_sweeps_with_pool(
                                        &model, step_len, alpha_rad, &s1_pool, 8,
                                    );
                                    unpack_s1_batch_binary_into_replicas_w(&model, batch, chunk);
                                }
                            }
                        } else {
                            for (batch, chunk) in ref_s3.iter_mut().zip(ref_slices.iter_mut()) {
                                if rgcx_enabled {
                                    let need_pack = chunk.iter().any(|rep| {
                                        matches!(rep.cont, ContState::S3F32 { dirty: true, .. })
                                    });
                                    if need_pack {
                                        let mut sc = s3_pool.checkout(|| {
                                            ResidualBlockScratch::<4>::new(
                                                model.num_meas,
                                                model.num_vars,
                                            )
                                        });
                                        pack_s3_batch_from_replicas_w(
                                            &model, batch, chunk, &mut sc,
                                        );
                                    }
                                    batch.step_sweeps_with_pool(
                                        &model, step_len, alpha_rad, &s3_pool, 8,
                                    );
                                    unpack_s3_batch_into_replicas_w(&model, batch, chunk);
                                } else {
                                    batch.step_sweeps_with_pool(
                                        &model, step_len, alpha_rad, &s3_pool, 8,
                                    );
                                    unpack_s3_batch_binary_into_replicas_w(&model, batch, chunk);
                                }
                            }
                        }
                        sweep += step_len;
                        update_global_best(&ref_reps, &mut best_energy, &mut best_x);
                        if let Some(sched_ref) = &schedule {
                            let st = run_rgcx_pass(
                                &model,
                                &mut ref_reps,
                                &ws_pool,
                                sched_ref,
                                &mut rgcx_order,
                                false,
                            );
                            ref_stats.merge(st);
                            update_global_best(&ref_reps, &mut best_energy, &mut best_x);
                        }
                    }

                    let ref_energy = model.eval_binary_breakdown(&best_x).total;
                    assert_eq!(
                        adaptive.best_x, best_x,
                        "W8 parity mismatch best_x {:?} no_rgcx={} r={}",
                        kernel, no_rgcx, r
                    );
                    assert_eq!(
                        adaptive.best_energy.to_bits(),
                        ref_energy.to_bits(),
                        "W8 parity mismatch best_energy {:?} no_rgcx={} r={}",
                        kernel,
                        no_rgcx,
                        r
                    );
                    assert_eq!(
                        adaptive.rgcx_stats, ref_stats,
                        "W8 parity mismatch rgcx_stats {:?} no_rgcx={} r={}",
                        kernel, no_rgcx, r
                    );
                }
            }
        }
    }

    #[test]
    fn model_id_unique_and_clone_preserved_and_binary_candidate_validates() {
        let model_a = build_small_test_model(12, 8, 9101);
        let model_b = build_small_test_model(12, 8, 9101);
        let model_a_clone = model_a.clone();
        assert_ne!(model_a.model_id(), model_b.model_id());
        assert_eq!(model_a.model_id(), model_a_clone.model_id());

        let x = vec![0u8, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1];
        let mut cand = BinaryCandidate::new(&model_a, x.clone()).unwrap();
        assert_eq!(cand.model_id(), model_a.model_id());
        assert_eq!(cand.x(), x.as_slice());

        let (cx, cres, ce) = cand.clone().into_parts();
        assert!(BinaryCandidate::from_parts_checked(&model_a, cx.clone(), cres.clone(), ce).is_ok());

        let mut stale_res = cres.clone();
        stale_res[0] += 1.0;
        assert!(BinaryCandidate::from_parts_checked(&model_a, cx.clone(), stale_res, ce).is_err());

        assert!(BinaryCandidate::from_parts_checked(&model_a, cx.clone(), cres.clone(), ce + 1.0).is_err());
        assert!(BinaryCandidate::from_parts_checked(&model_a, vec![0u8; 3], cres.clone(), ce).is_err());
        assert!(BinaryCandidate::from_parts_checked(&model_a, cx.clone(), vec![0.0; 2], ce).is_err());
        let mut bad_x = cx;
        bad_x[0] = 2;
        assert!(BinaryCandidate::from_parts_checked(&model_a, bad_x, cres, ce).is_err());

        let de = cand.single_flip_delta(0);
        let e0 = cand.energy();
        assert_eq!(cand.apply_single_flip(0), de);
        assert!((cand.energy() - (e0 + de)).abs() < 1e-10);
        cand.refresh();
        assert!((cand.energy() - model_a.eval_binary(cand.x())).abs() < 1e-10);

        let pde = cand.pair_flip_delta(1, 2);
        let e1 = cand.energy();
        assert_eq!(cand.apply_pair_flip(1, 2), pde);
        assert!((cand.energy() - (e1 + pde)).abs() < 1e-10);

        let _ = cand.quench(8);
        assert!((cand.energy() - model_a.eval_binary(cand.x())).abs() < 1e-10);

        let b_s1 = FactorizedBatchS1F32::new(&model_a, 4, 1);
        let b_s3 = FactorizedBatchS3F32::new(&model_a, 4, 2);
        assert_eq!(b_s1.model_id(), model_a.model_id());
        assert_eq!(b_s3.model_id(), model_a.model_id());
    }

    #[test]
    fn from_parts_checked_rejects_large_scale_stale_residual_and_nonfinite_energy() {
        let model_big_b = FactorizedIsing::new(
            1,
            1,
            vec![0, 1],
            vec![0],
            vec![1.0],
            vec![1e10],
            1.0,
            Vec::new(),
            Vec::new(),
        )
        .unwrap();
        let x0 = vec![0u8];
        let exp_e = model_big_b.eval_binary(&x0);
        assert!(exp_e.is_finite());
        assert!(BinaryCandidate::from_parts_checked(&model_big_b, x0.clone(), vec![0.0], exp_e).is_err());
        assert!(BinaryCandidate::from_parts_checked(&model_big_b, x0, vec![-1e10], exp_e).is_ok());

        let model_ovf = FactorizedIsing::new(
            1,
            2,
            vec![0, 1, 2],
            vec![0, 0],
            vec![8e153, -8e153],
            vec![0.0],
            2.0,
            Vec::new(),
            Vec::new(),
        )
        .unwrap();
        let x_ovf = vec![1u8, 0];
        let exp_res_ovf = model_ovf.compute_scalar_residual(&x_ovf);
        assert!(exp_res_ovf[0].is_finite());
        assert!(!model_ovf.eval_binary(&x_ovf).is_finite());
        assert!(BinaryCandidate::from_parts_checked(&model_ovf, x_ovf.clone(), vec![0.0], 0.0).is_err());
        assert!(
            BinaryCandidate::from_parts_checked(&model_ovf, x_ovf, exp_res_ovf, f64::INFINITY)
                .is_err()
        );
    }

    #[test]
    #[should_panic(expected = "model_id")]
    fn eval_binary_from_residual_rejects_mismatched_model() {
        let model_a = build_small_test_model(12, 8, 9201);
        let model_b = build_small_test_model(12, 8, 9202);
        let cand_a = BinaryCandidate::new(&model_a, vec![0u8; 12]).unwrap();
        let _ = model_b.eval_binary_from_residual(&cand_a);
    }

    #[test]
    #[should_panic(expected = "model_id")]
    fn recombine_rejects_mismatched_candidate_model() {
        let model_a = build_small_test_model(12, 8, 9203);
        let model_b = build_small_test_model(12, 8, 9204);
        let mut ws = ButterflyWorkspace::new(&model_a);
        let mut cand_a = BinaryCandidate::new(&model_a, vec![0u8; 12]).unwrap();
        let mut cand_b = BinaryCandidate::new(&model_b, vec![1u8; 12]).unwrap();
        let _ = butterfly2_recombine_binary_pair(&model_a, &mut ws, &mut cand_a, &mut cand_b);
    }

    #[test]
    #[should_panic(expected = "model_id")]
    fn s1_batch_step_sweeps_rejects_mismatched_model() {
        let model_a = build_small_test_model(12, 8, 9205);
        let model_b = build_small_test_model(12, 8, 9206);
        let mut batch = FactorizedBatchS1F32::new(&model_a, 4, 7);
        batch.step_sweeps(&model_b, 1, 0.1);
    }

    #[test]
    #[should_panic(expected = "model_id")]
    fn s3_batch_step_sweeps_rejects_mismatched_model() {
        let model_a = build_small_test_model(12, 8, 9207);
        let model_b = build_small_test_model(12, 8, 9208);
        let mut batch = FactorizedBatchS3F32::new(&model_a, 4, 8);
        batch.step_sweeps(&model_b, 1, 0.1);
    }

    #[test]
    #[should_panic(expected = "model_id")]
    fn s1_batch_pack_rejects_mismatched_model() {
        let model_a = build_small_test_model(12, 8, 9209);
        let model_b = build_small_test_model(12, 8, 9210);
        let mut batch = FactorizedBatchS1F32::new(&model_a, 1, 9);
        let u = vec![[1.0_f64, 0.0]; 12];
        batch.pack_from_slices(&model_b, &[&u]);
    }
}

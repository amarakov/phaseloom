use crate::graph::{
    Adjacency, ColorClassRef, Graph, VertexColoring, INDEX_MASK_U32, SIGN_BIT_U32,
};
use crate::rgcx::{
    PairSchedule, RgcxEngine, RgcxPassStats, RgcxReplica, S3ReplicaF32, S3ReplicaF64, ScratchPool,
};
use crate::s1::U16_HALF_TURN;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::time::Instant;

pub trait VecF64: Copy + Send + Sync {
    const LANES: usize;
    type LaneArray: AsRef<[f64]> + AsMut<[f64]> + Default + Copy;
    fn splat(x: f64) -> Self;
    fn load_array(a: &Self::LaneArray) -> Self;
    fn store_array(self, out: &mut Self::LaneArray);
    fn mul(self, rhs: Self) -> Self;
    fn div(self, rhs: Self) -> Self;
    fn fma(self, a: Self, b: Self) -> Self;
    fn fms(self, a: Self, b: Self) -> Self;
    fn sqrt(self) -> Self;
    fn select_gt(lhs: Self, rhs: Self, a: Self, b: Self) -> Self;
    fn sin_cos(self) -> (Self, Self);
}

pub trait VecF32: Copy + Send + Sync {
    const LANES: usize;
    type LaneArray: AsRef<[f32]> + AsMut<[f32]> + Default + Copy;
    fn splat(x: f32) -> Self;
    fn load_array(a: &Self::LaneArray) -> Self;
    fn store_array(self, out: &mut Self::LaneArray);
    fn sub(self, rhs: Self) -> Self;
    fn mul(self, rhs: Self) -> Self;
    fn fma(self, a: Self, b: Self) -> Self;
    fn fms(self, a: Self, b: Self) -> Self;
    fn rsqrt_nr1(self) -> Self;
    fn rsqrt_nr2(self) -> Self;
    fn select_gt(lhs: Self, rhs: Self, a: Self, b: Self) -> Self;
}

#[cfg(target_arch = "aarch64")]
mod arch {
    use super::{VecF32, VecF64};
    use core::arch::aarch64::*;

    #[derive(Clone, Copy)]
    #[repr(transparent)]
    pub struct F64x2(pub float64x2_t);

    unsafe impl Send for F64x2 {}
    unsafe impl Sync for F64x2 {}

    impl VecF64 for F64x2 {
        const LANES: usize = 2;
        type LaneArray = [f64; 2];

        #[inline(always)]
        fn splat(x: f64) -> Self {
            unsafe { Self(vdupq_n_f64(x)) }
        }

        #[inline(always)]
        fn load_array(a: &[f64; 2]) -> Self {
            assert_eq!(a.len(), 2);
            unsafe { Self(vld1q_f64(a.as_ptr())) }
        }

        #[inline(always)]
        fn store_array(self, out: &mut [f64; 2]) {
            assert_eq!(out.len(), 2);
            unsafe { vst1q_f64(out.as_mut_ptr(), self.0) }
        }

        #[inline(always)]
        fn mul(self, rhs: Self) -> Self {
            unsafe { Self(vmulq_f64(self.0, rhs.0)) }
        }

        #[inline(always)]
        fn div(self, rhs: Self) -> Self {
            unsafe { Self(vdivq_f64(self.0, rhs.0)) }
        }

        #[inline(always)]
        fn fma(self, a: Self, b: Self) -> Self {
            unsafe { Self(vfmaq_f64(self.0, a.0, b.0)) }
        }

        #[inline(always)]
        fn fms(self, a: Self, b: Self) -> Self {
            unsafe { Self(vfmsq_f64(self.0, a.0, b.0)) }
        }

        #[inline(always)]
        fn sqrt(self) -> Self {
            unsafe { Self(vsqrtq_f64(self.0)) }
        }

        #[inline(always)]
        fn select_gt(lhs: Self, rhs: Self, a: Self, b: Self) -> Self {
            unsafe {
                let m = vcgtq_f64(lhs.0, rhs.0);
                Self(vbslq_f64(m, a.0, b.0))
            }
        }

        #[inline(always)]
        fn sin_cos(self) -> (Self, Self) {
            let mut buf = [0.0_f64; 2];
            self.store_array(&mut buf);
            let (s0, c0) = buf[0].sin_cos();
            let (s1, c1) = buf[1].sin_cos();
            (Self::load_array(&[s0, s1]), Self::load_array(&[c0, c1]))
        }
    }

    #[derive(Clone, Copy)]
    #[repr(C, align(32))]
    pub struct F64x4(pub F64x2, pub F64x2);

    impl VecF64 for F64x4 {
        const LANES: usize = 4;
        type LaneArray = [f64; 4];

        #[inline(always)]
        fn splat(x: f64) -> Self {
            let v = F64x2::splat(x);
            Self(v, v)
        }

        #[inline(always)]
        fn load_array(a: &[f64; 4]) -> Self {
            assert_eq!(a.len(), 4);
            unsafe {
                Self(
                    F64x2(vld1q_f64(a.as_ptr())),
                    F64x2(vld1q_f64(a.as_ptr().add(2))),
                )
            }
        }

        #[inline(always)]
        fn store_array(self, out: &mut [f64; 4]) {
            assert_eq!(out.len(), 4);
            unsafe {
                vst1q_f64(out.as_mut_ptr(), self.0 .0);
                vst1q_f64(out.as_mut_ptr().add(2), self.1 .0);
            }
        }

        #[inline(always)]
        fn mul(self, rhs: Self) -> Self {
            Self(self.0.mul(rhs.0), self.1.mul(rhs.1))
        }

        #[inline(always)]
        fn div(self, rhs: Self) -> Self {
            Self(self.0.div(rhs.0), self.1.div(rhs.1))
        }

        #[inline(always)]
        fn fma(self, a: Self, b: Self) -> Self {
            Self(self.0.fma(a.0, b.0), self.1.fma(a.1, b.1))
        }

        #[inline(always)]
        fn fms(self, a: Self, b: Self) -> Self {
            Self(self.0.fms(a.0, b.0), self.1.fms(a.1, b.1))
        }

        #[inline(always)]
        fn sqrt(self) -> Self {
            Self(self.0.sqrt(), self.1.sqrt())
        }

        #[inline(always)]
        fn select_gt(lhs: Self, rhs: Self, a: Self, b: Self) -> Self {
            Self(
                F64x2::select_gt(lhs.0, rhs.0, a.0, b.0),
                F64x2::select_gt(lhs.1, rhs.1, a.1, b.1),
            )
        }

        #[inline(always)]
        fn sin_cos(self) -> (Self, Self) {
            let (s0, c0) = self.0.sin_cos();
            let (s1, c1) = self.1.sin_cos();
            (Self(s0, s1), Self(c0, c1))
        }
    }

    #[derive(Clone, Copy)]
    #[repr(transparent)]
    pub struct F32x1(pub f32);

    impl VecF32 for F32x1 {
        const LANES: usize = 1;
        type LaneArray = [f32; 1];

        #[inline(always)]
        fn splat(x: f32) -> Self {
            Self(x)
        }

        #[inline(always)]
        fn load_array(a: &[f32; 1]) -> Self {
            Self(a[0])
        }

        #[inline(always)]
        fn store_array(self, out: &mut [f32; 1]) {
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
                let est = vrsqrte_f32(v);
                let est2 = vmul_f32(est, est);
                let step = vrsqrts_f32(v, est2);
                Self(vget_lane_f32::<0>(vmul_f32(est, step)))
            }
        }

        #[inline(always)]
        fn rsqrt_nr2(self) -> Self {
            unsafe {
                let v = vdup_n_f32(self.0);
                let est0 = vrsqrte_f32(v);
                let step0 = vrsqrts_f32(v, vmul_f32(est0, est0));
                let est1 = vmul_f32(est0, step0);
                let step1 = vrsqrts_f32(v, vmul_f32(est1, est1));
                Self(vget_lane_f32::<0>(vmul_f32(est1, step1)))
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

    impl VecF32 for F32x2 {
        const LANES: usize = 2;
        type LaneArray = [f32; 2];

        #[inline(always)]
        fn splat(x: f32) -> Self {
            unsafe { Self(vdup_n_f32(x)) }
        }

        #[inline(always)]
        fn load_array(a: &[f32; 2]) -> Self {
            unsafe { Self(vld1_f32(a.as_ptr())) }
        }

        #[inline(always)]
        fn store_array(self, out: &mut [f32; 2]) {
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
                let est = vrsqrte_f32(self.0);
                let est2 = vmul_f32(est, est);
                let step = vrsqrts_f32(self.0, est2);
                Self(vmul_f32(est, step))
            }
        }

        #[inline(always)]
        fn rsqrt_nr2(self) -> Self {
            unsafe {
                let est0 = vrsqrte_f32(self.0);
                let step0 = vrsqrts_f32(self.0, vmul_f32(est0, est0));
                let est1 = vmul_f32(est0, step0);
                let step1 = vrsqrts_f32(self.0, vmul_f32(est1, est1));
                Self(vmul_f32(est1, step1))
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

    impl VecF32 for F32x4 {
        const LANES: usize = 4;
        type LaneArray = [f32; 4];

        #[inline(always)]
        fn splat(x: f32) -> Self {
            unsafe { Self(vdupq_n_f32(x)) }
        }

        #[inline(always)]
        fn load_array(a: &[f32; 4]) -> Self {
            unsafe { Self(vld1q_f32(a.as_ptr())) }
        }

        #[inline(always)]
        fn store_array(self, out: &mut [f32; 4]) {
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
                let est = vrsqrteq_f32(self.0);
                let est2 = vmulq_f32(est, est);
                let step = vrsqrtsq_f32(self.0, est2);
                Self(vmulq_f32(est, step))
            }
        }

        #[inline(always)]
        fn rsqrt_nr2(self) -> Self {
            unsafe {
                let est0 = vrsqrteq_f32(self.0);
                let step0 = vrsqrtsq_f32(self.0, vmulq_f32(est0, est0));
                let est1 = vmulq_f32(est0, step0);
                let step1 = vrsqrtsq_f32(self.0, vmulq_f32(est1, est1));
                Self(vmulq_f32(est1, step1))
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
    pub struct F32x8(pub F32x4, pub F32x4);

    impl VecF32 for F32x8 {
        const LANES: usize = 8;
        type LaneArray = [f32; 8];

        #[inline(always)]
        fn splat(x: f32) -> Self {
            let v = F32x4::splat(x);
            Self(v, v)
        }

        #[inline(always)]
        fn load_array(a: &[f32; 8]) -> Self {
            unsafe {
                Self(
                    F32x4(vld1q_f32(a.as_ptr())),
                    F32x4(vld1q_f32(a.as_ptr().add(4))),
                )
            }
        }

        #[inline(always)]
        fn store_array(self, out: &mut [f32; 8]) {
            unsafe {
                vst1q_f32(out.as_mut_ptr(), self.0 .0);
                vst1q_f32(out.as_mut_ptr().add(4), self.1 .0);
            }
        }

        #[inline(always)]
        fn sub(self, rhs: Self) -> Self {
            Self(self.0.sub(rhs.0), self.1.sub(rhs.1))
        }

        #[inline(always)]
        fn mul(self, rhs: Self) -> Self {
            Self(self.0.mul(rhs.0), self.1.mul(rhs.1))
        }

        #[inline(always)]
        fn fma(self, a: Self, b: Self) -> Self {
            Self(self.0.fma(a.0, b.0), self.1.fma(a.1, b.1))
        }

        #[inline(always)]
        fn fms(self, a: Self, b: Self) -> Self {
            Self(self.0.fms(a.0, b.0), self.1.fms(a.1, b.1))
        }

        #[inline(always)]
        fn rsqrt_nr1(self) -> Self {
            Self(self.0.rsqrt_nr1(), self.1.rsqrt_nr1())
        }

        #[inline(always)]
        fn rsqrt_nr2(self) -> Self {
            Self(self.0.rsqrt_nr2(), self.1.rsqrt_nr2())
        }

        #[inline(always)]
        fn select_gt(lhs: Self, rhs: Self, a: Self, b: Self) -> Self {
            Self(
                F32x4::select_gt(lhs.0, rhs.0, a.0, b.0),
                F32x4::select_gt(lhs.1, rhs.1, a.1, b.1),
            )
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
mod arch {
    use super::{VecF32, VecF64};

    #[derive(Clone, Copy)]
    #[repr(C, align(16))]
    pub struct F64x2(pub [f64; 2]);

    impl VecF64 for F64x2 {
        const LANES: usize = 2;
        type LaneArray = [f64; 2];

        #[inline(always)]
        fn splat(x: f64) -> Self {
            Self([x, x])
        }

        #[inline(always)]
        fn load_array(a: &[f64; 2]) -> Self {
            Self(*a)
        }

        #[inline(always)]
        fn store_array(self, out: &mut [f64; 2]) {
            *out = self.0;
        }

        #[inline(always)]
        fn mul(self, rhs: Self) -> Self {
            Self([self.0[0] * rhs.0[0], self.0[1] * rhs.0[1]])
        }

        #[inline(always)]
        fn div(self, rhs: Self) -> Self {
            Self([self.0[0] / rhs.0[0], self.0[1] / rhs.0[1]])
        }

        #[inline(always)]
        fn fma(self, a: Self, b: Self) -> Self {
            Self([
                a.0[0].mul_add(b.0[0], self.0[0]),
                a.0[1].mul_add(b.0[1], self.0[1]),
            ])
        }

        #[inline(always)]
        fn fms(self, a: Self, b: Self) -> Self {
            Self([
                (-a.0[0]).mul_add(b.0[0], self.0[0]),
                (-a.0[1]).mul_add(b.0[1], self.0[1]),
            ])
        }

        #[inline(always)]
        fn sqrt(self) -> Self {
            Self([self.0[0].sqrt(), self.0[1].sqrt()])
        }

        #[inline(always)]
        fn select_gt(lhs: Self, rhs: Self, a: Self, b: Self) -> Self {
            Self([
                if lhs.0[0] > rhs.0[0] { a.0[0] } else { b.0[0] },
                if lhs.0[1] > rhs.0[1] { a.0[1] } else { b.0[1] },
            ])
        }

        #[inline(always)]
        fn sin_cos(self) -> (Self, Self) {
            let (s0, c0) = self.0[0].sin_cos();
            let (s1, c1) = self.0[1].sin_cos();
            (Self([s0, s1]), Self([c0, c1]))
        }
    }

    #[derive(Clone, Copy)]
    #[repr(C, align(32))]
    pub struct F64x4(pub [f64; 4]);

    impl VecF64 for F64x4 {
        const LANES: usize = 4;
        type LaneArray = [f64; 4];

        #[inline(always)]
        fn splat(x: f64) -> Self {
            Self([x, x, x, x])
        }

        #[inline(always)]
        fn load_array(a: &[f64; 4]) -> Self {
            Self(*a)
        }

        #[inline(always)]
        fn store_array(self, out: &mut [f64; 4]) {
            *out = self.0;
        }

        #[inline(always)]
        fn mul(self, rhs: Self) -> Self {
            Self([
                self.0[0] * rhs.0[0],
                self.0[1] * rhs.0[1],
                self.0[2] * rhs.0[2],
                self.0[3] * rhs.0[3],
            ])
        }

        #[inline(always)]
        fn div(self, rhs: Self) -> Self {
            Self([
                self.0[0] / rhs.0[0],
                self.0[1] / rhs.0[1],
                self.0[2] / rhs.0[2],
                self.0[3] / rhs.0[3],
            ])
        }

        #[inline(always)]
        fn fma(self, a: Self, b: Self) -> Self {
            Self([
                a.0[0].mul_add(b.0[0], self.0[0]),
                a.0[1].mul_add(b.0[1], self.0[1]),
                a.0[2].mul_add(b.0[2], self.0[2]),
                a.0[3].mul_add(b.0[3], self.0[3]),
            ])
        }

        #[inline(always)]
        fn fms(self, a: Self, b: Self) -> Self {
            Self([
                (-a.0[0]).mul_add(b.0[0], self.0[0]),
                (-a.0[1]).mul_add(b.0[1], self.0[1]),
                (-a.0[2]).mul_add(b.0[2], self.0[2]),
                (-a.0[3]).mul_add(b.0[3], self.0[3]),
            ])
        }

        #[inline(always)]
        fn sqrt(self) -> Self {
            Self([
                self.0[0].sqrt(),
                self.0[1].sqrt(),
                self.0[2].sqrt(),
                self.0[3].sqrt(),
            ])
        }

        #[inline(always)]
        fn select_gt(lhs: Self, rhs: Self, a: Self, b: Self) -> Self {
            Self([
                if lhs.0[0] > rhs.0[0] { a.0[0] } else { b.0[0] },
                if lhs.0[1] > rhs.0[1] { a.0[1] } else { b.0[1] },
                if lhs.0[2] > rhs.0[2] { a.0[2] } else { b.0[2] },
                if lhs.0[3] > rhs.0[3] { a.0[3] } else { b.0[3] },
            ])
        }

        #[inline(always)]
        fn sin_cos(self) -> (Self, Self) {
            let (s0, c0) = self.0[0].sin_cos();
            let (s1, c1) = self.0[1].sin_cos();
            let (s2, c2) = self.0[2].sin_cos();
            let (s3, c3) = self.0[3].sin_cos();
            (Self([s0, s1, s2, s3]), Self([c0, c1, c2, c3]))
        }
    }

    #[derive(Clone, Copy)]
    #[repr(transparent)]
    pub struct F32x1(pub f32);

    impl VecF32 for F32x1 {
        const LANES: usize = 1;
        type LaneArray = [f32; 1];

        #[inline(always)]
        fn splat(x: f32) -> Self {
            Self(x)
        }

        #[inline(always)]
        fn load_array(a: &[f32; 1]) -> Self {
            Self(a[0])
        }

        #[inline(always)]
        fn store_array(self, out: &mut [f32; 1]) {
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
        fn rsqrt_nr2(self) -> Self {
            self.rsqrt_nr1()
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

    impl VecF32 for F32x2 {
        const LANES: usize = 2;
        type LaneArray = [f32; 2];

        #[inline(always)]
        fn splat(x: f32) -> Self {
            Self([x, x])
        }

        #[inline(always)]
        fn load_array(a: &[f32; 2]) -> Self {
            Self(*a)
        }

        #[inline(always)]
        fn store_array(self, out: &mut [f32; 2]) {
            *out = self.0;
        }

        #[inline(always)]
        fn sub(self, rhs: Self) -> Self {
            Self([self.0[0] - rhs.0[0], self.0[1] - rhs.0[1]])
        }

        #[inline(always)]
        fn mul(self, rhs: Self) -> Self {
            Self([self.0[0] * rhs.0[0], self.0[1] * rhs.0[1]])
        }

        #[inline(always)]
        fn fma(self, a: Self, b: Self) -> Self {
            Self([
                a.0[0].mul_add(b.0[0], self.0[0]),
                a.0[1].mul_add(b.0[1], self.0[1]),
            ])
        }

        #[inline(always)]
        fn fms(self, a: Self, b: Self) -> Self {
            Self([
                (-a.0[0]).mul_add(b.0[0], self.0[0]),
                (-a.0[1]).mul_add(b.0[1], self.0[1]),
            ])
        }

        #[inline(always)]
        fn rsqrt_nr1(self) -> Self {
            Self([1.0_f32 / self.0[0].sqrt(), 1.0_f32 / self.0[1].sqrt()])
        }

        #[inline(always)]
        fn rsqrt_nr2(self) -> Self {
            self.rsqrt_nr1()
        }

        #[inline(always)]
        fn select_gt(lhs: Self, rhs: Self, a: Self, b: Self) -> Self {
            Self([
                if lhs.0[0] > rhs.0[0] { a.0[0] } else { b.0[0] },
                if lhs.0[1] > rhs.0[1] { a.0[1] } else { b.0[1] },
            ])
        }
    }

    #[derive(Clone, Copy)]
    #[repr(C, align(16))]
    pub struct F32x4(pub [f32; 4]);

    impl VecF32 for F32x4 {
        const LANES: usize = 4;
        type LaneArray = [f32; 4];

        #[inline(always)]
        fn splat(x: f32) -> Self {
            Self([x, x, x, x])
        }

        #[inline(always)]
        fn load_array(a: &[f32; 4]) -> Self {
            Self(*a)
        }

        #[inline(always)]
        fn store_array(self, out: &mut [f32; 4]) {
            *out = self.0;
        }

        #[inline(always)]
        fn sub(self, rhs: Self) -> Self {
            Self([
                self.0[0] - rhs.0[0],
                self.0[1] - rhs.0[1],
                self.0[2] - rhs.0[2],
                self.0[3] - rhs.0[3],
            ])
        }

        #[inline(always)]
        fn mul(self, rhs: Self) -> Self {
            Self([
                self.0[0] * rhs.0[0],
                self.0[1] * rhs.0[1],
                self.0[2] * rhs.0[2],
                self.0[3] * rhs.0[3],
            ])
        }

        #[inline(always)]
        fn fma(self, a: Self, b: Self) -> Self {
            Self([
                a.0[0].mul_add(b.0[0], self.0[0]),
                a.0[1].mul_add(b.0[1], self.0[1]),
                a.0[2].mul_add(b.0[2], self.0[2]),
                a.0[3].mul_add(b.0[3], self.0[3]),
            ])
        }

        #[inline(always)]
        fn fms(self, a: Self, b: Self) -> Self {
            Self([
                (-a.0[0]).mul_add(b.0[0], self.0[0]),
                (-a.0[1]).mul_add(b.0[1], self.0[1]),
                (-a.0[2]).mul_add(b.0[2], self.0[2]),
                (-a.0[3]).mul_add(b.0[3], self.0[3]),
            ])
        }

        #[inline(always)]
        fn rsqrt_nr1(self) -> Self {
            Self([
                1.0_f32 / self.0[0].sqrt(),
                1.0_f32 / self.0[1].sqrt(),
                1.0_f32 / self.0[2].sqrt(),
                1.0_f32 / self.0[3].sqrt(),
            ])
        }

        #[inline(always)]
        fn rsqrt_nr2(self) -> Self {
            self.rsqrt_nr1()
        }

        #[inline(always)]
        fn select_gt(lhs: Self, rhs: Self, a: Self, b: Self) -> Self {
            Self([
                if lhs.0[0] > rhs.0[0] { a.0[0] } else { b.0[0] },
                if lhs.0[1] > rhs.0[1] { a.0[1] } else { b.0[1] },
                if lhs.0[2] > rhs.0[2] { a.0[2] } else { b.0[2] },
                if lhs.0[3] > rhs.0[3] { a.0[3] } else { b.0[3] },
            ])
        }
    }

    #[derive(Clone, Copy)]
    #[repr(C, align(32))]
    pub struct F32x8(pub F32x4, pub F32x4);

    impl VecF32 for F32x8 {
        const LANES: usize = 8;
        type LaneArray = [f32; 8];

        #[inline(always)]
        fn splat(x: f32) -> Self {
            let v = F32x4::splat(x);
            Self(v, v)
        }

        #[inline(always)]
        fn load_array(a: &[f32; 8]) -> Self {
            Self(
                F32x4([a[0], a[1], a[2], a[3]]),
                F32x4([a[4], a[5], a[6], a[7]]),
            )
        }

        #[inline(always)]
        fn store_array(self, out: &mut [f32; 8]) {
            out[0] = self.0 .0[0];
            out[1] = self.0 .0[1];
            out[2] = self.0 .0[2];
            out[3] = self.0 .0[3];
            out[4] = self.1 .0[0];
            out[5] = self.1 .0[1];
            out[6] = self.1 .0[2];
            out[7] = self.1 .0[3];
        }

        #[inline(always)]
        fn sub(self, rhs: Self) -> Self {
            Self(self.0.sub(rhs.0), self.1.sub(rhs.1))
        }

        #[inline(always)]
        fn mul(self, rhs: Self) -> Self {
            Self(self.0.mul(rhs.0), self.1.mul(rhs.1))
        }

        #[inline(always)]
        fn fma(self, a: Self, b: Self) -> Self {
            Self(self.0.fma(a.0, b.0), self.1.fma(a.1, b.1))
        }

        #[inline(always)]
        fn fms(self, a: Self, b: Self) -> Self {
            Self(self.0.fms(a.0, b.0), self.1.fms(a.1, b.1))
        }

        #[inline(always)]
        fn rsqrt_nr1(self) -> Self {
            Self(self.0.rsqrt_nr1(), self.1.rsqrt_nr1())
        }

        #[inline(always)]
        fn rsqrt_nr2(self) -> Self {
            Self(self.0.rsqrt_nr2(), self.1.rsqrt_nr2())
        }

        #[inline(always)]
        fn select_gt(lhs: Self, rhs: Self, a: Self, b: Self) -> Self {
            Self(
                F32x4::select_gt(lhs.0, rhs.0, a.0, b.0),
                F32x4::select_gt(lhs.1, rhs.1, a.1, b.1),
            )
        }
    }
}

pub use arch::{F32x1, F32x2, F32x4, F32x8, F64x2, F64x4};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum S3RetractionMode {
    #[default]
    Cayley,
    Projective,
}

impl S3RetractionMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "cayley" => Ok(Self::Cayley),
            "projective" | "proj" => Ok(Self::Projective),
            other => Err(format!(
                "invalid S3 retraction mode '{}': expected cayley or projective",
                other
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cayley => "cayley",
            Self::Projective => "projective",
        }
    }
}

#[derive(Debug, Clone)]
enum S3ColorStorage {
    UnitDeg4 {
        colors: Vec<(Vec<u32>, Vec<[u32; 4]>)>,
    },
    UnitDeg4Ref {
        num_colors: usize,
    },
    Csr {
        colors: Vec<Vec<u32>>,
        offsets: Vec<u32>,
        nbr_idx: Vec<u32>,
        nbr_w: Vec<i32>,
        fields: Vec<i32>,
    },
    CsrRef {
        num_colors: usize,
        num_half_edges: usize,
    },
}

enum S3ExtRef<'a> {
    None,
    UnitDeg4 {
        coloring: &'a VertexColoring,
        adj4: &'a [[u32; 4]],
    },
    Csr {
        coloring: &'a VertexColoring,
        offsets: &'a [u32],
        nbr_idx: &'a [u32],
        nbr_w: &'a [i32],
        fields: &'a [i32],
    },
}

#[derive(Debug, Clone)]
pub struct S3ColorGraph {
    graph_id: u64,
    num_nodes: usize,
    is_bipartite: bool,
    storage: S3ColorStorage,
}

impl S3ColorGraph {
    pub fn from_graph(graph: &Graph, coloring: &VertexColoring) -> Self {
        Self::from_graph_inner(graph, coloring, false)
    }

    pub fn from_graph_ref(graph: &Graph, coloring: &VertexColoring) -> Self {
        Self::from_graph_inner(graph, coloring, true)
    }

    fn from_graph_inner(graph: &Graph, coloring: &VertexColoring, borrow_graph: bool) -> Self {
        let n = graph.num_nodes();
        assert_eq!(coloring.graph_id(), graph.graph_id());
        assert_eq!(coloring.num_nodes(), n);
        let storage = match graph.adj() {
            Adjacency::UnitDeg4(adj4) => {
                assert_eq!(adj4.len(), n);
                if borrow_graph {
                    for row in adj4 {
                        for &entry in row {
                            assert!(((entry & INDEX_MASK_U32) as usize) < n);
                        }
                    }
                    for c in 0..coloring.num_colors() {
                        coloring.color_class(c).for_each_usize(|ui| assert!(ui < n));
                    }
                    S3ColorStorage::UnitDeg4Ref {
                        num_colors: coloring.num_colors(),
                    }
                } else {
                    let mut colors = Vec::with_capacity(coloring.num_colors());
                    for c in 0..coloring.num_colors() {
                        let cls = coloring.color_class(c);
                        let mut idxs = Vec::with_capacity(cls.len());
                        let mut nbrs = Vec::with_capacity(cls.len());
                        cls.for_each_usize(|ui| {
                            assert!(ui < n);
                            let row = adj4[ui];
                            for entry in row {
                                assert!(((entry & INDEX_MASK_U32) as usize) < n);
                            }
                            idxs.push(ui as u32);
                            nbrs.push(row);
                        });
                        colors.push((idxs, nbrs));
                    }
                    S3ColorStorage::UnitDeg4 { colors }
                }
            }
            Adjacency::Csr {
                offsets,
                nbr_idx,
                nbr_w,
            } => {
                assert_eq!(offsets.len(), n + 1);
                assert_eq!(nbr_idx.len(), nbr_w.len());
                assert_eq!(offsets[n] as usize, nbr_idx.len());
                for &v in nbr_idx {
                    assert!((v as usize) < n);
                }
                for c in 0..coloring.num_colors() {
                    coloring.color_class(c).for_each_usize(|ui| assert!(ui < n));
                }
                if borrow_graph {
                    S3ColorStorage::CsrRef {
                        num_colors: coloring.num_colors(),
                        num_half_edges: nbr_idx.len(),
                    }
                } else {
                    S3ColorStorage::Csr {
                        colors: coloring.colors_to_vec(),
                        offsets: offsets.clone(),
                        nbr_idx: nbr_idx.clone(),
                        nbr_w: nbr_w.clone(),
                        fields: graph.fields().to_vec(),
                    }
                }
            }
        };
        Self {
            graph_id: graph.graph_id(),
            num_nodes: n,
            is_bipartite: coloring.is_bipartite(),
            storage,
        }
    }

    #[inline]
    pub fn graph_id(&self) -> u64 {
        self.graph_id
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    #[inline]
    pub fn is_bipartite(&self) -> bool {
        self.is_bipartite
    }

    #[inline]
    pub fn is_borrowed(&self) -> bool {
        matches!(
            self.storage,
            S3ColorStorage::UnitDeg4Ref { .. } | S3ColorStorage::CsrRef { .. }
        )
    }

    #[inline]
    pub fn is_borrowed_csr(&self) -> bool {
        matches!(self.storage, S3ColorStorage::CsrRef { .. })
    }

    pub fn heap_bytes(&self) -> usize {
        match &self.storage {
            S3ColorStorage::UnitDeg4 { colors } => colors
                .iter()
                .map(|(i, n)| {
                    i.len() * std::mem::size_of::<u32>()
                        + n.len() * std::mem::size_of::<[u32; 4]>()
                })
                .sum(),
            S3ColorStorage::UnitDeg4Ref { .. } => 0,
            S3ColorStorage::Csr {
                colors,
                offsets,
                nbr_idx,
                nbr_w,
                fields,
            } => {
                colors.iter().map(|v| v.len() * 4).sum::<usize>()
                    + offsets.len() * 4
                    + nbr_idx.len() * 4
                    + nbr_w.len() * 4
                    + fields.len() * 4
            }
            S3ColorStorage::CsrRef { .. } => 0,
        }
    }

    #[inline]
    pub fn num_colors(&self) -> usize {
        match &self.storage {
            S3ColorStorage::UnitDeg4 { colors } => colors.len(),
            S3ColorStorage::UnitDeg4Ref { num_colors } => *num_colors,
            S3ColorStorage::Csr { colors, .. } => colors.len(),
            S3ColorStorage::CsrRef { num_colors, .. } => *num_colors,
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

#[inline(always)]
fn dot4<V: VecF64>(a: &[V; 4], b: &[V; 4]) -> V {
    let mut acc = a[0].mul(b[0]);
    acc = acc.fma(a[1], b[1]);
    acc = acc.fma(a[2], b[2]);
    acc.fma(a[3], b[3])
}

#[inline(always)]
fn accumulate_unit_tangent<V: VecF64>(
    acc: &mut [V; 4],
    pi: &[V; 4],
    pj: &[V; 4],
    coeff: V,
    one: V,
    zero: V,
    eps_sq: V,
) {
    let d = dot4(pi, pj);
    let norm_sq = one.fms(d, d);
    let safe_nsq = V::select_gt(norm_sq, eps_sq, norm_sq, one);
    let scale = V::select_gt(norm_sq, eps_sq, coeff.div(safe_nsq.sqrt()), zero);
    let t0 = pj[0].fms(d, pi[0]);
    let t1 = pj[1].fms(d, pi[1]);
    let t2 = pj[2].fms(d, pi[2]);
    let t3 = pj[3].fms(d, pi[3]);
    acc[0] = acc[0].fma(t0, scale);
    acc[1] = acc[1].fma(t1, scale);
    acc[2] = acc[2].fma(t2, scale);
    acc[3] = acc[3].fma(t3, scale);
}

#[inline(always)]
fn exp_map_s3<V: VecF64>(pi: [V; 4], vel: [V; 4], alpha_v: V, one: V, eps_sq: V) -> [V; 4] {
    let vp = dot4(&vel, &pi);
    let t0 = vel[0].fms(vp, pi[0]);
    let t1 = vel[1].fms(vp, pi[1]);
    let t2 = vel[2].fms(vp, pi[2]);
    let t3 = vel[3].fms(vp, pi[3]);
    let t = [t0, t1, t2, t3];
    let norm_sq = dot4(&t, &t);
    let safe_nsq = V::select_gt(norm_sq, eps_sq, norm_sq, one);
    let norm = safe_nsq.sqrt();
    let theta = alpha_v.mul(norm);
    let (sin_t, cos_t) = theta.sin_cos();
    let scale = sin_t.div(norm);
    let c0 = pi[0].mul(cos_t).fma(t0, scale);
    let c1 = pi[1].mul(cos_t).fma(t1, scale);
    let c2 = pi[2].mul(cos_t).fma(t2, scale);
    let c3 = pi[3].mul(cos_t).fma(t3, scale);
    [
        V::select_gt(norm_sq, eps_sq, c0, pi[0]),
        V::select_gt(norm_sq, eps_sq, c1, pi[1]),
        V::select_gt(norm_sq, eps_sq, c2, pi[2]),
        V::select_gt(norm_sq, eps_sq, c3, pi[3]),
    ]
}

fn normalize_all<V: VecF64>(phases: &mut [[V; 4]]) {
    let one = V::splat(1.0);
    let eps = V::splat(1e-24);
    for p in phases.iter_mut() {
        let nsq = dot4(p, p);
        let safe = V::select_gt(nsq, eps, nsq, one);
        let inv = one.div(safe.sqrt());
        p[0] = p[0].mul(inv);
        p[1] = p[1].mul(inv);
        p[2] = p[2].mul(inv);
        p[3] = p[3].mul(inv);
    }
}

pub struct S3State<V: VecF64> {
    phases: Vec<[V; 4]>,
    sweep_idx: usize,
}

pub type S3StateF64 = S3State<F64x2>;
pub type S3StateF64W4 = S3State<F64x4>;

impl<V: VecF64> S3State<V> {
    pub fn new(num_nodes: usize, seeds: &[u64]) -> Self {
        assert_eq!(seeds.len(), V::LANES);
        let mut rngs: Vec<ChaCha8Rng> = seeds
            .iter()
            .map(|&seed| ChaCha8Rng::seed_from_u64(seed))
            .collect();

        let mut phases = Vec::with_capacity(num_nodes);
        for _ in 0..num_nodes {
            let mut c0 = V::LaneArray::default();
            let mut c1 = V::LaneArray::default();
            let mut c2 = V::LaneArray::default();
            let mut c3 = V::LaneArray::default();
            {
                let s0 = c0.as_mut();
                let s1 = c1.as_mut();
                let s2 = c2.as_mut();
                let s3 = c3.as_mut();
                for (l, rng) in rngs.iter_mut().enumerate() {
                    let v = random_unit_4d(rng);
                    s0[l] = v[0];
                    s1[l] = v[1];
                    s2[l] = v[2];
                    s3[l] = v[3];
                }
            }
            phases.push([
                V::load_array(&c0),
                V::load_array(&c1),
                V::load_array(&c2),
                V::load_array(&c3),
            ]);
        }
        Self {
            phases,
            sweep_idx: 0,
        }
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.phases.len()
    }

    pub fn step_sweeps(&mut self, graph: &S3ColorGraph, num_sweeps: usize, alpha_rad: f64) {
        self.step_sweeps_inner(graph, None, num_sweeps, alpha_rad);
    }

    pub fn step_sweeps_with_graph(
        &mut self,
        s3_graph: &S3ColorGraph,
        graph: &Graph,
        coloring: &VertexColoring,
        num_sweeps: usize,
        alpha_rad: f64,
    ) {
        self.step_sweeps_inner(s3_graph, Some((graph, coloring)), num_sweeps, alpha_rad);
    }

    fn step_sweeps_inner(
        &mut self,
        graph: &S3ColorGraph,
        ext: Option<(&Graph, &VertexColoring)>,
        num_sweeps: usize,
        alpha_rad: f64,
    ) {
        assert_eq!(self.phases.len(), graph.num_nodes);
        if let Some((ext_graph, _)) = ext {
            assert_eq!(ext_graph.graph_id(), graph.graph_id);
        }
        if num_sweeps == 0 || alpha_rad == 0.0 {
            return;
        }
        const NORMALIZE_PERIOD: usize = 10;
        let one = V::splat(1.0);
        let neg_one = V::splat(-1.0);
        let zero = V::splat(0.0);
        let eps_sq = V::splat(1e-24);
        let alpha_v = V::splat(alpha_rad);

        let ext_ref = match &graph.storage {
            S3ColorStorage::UnitDeg4Ref { num_colors } => {
                let (ext_graph, ext_coloring) =
                    ext.expect("borrowed S3ColorGraph requires step_sweeps_with_graph");
                assert_eq!(ext_coloring.graph_id(), ext_graph.graph_id());
                let n = graph.num_nodes;
                assert_eq!(ext_graph.num_nodes(), n);
                assert_eq!(ext_coloring.num_nodes(), n);
                assert_eq!(ext_coloring.num_colors(), *num_colors);
                let Adjacency::UnitDeg4(adj4) = ext_graph.adj() else {
                    panic!("borrowed S3 UnitDeg4Ref requires Adjacency::UnitDeg4");
                };
                assert_eq!(adj4.len(), n);
                S3ExtRef::UnitDeg4 {
                    coloring: ext_coloring,
                    adj4: adj4.as_slice(),
                }
            }
            S3ColorStorage::CsrRef {
                num_colors,
                num_half_edges,
            } => {
                let (ext_graph, ext_coloring) =
                    ext.expect("borrowed S3ColorGraph requires step_sweeps_with_graph");
                assert_eq!(ext_coloring.graph_id(), ext_graph.graph_id());
                let n = graph.num_nodes;
                assert_eq!(ext_graph.num_nodes(), n);
                assert_eq!(ext_coloring.num_nodes(), n);
                assert_eq!(ext_coloring.num_colors(), *num_colors);
                let Adjacency::Csr {
                    offsets,
                    nbr_idx,
                    nbr_w,
                } = ext_graph.adj()
                else {
                    panic!("borrowed S3 CsrRef requires Adjacency::Csr");
                };
                let fields = ext_graph.fields();
                assert_eq!(offsets.len(), n + 1);
                assert_eq!(nbr_idx.len(), *num_half_edges);
                assert_eq!(nbr_idx.len(), nbr_w.len());
                assert_eq!(offsets[n] as usize, nbr_idx.len());
                assert!(fields.is_empty() || fields.len() == n);
                S3ExtRef::Csr {
                    coloring: ext_coloring,
                    offsets: offsets.as_slice(),
                    nbr_idx: nbr_idx.as_slice(),
                    nbr_w: nbr_w.as_slice(),
                    fields,
                }
            }
            _ => S3ExtRef::None,
        };

        for step_pos in 0..num_sweeps {
            match &graph.storage {
                S3ColorStorage::UnitDeg4 { colors } => {
                    for (idxs, nbrs) in colors {
                        assert_eq!(idxs.len(), nbrs.len());
                        for (&u, &row) in idxs.iter().zip(nbrs.iter()) {
                            let ui = u as usize;
                            let pi = self.phases[ui];
                            let mut vel = [zero; 4];
                            for entry in row {
                                let j = (entry & INDEX_MASK_U32) as usize;
                                let pj = self.phases[j];
                                let coeff = if (entry & SIGN_BIT_U32) != 0 {
                                    one
                                } else {
                                    neg_one
                                };
                                accumulate_unit_tangent(
                                    &mut vel, &pi, &pj, coeff, one, zero, eps_sq,
                                );
                            }
                            self.phases[ui] = exp_map_s3(pi, vel, alpha_v, one, eps_sq);
                        }
                    }
                }
                S3ColorStorage::UnitDeg4Ref { .. } => {
                    let S3ExtRef::UnitDeg4 { coloring, adj4 } = ext_ref else {
                        unreachable!("validated ext_ref");
                    };
                    for c in 0..coloring.num_colors() {
                        match coloring.color_class(c) {
                            ColorClassRef::Range { start, len } => {
                                let s = start as usize;
                                let e = s + len as usize;
                                for (off, &row) in adj4[s..e].iter().enumerate() {
                                    let ui = s + off;
                                    let pi = self.phases[ui];
                                    let mut vel = [zero; 4];
                                    for entry in row {
                                        let j = (entry & INDEX_MASK_U32) as usize;
                                        let pj = self.phases[j];
                                        let coeff = if (entry & SIGN_BIT_U32) != 0 {
                                            one
                                        } else {
                                            neg_one
                                        };
                                        accumulate_unit_tangent(
                                            &mut vel, &pi, &pj, coeff, one, zero, eps_sq,
                                        );
                                    }
                                    self.phases[ui] = exp_map_s3(pi, vel, alpha_v, one, eps_sq);
                                }
                            }
                            ColorClassRef::Slice(idxs) => {
                                for &u in idxs {
                                    let ui = u as usize;
                                    let row = adj4[ui];
                                    let pi = self.phases[ui];
                                    let mut vel = [zero; 4];
                                    for entry in row {
                                        let j = (entry & INDEX_MASK_U32) as usize;
                                        let pj = self.phases[j];
                                        let coeff = if (entry & SIGN_BIT_U32) != 0 {
                                            one
                                        } else {
                                            neg_one
                                        };
                                        accumulate_unit_tangent(
                                            &mut vel, &pi, &pj, coeff, one, zero, eps_sq,
                                        );
                                    }
                                    self.phases[ui] = exp_map_s3(pi, vel, alpha_v, one, eps_sq);
                                }
                            }
                        }
                    }
                }
                S3ColorStorage::Csr {
                    colors,
                    offsets,
                    nbr_idx,
                    nbr_w,
                    fields,
                } => {
                    for idxs in colors {
                        Self::step_csr_class(
                            &mut self.phases,
                            ColorClassRef::Slice(idxs),
                            offsets,
                            nbr_idx,
                            nbr_w,
                            fields,
                            alpha_v,
                            one,
                            neg_one,
                            zero,
                            eps_sq,
                        );
                    }
                }
                S3ColorStorage::CsrRef { .. } => {
                    let S3ExtRef::Csr {
                        coloring,
                        offsets,
                        nbr_idx,
                        nbr_w,
                        fields,
                    } = ext_ref
                    else {
                        unreachable!("validated ext_ref");
                    };
                    for c in 0..coloring.num_colors() {
                        Self::step_csr_class(
                            &mut self.phases,
                            coloring.color_class(c),
                            offsets,
                            nbr_idx,
                            nbr_w,
                            fields,
                            alpha_v,
                            one,
                            neg_one,
                            zero,
                            eps_sq,
                        );
                    }
                }
            }

            let is_last = step_pos + 1 == num_sweeps;
            if self.sweep_idx % NORMALIZE_PERIOD == 0 || is_last {
                normalize_all(&mut self.phases);
            }
            self.sweep_idx += 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_csr_class(
        phases: &mut [[V; 4]],
        class: ColorClassRef<'_>,
        offsets: &[u32],
        nbr_idx: &[u32],
        nbr_w: &[i32],
        fields: &[i32],
        alpha_v: V,
        one: V,
        neg_one: V,
        zero: V,
        eps_sq: V,
    ) {
        let has_fields = !fields.is_empty();
        let e0 = [one, zero, zero, zero];
        class.for_each_usize(|ui| {
            let pi = phases[ui];
            let mut vel = [zero; 4];
            let lo = offsets[ui] as usize;
            let hi = offsets[ui + 1] as usize;
            for e in lo..hi {
                let j = nbr_idx[e] as usize;
                let w = nbr_w[e];
                let pj = phases[j];
                let coeff = if w == 1 {
                    neg_one
                } else if w == -1 {
                    one
                } else {
                    V::splat(-(w as f64))
                };
                accumulate_unit_tangent(&mut vel, &pi, &pj, coeff, one, zero, eps_sq);
            }
            if has_fields {
                let h = fields[ui];
                if h != 0 {
                    let f_coeff = V::splat(-(h as f64));
                    accumulate_unit_tangent(&mut vel, &pi, &e0, f_coeff, one, zero, eps_sq);
                }
            }
            phases[ui] = exp_map_s3(pi, vel, alpha_v, one, eps_sq);
        });
    }

    pub fn fill_lane(&mut self, lane: usize, mut f: impl FnMut(usize) -> [f64; 4]) {
        assert!(lane < V::LANES);
        for (i, node) in self.phases.iter_mut().enumerate() {
            let v = f(i);
            let mut a0 = V::LaneArray::default();
            let mut a1 = V::LaneArray::default();
            let mut a2 = V::LaneArray::default();
            let mut a3 = V::LaneArray::default();
            node[0].store_array(&mut a0);
            node[1].store_array(&mut a1);
            node[2].store_array(&mut a2);
            node[3].store_array(&mut a3);
            a0.as_mut()[lane] = v[0];
            a1.as_mut()[lane] = v[1];
            a2.as_mut()[lane] = v[2];
            a3.as_mut()[lane] = v[3];
            *node = [
                V::load_array(&a0),
                V::load_array(&a1),
                V::load_array(&a2),
                V::load_array(&a3),
            ];
        }
    }

    pub fn unpack_into(&self, dst: &mut [&mut [[f64; 4]]]) {
        let count = dst.len().min(V::LANES);
        let n = self.phases.len();
        for slice in dst.iter().take(count) {
            assert_eq!(slice.len(), n);
        }
        if count == 0 || n == 0 {
            return;
        }
        const BLOCK: usize = 32;
        const MAX_TILED_LANES: usize = 4;
        if count <= MAX_TILED_LANES {
            let mut tile = [[[0.0_f64; 4]; BLOCK]; MAX_TILED_LANES];
            let mut base = 0usize;
            while base < n {
                let len = (n - base).min(BLOCK);
                for (k, node) in self.phases[base..base + len].iter().enumerate() {
                    let mut a0 = V::LaneArray::default();
                    let mut a1 = V::LaneArray::default();
                    let mut a2 = V::LaneArray::default();
                    let mut a3 = V::LaneArray::default();
                    node[0].store_array(&mut a0);
                    node[1].store_array(&mut a1);
                    node[2].store_array(&mut a2);
                    node[3].store_array(&mut a3);
                    let s0 = a0.as_ref();
                    let s1 = a1.as_ref();
                    let s2 = a2.as_ref();
                    let s3 = a3.as_ref();
                    for (l, lane_tile) in tile.iter_mut().take(count).enumerate() {
                        lane_tile[k] = [s0[l], s1[l], s2[l], s3[l]];
                    }
                }
                for (dst_lane, lane_tile) in dst.iter_mut().take(count).zip(tile.iter()) {
                    dst_lane[base..base + len].copy_from_slice(&lane_tile[..len]);
                }
                base += len;
            }
            return;
        }
        for (i, node) in self.phases.iter().enumerate() {
            let mut a0 = V::LaneArray::default();
            let mut a1 = V::LaneArray::default();
            let mut a2 = V::LaneArray::default();
            let mut a3 = V::LaneArray::default();
            node[0].store_array(&mut a0);
            node[1].store_array(&mut a1);
            node[2].store_array(&mut a2);
            node[3].store_array(&mut a3);
            let s0 = a0.as_ref();
            let s1 = a1.as_ref();
            let s2 = a2.as_ref();
            let s3 = a3.as_ref();
            for (l, slice) in dst.iter_mut().take(count).enumerate() {
                slice[i] = [s0[l], s1[l], s2[l], s3[l]];
            }
        }
    }

    pub fn pack_from(&mut self, src: &[&[[f64; 4]]]) {
        let count = src.len().min(V::LANES);
        assert!(count > 0);
        let n = self.phases.len();
        for slice in src.iter().take(count) {
            assert_eq!(slice.len(), n);
        }
        if n == 0 {
            return;
        }
        const BLOCK: usize = 32;
        const MAX_TILED_LANES: usize = 4;
        if count <= MAX_TILED_LANES {
            let mut tile = [[[0.0_f64; 4]; BLOCK]; MAX_TILED_LANES];
            let mut base = 0usize;
            while base < n {
                let len = (n - base).min(BLOCK);
                for (src_lane, lane_tile) in src.iter().take(count).zip(tile.iter_mut()) {
                    lane_tile[..len].copy_from_slice(&src_lane[base..base + len]);
                }
                for (k, node) in self.phases[base..base + len].iter_mut().enumerate() {
                    let mut a0 = V::LaneArray::default();
                    let mut a1 = V::LaneArray::default();
                    let mut a2 = V::LaneArray::default();
                    let mut a3 = V::LaneArray::default();
                    {
                        let s0 = a0.as_mut();
                        let s1 = a1.as_mut();
                        let s2 = a2.as_mut();
                        let s3 = a3.as_mut();
                        for (l, lane_tile) in tile.iter().take(count).enumerate() {
                            let v = lane_tile[k];
                            s0[l] = v[0];
                            s1[l] = v[1];
                            s2[l] = v[2];
                            s3[l] = v[3];
                        }
                        let v0 = tile[0][k];
                        for l in count..V::LANES {
                            s0[l] = v0[0];
                            s1[l] = v0[1];
                            s2[l] = v0[2];
                            s3[l] = v0[3];
                        }
                    }
                    *node = [
                        V::load_array(&a0),
                        V::load_array(&a1),
                        V::load_array(&a2),
                        V::load_array(&a3),
                    ];
                }
                base += len;
            }
            return;
        }
        for (i, node) in self.phases.iter_mut().enumerate() {
            let mut a0 = V::LaneArray::default();
            let mut a1 = V::LaneArray::default();
            let mut a2 = V::LaneArray::default();
            let mut a3 = V::LaneArray::default();
            {
                let s0 = a0.as_mut();
                let s1 = a1.as_mut();
                let s2 = a2.as_mut();
                let s3 = a3.as_mut();
                for (l, src_lane) in src.iter().take(count).enumerate() {
                    let v = src_lane[i];
                    s0[l] = v[0];
                    s1[l] = v[1];
                    s2[l] = v[2];
                    s3[l] = v[3];
                }
                let v0 = src[0][i];
                for l in count..V::LANES {
                    s0[l] = v0[0];
                    s1[l] = v0[1];
                    s2[l] = v0[2];
                    s3[l] = v0[3];
                }
            }
            *node = [
                V::load_array(&a0),
                V::load_array(&a1),
                V::load_array(&a2),
                V::load_array(&a3),
            ];
        }
    }
}

#[derive(Default)]
pub struct S3AlignScratch {
    k_flip: Vec<u8>,
    tmp_bits: Vec<u64>,
    plane_cand_u16: Vec<u16>,
    cand_u64: Vec<u64>,
    rand_normals: Vec<[f64; 4]>,
}

fn jacobi_eigen_4x4(mut a: [[f64; 4]; 4]) -> ([f64; 4], [[f64; 4]; 4]) {
    let mut v = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];

    for _ in 0..16 {
        let mut max_off = 0.0_f64;
        for p in 0..4 {
            for q in (p + 1)..4 {
                let apq = a[p][q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq < 1e-15 {
                    continue;
                }
                let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                let app = a[p][p] - t * apq;
                let aqq = a[q][q] + t * apq;
                a[p][p] = app;
                a[q][q] = aqq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;

                for r in 0..4 {
                    if r != p && r != q {
                        let arp = a[r][p];
                        let arq = a[r][q];
                        let nrp = c * arp - s * arq;
                        let nrq = s * arp + c * arq;
                        a[r][p] = nrp;
                        a[p][r] = nrp;
                        a[r][q] = nrq;
                        a[q][r] = nrq;
                    }
                }
                for row in &mut v {
                    let vp = row[p];
                    let vq = row[q];
                    row[p] = c * vp - s * vq;
                    row[q] = s * vp + c * vq;
                }
            }
        }
        if max_off < 1e-14 {
            break;
        }
    }

    let mut pairs: [(f64, usize); 4] = [(a[0][0], 0), (a[1][1], 1), (a[2][2], 2), (a[3][3], 3)];
    pairs.sort_by(|x, y| y.0.total_cmp(&x.0));

    let mut evals = [0.0; 4];
    let mut evecs = [[0.0; 4]; 4];
    for (rank, &(ev, col)) in pairs.iter().enumerate() {
        evals[rank] = ev;
        for (row, v_row) in v.iter().enumerate() {
            evecs[rank][row] = v_row[col];
        }
    }
    (evals, evecs)
}

#[derive(Clone, Copy)]
enum HouseholderOp {
    Identity,
    Negate,
    Reflect { w: [f64; 4], inv_half_w2: f64 },
}

#[inline]
fn prepare_householder_op(n: [f64; 4]) -> HouseholderOp {
    let norm = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2] + n[3] * n[3]).sqrt();
    if !(norm >= 1e-15 && norm.is_finite()) {
        return HouseholderOp::Identity;
    }
    let mut m = [n[0] / norm, n[1] / norm, n[2] / norm, n[3] / norm];
    if m[0].abs() > 1.0 - 1e-13 {
        return if m[0] < 0.0 {
            HouseholderOp::Negate
        } else {
            HouseholderOp::Identity
        };
    }
    if m[0] > 0.0 {
        m = [-m[0], -m[1], -m[2], -m[3]];
    }
    let w = [m[0] - 1.0, m[1], m[2], m[3]];
    let inv_half_w2 = 2.0 / (w[0] * w[0] + w[1] * w[1] + w[2] * w[2] + w[3] * w[3]);
    HouseholderOp::Reflect { w, inv_half_w2 }
}

pub fn householder_align_to_e0_f64(vecs: &mut [[f64; 4]], n: [f64; 4]) {
    match prepare_householder_op(n) {
        HouseholderOp::Identity => {}
        HouseholderOp::Negate => {
            for v in vecs.iter_mut() {
                v[0] = -v[0];
                v[1] = -v[1];
                v[2] = -v[2];
                v[3] = -v[3];
            }
        }
        HouseholderOp::Reflect { w, inv_half_w2 } => {
            for v in vecs.iter_mut() {
                let dot = w[0] * v[0] + w[1] * v[1] + w[2] * v[2] + w[3] * v[3];
                let scale = dot * inv_half_w2;
                v[0] -= scale * w[0];
                v[1] -= scale * w[1];
                v[2] -= scale * w[2];
                v[3] -= scale * w[3];
            }
        }
    }
}

pub fn householder_align_to_e0_f32(vecs: &mut [[f32; 4]], n: [f64; 4]) {
    match prepare_householder_op(n) {
        HouseholderOp::Identity => {}
        HouseholderOp::Negate => {
            for v in vecs.iter_mut() {
                v[0] = -v[0];
                v[1] = -v[1];
                v[2] = -v[2];
                v[3] = -v[3];
            }
        }
        HouseholderOp::Reflect { w, inv_half_w2 } => {
            for v in vecs.iter_mut() {
                let v0 = f64::from(v[0]);
                let v1 = f64::from(v[1]);
                let v2 = f64::from(v[2]);
                let v3 = f64::from(v[3]);
                let dot = w[0] * v0 + w[1] * v1 + w[2] * v2 + w[3] * v3;
                let scale = dot * inv_half_w2;
                v[0] = (v0 - scale * w[0]) as f32;
                v[1] = (v1 - scale * w[1]) as f32;
                v[2] = (v2 - scale * w[2]) as f32;
                v[3] = (v3 - scale * w[3]) as f32;
            }
        }
    }
}

trait S3VecRead {
    fn len(&self) -> usize;
    fn get_f64(&self, idx: usize) -> [f64; 4];
}

impl S3VecRead for [[f64; 4]] {
    #[inline(always)]
    fn len(&self) -> usize {
        <[[f64; 4]]>::len(self)
    }

    #[inline(always)]
    fn get_f64(&self, idx: usize) -> [f64; 4] {
        self[idx]
    }
}

impl S3VecRead for [[f32; 4]] {
    #[inline(always)]
    fn len(&self) -> usize {
        <[[f32; 4]]>::len(self)
    }

    #[inline(always)]
    fn get_f64(&self, idx: usize) -> [f64; 4] {
        let v = self[idx];
        [
            f64::from(v[0]),
            f64::from(v[1]),
            f64::from(v[2]),
            f64::from(v[3]),
        ]
    }
}

struct S3AlignSelection {
    e0_cut: i64,
    best_cut: i64,
    best_normal: [f64; 4],
    need_householder: bool,
}

#[inline(always)]
fn encode_plane_entry(p: [f64; 4], v1: [f64; 4], v2: [f64; 4]) -> u8 {
    const K: usize = 64;
    const RAD_TO_U16_F64: f64 = 65536.0 / (2.0 * std::f64::consts::PI);
    let x = p[0] * v1[0] + p[1] * v1[1] + p[2] * v1[2] + p[3] * v1[3];
    let y = p[0] * v2[0] + p[1] * v2[1] + p[2] * v2[2] + p[3] * v2[3];
    if x == 0.0 && y == 0.0 {
        return 0x80u8 | (K as u8);
    }
    let ang = y.atan2(x);
    let ang_pos = if ang < 0.0 {
        ang + 2.0 * std::f64::consts::PI
    } else {
        ang
    };
    let p_u16 = (ang_pos * RAD_TO_U16_F64) as u32 as u16;
    let s_bit = if p_u16 < U16_HALF_TURN { 0x80u8 } else { 0u8 };
    let q = p_u16 & 0x7FFF;
    s_bit | (((q >> 9) + 1) as u8)
}

#[inline]
fn plane_normal_from_diff(diff: &[i64; 65], v1: [f64; 4], v2: [f64; 4]) -> [f64; 4] {
    const K: usize = 64;
    let mut cur = 0i64;
    let mut best = i64::MIN;
    let mut best_k = 0usize;
    for (k, &d) in diff.iter().take(K).enumerate() {
        cur += d;
        if cur > best {
            best = cur;
            best_k = k;
        }
    }
    let theta = (best_k as f64) * (std::f64::consts::PI / (K as f64));
    let (st, ct) = theta.sin_cos();
    [
        -st * v1[0] + ct * v2[0],
        -st * v1[1] + ct * v2[1],
        -st * v1[2] + ct * v2[2],
        -st * v1[3] + ct * v2[3],
    ]
}

#[inline]
fn normalize_plane_eval_normal(plane_normal: [f64; 4]) -> Option<[f64; 4]> {
    let pnorm = (plane_normal[0] * plane_normal[0]
        + plane_normal[1] * plane_normal[1]
        + plane_normal[2] * plane_normal[2]
        + plane_normal[3] * plane_normal[3])
    .sqrt();
    if !(pnorm >= 1e-15 && pnorm.is_finite()) {
        return None;
    }
    let m = [
        plane_normal[0] / pnorm,
        plane_normal[1] / pnorm,
        plane_normal[2] / pnorm,
        plane_normal[3] / pnorm,
    ];
    Some(if m[0] > 0.0 && m[0] <= 1.0 - 1e-13 {
        [-m[0], -m[1], -m[2], -m[3]]
    } else {
        m
    })
}

#[inline]
fn eval_fused_edges_u16(
    graph: &Graph,
    packed: &[u16],
    v1: [f64; 4],
    v2: [f64; 4],
) -> ([i64; 64], [f64; 4]) {
    const K: usize = 64;
    let mut diff = [0i64; K + 1];
    let mut cand_cuts = [0i64; 64];
    for &(u, v, w) in graph.edges() {
        let pu = packed[u as usize];
        let pv = packed[v as usize];
        let w64 = i64::from(w);
        let x = pu ^ pv;

        for (k, slot) in cand_cuts[..8].iter_mut().enumerate() {
            *slot += w64 & -(((x >> k) & 1) as i64);
        }

        let ku = ((pu >> 8) & 0x7F) as usize;
        let kv = ((pv >> 8) & 0x7F) as usize;
        let ka = ku.min(kv);
        let kb = ku.max(kv);
        let s = ((x as i16) >> 15) as i64;
        diff[0] += w64 & s;
        let delta = (w64 ^ s).wrapping_sub(s);
        diff[ka] += delta;
        diff[kb] -= delta;
    }
    let plane_normal = plane_normal_from_diff(&diff, v1, v2);
    (cand_cuts, plane_normal)
}

#[inline]
fn eval_fused_edges_u64(
    graph: &Graph,
    cand_slice: &[u64],
    plane_slice: &[u8],
    v1: [f64; 4],
    v2: [f64; 4],
) -> ([i64; 64], [f64; 4]) {
    const K: usize = 64;
    let mut diff = [0i64; K + 1];
    let mut cand_cuts = [0i64; 64];
    for &(u, v, w) in graph.edges() {
        let ui = u as usize;
        let vi = v as usize;
        let w64 = i64::from(w);

        let mut rem = cand_slice[ui] ^ cand_slice[vi];
        while rem != 0 {
            let tz = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            cand_cuts[tz] += w64;
        }

        let eu = plane_slice[ui];
        let ev = plane_slice[vi];
        let ku = (eu & 0x7F) as usize;
        let kv = (ev & 0x7F) as usize;
        let ka = ku.min(kv);
        let kb = ku.max(kv);
        let s = (((eu ^ ev) as i8) >> 7) as i64;
        diff[0] += w64 & s;
        let delta = (w64 ^ s).wrapping_sub(s);
        diff[ka] += delta;
        diff[kb] -= delta;
    }
    let plane_normal = plane_normal_from_diff(&diff, v1, v2);
    (cand_cuts, plane_normal)
}

fn align_select_s3_emergent_plane<S: S3VecRead + ?Sized>(
    graph: &Graph,
    vecs: &S,
    bits: &mut [u64],
    num_random_cuts: usize,
    rng: &mut ChaCha8Rng,
    scratch: &mut S3AlignScratch,
) -> S3AlignSelection {
    let n = graph.num_nodes();
    let num_words = graph.num_words();
    assert_eq!(vecs.len(), n);
    assert!(bits.len() >= num_words);

    if graph.has_fields() {
        for (w, word_slot) in bits.iter_mut().take(num_words).enumerate() {
            let base = w << 6;
            let end = (base + 64).min(n);
            let mut word = 0u64;
            for i in base..end {
                if vecs.get_f64(i)[0] >= 0.0 {
                    word |= 1u64 << (i - base);
                }
            }
            *word_slot = word;
        }
        if bits.len() > num_words {
            bits[num_words..].fill(0);
        }
        let cut = graph.calculate_cut_bits(bits);
        return S3AlignSelection {
            e0_cut: cut,
            best_cut: cut,
            best_normal: [1.0, 0.0, 0.0, 0.0],
            need_householder: false,
        };
    }

    scratch.rand_normals.clear();
    scratch.rand_normals.reserve(num_random_cuts);
    for _ in 0..num_random_cuts {
        scratch.rand_normals.push(random_unit_4d(rng));
    }

    let mut c00 = 0.0_f64;
    let mut c01 = 0.0_f64;
    let mut c02 = 0.0_f64;
    let mut c03 = 0.0_f64;
    let mut c11 = 0.0_f64;
    let mut c12 = 0.0_f64;
    let mut c13 = 0.0_f64;
    let mut c22 = 0.0_f64;
    let mut c23 = 0.0_f64;
    let mut c33 = 0.0_f64;

    let (e0_cut, plane_normal, k_fast, cand_cuts_fast) = if num_random_cuts <= 7 {
        if scratch.plane_cand_u16.len() < n {
            scratch.plane_cand_u16.resize(n, 0);
        }
        {
            let rand_normals = scratch.rand_normals.as_slice();
            let packed = &mut scratch.plane_cand_u16[..n];
            for (w, word_slot) in bits.iter_mut().take(num_words).enumerate() {
                let base = w << 6;
                let end = (base + 64).min(n);
                let mut e0_word = 0u64;
                for (offset, slot) in packed[base..end].iter_mut().enumerate() {
                    let v = vecs.get_f64(base + offset);
                    c00 += v[0] * v[0];
                    c01 += v[0] * v[1];
                    c02 += v[0] * v[2];
                    c03 += v[0] * v[3];
                    c11 += v[1] * v[1];
                    c12 += v[1] * v[2];
                    c13 += v[1] * v[3];
                    c22 += v[2] * v[2];
                    c23 += v[2] * v[3];
                    c33 += v[3] * v[3];

                    let b0 = u8::from(v[0] >= 0.0);
                    e0_word |= u64::from(b0) << offset;
                    let mut mask = b0;
                    for (k, nr) in rand_normals.iter().enumerate() {
                        let dot = v[0] * nr[0] + v[1] * nr[1] + v[2] * nr[2] + v[3] * nr[3];
                        if dot >= 0.0 {
                            mask |= 1u8 << (k + 1);
                        }
                    }
                    *slot = u16::from(mask);
                }
                *word_slot = e0_word;
            }
        }
        if bits.len() > num_words {
            bits[num_words..].fill(0);
        }

        let cov = [
            [c00, c01, c02, c03],
            [c01, c11, c12, c13],
            [c02, c12, c22, c23],
            [c03, c13, c23, c33],
        ];
        let (_evals, evecs) = jacobi_eigen_4x4(cov);
        let v1 = evecs[0];
        let v2 = evecs[1];
        for (i, slot) in scratch.plane_cand_u16.iter_mut().take(n).enumerate() {
            let entry = encode_plane_entry(vecs.get_f64(i), v1, v2);
            *slot |= u16::from(entry) << 8;
        }

        let (cand_cuts, plane_normal) =
            eval_fused_edges_u16(graph, &scratch.plane_cand_u16[..n], v1, v2);
        (cand_cuts[0], plane_normal, num_random_cuts, cand_cuts)
    } else {
        let k_fast = num_random_cuts.min(63);
        if scratch.cand_u64.len() < n {
            scratch.cand_u64.resize(n, 0);
        }
        if scratch.k_flip.len() < n {
            scratch.k_flip.resize(n, 0);
        }
        {
            let rand_normals = &scratch.rand_normals[..k_fast];
            let cand_u64 = &mut scratch.cand_u64[..n];
            for (w, word_slot) in bits.iter_mut().take(num_words).enumerate() {
                let base = w << 6;
                let end = (base + 64).min(n);
                let mut e0_word = 0u64;
                for (offset, slot) in cand_u64[base..end].iter_mut().enumerate() {
                    let v = vecs.get_f64(base + offset);
                    c00 += v[0] * v[0];
                    c01 += v[0] * v[1];
                    c02 += v[0] * v[2];
                    c03 += v[0] * v[3];
                    c11 += v[1] * v[1];
                    c12 += v[1] * v[2];
                    c13 += v[1] * v[3];
                    c22 += v[2] * v[2];
                    c23 += v[2] * v[3];
                    c33 += v[3] * v[3];

                    let b0 = u64::from(v[0] >= 0.0);
                    e0_word |= b0 << offset;
                    let mut mask = b0;
                    for (k, nr) in rand_normals.iter().enumerate() {
                        let dot = v[0] * nr[0] + v[1] * nr[1] + v[2] * nr[2] + v[3] * nr[3];
                        if dot >= 0.0 {
                            mask |= 1u64 << (k + 1);
                        }
                    }
                    *slot = mask;
                }
                *word_slot = e0_word;
            }
        }
        if bits.len() > num_words {
            bits[num_words..].fill(0);
        }

        let cov = [
            [c00, c01, c02, c03],
            [c01, c11, c12, c13],
            [c02, c12, c22, c23],
            [c03, c13, c23, c33],
        ];
        let (_evals, evecs) = jacobi_eigen_4x4(cov);
        let v1 = evecs[0];
        let v2 = evecs[1];
        for (i, slot) in scratch.k_flip.iter_mut().take(n).enumerate() {
            *slot = encode_plane_entry(vecs.get_f64(i), v1, v2);
        }

        let (cand_cuts, plane_normal) =
            eval_fused_edges_u64(graph, &scratch.cand_u64[..n], &scratch.k_flip[..n], v1, v2);
        (cand_cuts[0], plane_normal, k_fast, cand_cuts)
    };

    let mut best_cut = e0_cut;
    let mut best_normal = [1.0_f64, 0.0, 0.0, 0.0];
    let mut need_householder = false;

    if let Some(eval_n) = normalize_plane_eval_normal(plane_normal) {
        if scratch.tmp_bits.len() < num_words {
            scratch.tmp_bits.resize(num_words, 0);
        }
        for (w, word_slot) in scratch.tmp_bits.iter_mut().take(num_words).enumerate() {
            let base = w << 6;
            let end = (base + 64).min(n);
            let mut word = 0u64;
            for i in base..end {
                let v = vecs.get_f64(i);
                let dot =
                    v[0] * eval_n[0] + v[1] * eval_n[1] + v[2] * eval_n[2] + v[3] * eval_n[3];
                if dot >= 0.0 {
                    word |= 1u64 << (i - base);
                }
            }
            *word_slot = word;
        }
        let exact_plane_cut = graph.calculate_cut_bits(&scratch.tmp_bits[..num_words]);
        if exact_plane_cut > best_cut {
            best_cut = exact_plane_cut;
            best_normal = eval_n;
            need_householder = true;
        }
    }

    for (k, &nr) in scratch.rand_normals[..k_fast].iter().enumerate() {
        let c = cand_cuts_fast[k + 1];
        if c > best_cut {
            best_cut = c;
            best_normal = nr;
            need_householder = true;
        }
    }

    if num_random_cuts > k_fast {
        let rand_normals = scratch.rand_normals.as_slice();
        let cand_u64 = &mut scratch.cand_u64[..n];
        for chunk in rand_normals[k_fast..].chunks(64) {
            for (i, slot) in cand_u64.iter_mut().enumerate() {
                let v = vecs.get_f64(i);
                let mut mask = 0u64;
                for (k, nr) in chunk.iter().enumerate() {
                    let dot = v[0] * nr[0] + v[1] * nr[1] + v[2] * nr[2] + v[3] * nr[3];
                    if dot >= 0.0 {
                        mask |= 1u64 << k;
                    }
                }
                *slot = mask;
            }
            let mut chunk_cuts = [0i64; 64];
            for &(u, v, w) in graph.edges() {
                let mut rem = cand_u64[u as usize] ^ cand_u64[v as usize];
                if rem == 0 {
                    continue;
                }
                let w64 = i64::from(w);
                while rem != 0 {
                    let tz = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    chunk_cuts[tz] += w64;
                }
            }
            for (k, &nr) in chunk.iter().enumerate() {
                let c = chunk_cuts[k];
                if c > best_cut {
                    best_cut = c;
                    best_normal = nr;
                    need_householder = true;
                }
            }
        }
    }

    S3AlignSelection {
        e0_cut,
        best_cut,
        best_normal,
        need_householder,
    }
}

pub fn align_and_binarize_s3_emergent_plane(
    graph: &Graph,
    rep: &mut RgcxReplica<S3ReplicaF64>,
    num_random_cuts: usize,
    rng: &mut ChaCha8Rng,
    scratch: &mut S3AlignScratch,
) {
    let (bits, cont) = rep.bits_and_state_mut();
    let sel = align_select_s3_emergent_plane(
        graph,
        cont.0.as_slice(),
        bits,
        num_random_cuts,
        rng,
        scratch,
    );
    let new_cut = if sel.need_householder {
        let n = graph.num_nodes();
        let num_words = graph.num_words();
        match prepare_householder_op(sel.best_normal) {
            HouseholderOp::Identity => sel.e0_cut,
            HouseholderOp::Negate => {
                let vecs = &mut cont.0;
                for (w, word_slot) in bits.iter_mut().take(num_words).enumerate() {
                    let base = w << 6;
                    let end = (base + 64).min(n);
                    let mut word = 0u64;
                    for (offset, v) in vecs[base..end].iter_mut().enumerate() {
                        v[0] = -v[0];
                        v[1] = -v[1];
                        v[2] = -v[2];
                        v[3] = -v[3];
                        if v[0] >= 0.0 {
                            word |= 1u64 << offset;
                        }
                    }
                    *word_slot = word;
                }
                graph.calculate_cut_bits(bits)
            }
            HouseholderOp::Reflect { w, inv_half_w2 } => {
                let vecs = &mut cont.0;
                for (word_idx, word_slot) in bits.iter_mut().take(num_words).enumerate() {
                    let base = word_idx << 6;
                    let end = (base + 64).min(n);
                    let mut word = 0u64;
                    for (offset, v) in vecs[base..end].iter_mut().enumerate() {
                        let dot = w[0] * v[0] + w[1] * v[1] + w[2] * v[2] + w[3] * v[3];
                        let scale = dot * inv_half_w2;
                        v[0] -= scale * w[0];
                        v[1] -= scale * w[1];
                        v[2] -= scale * w[2];
                        v[3] -= scale * w[3];
                        if v[0] >= 0.0 {
                            word |= 1u64 << offset;
                        }
                    }
                    *word_slot = word;
                }
                graph.calculate_cut_bits(bits)
            }
        }
    } else {
        sel.best_cut
    };
    *rep.bits_cut_mut().1 = new_cut;
    rep.clear_lazy_flip();
}

pub fn align_and_binarize_s3_emergent_plane_f32(
    graph: &Graph,
    rep: &mut RgcxReplica<S3ReplicaF32>,
    num_random_cuts: usize,
    rng: &mut ChaCha8Rng,
    scratch: &mut S3AlignScratch,
) {
    let (bits, cont) = rep.bits_and_state_mut();
    let sel = align_select_s3_emergent_plane(
        graph,
        cont.0.as_slice(),
        bits,
        num_random_cuts,
        rng,
        scratch,
    );
    let new_cut = if sel.need_householder {
        let n = graph.num_nodes();
        let num_words = graph.num_words();
        match prepare_householder_op(sel.best_normal) {
            HouseholderOp::Identity => sel.e0_cut,
            HouseholderOp::Negate => {
                let vecs = &mut cont.0;
                for (w, word_slot) in bits.iter_mut().take(num_words).enumerate() {
                    let base = w << 6;
                    let end = (base + 64).min(n);
                    let mut word = 0u64;
                    for (offset, v) in vecs[base..end].iter_mut().enumerate() {
                        v[0] = -v[0];
                        v[1] = -v[1];
                        v[2] = -v[2];
                        v[3] = -v[3];
                        if v[0] >= 0.0_f32 {
                            word |= 1u64 << offset;
                        }
                    }
                    *word_slot = word;
                }
                graph.calculate_cut_bits(bits)
            }
            HouseholderOp::Reflect { w, inv_half_w2 } => {
                let vecs = &mut cont.0;
                for (word_idx, word_slot) in bits.iter_mut().take(num_words).enumerate() {
                    let base = word_idx << 6;
                    let end = (base + 64).min(n);
                    let mut word = 0u64;
                    for (offset, v) in vecs[base..end].iter_mut().enumerate() {
                        let v0 = f64::from(v[0]);
                        let v1 = f64::from(v[1]);
                        let v2 = f64::from(v[2]);
                        let v3 = f64::from(v[3]);
                        let dot = w[0] * v0 + w[1] * v1 + w[2] * v2 + w[3] * v3;
                        let scale = dot * inv_half_w2;
                        let r0 = (v0 - scale * w[0]) as f32;
                        v[0] = r0;
                        v[1] = (v1 - scale * w[1]) as f32;
                        v[2] = (v2 - scale * w[2]) as f32;
                        v[3] = (v3 - scale * w[3]) as f32;
                        if r0 >= 0.0_f32 {
                            word |= 1u64 << offset;
                        }
                    }
                    *word_slot = word;
                }
                graph.calculate_cut_bits(bits)
            }
        }
    } else {
        sel.best_cut
    };
    *rep.bits_cut_mut().1 = new_cut;
    rep.clear_lazy_flip();
}

struct BatchBitsTask<'a, V: VecF32> {
    phases: &'a [[V; 4]],
    bits: [&'a mut [u64]; 8],
}

struct BatchV1U16Task<'a, V: VecF32> {
    phases: &'a [[V; 4]],
    bits: [&'a mut [u64]; 8],
    packed: [&'a mut [u16]; 8],
}

struct BatchV1U64Task<'a, V: VecF32> {
    phases: &'a [[V; 4]],
    bits: [&'a mut [u64]; 8],
    cand: [&'a mut [u64]; 8],
}

struct BatchU16Task<'a, V: VecF32> {
    phases: &'a [[V; 4]],
    out: [&'a mut [u16]; 8],
}

struct BatchU8Task<'a, V: VecF32> {
    phases: &'a [[V; 4]],
    out: [&'a mut [u8]; 8],
}

struct BatchU64Task<'a, V: VecF32> {
    phases: &'a [[V; 4]],
    out: [&'a mut [u64]; 8],
}

pub(crate) fn align_and_binarize_s3_f32_batch_ro<V: VecF32>(
    graph: &Graph,
    state: &S3StateF32<V>,
    rep_chunk: &mut [RgcxReplica<()>],
    seeds: &[u64],
    num_random_cuts: usize,
    scratches: &mut [S3AlignScratch],
    parallel: bool,
) {
    const CHUNK_WORDS: usize = 64;
    const CHUNK_NODES: usize = CHUNK_WORDS * 64;

    let count = rep_chunk.len();
    assert!(count > 0 && count <= V::LANES && count <= 8);
    assert_eq!(seeds.len(), count);
    assert!(scratches.len() >= count);

    let n = graph.num_nodes();
    let num_words = graph.num_words();
    assert_eq!(state.phases.len(), n);
    for rep in rep_chunk.iter() {
        assert!(rep.bits().len() >= num_words);
    }

    if graph.has_fields() {
        let num_chunks = n.div_ceil(CHUNK_NODES);
        let mut bits_iters: Vec<std::slice::ChunksMut<'_, u64>> = rep_chunk
            .iter_mut()
            .map(|rep| rep.bits_mut()[..num_words].chunks_mut(CHUNK_WORDS))
            .collect();
        let mut tasks: Vec<BatchBitsTask<'_, V>> = Vec::with_capacity(num_chunks);
        for p_chunk in state.phases.chunks(CHUNK_NODES) {
            let mut b_arr: [&mut [u64]; 8] = Default::default();
            for (l, iter) in bits_iters.iter_mut().enumerate() {
                b_arr[l] = iter.next().expect("bits chunk");
            }
            tasks.push(BatchBitsTask {
                phases: p_chunk,
                bits: b_arr,
            });
        }
        let run_fields = |task: &mut BatchBitsTask<'_, V>| {
            let chunk_nodes = task.phases.len();
            let chunk_words = task.bits[0].len();
            for w in 0..chunk_words {
                let base = w << 6;
                let end = (base + 64).min(chunk_nodes);
                let mut words = [0u64; 8];
                for (bit_pos, node) in task.phases[base..end].iter().enumerate() {
                    let mut a0 = V::LaneArray::default();
                    node[0].store_array(&mut a0);
                    let s0 = a0.as_ref();
                    for (l, word) in words.iter_mut().take(count).enumerate() {
                        *word |= u64::from(s0[l] >= 0.0_f32) << bit_pos;
                    }
                }
                for (dst_bits, &word) in task.bits.iter_mut().take(count).zip(words.iter()) {
                    dst_bits[w] = word;
                }
            }
        };
        if parallel && tasks.len() > 1 {
            tasks.par_iter_mut().for_each(run_fields);
        } else {
            for task in &mut tasks {
                run_fields(task);
            }
        }
        let eval_lane = |rep: &mut RgcxReplica<()>| {
            let (bits, cut) = rep.bits_cut_mut();
            if bits.len() > num_words {
                bits[num_words..].fill(0);
            }
            *cut = graph.calculate_cut_bits(bits);
            rep.clear_lazy_flip();
        };
        if parallel && count > 1 {
            rep_chunk.par_iter_mut().for_each(eval_lane);
        } else {
            for rep in rep_chunk.iter_mut() {
                eval_lane(rep);
            }
        }
        return;
    }

    for (sc, &seed) in scratches.iter_mut().take(count).zip(seeds.iter()) {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        sc.rand_normals.clear();
        sc.rand_normals.reserve(num_random_cuts);
        for _ in 0..num_random_cuts {
            sc.rand_normals.push(random_unit_4d(&mut rng));
        }
    }

    let num_chunks = n.div_ceil(CHUNK_NODES);
    let mut total_cov = [[0.0_f64; 10]; 8];
    let k_fast = if num_random_cuts <= 7 {
        let mut rand_refs: [&[[f64; 4]]; 8] = [&[]; 8];
        let mut packed_iters: Vec<std::slice::ChunksMut<'_, u16>> = Vec::with_capacity(count);
        for (l, sc) in scratches.iter_mut().take(count).enumerate() {
            if sc.plane_cand_u16.len() < n {
                sc.plane_cand_u16.resize(n, 0);
            }
            rand_refs[l] = sc.rand_normals.as_slice();
            packed_iters.push(sc.plane_cand_u16[..n].chunks_mut(CHUNK_NODES));
        }
        let mut bits_iters: Vec<std::slice::ChunksMut<'_, u64>> = rep_chunk
            .iter_mut()
            .map(|rep| rep.bits_mut()[..num_words].chunks_mut(CHUNK_WORDS))
            .collect();
        let mut tasks: Vec<BatchV1U16Task<'_, V>> = Vec::with_capacity(num_chunks);
        for p_chunk in state.phases.chunks(CHUNK_NODES) {
            let mut b_arr: [&mut [u64]; 8] = Default::default();
            let mut u_arr: [&mut [u16]; 8] = Default::default();
            for l in 0..count {
                b_arr[l] = bits_iters[l].next().expect("bits chunk");
                u_arr[l] = packed_iters[l].next().expect("packed chunk");
            }
            tasks.push(BatchV1U16Task {
                phases: p_chunk,
                bits: b_arr,
                packed: u_arr,
            });
        }
        let run_v1 = |task: &mut BatchV1U16Task<'_, V>| -> [[f64; 10]; 8] {
            let mut cov10 = [[0.0_f64; 10]; 8];
            let chunk_nodes = task.phases.len();
            let chunk_words = task.bits[0].len();
            for w in 0..chunk_words {
                let base = w << 6;
                let end = (base + 64).min(chunk_nodes);
                let mut e0_words = [0u64; 8];
                for local_i in base..end {
                    let node = &task.phases[local_i];
                    let mut a0 = V::LaneArray::default();
                    let mut a1 = V::LaneArray::default();
                    let mut a2 = V::LaneArray::default();
                    let mut a3 = V::LaneArray::default();
                    node[0].store_array(&mut a0);
                    node[1].store_array(&mut a1);
                    node[2].store_array(&mut a2);
                    node[3].store_array(&mut a3);
                    let s0 = a0.as_ref();
                    let s1 = a1.as_ref();
                    let s2 = a2.as_ref();
                    let s3 = a3.as_ref();
                    let bit_pos = local_i - base;
                    for l in 0..count {
                        let v0 = f64::from(s0[l]);
                        let v1 = f64::from(s1[l]);
                        let v2 = f64::from(s2[l]);
                        let v3 = f64::from(s3[l]);
                        let cv = &mut cov10[l];
                        cv[0] += v0 * v0;
                        cv[1] += v0 * v1;
                        cv[2] += v0 * v2;
                        cv[3] += v0 * v3;
                        cv[4] += v1 * v1;
                        cv[5] += v1 * v2;
                        cv[6] += v1 * v3;
                        cv[7] += v2 * v2;
                        cv[8] += v2 * v3;
                        cv[9] += v3 * v3;

                        let b0 = u8::from(v0 >= 0.0);
                        e0_words[l] |= u64::from(b0) << bit_pos;
                        let mut mask = b0;
                        for (k, nr) in rand_refs[l].iter().enumerate() {
                            let dot = v0 * nr[0] + v1 * nr[1] + v2 * nr[2] + v3 * nr[3];
                            if dot >= 0.0 {
                                mask |= 1u8 << (k + 1);
                            }
                        }
                        task.packed[l][local_i] = u16::from(mask);
                    }
                }
                for (dst_bits, &word) in task.bits.iter_mut().take(count).zip(e0_words.iter()) {
                    dst_bits[w] = word;
                }
            }
            cov10
        };
        let parts: Vec<[[f64; 10]; 8]> = if parallel && tasks.len() > 1 {
            tasks.par_iter_mut().map(run_v1).collect()
        } else {
            tasks.iter_mut().map(run_v1).collect()
        };
        if let Some((first, rest)) = parts.split_first() {
            total_cov = *first;
            for part in rest {
                for l in 0..count {
                    for c in 0..10 {
                        total_cov[l][c] += part[l][c];
                    }
                }
            }
        }
        num_random_cuts
    } else {
        let k_fast = num_random_cuts.min(63);
        let mut rand_refs: [&[[f64; 4]]; 8] = [&[]; 8];
        let mut cand_iters: Vec<std::slice::ChunksMut<'_, u64>> = Vec::with_capacity(count);
        for (l, sc) in scratches.iter_mut().take(count).enumerate() {
            if sc.cand_u64.len() < n {
                sc.cand_u64.resize(n, 0);
            }
            if sc.k_flip.len() < n {
                sc.k_flip.resize(n, 0);
            }
            rand_refs[l] = &sc.rand_normals[..k_fast];
            cand_iters.push(sc.cand_u64[..n].chunks_mut(CHUNK_NODES));
        }
        let mut bits_iters: Vec<std::slice::ChunksMut<'_, u64>> = rep_chunk
            .iter_mut()
            .map(|rep| rep.bits_mut()[..num_words].chunks_mut(CHUNK_WORDS))
            .collect();
        let mut tasks: Vec<BatchV1U64Task<'_, V>> = Vec::with_capacity(num_chunks);
        for p_chunk in state.phases.chunks(CHUNK_NODES) {
            let mut b_arr: [&mut [u64]; 8] = Default::default();
            let mut c_arr: [&mut [u64]; 8] = Default::default();
            for l in 0..count {
                b_arr[l] = bits_iters[l].next().expect("bits chunk");
                c_arr[l] = cand_iters[l].next().expect("cand chunk");
            }
            tasks.push(BatchV1U64Task {
                phases: p_chunk,
                bits: b_arr,
                cand: c_arr,
            });
        }
        let run_v1 = |task: &mut BatchV1U64Task<'_, V>| -> [[f64; 10]; 8] {
            let mut cov10 = [[0.0_f64; 10]; 8];
            let chunk_nodes = task.phases.len();
            let chunk_words = task.bits[0].len();
            for w in 0..chunk_words {
                let base = w << 6;
                let end = (base + 64).min(chunk_nodes);
                let mut e0_words = [0u64; 8];
                for local_i in base..end {
                    let node = &task.phases[local_i];
                    let mut a0 = V::LaneArray::default();
                    let mut a1 = V::LaneArray::default();
                    let mut a2 = V::LaneArray::default();
                    let mut a3 = V::LaneArray::default();
                    node[0].store_array(&mut a0);
                    node[1].store_array(&mut a1);
                    node[2].store_array(&mut a2);
                    node[3].store_array(&mut a3);
                    let s0 = a0.as_ref();
                    let s1 = a1.as_ref();
                    let s2 = a2.as_ref();
                    let s3 = a3.as_ref();
                    let bit_pos = local_i - base;
                    for l in 0..count {
                        let v0 = f64::from(s0[l]);
                        let v1 = f64::from(s1[l]);
                        let v2 = f64::from(s2[l]);
                        let v3 = f64::from(s3[l]);
                        let cv = &mut cov10[l];
                        cv[0] += v0 * v0;
                        cv[1] += v0 * v1;
                        cv[2] += v0 * v2;
                        cv[3] += v0 * v3;
                        cv[4] += v1 * v1;
                        cv[5] += v1 * v2;
                        cv[6] += v1 * v3;
                        cv[7] += v2 * v2;
                        cv[8] += v2 * v3;
                        cv[9] += v3 * v3;

                        let b0 = u64::from(v0 >= 0.0);
                        e0_words[l] |= b0 << bit_pos;
                        let mut mask = b0;
                        for (k, nr) in rand_refs[l].iter().enumerate() {
                            let dot = v0 * nr[0] + v1 * nr[1] + v2 * nr[2] + v3 * nr[3];
                            if dot >= 0.0 {
                                mask |= 1u64 << (k + 1);
                            }
                        }
                        task.cand[l][local_i] = mask;
                    }
                }
                for (dst_bits, &word) in task.bits.iter_mut().take(count).zip(e0_words.iter()) {
                    dst_bits[w] = word;
                }
            }
            cov10
        };
        let parts: Vec<[[f64; 10]; 8]> = if parallel && tasks.len() > 1 {
            tasks.par_iter_mut().map(run_v1).collect()
        } else {
            tasks.iter_mut().map(run_v1).collect()
        };
        if let Some((first, rest)) = parts.split_first() {
            total_cov = *first;
            for part in rest {
                for l in 0..count {
                    for c in 0..10 {
                        total_cov[l][c] += part[l][c];
                    }
                }
            }
        }
        k_fast
    };

    for rep in rep_chunk.iter_mut() {
        if rep.bits().len() > num_words {
            rep.bits_mut()[num_words..].fill(0);
        }
    }

    let mut v1s = [[0.0_f64; 4]; 8];
    let mut v2s = [[0.0_f64; 4]; 8];
    for l in 0..count {
        let cv = total_cov[l];
        let cov = [
            [cv[0], cv[1], cv[2], cv[3]],
            [cv[1], cv[4], cv[5], cv[6]],
            [cv[2], cv[5], cv[7], cv[8]],
            [cv[3], cv[6], cv[8], cv[9]],
        ];
        let (_evals, evecs) = jacobi_eigen_4x4(cov);
        v1s[l] = evecs[0];
        v2s[l] = evecs[1];
    }

    if num_random_cuts <= 7 {
        let mut packed_iters: Vec<std::slice::ChunksMut<'_, u16>> = scratches
            .iter_mut()
            .take(count)
            .map(|sc| sc.plane_cand_u16[..n].chunks_mut(CHUNK_NODES))
            .collect();
        let mut tasks: Vec<BatchU16Task<'_, V>> = Vec::with_capacity(num_chunks);
        for p_chunk in state.phases.chunks(CHUNK_NODES) {
            let mut u_arr: [&mut [u16]; 8] = Default::default();
            for l in 0..count {
                u_arr[l] = packed_iters[l].next().expect("packed chunk");
            }
            tasks.push(BatchU16Task {
                phases: p_chunk,
                out: u_arr,
            });
        }
        let run_v2 = |task: &mut BatchU16Task<'_, V>| {
            for (local_i, node) in task.phases.iter().enumerate() {
                let mut a0 = V::LaneArray::default();
                let mut a1 = V::LaneArray::default();
                let mut a2 = V::LaneArray::default();
                let mut a3 = V::LaneArray::default();
                node[0].store_array(&mut a0);
                node[1].store_array(&mut a1);
                node[2].store_array(&mut a2);
                node[3].store_array(&mut a3);
                let s0 = a0.as_ref();
                let s1 = a1.as_ref();
                let s2 = a2.as_ref();
                let s3 = a3.as_ref();
                for l in 0..count {
                    let p = [
                        f64::from(s0[l]),
                        f64::from(s1[l]),
                        f64::from(s2[l]),
                        f64::from(s3[l]),
                    ];
                    let entry = encode_plane_entry(p, v1s[l], v2s[l]);
                    task.out[l][local_i] |= u16::from(entry) << 8;
                }
            }
        };
        if parallel && tasks.len() > 1 {
            tasks.par_iter_mut().for_each(run_v2);
        } else {
            for task in &mut tasks {
                run_v2(task);
            }
        }
    } else {
        let mut kflip_iters: Vec<std::slice::ChunksMut<'_, u8>> = scratches
            .iter_mut()
            .take(count)
            .map(|sc| sc.k_flip[..n].chunks_mut(CHUNK_NODES))
            .collect();
        let mut tasks: Vec<BatchU8Task<'_, V>> = Vec::with_capacity(num_chunks);
        for p_chunk in state.phases.chunks(CHUNK_NODES) {
            let mut k_arr: [&mut [u8]; 8] = Default::default();
            for l in 0..count {
                k_arr[l] = kflip_iters[l].next().expect("kflip chunk");
            }
            tasks.push(BatchU8Task {
                phases: p_chunk,
                out: k_arr,
            });
        }
        let run_v2 = |task: &mut BatchU8Task<'_, V>| {
            for (local_i, node) in task.phases.iter().enumerate() {
                let mut a0 = V::LaneArray::default();
                let mut a1 = V::LaneArray::default();
                let mut a2 = V::LaneArray::default();
                let mut a3 = V::LaneArray::default();
                node[0].store_array(&mut a0);
                node[1].store_array(&mut a1);
                node[2].store_array(&mut a2);
                node[3].store_array(&mut a3);
                let s0 = a0.as_ref();
                let s1 = a1.as_ref();
                let s2 = a2.as_ref();
                let s3 = a3.as_ref();
                for l in 0..count {
                    let p = [
                        f64::from(s0[l]),
                        f64::from(s1[l]),
                        f64::from(s2[l]),
                        f64::from(s3[l]),
                    ];
                    task.out[l][local_i] = encode_plane_entry(p, v1s[l], v2s[l]);
                }
            }
        };
        if parallel && tasks.len() > 1 {
            tasks.par_iter_mut().for_each(run_v2);
        } else {
            for task in &mut tasks {
                run_v2(task);
            }
        }
    }

    let eval_e1 = |(l, sc): (usize, &S3AlignScratch)| -> ([i64; 64], Option<[f64; 4]>) {
        let (cand_cuts, plane_normal) = if num_random_cuts <= 7 {
            eval_fused_edges_u16(graph, &sc.plane_cand_u16[..n], v1s[l], v2s[l])
        } else {
            eval_fused_edges_u64(graph, &sc.cand_u64[..n], &sc.k_flip[..n], v1s[l], v2s[l])
        };
        (cand_cuts, normalize_plane_eval_normal(plane_normal))
    };
    let e1_results: Vec<([i64; 64], Option<[f64; 4]>)> = if parallel && count > 1 {
        scratches[..count]
            .par_iter()
            .enumerate()
            .map(eval_e1)
            .collect()
    } else {
        scratches[..count].iter().enumerate().map(eval_e1).collect()
    };

    let mut eval_ns: [Option<[f64; 4]>; 8] = [None; 8];
    let mut any_plane = false;
    for (l, &(_, en)) in e1_results.iter().enumerate() {
        eval_ns[l] = en;
        if en.is_some() {
            any_plane = true;
        }
    }

    if any_plane {
        let mut tmp_iters: Vec<std::slice::ChunksMut<'_, u64>> = scratches
            .iter_mut()
            .take(count)
            .map(|sc| {
                if sc.tmp_bits.len() < num_words {
                    sc.tmp_bits.resize(num_words, 0);
                }
                sc.tmp_bits[..num_words].chunks_mut(CHUNK_WORDS)
            })
            .collect();
        let mut tasks: Vec<BatchBitsTask<'_, V>> = Vec::with_capacity(num_chunks);
        for p_chunk in state.phases.chunks(CHUNK_NODES) {
            let mut t_arr: [&mut [u64]; 8] = Default::default();
            for (l, iter) in tmp_iters.iter_mut().enumerate() {
                t_arr[l] = iter.next().expect("tmp_bits chunk");
            }
            tasks.push(BatchBitsTask {
                phases: p_chunk,
                bits: t_arr,
            });
        }
        let run_v3 = |task: &mut BatchBitsTask<'_, V>| {
            let chunk_nodes = task.phases.len();
            let chunk_words = task.bits[0].len();
            for w in 0..chunk_words {
                let base = w << 6;
                let end = (base + 64).min(chunk_nodes);
                let mut words = [0u64; 8];
                for (bit_pos, node) in task.phases[base..end].iter().enumerate() {
                    let mut a0 = V::LaneArray::default();
                    let mut a1 = V::LaneArray::default();
                    let mut a2 = V::LaneArray::default();
                    let mut a3 = V::LaneArray::default();
                    node[0].store_array(&mut a0);
                    node[1].store_array(&mut a1);
                    node[2].store_array(&mut a2);
                    node[3].store_array(&mut a3);
                    let s0 = a0.as_ref();
                    let s1 = a1.as_ref();
                    let s2 = a2.as_ref();
                    let s3 = a3.as_ref();
                    for (l, en_opt) in eval_ns.iter().take(count).enumerate() {
                        if let Some(en) = en_opt {
                            let dot = f64::from(s0[l]) * en[0]
                                + f64::from(s1[l]) * en[1]
                                + f64::from(s2[l]) * en[2]
                                + f64::from(s3[l]) * en[3];
                            if dot >= 0.0 {
                                words[l] |= 1u64 << bit_pos;
                            }
                        }
                    }
                }
                for (l, en_opt) in eval_ns.iter().take(count).enumerate() {
                    if en_opt.is_some() {
                        task.bits[l][w] = words[l];
                    }
                }
            }
        };
        if parallel && tasks.len() > 1 {
            tasks.par_iter_mut().for_each(run_v3);
        } else {
            for task in &mut tasks {
                run_v3(task);
            }
        }
    }

    let eval_e2 = |(l, sc): (usize, &S3AlignScratch)| -> S3AlignSelection {
        let (cand_cuts, eval_n_opt) = e1_results[l];
        let e0_cut = cand_cuts[0];
        let mut best_cut = e0_cut;
        let mut best_normal = [1.0_f64, 0.0, 0.0, 0.0];
        let mut need_householder = false;

        if let Some(eval_n) = eval_n_opt {
            let exact_plane_cut = graph.calculate_cut_bits(&sc.tmp_bits[..num_words]);
            if exact_plane_cut > best_cut {
                best_cut = exact_plane_cut;
                best_normal = eval_n;
                need_householder = true;
            }
        }

        for (k, &nr) in sc.rand_normals[..k_fast].iter().enumerate() {
            let c = cand_cuts[k + 1];
            if c > best_cut {
                best_cut = c;
                best_normal = nr;
                need_householder = true;
            }
        }

        S3AlignSelection {
            e0_cut,
            best_cut,
            best_normal,
            need_householder,
        }
    };
    let mut selections: Vec<S3AlignSelection> = if parallel && count > 1 {
        scratches[..count]
            .par_iter()
            .enumerate()
            .map(eval_e2)
            .collect()
    } else {
        scratches[..count].iter().enumerate().map(eval_e2).collect()
    };

    if num_random_cuts > k_fast {
        let mut offset = k_fast;
        while offset < num_random_cuts {
            let chunk_len = (num_random_cuts - offset).min(64);
            let mut rand_refs: [&[[f64; 4]]; 8] = [&[]; 8];
            let mut cand_iters: Vec<std::slice::ChunksMut<'_, u64>> = Vec::with_capacity(count);
            for (l, sc) in scratches.iter_mut().take(count).enumerate() {
                rand_refs[l] = &sc.rand_normals[offset..offset + chunk_len];
                cand_iters.push(sc.cand_u64[..n].chunks_mut(CHUNK_NODES));
            }
            let mut tasks: Vec<BatchU64Task<'_, V>> = Vec::with_capacity(num_chunks);
            for p_chunk in state.phases.chunks(CHUNK_NODES) {
                let mut c_arr: [&mut [u64]; 8] = Default::default();
                for l in 0..count {
                    c_arr[l] = cand_iters[l].next().expect("tail cand chunk");
                }
                tasks.push(BatchU64Task {
                    phases: p_chunk,
                    out: c_arr,
                });
            }
            let run_tail = |task: &mut BatchU64Task<'_, V>| {
                for (local_i, node) in task.phases.iter().enumerate() {
                    let mut a0 = V::LaneArray::default();
                    let mut a1 = V::LaneArray::default();
                    let mut a2 = V::LaneArray::default();
                    let mut a3 = V::LaneArray::default();
                    node[0].store_array(&mut a0);
                    node[1].store_array(&mut a1);
                    node[2].store_array(&mut a2);
                    node[3].store_array(&mut a3);
                    let s0 = a0.as_ref();
                    let s1 = a1.as_ref();
                    let s2 = a2.as_ref();
                    let s3 = a3.as_ref();
                    for l in 0..count {
                        let v0 = f64::from(s0[l]);
                        let v1 = f64::from(s1[l]);
                        let v2 = f64::from(s2[l]);
                        let v3 = f64::from(s3[l]);
                        let mut mask = 0u64;
                        for (k, nr) in rand_refs[l].iter().enumerate() {
                            let dot = v0 * nr[0] + v1 * nr[1] + v2 * nr[2] + v3 * nr[3];
                            if dot >= 0.0 {
                                mask |= 1u64 << k;
                            }
                        }
                        task.out[l][local_i] = mask;
                    }
                }
            };
            if parallel && tasks.len() > 1 {
                tasks.par_iter_mut().for_each(run_tail);
            } else {
                for task in &mut tasks {
                    run_tail(task);
                }
            }

            let eval_tail = |(sc, sel): (&S3AlignScratch, &mut S3AlignSelection)| {
                let mut chunk_cuts = [0i64; 64];
                let cand_slice = &sc.cand_u64[..n];
                for &(u, v, w) in graph.edges() {
                    let mut rem = cand_slice[u as usize] ^ cand_slice[v as usize];
                    if rem == 0 {
                        continue;
                    }
                    let w64 = i64::from(w);
                    while rem != 0 {
                        let tz = rem.trailing_zeros() as usize;
                        rem &= rem - 1;
                        chunk_cuts[tz] += w64;
                    }
                }
                for (k, &nr) in sc.rand_normals[offset..offset + chunk_len]
                    .iter()
                    .enumerate()
                {
                    let c = chunk_cuts[k];
                    if c > sel.best_cut {
                        sel.best_cut = c;
                        sel.best_normal = nr;
                        sel.need_householder = true;
                    }
                }
            };
            if parallel && count > 1 {
                scratches[..count]
                    .par_iter()
                    .zip(selections.par_iter_mut())
                    .for_each(eval_tail);
            } else {
                for pair in scratches[..count].iter().zip(selections.iter_mut()) {
                    eval_tail(pair);
                }
            }
            offset += chunk_len;
        }
    }

    let mut ops: [Option<HouseholderOp>; 8] = [None; 8];
    let mut any_rebinarize = false;
    for (l, (rep, sel)) in rep_chunk.iter_mut().zip(selections.iter()).enumerate() {
        if sel.need_householder {
            match prepare_householder_op(sel.best_normal) {
                HouseholderOp::Identity => {
                    *rep.bits_cut_mut().1 = sel.e0_cut;
                }
                op => {
                    ops[l] = Some(op);
                    any_rebinarize = true;
                }
            }
        } else {
            *rep.bits_cut_mut().1 = sel.best_cut;
        }
    }

    if any_rebinarize {
        let mut bits_iters: Vec<std::slice::ChunksMut<'_, u64>> = rep_chunk
            .iter_mut()
            .map(|rep| rep.bits_mut()[..num_words].chunks_mut(CHUNK_WORDS))
            .collect();
        let mut tasks: Vec<BatchBitsTask<'_, V>> = Vec::with_capacity(num_chunks);
        for p_chunk in state.phases.chunks(CHUNK_NODES) {
            let mut b_arr: [&mut [u64]; 8] = Default::default();
            for (l, iter) in bits_iters.iter_mut().enumerate() {
                b_arr[l] = iter.next().expect("bits chunk");
            }
            tasks.push(BatchBitsTask {
                phases: p_chunk,
                bits: b_arr,
            });
        }
        let run_v4 = |task: &mut BatchBitsTask<'_, V>| {
            let chunk_nodes = task.phases.len();
            let chunk_words = task.bits[0].len();
            for w in 0..chunk_words {
                let base = w << 6;
                let end = (base + 64).min(chunk_nodes);
                let mut words = [0u64; 8];
                for (bit_pos, node) in task.phases[base..end].iter().enumerate() {
                    let mut a0 = V::LaneArray::default();
                    let mut a1 = V::LaneArray::default();
                    let mut a2 = V::LaneArray::default();
                    let mut a3 = V::LaneArray::default();
                    node[0].store_array(&mut a0);
                    node[1].store_array(&mut a1);
                    node[2].store_array(&mut a2);
                    node[3].store_array(&mut a3);
                    let s0 = a0.as_ref();
                    let s1 = a1.as_ref();
                    let s2 = a2.as_ref();
                    let s3 = a3.as_ref();
                    for (l, op_opt) in ops.iter().take(count).enumerate() {
                        match op_opt {
                            Some(HouseholderOp::Negate) => {
                                if -f64::from(s0[l]) >= 0.0 {
                                    words[l] |= 1u64 << bit_pos;
                                }
                            }
                            Some(HouseholderOp::Reflect { w: hw, inv_half_w2 }) => {
                                let v0 = f64::from(s0[l]);
                                let v1 = f64::from(s1[l]);
                                let v2 = f64::from(s2[l]);
                                let v3 = f64::from(s3[l]);
                                let dot =
                                    hw[0] * v0 + hw[1] * v1 + hw[2] * v2 + hw[3] * v3;
                                let r0 = v0 - (dot * inv_half_w2) * hw[0];
                                if r0 >= 0.0 {
                                    words[l] |= 1u64 << bit_pos;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                for (l, op_opt) in ops.iter().take(count).enumerate() {
                    if op_opt.is_some() {
                        task.bits[l][w] = words[l];
                    }
                }
            }
        };
        if parallel && tasks.len() > 1 {
            tasks.par_iter_mut().for_each(run_v4);
        } else {
            for task in &mut tasks {
                run_v4(task);
            }
        }

        let eval_e3 = |(l, rep): (usize, &mut RgcxReplica<()>)| {
            if ops[l].is_some() {
                let (bits, cut) = rep.bits_cut_mut();
                *cut = graph.calculate_cut_bits(bits);
            }
        };
        if parallel && count > 1 {
            rep_chunk.par_iter_mut().enumerate().for_each(eval_e3);
        } else {
            for pair in rep_chunk.iter_mut().enumerate() {
                eval_e3(pair);
            }
        }
    }

    for rep in rep_chunk.iter_mut() {
        rep.clear_lazy_flip();
    }
}

struct F64BatchBitsTask<'a, V: VecF64> {
    phases: &'a [[V; 4]],
    bits: [&'a mut [u64]; 4],
}

struct F64BatchV1U16Task<'a, V: VecF64> {
    phases: &'a [[V; 4]],
    bits: [&'a mut [u64]; 4],
    packed: [&'a mut [u16]; 4],
}

struct F64BatchV1U64Task<'a, V: VecF64> {
    phases: &'a [[V; 4]],
    bits: [&'a mut [u64]; 4],
    cand: [&'a mut [u64]; 4],
}

struct F64BatchU16Task<'a, V: VecF64> {
    phases: &'a [[V; 4]],
    out: [&'a mut [u16]; 4],
}

struct F64BatchU8Task<'a, V: VecF64> {
    phases: &'a [[V; 4]],
    out: [&'a mut [u8]; 4],
}

struct F64BatchU64Task<'a, V: VecF64> {
    phases: &'a [[V; 4]],
    out: [&'a mut [u64]; 4],
}

pub(crate) fn align_and_binarize_s3_f64_batch_ro<V: VecF64>(
    graph: &Graph,
    state: &S3State<V>,
    rep_chunk: &mut [RgcxReplica<()>],
    seeds: &[u64],
    num_random_cuts: usize,
    scratches: &mut [S3AlignScratch],
    parallel: bool,
) {
    const CHUNK_WORDS: usize = 64;
    const CHUNK_NODES: usize = CHUNK_WORDS * 64;

    let count = rep_chunk.len();
    assert!(count > 0 && count <= V::LANES && count <= 4);
    assert_eq!(seeds.len(), count);
    assert!(scratches.len() >= count);

    let n = graph.num_nodes();
    let num_words = graph.num_words();
    assert_eq!(state.phases.len(), n);
    for rep in rep_chunk.iter() {
        assert!(rep.bits().len() >= num_words);
    }

    if graph.has_fields() {
        let num_chunks = n.div_ceil(CHUNK_NODES);
        let mut bits_iters: Vec<std::slice::ChunksMut<'_, u64>> = rep_chunk
            .iter_mut()
            .map(|rep| rep.bits_mut()[..num_words].chunks_mut(CHUNK_WORDS))
            .collect();
        let mut tasks: Vec<F64BatchBitsTask<'_, V>> = Vec::with_capacity(num_chunks);
        for p_chunk in state.phases.chunks(CHUNK_NODES) {
            let mut b_arr: [&mut [u64]; 4] = Default::default();
            for (dst_slot, iter) in b_arr.iter_mut().take(count).zip(bits_iters.iter_mut()) {
                *dst_slot = iter.next().expect("bits chunk");
            }
            tasks.push(F64BatchBitsTask {
                phases: p_chunk,
                bits: b_arr,
            });
        }
        let run_fields = |task: &mut F64BatchBitsTask<'_, V>| {
            let chunk_nodes = task.phases.len();
            let chunk_words = task.bits[0].len();
            for w in 0..chunk_words {
                let base = w << 6;
                let end = (base + 64).min(chunk_nodes);
                let mut words = [0u64; 4];
                for (bit_pos, node) in task.phases[base..end].iter().enumerate() {
                    let mut a0 = V::LaneArray::default();
                    node[0].store_array(&mut a0);
                    let s0 = a0.as_ref();
                    for (l, word) in words.iter_mut().take(count).enumerate() {
                        *word |= u64::from(s0[l] >= 0.0) << bit_pos;
                    }
                }
                for (dst_bits, &word) in task.bits.iter_mut().take(count).zip(words.iter()) {
                    dst_bits[w] = word;
                }
            }
        };
        if parallel && tasks.len() > 1 {
            tasks.par_iter_mut().for_each(run_fields);
        } else {
            for task in &mut tasks {
                run_fields(task);
            }
        }
        let eval_lane = |rep: &mut RgcxReplica<()>| {
            let (bits, cut) = rep.bits_cut_mut();
            if bits.len() > num_words {
                bits[num_words..].fill(0);
            }
            *cut = graph.calculate_cut_bits(bits);
            rep.clear_lazy_flip();
        };
        if parallel && count > 1 {
            rep_chunk.par_iter_mut().for_each(eval_lane);
        } else {
            for rep in rep_chunk.iter_mut() {
                eval_lane(rep);
            }
        }
        return;
    }

    for (sc, &seed) in scratches.iter_mut().take(count).zip(seeds.iter()) {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        sc.rand_normals.clear();
        sc.rand_normals.reserve(num_random_cuts);
        for _ in 0..num_random_cuts {
            sc.rand_normals.push(random_unit_4d(&mut rng));
        }
    }

    let num_chunks = n.div_ceil(CHUNK_NODES);
    let mut total_cov = [[0.0_f64; 10]; 4];
    let k_fast = if num_random_cuts <= 7 {
        let mut rand_refs: [&[[f64; 4]]; 4] = [&[]; 4];
        let mut packed_iters: Vec<std::slice::ChunksMut<'_, u16>> = Vec::with_capacity(count);
        for (l, sc) in scratches.iter_mut().take(count).enumerate() {
            if sc.plane_cand_u16.len() < n {
                sc.plane_cand_u16.resize(n, 0);
            }
            rand_refs[l] = sc.rand_normals.as_slice();
            packed_iters.push(sc.plane_cand_u16[..n].chunks_mut(CHUNK_NODES));
        }
        let mut bits_iters: Vec<std::slice::ChunksMut<'_, u64>> = rep_chunk
            .iter_mut()
            .map(|rep| rep.bits_mut()[..num_words].chunks_mut(CHUNK_WORDS))
            .collect();
        let mut tasks: Vec<F64BatchV1U16Task<'_, V>> = Vec::with_capacity(num_chunks);
        for p_chunk in state.phases.chunks(CHUNK_NODES) {
            let mut b_arr: [&mut [u64]; 4] = Default::default();
            let mut u_arr: [&mut [u16]; 4] = Default::default();
            for l in 0..count {
                b_arr[l] = bits_iters[l].next().expect("bits chunk");
                u_arr[l] = packed_iters[l].next().expect("packed chunk");
            }
            tasks.push(F64BatchV1U16Task {
                phases: p_chunk,
                bits: b_arr,
                packed: u_arr,
            });
        }
        let run_v1 = |task: &mut F64BatchV1U16Task<'_, V>| -> [[f64; 10]; 4] {
            let mut cov10 = [[0.0_f64; 10]; 4];
            let chunk_nodes = task.phases.len();
            let chunk_words = task.bits[0].len();
            for w in 0..chunk_words {
                let base = w << 6;
                let end = (base + 64).min(chunk_nodes);
                let mut e0_words = [0u64; 4];
                for local_i in base..end {
                    let node = &task.phases[local_i];
                    let mut a0 = V::LaneArray::default();
                    let mut a1 = V::LaneArray::default();
                    let mut a2 = V::LaneArray::default();
                    let mut a3 = V::LaneArray::default();
                    node[0].store_array(&mut a0);
                    node[1].store_array(&mut a1);
                    node[2].store_array(&mut a2);
                    node[3].store_array(&mut a3);
                    let s0 = a0.as_ref();
                    let s1 = a1.as_ref();
                    let s2 = a2.as_ref();
                    let s3 = a3.as_ref();
                    let bit_pos = local_i - base;
                    for l in 0..count {
                        let v0 = s0[l];
                        let v1 = s1[l];
                        let v2 = s2[l];
                        let v3 = s3[l];
                        let cv = &mut cov10[l];
                        cv[0] += v0 * v0;
                        cv[1] += v0 * v1;
                        cv[2] += v0 * v2;
                        cv[3] += v0 * v3;
                        cv[4] += v1 * v1;
                        cv[5] += v1 * v2;
                        cv[6] += v1 * v3;
                        cv[7] += v2 * v2;
                        cv[8] += v2 * v3;
                        cv[9] += v3 * v3;

                        let b0 = u8::from(v0 >= 0.0);
                        e0_words[l] |= u64::from(b0) << bit_pos;
                        let mut mask = b0;
                        for (k, nr) in rand_refs[l].iter().enumerate() {
                            let dot = v0 * nr[0] + v1 * nr[1] + v2 * nr[2] + v3 * nr[3];
                            if dot >= 0.0 {
                                mask |= 1u8 << (k + 1);
                            }
                        }
                        task.packed[l][local_i] = u16::from(mask);
                    }
                }
                for (dst_bits, &word) in task.bits.iter_mut().take(count).zip(e0_words.iter()) {
                    dst_bits[w] = word;
                }
            }
            cov10
        };
        let parts: Vec<[[f64; 10]; 4]> = if parallel && tasks.len() > 1 {
            tasks.par_iter_mut().map(run_v1).collect()
        } else {
            tasks.iter_mut().map(run_v1).collect()
        };
        if let Some((first, rest)) = parts.split_first() {
            total_cov = *first;
            for part in rest {
                for (dst_cv, src_cv) in total_cov.iter_mut().take(count).zip(part.iter()) {
                    for (d, &s) in dst_cv.iter_mut().zip(src_cv.iter()) {
                        *d += s;
                    }
                }
            }
        }
        num_random_cuts
    } else {
        let k_fast = num_random_cuts.min(63);
        let mut rand_refs: [&[[f64; 4]]; 4] = [&[]; 4];
        let mut cand_iters: Vec<std::slice::ChunksMut<'_, u64>> = Vec::with_capacity(count);
        for (l, sc) in scratches.iter_mut().take(count).enumerate() {
            if sc.cand_u64.len() < n {
                sc.cand_u64.resize(n, 0);
            }
            if sc.k_flip.len() < n {
                sc.k_flip.resize(n, 0);
            }
            rand_refs[l] = &sc.rand_normals[..k_fast];
            cand_iters.push(sc.cand_u64[..n].chunks_mut(CHUNK_NODES));
        }
        let mut bits_iters: Vec<std::slice::ChunksMut<'_, u64>> = rep_chunk
            .iter_mut()
            .map(|rep| rep.bits_mut()[..num_words].chunks_mut(CHUNK_WORDS))
            .collect();
        let mut tasks: Vec<F64BatchV1U64Task<'_, V>> = Vec::with_capacity(num_chunks);
        for p_chunk in state.phases.chunks(CHUNK_NODES) {
            let mut b_arr: [&mut [u64]; 4] = Default::default();
            let mut c_arr: [&mut [u64]; 4] = Default::default();
            for l in 0..count {
                b_arr[l] = bits_iters[l].next().expect("bits chunk");
                c_arr[l] = cand_iters[l].next().expect("cand chunk");
            }
            tasks.push(F64BatchV1U64Task {
                phases: p_chunk,
                bits: b_arr,
                cand: c_arr,
            });
        }
        let run_v1 = |task: &mut F64BatchV1U64Task<'_, V>| -> [[f64; 10]; 4] {
            let mut cov10 = [[0.0_f64; 10]; 4];
            let chunk_nodes = task.phases.len();
            let chunk_words = task.bits[0].len();
            for w in 0..chunk_words {
                let base = w << 6;
                let end = (base + 64).min(chunk_nodes);
                let mut e0_words = [0u64; 4];
                for local_i in base..end {
                    let node = &task.phases[local_i];
                    let mut a0 = V::LaneArray::default();
                    let mut a1 = V::LaneArray::default();
                    let mut a2 = V::LaneArray::default();
                    let mut a3 = V::LaneArray::default();
                    node[0].store_array(&mut a0);
                    node[1].store_array(&mut a1);
                    node[2].store_array(&mut a2);
                    node[3].store_array(&mut a3);
                    let s0 = a0.as_ref();
                    let s1 = a1.as_ref();
                    let s2 = a2.as_ref();
                    let s3 = a3.as_ref();
                    let bit_pos = local_i - base;
                    for l in 0..count {
                        let v0 = s0[l];
                        let v1 = s1[l];
                        let v2 = s2[l];
                        let v3 = s3[l];
                        let cv = &mut cov10[l];
                        cv[0] += v0 * v0;
                        cv[1] += v0 * v1;
                        cv[2] += v0 * v2;
                        cv[3] += v0 * v3;
                        cv[4] += v1 * v1;
                        cv[5] += v1 * v2;
                        cv[6] += v1 * v3;
                        cv[7] += v2 * v2;
                        cv[8] += v2 * v3;
                        cv[9] += v3 * v3;

                        let b0 = u64::from(v0 >= 0.0);
                        e0_words[l] |= b0 << bit_pos;
                        let mut mask = b0;
                        for (k, nr) in rand_refs[l].iter().enumerate() {
                            let dot = v0 * nr[0] + v1 * nr[1] + v2 * nr[2] + v3 * nr[3];
                            if dot >= 0.0 {
                                mask |= 1u64 << (k + 1);
                            }
                        }
                        task.cand[l][local_i] = mask;
                    }
                }
                for (dst_bits, &word) in task.bits.iter_mut().take(count).zip(e0_words.iter()) {
                    dst_bits[w] = word;
                }
            }
            cov10
        };
        let parts: Vec<[[f64; 10]; 4]> = if parallel && tasks.len() > 1 {
            tasks.par_iter_mut().map(run_v1).collect()
        } else {
            tasks.iter_mut().map(run_v1).collect()
        };
        if let Some((first, rest)) = parts.split_first() {
            total_cov = *first;
            for part in rest {
                for (dst_cv, src_cv) in total_cov.iter_mut().take(count).zip(part.iter()) {
                    for (d, &s) in dst_cv.iter_mut().zip(src_cv.iter()) {
                        *d += s;
                    }
                }
            }
        }
        k_fast
    };

    for rep in rep_chunk.iter_mut() {
        if rep.bits().len() > num_words {
            rep.bits_mut()[num_words..].fill(0);
        }
    }

    let mut v1s = [[0.0_f64; 4]; 4];
    let mut v2s = [[0.0_f64; 4]; 4];
    for l in 0..count {
        let cv = total_cov[l];
        let cov = [
            [cv[0], cv[1], cv[2], cv[3]],
            [cv[1], cv[4], cv[5], cv[6]],
            [cv[2], cv[5], cv[7], cv[8]],
            [cv[3], cv[6], cv[8], cv[9]],
        ];
        let (_evals, evecs) = jacobi_eigen_4x4(cov);
        v1s[l] = evecs[0];
        v2s[l] = evecs[1];
    }

    if num_random_cuts <= 7 {
        let mut packed_iters: Vec<std::slice::ChunksMut<'_, u16>> = scratches
            .iter_mut()
            .take(count)
            .map(|sc| sc.plane_cand_u16[..n].chunks_mut(CHUNK_NODES))
            .collect();
        let mut tasks: Vec<F64BatchU16Task<'_, V>> = Vec::with_capacity(num_chunks);
        for p_chunk in state.phases.chunks(CHUNK_NODES) {
            let mut u_arr: [&mut [u16]; 4] = Default::default();
            for (dst_slot, iter) in u_arr.iter_mut().take(count).zip(packed_iters.iter_mut()) {
                *dst_slot = iter.next().expect("packed chunk");
            }
            tasks.push(F64BatchU16Task {
                phases: p_chunk,
                out: u_arr,
            });
        }
        let run_v2 = |task: &mut F64BatchU16Task<'_, V>| {
            for (local_i, node) in task.phases.iter().enumerate() {
                let mut a0 = V::LaneArray::default();
                let mut a1 = V::LaneArray::default();
                let mut a2 = V::LaneArray::default();
                let mut a3 = V::LaneArray::default();
                node[0].store_array(&mut a0);
                node[1].store_array(&mut a1);
                node[2].store_array(&mut a2);
                node[3].store_array(&mut a3);
                let s0 = a0.as_ref();
                let s1 = a1.as_ref();
                let s2 = a2.as_ref();
                let s3 = a3.as_ref();
                for (l, out_slice) in task.out.iter_mut().take(count).enumerate() {
                    let p = [s0[l], s1[l], s2[l], s3[l]];
                    let entry = encode_plane_entry(p, v1s[l], v2s[l]);
                    out_slice[local_i] |= u16::from(entry) << 8;
                }
            }
        };
        if parallel && tasks.len() > 1 {
            tasks.par_iter_mut().for_each(run_v2);
        } else {
            for task in &mut tasks {
                run_v2(task);
            }
        }
    } else {
        let mut kflip_iters: Vec<std::slice::ChunksMut<'_, u8>> = scratches
            .iter_mut()
            .take(count)
            .map(|sc| sc.k_flip[..n].chunks_mut(CHUNK_NODES))
            .collect();
        let mut tasks: Vec<F64BatchU8Task<'_, V>> = Vec::with_capacity(num_chunks);
        for p_chunk in state.phases.chunks(CHUNK_NODES) {
            let mut k_arr: [&mut [u8]; 4] = Default::default();
            for (dst_slot, iter) in k_arr.iter_mut().take(count).zip(kflip_iters.iter_mut()) {
                *dst_slot = iter.next().expect("kflip chunk");
            }
            tasks.push(F64BatchU8Task {
                phases: p_chunk,
                out: k_arr,
            });
        }
        let run_v2 = |task: &mut F64BatchU8Task<'_, V>| {
            for (local_i, node) in task.phases.iter().enumerate() {
                let mut a0 = V::LaneArray::default();
                let mut a1 = V::LaneArray::default();
                let mut a2 = V::LaneArray::default();
                let mut a3 = V::LaneArray::default();
                node[0].store_array(&mut a0);
                node[1].store_array(&mut a1);
                node[2].store_array(&mut a2);
                node[3].store_array(&mut a3);
                let s0 = a0.as_ref();
                let s1 = a1.as_ref();
                let s2 = a2.as_ref();
                let s3 = a3.as_ref();
                for (l, out_slice) in task.out.iter_mut().take(count).enumerate() {
                    let p = [s0[l], s1[l], s2[l], s3[l]];
                    out_slice[local_i] = encode_plane_entry(p, v1s[l], v2s[l]);
                }
            }
        };
        if parallel && tasks.len() > 1 {
            tasks.par_iter_mut().for_each(run_v2);
        } else {
            for task in &mut tasks {
                run_v2(task);
            }
        }
    }

    let eval_e1 = |(l, sc): (usize, &S3AlignScratch)| -> ([i64; 64], Option<[f64; 4]>) {
        let (cand_cuts, plane_normal) = if num_random_cuts <= 7 {
            eval_fused_edges_u16(graph, &sc.plane_cand_u16[..n], v1s[l], v2s[l])
        } else {
            eval_fused_edges_u64(graph, &sc.cand_u64[..n], &sc.k_flip[..n], v1s[l], v2s[l])
        };
        (cand_cuts, normalize_plane_eval_normal(plane_normal))
    };
    let e1_results: Vec<([i64; 64], Option<[f64; 4]>)> = if parallel && count > 1 {
        scratches[..count]
            .par_iter()
            .enumerate()
            .map(eval_e1)
            .collect()
    } else {
        scratches[..count].iter().enumerate().map(eval_e1).collect()
    };

    let mut eval_ns: [Option<[f64; 4]>; 4] = [None; 4];
    let mut any_plane = false;
    for (l, &(_, en)) in e1_results.iter().enumerate() {
        eval_ns[l] = en;
        if en.is_some() {
            any_plane = true;
        }
    }

    if any_plane {
        let mut tmp_iters: Vec<std::slice::ChunksMut<'_, u64>> = scratches
            .iter_mut()
            .take(count)
            .map(|sc| {
                if sc.tmp_bits.len() < num_words {
                    sc.tmp_bits.resize(num_words, 0);
                }
                sc.tmp_bits[..num_words].chunks_mut(CHUNK_WORDS)
            })
            .collect();
        let mut tasks: Vec<F64BatchBitsTask<'_, V>> = Vec::with_capacity(num_chunks);
        for p_chunk in state.phases.chunks(CHUNK_NODES) {
            let mut t_arr: [&mut [u64]; 4] = Default::default();
            for (dst_slot, iter) in t_arr.iter_mut().take(count).zip(tmp_iters.iter_mut()) {
                *dst_slot = iter.next().expect("tmp_bits chunk");
            }
            tasks.push(F64BatchBitsTask {
                phases: p_chunk,
                bits: t_arr,
            });
        }
        let run_v3 = |task: &mut F64BatchBitsTask<'_, V>| {
            let chunk_nodes = task.phases.len();
            let chunk_words = task.bits[0].len();
            for w in 0..chunk_words {
                let base = w << 6;
                let end = (base + 64).min(chunk_nodes);
                let mut words = [0u64; 4];
                for (bit_pos, node) in task.phases[base..end].iter().enumerate() {
                    let mut a0 = V::LaneArray::default();
                    let mut a1 = V::LaneArray::default();
                    let mut a2 = V::LaneArray::default();
                    let mut a3 = V::LaneArray::default();
                    node[0].store_array(&mut a0);
                    node[1].store_array(&mut a1);
                    node[2].store_array(&mut a2);
                    node[3].store_array(&mut a3);
                    let s0 = a0.as_ref();
                    let s1 = a1.as_ref();
                    let s2 = a2.as_ref();
                    let s3 = a3.as_ref();
                    for (l, en_opt) in eval_ns.iter().take(count).enumerate() {
                        if let Some(en) = en_opt {
                            let dot = s0[l] * en[0] + s1[l] * en[1] + s2[l] * en[2] + s3[l] * en[3];
                            if dot >= 0.0 {
                                words[l] |= 1u64 << bit_pos;
                            }
                        }
                    }
                }
                for (l, en_opt) in eval_ns.iter().take(count).enumerate() {
                    if en_opt.is_some() {
                        task.bits[l][w] = words[l];
                    }
                }
            }
        };
        if parallel && tasks.len() > 1 {
            tasks.par_iter_mut().for_each(run_v3);
        } else {
            for task in &mut tasks {
                run_v3(task);
            }
        }
    }

    let eval_e2 = |(l, sc): (usize, &S3AlignScratch)| -> S3AlignSelection {
        let (cand_cuts, eval_n_opt) = e1_results[l];
        let e0_cut = cand_cuts[0];
        let mut best_cut = e0_cut;
        let mut best_normal = [1.0_f64, 0.0, 0.0, 0.0];
        let mut need_householder = false;

        if let Some(eval_n) = eval_n_opt {
            let exact_plane_cut = graph.calculate_cut_bits(&sc.tmp_bits[..num_words]);
            if exact_plane_cut > best_cut {
                best_cut = exact_plane_cut;
                best_normal = eval_n;
                need_householder = true;
            }
        }

        for (k, &nr) in sc.rand_normals[..k_fast].iter().enumerate() {
            let c = cand_cuts[k + 1];
            if c > best_cut {
                best_cut = c;
                best_normal = nr;
                need_householder = true;
            }
        }

        S3AlignSelection {
            e0_cut,
            best_cut,
            best_normal,
            need_householder,
        }
    };
    let mut selections: Vec<S3AlignSelection> = if parallel && count > 1 {
        scratches[..count]
            .par_iter()
            .enumerate()
            .map(eval_e2)
            .collect()
    } else {
        scratches[..count].iter().enumerate().map(eval_e2).collect()
    };

    if num_random_cuts > k_fast {
        let mut offset = k_fast;
        while offset < num_random_cuts {
            let chunk_len = (num_random_cuts - offset).min(64);
            let mut rand_refs: [&[[f64; 4]]; 4] = [&[]; 4];
            let mut cand_iters: Vec<std::slice::ChunksMut<'_, u64>> = Vec::with_capacity(count);
            for (l, sc) in scratches.iter_mut().take(count).enumerate() {
                rand_refs[l] = &sc.rand_normals[offset..offset + chunk_len];
                cand_iters.push(sc.cand_u64[..n].chunks_mut(CHUNK_NODES));
            }
            let mut tasks: Vec<F64BatchU64Task<'_, V>> = Vec::with_capacity(num_chunks);
            for p_chunk in state.phases.chunks(CHUNK_NODES) {
                let mut c_arr: [&mut [u64]; 4] = Default::default();
                for (dst_slot, iter) in c_arr.iter_mut().take(count).zip(cand_iters.iter_mut()) {
                    *dst_slot = iter.next().expect("tail cand chunk");
                }
                tasks.push(F64BatchU64Task {
                    phases: p_chunk,
                    out: c_arr,
                });
            }
            let run_tail = |task: &mut F64BatchU64Task<'_, V>| {
                for (local_i, node) in task.phases.iter().enumerate() {
                    let mut a0 = V::LaneArray::default();
                    let mut a1 = V::LaneArray::default();
                    let mut a2 = V::LaneArray::default();
                    let mut a3 = V::LaneArray::default();
                    node[0].store_array(&mut a0);
                    node[1].store_array(&mut a1);
                    node[2].store_array(&mut a2);
                    node[3].store_array(&mut a3);
                    let s0 = a0.as_ref();
                    let s1 = a1.as_ref();
                    let s2 = a2.as_ref();
                    let s3 = a3.as_ref();
                    for (l, out_slice) in task.out.iter_mut().take(count).enumerate() {
                        let v0 = s0[l];
                        let v1 = s1[l];
                        let v2 = s2[l];
                        let v3 = s3[l];
                        let mut mask = 0u64;
                        for (k, nr) in rand_refs[l].iter().enumerate() {
                            let dot = v0 * nr[0] + v1 * nr[1] + v2 * nr[2] + v3 * nr[3];
                            if dot >= 0.0 {
                                mask |= 1u64 << k;
                            }
                        }
                        out_slice[local_i] = mask;
                    }
                }
            };
            if parallel && tasks.len() > 1 {
                tasks.par_iter_mut().for_each(run_tail);
            } else {
                for task in &mut tasks {
                    run_tail(task);
                }
            }

            let eval_tail = |(sc, sel): (&S3AlignScratch, &mut S3AlignSelection)| {
                let mut chunk_cuts = [0i64; 64];
                let cand_slice = &sc.cand_u64[..n];
                for &(u, v, w) in graph.edges() {
                    let mut rem = cand_slice[u as usize] ^ cand_slice[v as usize];
                    if rem == 0 {
                        continue;
                    }
                    let w64 = i64::from(w);
                    while rem != 0 {
                        let tz = rem.trailing_zeros() as usize;
                        rem &= rem - 1;
                        chunk_cuts[tz] += w64;
                    }
                }
                for (k, &nr) in sc.rand_normals[offset..offset + chunk_len]
                    .iter()
                    .enumerate()
                {
                    let c = chunk_cuts[k];
                    if c > sel.best_cut {
                        sel.best_cut = c;
                        sel.best_normal = nr;
                        sel.need_householder = true;
                    }
                }
            };
            if parallel && count > 1 {
                scratches[..count]
                    .par_iter()
                    .zip(selections.par_iter_mut())
                    .for_each(eval_tail);
            } else {
                for pair in scratches[..count].iter().zip(selections.iter_mut()) {
                    eval_tail(pair);
                }
            }
            offset += chunk_len;
        }
    }

    let mut ops: [Option<HouseholderOp>; 4] = [None; 4];
    let mut any_rebinarize = false;
    for (l, (rep, sel)) in rep_chunk.iter_mut().zip(selections.iter()).enumerate() {
        if sel.need_householder {
            match prepare_householder_op(sel.best_normal) {
                HouseholderOp::Identity => {
                    *rep.bits_cut_mut().1 = sel.e0_cut;
                }
                op => {
                    ops[l] = Some(op);
                    any_rebinarize = true;
                }
            }
        } else {
            *rep.bits_cut_mut().1 = sel.best_cut;
        }
    }

    if any_rebinarize {
        let mut bits_iters: Vec<std::slice::ChunksMut<'_, u64>> = rep_chunk
            .iter_mut()
            .map(|rep| rep.bits_mut()[..num_words].chunks_mut(CHUNK_WORDS))
            .collect();
        let mut tasks: Vec<F64BatchBitsTask<'_, V>> = Vec::with_capacity(num_chunks);
        for p_chunk in state.phases.chunks(CHUNK_NODES) {
            let mut b_arr: [&mut [u64]; 4] = Default::default();
            for (dst_slot, iter) in b_arr.iter_mut().take(count).zip(bits_iters.iter_mut()) {
                *dst_slot = iter.next().expect("bits chunk");
            }
            tasks.push(F64BatchBitsTask {
                phases: p_chunk,
                bits: b_arr,
            });
        }
        let run_v4 = |task: &mut F64BatchBitsTask<'_, V>| {
            let chunk_nodes = task.phases.len();
            let chunk_words = task.bits[0].len();
            for w in 0..chunk_words {
                let base = w << 6;
                let end = (base + 64).min(chunk_nodes);
                let mut words = [0u64; 4];
                for (bit_pos, node) in task.phases[base..end].iter().enumerate() {
                    let mut a0 = V::LaneArray::default();
                    let mut a1 = V::LaneArray::default();
                    let mut a2 = V::LaneArray::default();
                    let mut a3 = V::LaneArray::default();
                    node[0].store_array(&mut a0);
                    node[1].store_array(&mut a1);
                    node[2].store_array(&mut a2);
                    node[3].store_array(&mut a3);
                    let s0 = a0.as_ref();
                    let s1 = a1.as_ref();
                    let s2 = a2.as_ref();
                    let s3 = a3.as_ref();
                    for (l, op_opt) in ops.iter().take(count).enumerate() {
                        match op_opt {
                            Some(HouseholderOp::Negate) => {
                                if -s0[l] >= 0.0 {
                                    words[l] |= 1u64 << bit_pos;
                                }
                            }
                            Some(HouseholderOp::Reflect { w: hw, inv_half_w2 }) => {
                                let v0 = s0[l];
                                let v1 = s1[l];
                                let v2 = s2[l];
                                let v3 = s3[l];
                                let dot = hw[0] * v0 + hw[1] * v1 + hw[2] * v2 + hw[3] * v3;
                                let r0 = v0 - (dot * inv_half_w2) * hw[0];
                                if r0 >= 0.0 {
                                    words[l] |= 1u64 << bit_pos;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                for (l, op_opt) in ops.iter().take(count).enumerate() {
                    if op_opt.is_some() {
                        task.bits[l][w] = words[l];
                    }
                }
            }
        };
        if parallel && tasks.len() > 1 {
            tasks.par_iter_mut().for_each(run_v4);
        } else {
            for task in &mut tasks {
                run_v4(task);
            }
        }

        let eval_e3 = |(l, rep): (usize, &mut RgcxReplica<()>)| {
            if ops[l].is_some() {
                let (bits, cut) = rep.bits_cut_mut();
                *cut = graph.calculate_cut_bits(bits);
            }
        };
        if parallel && count > 1 {
            rep_chunk.par_iter_mut().enumerate().for_each(eval_e3);
        } else {
            for pair in rep_chunk.iter_mut().enumerate() {
                eval_e3(pair);
            }
        }
    }

    for rep in rep_chunk.iter_mut() {
        rep.clear_lazy_flip();
    }
}

#[inline(always)]
fn dot4_f32<V: VecF32>(a: &[V; 4], b: &[V; 4]) -> V {
    let mut acc = a[0].mul(b[0]);
    acc = acc.fma(a[1], b[1]);
    acc = acc.fma(a[2], b[2]);
    acc.fma(a[3], b[3])
}

#[inline(always)]
fn accumulate_unit_tangent_f32<V: VecF32>(
    acc: &mut [V; 4],
    pi: &[V; 4],
    pj: &[V; 4],
    coeff: V,
    one: V,
    zero: V,
    eps_sq: V,
) {
    let d = dot4_f32(pi, pj);
    let norm_sq = one.fms(d, d);
    let safe_nsq = V::select_gt(norm_sq, eps_sq, norm_sq, one);
    let scale = V::select_gt(norm_sq, eps_sq, coeff.mul(safe_nsq.rsqrt_nr1()), zero);
    let t0 = pj[0].fms(d, pi[0]);
    acc[0] = acc[0].fma(t0, scale);
    let t1 = pj[1].fms(d, pi[1]);
    acc[1] = acc[1].fma(t1, scale);
    let t2 = pj[2].fms(d, pi[2]);
    acc[2] = acc[2].fma(t2, scale);
    let t3 = pj[3].fms(d, pi[3]);
    acc[3] = acc[3].fma(t3, scale);
}

#[inline(always)]
fn retract_s3_f32<V: VecF32, const PROJECTIVE: bool>(
    pi: [V; 4],
    vel: [V; 4],
    alpha_v: V,
    quarter_alpha_sq: V,
    one: V,
    eps_sq: V,
) -> [V; 4] {
    let vp = dot4_f32(&vel, &pi);
    let t0 = vel[0].fms(vp, pi[0]);
    let t1 = vel[1].fms(vp, pi[1]);
    let t2 = vel[2].fms(vp, pi[2]);
    let t3 = vel[3].fms(vp, pi[3]);
    let t = [t0, t1, t2, t3];
    let t_nsq = dot4_f32(&t, &t);
    let (w0, w1, w2, w3) = if PROJECTIVE {
        (
            pi[0].fma(alpha_v, t0),
            pi[1].fma(alpha_v, t1),
            pi[2].fma(alpha_v, t2),
            pi[3].fma(alpha_v, t3),
        )
    } else {
        let s = quarter_alpha_sq.mul(t_nsq);
        let one_minus_s = one.sub(s);
        (
            pi[0].mul(one_minus_s).fma(alpha_v, t0),
            pi[1].mul(one_minus_s).fma(alpha_v, t1),
            pi[2].mul(one_minus_s).fma(alpha_v, t2),
            pi[3].mul(one_minus_s).fma(alpha_v, t3),
        )
    };
    let w = [w0, w1, w2, w3];
    let w_nsq = dot4_f32(&w, &w);
    let safe_w_nsq = V::select_gt(w_nsq, eps_sq, w_nsq, one);
    let inv = safe_w_nsq.rsqrt_nr1();
    let c0 = w0.mul(inv);
    let c1 = w1.mul(inv);
    let c2 = w2.mul(inv);
    let c3 = w3.mul(inv);
    [
        V::select_gt(t_nsq, eps_sq, c0, pi[0]),
        V::select_gt(t_nsq, eps_sq, c1, pi[1]),
        V::select_gt(t_nsq, eps_sq, c2, pi[2]),
        V::select_gt(t_nsq, eps_sq, c3, pi[3]),
    ]
}

fn normalize_all_f32<V: VecF32>(phases: &mut [[V; 4]]) {
    let one = V::splat(1.0);
    let eps = V::splat(1e-12);
    for p in phases.iter_mut() {
        let nsq = dot4_f32(p, p);
        let safe = V::select_gt(nsq, eps, nsq, one);
        let inv = safe.rsqrt_nr2();
        p[0] = p[0].mul(inv);
        p[1] = p[1].mul(inv);
        p[2] = p[2].mul(inv);
        p[3] = p[3].mul(inv);
    }
}

pub struct S3StateF32<V: VecF32> {
    phases: Vec<[V; 4]>,
    sweep_idx: usize,
}

pub type S3StateF32W1 = S3StateF32<F32x1>;
pub type S3StateF32W2 = S3StateF32<F32x2>;
pub type S3StateF32W4 = S3StateF32<F32x4>;
pub type S3StateF32W8 = S3StateF32<F32x8>;

impl<V: VecF32> S3StateF32<V> {
    pub fn new(num_nodes: usize, seeds: &[u64]) -> Self {
        assert_eq!(seeds.len(), V::LANES);
        let mut rngs: Vec<ChaCha8Rng> = seeds
            .iter()
            .map(|&seed| ChaCha8Rng::seed_from_u64(seed))
            .collect();

        let mut phases = Vec::with_capacity(num_nodes);
        for _ in 0..num_nodes {
            let mut c0 = V::LaneArray::default();
            let mut c1 = V::LaneArray::default();
            let mut c2 = V::LaneArray::default();
            let mut c3 = V::LaneArray::default();
            {
                let s0 = c0.as_mut();
                let s1 = c1.as_mut();
                let s2 = c2.as_mut();
                let s3 = c3.as_mut();
                for (l, rng) in rngs.iter_mut().enumerate() {
                    let v = random_unit_4d(rng);
                    let x0 = v[0] as f32;
                    let x1 = v[1] as f32;
                    let x2 = v[2] as f32;
                    let x3 = v[3] as f32;
                    let inv = 1.0_f32 / (x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3).sqrt();
                    s0[l] = x0 * inv;
                    s1[l] = x1 * inv;
                    s2[l] = x2 * inv;
                    s3[l] = x3 * inv;
                }
            }
            phases.push([
                V::load_array(&c0),
                V::load_array(&c1),
                V::load_array(&c2),
                V::load_array(&c3),
            ]);
        }
        Self {
            phases,
            sweep_idx: 0,
        }
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.phases.len()
    }

    pub fn step_sweeps(&mut self, graph: &S3ColorGraph, num_sweeps: usize, alpha_rad: f64) {
        self.step_sweeps_with_mode(graph, num_sweeps, alpha_rad, S3RetractionMode::Cayley);
    }

    pub fn step_sweeps_with_mode(
        &mut self,
        graph: &S3ColorGraph,
        num_sweeps: usize,
        alpha_rad: f64,
        mode: S3RetractionMode,
    ) {
        match mode {
            S3RetractionMode::Cayley => {
                self.step_sweeps_inner::<false>(graph, None, num_sweeps, alpha_rad)
            }
            S3RetractionMode::Projective => {
                self.step_sweeps_inner::<true>(graph, None, num_sweeps, alpha_rad)
            }
        }
    }

    pub fn step_sweeps_with_mode_and_graph(
        &mut self,
        s3_graph: &S3ColorGraph,
        graph: &Graph,
        coloring: &VertexColoring,
        num_sweeps: usize,
        alpha_rad: f64,
        mode: S3RetractionMode,
    ) {
        match mode {
            S3RetractionMode::Cayley => self.step_sweeps_inner::<false>(
                s3_graph,
                Some((graph, coloring)),
                num_sweeps,
                alpha_rad,
            ),
            S3RetractionMode::Projective => self.step_sweeps_inner::<true>(
                s3_graph,
                Some((graph, coloring)),
                num_sweeps,
                alpha_rad,
            ),
        }
    }

    fn step_sweeps_inner<const PROJECTIVE: bool>(
        &mut self,
        graph: &S3ColorGraph,
        ext: Option<(&Graph, &VertexColoring)>,
        num_sweeps: usize,
        alpha_rad: f64,
    ) {
        assert_eq!(self.phases.len(), graph.num_nodes);
        if let Some((ext_graph, _)) = ext {
            assert_eq!(ext_graph.graph_id(), graph.graph_id);
        }
        if num_sweeps == 0 || alpha_rad == 0.0 {
            return;
        }
        const NORMALIZE_PERIOD: usize = 10;
        let one = V::splat(1.0);
        let neg_one = V::splat(-1.0);
        let zero = V::splat(0.0);
        let eps_sq = V::splat(1e-8);
        let alpha_f32 = alpha_rad as f32;
        let alpha_v = V::splat(alpha_f32);
        let quarter_alpha_sq = V::splat(0.25_f32 * alpha_f32 * alpha_f32);

        let ext_ref = match &graph.storage {
            S3ColorStorage::UnitDeg4Ref { num_colors } => {
                let (ext_graph, ext_coloring) =
                    ext.expect("borrowed S3ColorGraph requires step_sweeps_with_mode_and_graph");
                assert_eq!(ext_coloring.graph_id(), ext_graph.graph_id());
                let n = graph.num_nodes;
                assert_eq!(ext_graph.num_nodes(), n);
                assert_eq!(ext_coloring.num_nodes(), n);
                assert_eq!(ext_coloring.num_colors(), *num_colors);
                let Adjacency::UnitDeg4(adj4) = ext_graph.adj() else {
                    panic!("borrowed S3 UnitDeg4Ref requires Adjacency::UnitDeg4");
                };
                assert_eq!(adj4.len(), n);
                S3ExtRef::UnitDeg4 {
                    coloring: ext_coloring,
                    adj4: adj4.as_slice(),
                }
            }
            S3ColorStorage::CsrRef {
                num_colors,
                num_half_edges,
            } => {
                let (ext_graph, ext_coloring) =
                    ext.expect("borrowed S3ColorGraph requires step_sweeps_with_mode_and_graph");
                assert_eq!(ext_coloring.graph_id(), ext_graph.graph_id());
                let n = graph.num_nodes;
                assert_eq!(ext_graph.num_nodes(), n);
                assert_eq!(ext_coloring.num_nodes(), n);
                assert_eq!(ext_coloring.num_colors(), *num_colors);
                let Adjacency::Csr {
                    offsets,
                    nbr_idx,
                    nbr_w,
                } = ext_graph.adj()
                else {
                    panic!("borrowed S3 CsrRef requires Adjacency::Csr");
                };
                let fields = ext_graph.fields();
                assert_eq!(offsets.len(), n + 1);
                assert_eq!(nbr_idx.len(), *num_half_edges);
                assert_eq!(nbr_idx.len(), nbr_w.len());
                assert_eq!(offsets[n] as usize, nbr_idx.len());
                assert!(fields.is_empty() || fields.len() == n);
                S3ExtRef::Csr {
                    coloring: ext_coloring,
                    offsets: offsets.as_slice(),
                    nbr_idx: nbr_idx.as_slice(),
                    nbr_w: nbr_w.as_slice(),
                    fields,
                }
            }
            _ => S3ExtRef::None,
        };

        for step_pos in 0..num_sweeps {
            match &graph.storage {
                S3ColorStorage::UnitDeg4 { colors } => {
                    for (idxs, nbrs) in colors {
                        assert_eq!(idxs.len(), nbrs.len());
                        for (&u, &row) in idxs.iter().zip(nbrs.iter()) {
                            let ui = u as usize;
                            let pi = self.phases[ui];
                            let mut vel = [zero; 4];
                            for entry in row {
                                let j = (entry & INDEX_MASK_U32) as usize;
                                let pj = self.phases[j];
                                let coeff = if (entry & SIGN_BIT_U32) != 0 {
                                    one
                                } else {
                                    neg_one
                                };
                                accumulate_unit_tangent_f32(
                                    &mut vel, &pi, &pj, coeff, one, zero, eps_sq,
                                );
                            }
                            self.phases[ui] = retract_s3_f32::<V, PROJECTIVE>(
                                pi,
                                vel,
                                alpha_v,
                                quarter_alpha_sq,
                                one,
                                eps_sq,
                            );
                        }
                    }
                }
                S3ColorStorage::UnitDeg4Ref { .. } => {
                    let S3ExtRef::UnitDeg4 { coloring, adj4 } = ext_ref else {
                        unreachable!("validated ext_ref");
                    };
                    for c in 0..coloring.num_colors() {
                        match coloring.color_class(c) {
                            ColorClassRef::Range { start, len } => {
                                let s = start as usize;
                                let e = s + len as usize;
                                for (off, &row) in adj4[s..e].iter().enumerate() {
                                    let ui = s + off;
                                    let pi = self.phases[ui];
                                    let mut vel = [zero; 4];
                                    for entry in row {
                                        let j = (entry & INDEX_MASK_U32) as usize;
                                        let pj = self.phases[j];
                                        let coeff = if (entry & SIGN_BIT_U32) != 0 {
                                            one
                                        } else {
                                            neg_one
                                        };
                                        accumulate_unit_tangent_f32(
                                            &mut vel, &pi, &pj, coeff, one, zero, eps_sq,
                                        );
                                    }
                                    self.phases[ui] = retract_s3_f32::<V, PROJECTIVE>(
                                        pi,
                                        vel,
                                        alpha_v,
                                        quarter_alpha_sq,
                                        one,
                                        eps_sq,
                                    );
                                }
                            }
                            ColorClassRef::Slice(idxs) => {
                                for &u in idxs {
                                    let ui = u as usize;
                                    let row = adj4[ui];
                                    let pi = self.phases[ui];
                                    let mut vel = [zero; 4];
                                    for entry in row {
                                        let j = (entry & INDEX_MASK_U32) as usize;
                                        let pj = self.phases[j];
                                        let coeff = if (entry & SIGN_BIT_U32) != 0 {
                                            one
                                        } else {
                                            neg_one
                                        };
                                        accumulate_unit_tangent_f32(
                                            &mut vel, &pi, &pj, coeff, one, zero, eps_sq,
                                        );
                                    }
                                    self.phases[ui] = retract_s3_f32::<V, PROJECTIVE>(
                                        pi,
                                        vel,
                                        alpha_v,
                                        quarter_alpha_sq,
                                        one,
                                        eps_sq,
                                    );
                                }
                            }
                        }
                    }
                }
                S3ColorStorage::Csr {
                    colors,
                    offsets,
                    nbr_idx,
                    nbr_w,
                    fields,
                } => {
                    for idxs in colors {
                        Self::step_csr_class::<PROJECTIVE>(
                            &mut self.phases,
                            ColorClassRef::Slice(idxs),
                            offsets,
                            nbr_idx,
                            nbr_w,
                            fields,
                            alpha_v,
                            quarter_alpha_sq,
                            one,
                            neg_one,
                            zero,
                            eps_sq,
                        );
                    }
                }
                S3ColorStorage::CsrRef { .. } => {
                    let S3ExtRef::Csr {
                        coloring,
                        offsets,
                        nbr_idx,
                        nbr_w,
                        fields,
                    } = ext_ref
                    else {
                        unreachable!("validated ext_ref");
                    };
                    for c in 0..coloring.num_colors() {
                        Self::step_csr_class::<PROJECTIVE>(
                            &mut self.phases,
                            coloring.color_class(c),
                            offsets,
                            nbr_idx,
                            nbr_w,
                            fields,
                            alpha_v,
                            quarter_alpha_sq,
                            one,
                            neg_one,
                            zero,
                            eps_sq,
                        );
                    }
                }
            }

            let is_last = step_pos + 1 == num_sweeps;
            if self.sweep_idx % NORMALIZE_PERIOD == 0 || is_last {
                normalize_all_f32(&mut self.phases);
            }
            self.sweep_idx += 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_csr_class<const PROJECTIVE: bool>(
        phases: &mut [[V; 4]],
        class: ColorClassRef<'_>,
        offsets: &[u32],
        nbr_idx: &[u32],
        nbr_w: &[i32],
        fields: &[i32],
        alpha_v: V,
        quarter_alpha_sq: V,
        one: V,
        neg_one: V,
        zero: V,
        eps_sq: V,
    ) {
        let has_fields = !fields.is_empty();
        let e0 = [one, zero, zero, zero];
        class.for_each_usize(|ui| {
            let pi = phases[ui];
            let mut vel = [zero; 4];
            let lo = offsets[ui] as usize;
            let hi = offsets[ui + 1] as usize;
            for e in lo..hi {
                let j = nbr_idx[e] as usize;
                let w = nbr_w[e];
                let pj = phases[j];
                let coeff = if w == 1 {
                    neg_one
                } else if w == -1 {
                    one
                } else {
                    V::splat(-(w as f32))
                };
                accumulate_unit_tangent_f32(&mut vel, &pi, &pj, coeff, one, zero, eps_sq);
            }
            if has_fields {
                let h = fields[ui];
                if h != 0 {
                    let f_coeff = V::splat(-(h as f32));
                    accumulate_unit_tangent_f32(&mut vel, &pi, &e0, f_coeff, one, zero, eps_sq);
                }
            }
            phases[ui] = retract_s3_f32::<V, PROJECTIVE>(
                pi,
                vel,
                alpha_v,
                quarter_alpha_sq,
                one,
                eps_sq,
            );
        });
    }

    pub fn fill_lane_f32(&mut self, lane: usize, mut f: impl FnMut(usize) -> [f32; 4]) {
        assert!(lane < V::LANES);
        for (i, node) in self.phases.iter_mut().enumerate() {
            let v = f(i);
            let mut a0 = V::LaneArray::default();
            let mut a1 = V::LaneArray::default();
            let mut a2 = V::LaneArray::default();
            let mut a3 = V::LaneArray::default();
            node[0].store_array(&mut a0);
            node[1].store_array(&mut a1);
            node[2].store_array(&mut a2);
            node[3].store_array(&mut a3);
            a0.as_mut()[lane] = v[0];
            a1.as_mut()[lane] = v[1];
            a2.as_mut()[lane] = v[2];
            a3.as_mut()[lane] = v[3];
            *node = [
                V::load_array(&a0),
                V::load_array(&a1),
                V::load_array(&a2),
                V::load_array(&a3),
            ];
        }
    }

    pub fn unpack_into(&self, dst: &mut [&mut [[f64; 4]]]) {
        let count = dst.len().min(V::LANES);
        let n = self.phases.len();
        for slice in dst.iter().take(count) {
            assert_eq!(slice.len(), n);
        }
        if count == 0 || n == 0 {
            return;
        }
        const BLOCK: usize = 16;
        const MAX_TILED_LANES: usize = 8;
        if count <= MAX_TILED_LANES {
            let mut tile = [[[0.0_f64; 4]; BLOCK]; MAX_TILED_LANES];
            let mut base = 0usize;
            while base < n {
                let len = (n - base).min(BLOCK);
                for (k, node) in self.phases[base..base + len].iter().enumerate() {
                    let mut a0 = V::LaneArray::default();
                    let mut a1 = V::LaneArray::default();
                    let mut a2 = V::LaneArray::default();
                    let mut a3 = V::LaneArray::default();
                    node[0].store_array(&mut a0);
                    node[1].store_array(&mut a1);
                    node[2].store_array(&mut a2);
                    node[3].store_array(&mut a3);
                    let s0 = a0.as_ref();
                    let s1 = a1.as_ref();
                    let s2 = a2.as_ref();
                    let s3 = a3.as_ref();
                    for (l, lane_tile) in tile.iter_mut().take(count).enumerate() {
                        lane_tile[k] = [
                            f64::from(s0[l]),
                            f64::from(s1[l]),
                            f64::from(s2[l]),
                            f64::from(s3[l]),
                        ];
                    }
                }
                for (dst_lane, lane_tile) in dst.iter_mut().take(count).zip(tile.iter()) {
                    dst_lane[base..base + len].copy_from_slice(&lane_tile[..len]);
                }
                base += len;
            }
            return;
        }
        for (i, node) in self.phases.iter().enumerate() {
            let mut a0 = V::LaneArray::default();
            let mut a1 = V::LaneArray::default();
            let mut a2 = V::LaneArray::default();
            let mut a3 = V::LaneArray::default();
            node[0].store_array(&mut a0);
            node[1].store_array(&mut a1);
            node[2].store_array(&mut a2);
            node[3].store_array(&mut a3);
            let s0 = a0.as_ref();
            let s1 = a1.as_ref();
            let s2 = a2.as_ref();
            let s3 = a3.as_ref();
            for (l, slice) in dst.iter_mut().take(count).enumerate() {
                slice[i] = [
                    f64::from(s0[l]),
                    f64::from(s1[l]),
                    f64::from(s2[l]),
                    f64::from(s3[l]),
                ];
            }
        }
    }

    pub fn pack_from(&mut self, src: &[&[[f64; 4]]]) {
        let count = src.len().min(V::LANES);
        assert!(count > 0);
        let n = self.phases.len();
        for slice in src.iter().take(count) {
            assert_eq!(slice.len(), n);
        }
        if n == 0 {
            return;
        }
        const BLOCK: usize = 16;
        const MAX_TILED_LANES: usize = 8;
        if count <= MAX_TILED_LANES {
            let mut tile = [[[0.0_f64; 4]; BLOCK]; MAX_TILED_LANES];
            let mut base = 0usize;
            while base < n {
                let len = (n - base).min(BLOCK);
                for (src_lane, lane_tile) in src.iter().take(count).zip(tile.iter_mut()) {
                    lane_tile[..len].copy_from_slice(&src_lane[base..base + len]);
                }
                for (k, node) in self.phases[base..base + len].iter_mut().enumerate() {
                    let mut a0 = V::LaneArray::default();
                    let mut a1 = V::LaneArray::default();
                    let mut a2 = V::LaneArray::default();
                    let mut a3 = V::LaneArray::default();
                    {
                        let s0 = a0.as_mut();
                        let s1 = a1.as_mut();
                        let s2 = a2.as_mut();
                        let s3 = a3.as_mut();
                        for (l, lane_tile) in tile.iter().take(count).enumerate() {
                            let v = lane_tile[k];
                            s0[l] = v[0] as f32;
                            s1[l] = v[1] as f32;
                            s2[l] = v[2] as f32;
                            s3[l] = v[3] as f32;
                        }
                        let v0 = tile[0][k];
                        for l in count..V::LANES {
                            s0[l] = v0[0] as f32;
                            s1[l] = v0[1] as f32;
                            s2[l] = v0[2] as f32;
                            s3[l] = v0[3] as f32;
                        }
                    }
                    *node = [
                        V::load_array(&a0),
                        V::load_array(&a1),
                        V::load_array(&a2),
                        V::load_array(&a3),
                    ];
                }
                base += len;
            }
            return;
        }
        for (i, node) in self.phases.iter_mut().enumerate() {
            let mut a0 = V::LaneArray::default();
            let mut a1 = V::LaneArray::default();
            let mut a2 = V::LaneArray::default();
            let mut a3 = V::LaneArray::default();
            {
                let s0 = a0.as_mut();
                let s1 = a1.as_mut();
                let s2 = a2.as_mut();
                let s3 = a3.as_mut();
                for (l, src_lane) in src.iter().take(count).enumerate() {
                    let v = src_lane[i];
                    s0[l] = v[0] as f32;
                    s1[l] = v[1] as f32;
                    s2[l] = v[2] as f32;
                    s3[l] = v[3] as f32;
                }
                let v0 = src[0][i];
                for l in count..V::LANES {
                    s0[l] = v0[0] as f32;
                    s1[l] = v0[1] as f32;
                    s2[l] = v0[2] as f32;
                    s3[l] = v0[3] as f32;
                }
            }
            *node = [
                V::load_array(&a0),
                V::load_array(&a1),
                V::load_array(&a2),
                V::load_array(&a3),
            ];
        }
    }

    pub fn unpack_into_f32(&self, dst: &mut [&mut [[f32; 4]]]) {
        let count = dst.len().min(V::LANES);
        let n = self.phases.len();
        for slice in dst.iter().take(count) {
            assert_eq!(slice.len(), n);
        }
        if count == 0 || n == 0 {
            return;
        }
        const BLOCK: usize = 32;
        const MAX_TILED_LANES: usize = 8;
        if count <= MAX_TILED_LANES {
            let mut tile = [[[0.0_f32; 4]; BLOCK]; MAX_TILED_LANES];
            let mut base = 0usize;
            while base < n {
                let len = (n - base).min(BLOCK);
                for (k, node) in self.phases[base..base + len].iter().enumerate() {
                    let mut a0 = V::LaneArray::default();
                    let mut a1 = V::LaneArray::default();
                    let mut a2 = V::LaneArray::default();
                    let mut a3 = V::LaneArray::default();
                    node[0].store_array(&mut a0);
                    node[1].store_array(&mut a1);
                    node[2].store_array(&mut a2);
                    node[3].store_array(&mut a3);
                    let s0 = a0.as_ref();
                    let s1 = a1.as_ref();
                    let s2 = a2.as_ref();
                    let s3 = a3.as_ref();
                    for (l, lane_tile) in tile.iter_mut().take(count).enumerate() {
                        lane_tile[k] = [s0[l], s1[l], s2[l], s3[l]];
                    }
                }
                for (dst_lane, lane_tile) in dst.iter_mut().take(count).zip(tile.iter()) {
                    dst_lane[base..base + len].copy_from_slice(&lane_tile[..len]);
                }
                base += len;
            }
            return;
        }
        for (i, node) in self.phases.iter().enumerate() {
            let mut a0 = V::LaneArray::default();
            let mut a1 = V::LaneArray::default();
            let mut a2 = V::LaneArray::default();
            let mut a3 = V::LaneArray::default();
            node[0].store_array(&mut a0);
            node[1].store_array(&mut a1);
            node[2].store_array(&mut a2);
            node[3].store_array(&mut a3);
            let s0 = a0.as_ref();
            let s1 = a1.as_ref();
            let s2 = a2.as_ref();
            let s3 = a3.as_ref();
            for (l, slice) in dst.iter_mut().take(count).enumerate() {
                slice[i] = [s0[l], s1[l], s2[l], s3[l]];
            }
        }
    }

    pub fn pack_from_f32(&mut self, src: &[&[[f32; 4]]]) {
        let count = src.len().min(V::LANES);
        assert!(count > 0);
        let n = self.phases.len();
        for slice in src.iter().take(count) {
            assert_eq!(slice.len(), n);
        }
        if n == 0 {
            return;
        }
        const BLOCK: usize = 32;
        const MAX_TILED_LANES: usize = 8;
        if count <= MAX_TILED_LANES {
            let mut tile = [[[0.0_f32; 4]; BLOCK]; MAX_TILED_LANES];
            let mut base = 0usize;
            while base < n {
                let len = (n - base).min(BLOCK);
                for (src_lane, lane_tile) in src.iter().take(count).zip(tile.iter_mut()) {
                    lane_tile[..len].copy_from_slice(&src_lane[base..base + len]);
                }
                for (k, node) in self.phases[base..base + len].iter_mut().enumerate() {
                    let mut a0 = V::LaneArray::default();
                    let mut a1 = V::LaneArray::default();
                    let mut a2 = V::LaneArray::default();
                    let mut a3 = V::LaneArray::default();
                    {
                        let s0 = a0.as_mut();
                        let s1 = a1.as_mut();
                        let s2 = a2.as_mut();
                        let s3 = a3.as_mut();
                        for (l, lane_tile) in tile.iter().take(count).enumerate() {
                            let v = lane_tile[k];
                            s0[l] = v[0];
                            s1[l] = v[1];
                            s2[l] = v[2];
                            s3[l] = v[3];
                        }
                        let v0 = tile[0][k];
                        for l in count..V::LANES {
                            s0[l] = v0[0];
                            s1[l] = v0[1];
                            s2[l] = v0[2];
                            s3[l] = v0[3];
                        }
                    }
                    *node = [
                        V::load_array(&a0),
                        V::load_array(&a1),
                        V::load_array(&a2),
                        V::load_array(&a3),
                    ];
                }
                base += len;
            }
            return;
        }
        for (i, node) in self.phases.iter_mut().enumerate() {
            let mut a0 = V::LaneArray::default();
            let mut a1 = V::LaneArray::default();
            let mut a2 = V::LaneArray::default();
            let mut a3 = V::LaneArray::default();
            {
                let s0 = a0.as_mut();
                let s1 = a1.as_mut();
                let s2 = a2.as_mut();
                let s3 = a3.as_mut();
                for (l, src_lane) in src.iter().take(count).enumerate() {
                    let v = src_lane[i];
                    s0[l] = v[0];
                    s1[l] = v[1];
                    s2[l] = v[2];
                    s3[l] = v[3];
                }
                let v0 = src[0][i];
                for l in count..V::LANES {
                    s0[l] = v0[0];
                    s1[l] = v0[1];
                    s2[l] = v0[2];
                    s3[l] = v0[3];
                }
            }
            *node = [
                V::load_array(&a0),
                V::load_array(&a1),
                V::load_array(&a2),
                V::load_array(&a3),
            ];
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct S3FastConfig {
    pub replicas: usize,
    pub sweeps: usize,
    pub warmup_sweeps: usize,
    pub interval: usize,
    pub alpha_deg: f64,
    pub retraction: S3RetractionMode,
    pub no_rgcx: bool,
    pub pair_schedule: PairSchedule,
    pub s3_random_cuts: usize,
    pub seed: u64,
    pub cores: usize,
}

impl Default for S3FastConfig {
    fn default() -> Self {
        Self {
            replicas: 48,
            sweeps: 256,
            warmup_sweeps: 64,
            interval: 64,
            alpha_deg: 2.0,
            retraction: S3RetractionMode::Cayley,
            no_rgcx: false,
            pair_schedule: PairSchedule::Butterfly2,
            s3_random_cuts: 4,
            seed: 1,
            cores: 1,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct S3FastResult {
    pub best_cut: i64,
    pub best_ising_energy: i64,
    pub cuts: Vec<i64>,
    pub sweeps_executed: usize,
    pub rgcx_calls: usize,
    pub pass_stats: RgcxPassStats,
    pub dynamics_s: f64,
    pub align_s: f64,
    pub rgcx_s: f64,
    pub wall_s: f64,
    pub retraction: S3RetractionMode,
    pub replicas: usize,
    pub cores: usize,
    #[serde(skip_serializing)]
    pub best_bits: Vec<u64>,
}

pub(crate) fn derive_s3_fast_align_seed(run_seed: u64, pass_idx: usize, rep_idx: usize) -> u64 {
    run_seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((pass_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .wrapping_add((rep_idx as u64).wrapping_mul(0x94D0_49BB_1331_11EB))
        ^ 0x517C_C1B7_2722_0A95
}

struct S3FastLoopOutput {
    best_cut: i64,
    best_bits: Vec<u64>,
    cuts: Vec<i64>,
    sweeps_executed: usize,
    rgcx_calls: usize,
    pass_stats: RgcxPassStats,
    dynamics_s: f64,
    align_s: f64,
    rgcx_s: f64,
}

pub(crate) fn s3_f32_max_batch_width(replicas: usize) -> usize {
    if replicas >= 8 {
        8
    } else if replicas >= 4 {
        4
    } else if replicas >= 2 {
        2
    } else {
        replicas
    }
}

pub(crate) fn decompose_s3_f32_batches(replicas: usize) -> Vec<(usize, usize)> {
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

pub(crate) enum S3F32Batch {
    W1(S3StateF32W1),
    W2(S3StateF32W2),
    W4(S3StateF32W4),
    W8(S3StateF32W8),
}

impl S3F32Batch {
    pub(crate) fn new_with_width(width: usize, num_nodes: usize, seeds: &[u64]) -> Self {
        match width {
            1 => Self::W1(S3StateF32W1::new(num_nodes, seeds)),
            2 => Self::W2(S3StateF32W2::new(num_nodes, seeds)),
            4 => Self::W4(S3StateF32W4::new(num_nodes, seeds)),
            8 => Self::W8(S3StateF32W8::new(num_nodes, seeds)),
            _ => unreachable!("unsupported S3-f32 batch width {}", width),
        }
    }

    pub(crate) fn fill_lane_f32(&mut self, lane: usize, f: impl FnMut(usize) -> [f32; 4]) {
        match self {
            Self::W1(b) => b.fill_lane_f32(lane, f),
            Self::W2(b) => b.fill_lane_f32(lane, f),
            Self::W4(b) => b.fill_lane_f32(lane, f),
            Self::W8(b) => b.fill_lane_f32(lane, f),
        }
    }

    pub(crate) fn step_sweeps(
        &mut self,
        graph: &Graph,
        coloring: Option<&VertexColoring>,
        s3_graph: &S3ColorGraph,
        step_len: usize,
        alpha_rad: f64,
        mode: S3RetractionMode,
    ) {
        match (self, coloring) {
            (Self::W1(b), Some(vc)) => {
                b.step_sweeps_with_mode_and_graph(s3_graph, graph, vc, step_len, alpha_rad, mode)
            }
            (Self::W2(b), Some(vc)) => {
                b.step_sweeps_with_mode_and_graph(s3_graph, graph, vc, step_len, alpha_rad, mode)
            }
            (Self::W4(b), Some(vc)) => {
                b.step_sweeps_with_mode_and_graph(s3_graph, graph, vc, step_len, alpha_rad, mode)
            }
            (Self::W8(b), Some(vc)) => {
                b.step_sweeps_with_mode_and_graph(s3_graph, graph, vc, step_len, alpha_rad, mode)
            }
            (Self::W1(b), None) => b.step_sweeps_with_mode(s3_graph, step_len, alpha_rad, mode),
            (Self::W2(b), None) => b.step_sweeps_with_mode(s3_graph, step_len, alpha_rad, mode),
            (Self::W4(b), None) => b.step_sweeps_with_mode(s3_graph, step_len, alpha_rad, mode),
            (Self::W8(b), None) => b.step_sweeps_with_mode(s3_graph, step_len, alpha_rad, mode),
        }
    }

    pub(crate) fn align_ro(
        &self,
        graph: &Graph,
        rep_chunk: &mut [RgcxReplica<()>],
        seeds: &[u64],
        num_random_cuts: usize,
        scratches: &mut [S3AlignScratch],
        parallel: bool,
    ) {
        match self {
            Self::W1(b) => align_and_binarize_s3_f32_batch_ro(
                graph,
                b,
                rep_chunk,
                seeds,
                num_random_cuts,
                scratches,
                parallel,
            ),
            Self::W2(b) => align_and_binarize_s3_f32_batch_ro(
                graph,
                b,
                rep_chunk,
                seeds,
                num_random_cuts,
                scratches,
                parallel,
            ),
            Self::W4(b) => align_and_binarize_s3_f32_batch_ro(
                graph,
                b,
                rep_chunk,
                seeds,
                num_random_cuts,
                scratches,
                parallel,
            ),
            Self::W8(b) => align_and_binarize_s3_f32_batch_ro(
                graph,
                b,
                rep_chunk,
                seeds,
                num_random_cuts,
                scratches,
                parallel,
            ),
        }
    }

    pub(crate) fn unpack_into_f32(&self, dst: &mut [&mut [[f32; 4]]]) {
        match self {
            Self::W1(b) => b.unpack_into_f32(dst),
            Self::W2(b) => b.unpack_into_f32(dst),
            Self::W4(b) => b.unpack_into_f32(dst),
            Self::W8(b) => b.unpack_into_f32(dst),
        }
    }

    pub(crate) fn pack_from_f32(&mut self, src: &[&[[f32; 4]]]) {
        match self {
            Self::W1(b) => b.pack_from_f32(src),
            Self::W2(b) => b.pack_from_f32(src),
            Self::W4(b) => b.pack_from_f32(src),
            Self::W8(b) => b.pack_from_f32(src),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_s3_f32_w8_loop(
    graph: &Graph,
    coloring: Option<&VertexColoring>,
    s3_graph: &S3ColorGraph,
    cfg: &S3FastConfig,
    effective_cores: usize,
    parallel: bool,
    target_cut: Option<i64>,
    stop_on_target: bool,
) -> S3FastLoopOutput {
    let n = graph.num_nodes();
    let r = cfg.replicas;
    let alpha_rad = cfg.alpha_deg.to_radians();
    let batch_specs = decompose_s3_f32_batches(r);
    let num_batches = batch_specs.len();
    let make_batch = |&(start, width): &(usize, usize)| {
        let mut s = [0u64; 8];
        for (l, slot) in s.iter_mut().take(width).enumerate() {
            *slot = cfg.seed.wrapping_add((start + l) as u64);
        }
        S3F32Batch::new_with_width(width, n, &s[..width])
    };
    let mut batches: Vec<S3F32Batch> = if parallel && num_batches > 1 {
        batch_specs.par_iter().map(make_batch).collect()
    } else {
        batch_specs.iter().map(make_batch).collect()
    };

    let step_batch = |b: &mut S3F32Batch, step_len: usize| {
        b.step_sweeps(graph, coloring, s3_graph, step_len, alpha_rad, cfg.retraction);
    };

    let mut best_cut_overall = i64::MIN;
    let mut best_bits_overall = vec![0u64; graph.num_words()];
    let mut dynamics_s = 0.0_f64;
    let mut align_s = 0.0_f64;
    let mut rgcx_s = 0.0_f64;
    let mut rgcx_calls = 0usize;
    let mut pass_stats = RgcxPassStats::default();

    let mut sweep = 0usize;
    let mut first_chunk = true;
    let mut pass_idx = 0usize;
    let s3_rc = cfg.s3_random_cuts;

    if cfg.no_rgcx || r < 2 {
        let mut replicas: Vec<RgcxReplica<()>> = (0..r)
            .map(|_| RgcxReplica::new(vec![0u64; graph.num_words()], i64::MIN, ()))
            .collect();
        let max_w = s3_f32_max_batch_width(r);
        let mut batch_scratches: Vec<S3AlignScratch> =
            (0..max_w).map(|_| S3AlignScratch::default()).collect();

        while sweep < cfg.sweeps {
            let step_len = if first_chunk {
                first_chunk = false;
                cfg.warmup_sweeps.max(cfg.interval).min(cfg.sweeps - sweep)
            } else {
                cfg.interval.min(cfg.sweeps - sweep)
            };
            sweep += step_len;

            let t0 = Instant::now();
            if parallel && batches.len() > 1 {
                batches.par_iter_mut().for_each(|b| {
                    step_batch(b, step_len);
                });
            } else {
                for b in batches.iter_mut() {
                    step_batch(b, step_len);
                }
            }
            dynamics_s += t0.elapsed().as_secs_f64();

            let t1 = Instant::now();
            for (batch, &(start, width)) in batches.iter().zip(batch_specs.iter()) {
                let mut seeds = [0u64; 8];
                for (l, slot) in seeds.iter_mut().take(width).enumerate() {
                    *slot = derive_s3_fast_align_seed(cfg.seed, pass_idx, start + l);
                }
                batch.align_ro(
                    graph,
                    &mut replicas[start..start + width],
                    &seeds[..width],
                    s3_rc,
                    &mut batch_scratches[..width],
                    parallel,
                );
            }
            align_s += t1.elapsed().as_secs_f64();

            for rep in &replicas {
                if rep.cut() > best_cut_overall {
                    best_cut_overall = rep.cut();
                    best_bits_overall.clear();
                    best_bits_overall.extend_from_slice(rep.bits());
                }
            }
            if stop_on_target && target_cut.is_some_and(|t| best_cut_overall >= t) {
                break;
            }
            pass_idx += 1;
        }

        let cuts: Vec<i64> = replicas.iter().map(|rep| rep.cut()).collect();
        return S3FastLoopOutput {
            best_cut: best_cut_overall,
            best_bits: best_bits_overall,
            cuts,
            sweeps_executed: sweep,
            rgcx_calls,
            pass_stats,
            dynamics_s,
            align_s,
            rgcx_s,
        };
    }

    let align_cap = if parallel {
        effective_cores.min(r).max(1)
    } else {
        1
    };
    let align_pool = ScratchPool::new((0..align_cap).map(|_| S3AlignScratch::default()).collect());

    let num_words = graph.num_words();
    let mut replicas: Vec<RgcxReplica<S3ReplicaF32>> = if parallel && r > 1 {
        (0..r)
            .into_par_iter()
            .map(|_| {
                RgcxReplica::new(
                    vec![0u64; num_words],
                    i64::MIN,
                    S3ReplicaF32(vec![[0.0_f32; 4]; n]),
                )
            })
            .collect()
    } else {
        (0..r)
            .map(|_| {
                RgcxReplica::new(
                    vec![0u64; num_words],
                    i64::MIN,
                    S3ReplicaF32(vec![[0.0_f32; 4]; n]),
                )
            })
            .collect()
    };

    let mut engine: Option<RgcxEngine<S3ReplicaF32>> = None;

    while sweep < cfg.sweeps {
        let step_len = if first_chunk {
            first_chunk = false;
            cfg.warmup_sweeps.max(cfg.interval).min(cfg.sweeps - sweep)
        } else {
            cfg.interval.min(cfg.sweeps - sweep)
        };
        sweep += step_len;

        let t0 = Instant::now();
        if parallel && batches.len() > 1 {
            batches.par_iter_mut().for_each(|b| {
                step_batch(b, step_len);
            });
        } else {
            for b in batches.iter_mut() {
                step_batch(b, step_len);
            }
        }
        dynamics_s += t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        {
            let mut rem = replicas.as_mut_slice();
            let mut rep_slices: Vec<&mut [RgcxReplica<S3ReplicaF32>]> =
                Vec::with_capacity(num_batches);
            for &(_, width) in &batch_specs {
                let (head, tail) = rem.split_at_mut(width);
                rep_slices.push(head);
                rem = tail;
            }
            let unpack_batch =
                |(batch, rep_chunk): (&S3F32Batch, &mut &mut [RgcxReplica<S3ReplicaF32>])| {
                    let mut dst: [&mut [[f32; 4]]; 8] = Default::default();
                    let count = rep_chunk.len();
                    for (slot, rep) in dst.iter_mut().zip(rep_chunk.iter_mut()) {
                        *slot = rep.state_mut().0.as_mut_slice();
                    }
                    batch.unpack_into_f32(&mut dst[..count]);
                };
            if parallel && batches.len() > 1 {
                batches
                    .par_iter()
                    .zip(rep_slices.par_iter_mut())
                    .for_each(unpack_batch);
            } else {
                for pair in batches.iter().zip(rep_slices.iter_mut()) {
                    unpack_batch(pair);
                }
            }
        }

        if parallel && r > 1 {
            replicas.par_iter_mut().enumerate().for_each_init(
                || align_pool.checkout(S3AlignScratch::default),
                |scratch, (rep_idx, rep)| {
                    let mut rng = ChaCha8Rng::seed_from_u64(derive_s3_fast_align_seed(
                        cfg.seed, pass_idx, rep_idx,
                    ));
                    align_and_binarize_s3_emergent_plane_f32(graph, rep, s3_rc, &mut rng, scratch);
                },
            );
        } else {
            let mut scratch = align_pool.checkout(S3AlignScratch::default);
            for (rep_idx, rep) in replicas.iter_mut().enumerate() {
                let mut rng = ChaCha8Rng::seed_from_u64(derive_s3_fast_align_seed(
                    cfg.seed, pass_idx, rep_idx,
                ));
                align_and_binarize_s3_emergent_plane_f32(graph, rep, s3_rc, &mut rng, &mut scratch);
            }
        }
        align_s += t1.elapsed().as_secs_f64();

        for rep in &replicas {
            if rep.cut() > best_cut_overall {
                best_cut_overall = rep.cut();
                best_bits_overall.clear();
                best_bits_overall.extend_from_slice(rep.bits());
            }
        }
        if stop_on_target && target_cut.is_some_and(|t| best_cut_overall >= t) {
            break;
        }

        let eng = engine.get_or_insert_with(|| RgcxEngine::<S3ReplicaF32>::new(graph, r, parallel));
        let t2 = Instant::now();
        let (cur_pass, effects) = eng.run_pass_with_continuous(
            graph,
            &mut replicas,
            parallel,
            cfg.pair_schedule,
            sweep < cfg.sweeps,
        );
        rgcx_calls += 1;
        pass_stats.accumulate(cur_pass);
        rgcx_s += t2.elapsed().as_secs_f64();

        for rep in &replicas {
            if rep.cut() > best_cut_overall {
                best_cut_overall = rep.cut();
                best_bits_overall.clear();
                best_bits_overall.extend_from_slice(rep.bits());
            }
        }
        if stop_on_target && target_cut.is_some_and(|t| best_cut_overall >= t) {
            break;
        }

        if sweep < cfg.sweeps && cur_pass.exchanged_clusters > 0 {
            let t3 = Instant::now();
            let rep_slices: Vec<&[RgcxReplica<S3ReplicaF32>]> = batch_specs
                .iter()
                .map(|&(start, width)| &replicas[start..start + width])
                .collect();
            let pack_batch = |batch: &mut S3F32Batch,
                              start: usize,
                              width: usize,
                              rep_chunk: &[RgcxReplica<S3ReplicaF32>]| {
                if !effects[start..start + width].iter().any(|e| e.needs_repack()) {
                    return;
                }
                let mut src: [&[[f32; 4]]; 8] = [&[]; 8];
                for (slot, rep) in src.iter_mut().zip(rep_chunk.iter()) {
                    *slot = rep.state().0.as_slice();
                }
                batch.pack_from_f32(&src[..width]);
            };
            if parallel && batches.len() > 1 {
                batches
                    .par_iter_mut()
                    .zip(batch_specs.par_iter())
                    .zip(rep_slices.par_iter())
                    .for_each(|((batch, &(start, width)), rep_chunk)| {
                        pack_batch(batch, start, width, rep_chunk);
                    });
            } else {
                for ((batch, &(start, width)), rep_chunk) in batches
                    .iter_mut()
                    .zip(batch_specs.iter())
                    .zip(rep_slices.iter())
                {
                    pack_batch(batch, start, width, rep_chunk);
                }
            }
            align_s += t3.elapsed().as_secs_f64();
        }
        pass_idx += 1;
    }

    let cuts: Vec<i64> = replicas.iter().map(|rep| rep.cut()).collect();
    S3FastLoopOutput {
        best_cut: best_cut_overall,
        best_bits: best_bits_overall,
        cuts,
        sweeps_executed: sweep,
        rgcx_calls,
        pass_stats,
        dynamics_s,
        align_s,
        rgcx_s,
    }
}

fn solve_s3_f32_w8_inner(
    graph: &Graph,
    coloring: Option<&VertexColoring>,
    s3_graph: &S3ColorGraph,
    cfg: &S3FastConfig,
    target_cut: Option<i64>,
    stop_on_target: bool,
    use_current_pool: bool,
) -> Result<S3FastResult, String> {
    if cfg.replicas == 0 {
        return Err("replicas must be >= 1".to_string());
    }
    if cfg.sweeps == 0 {
        return Err("sweeps must be >= 1".to_string());
    }
    if cfg.interval == 0 {
        return Err("interval must be >= 1".to_string());
    }
    if !cfg.alpha_deg.is_finite() || cfg.alpha_deg <= 0.0 {
        return Err(format!(
            "alpha_deg must be finite and > 0, got {}",
            cfg.alpha_deg
        ));
    }
    if s3_graph.num_nodes() != graph.num_nodes() {
        return Err(format!(
            "s3_graph node count {} does not match graph node count {}",
            s3_graph.num_nodes(),
            graph.num_nodes()
        ));
    }
    if s3_graph.graph_id() != graph.graph_id() {
        return Err(format!(
            "s3_graph graph_id {} does not match graph graph_id {}",
            s3_graph.graph_id(),
            graph.graph_id()
        ));
    }
    if s3_graph.is_borrowed() {
        match coloring {
            None => {
                return Err(
                    "borrowed S3ColorGraph requires VertexColoring; use solve_s3_f32_w8 or solve_s3_f32_w8_with_ref_and_target"
                        .to_string(),
                );
            }
            Some(vc) if vc.graph_id() != graph.graph_id() => {
                return Err(format!(
                    "coloring graph_id {} does not match graph graph_id {}",
                    vc.graph_id(),
                    graph.graph_id()
                ));
            }
            Some(_) => {}
        }
    }
    let r = cfg.replicas;
    let max_work = if cfg.no_rgcx || r < 2 {
        r.max(graph.num_nodes().div_ceil(4096)).max(1)
    } else {
        r.max(1)
    };
    let effective_cores = cfg.cores.max(1).min(max_work);
    let parallel = effective_cores > 1;

    let t_wall = Instant::now();
    let out = if effective_cores <= 1 || use_current_pool {
        run_s3_f32_w8_loop(
            graph,
            coloring,
            s3_graph,
            cfg,
            effective_cores,
            parallel,
            target_cut,
            stop_on_target,
        )
    } else {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(effective_cores)
            .build()
            .map_err(|e| format!("failed to build rayon thread pool: {}", e))?;
        pool.install(|| {
            run_s3_f32_w8_loop(
                graph,
                coloring,
                s3_graph,
                cfg,
                effective_cores,
                parallel,
                target_cut,
                stop_on_target,
            )
        })
    };

    let wall_s = t_wall.elapsed().as_secs_f64();
    let best_ising_energy = graph.ising_energy_from_objective(out.best_cut);
    Ok(S3FastResult {
        best_cut: out.best_cut,
        best_ising_energy,
        cuts: out.cuts,
        sweeps_executed: out.sweeps_executed,
        rgcx_calls: out.rgcx_calls,
        pass_stats: out.pass_stats,
        dynamics_s: out.dynamics_s,
        align_s: out.align_s,
        rgcx_s: out.rgcx_s,
        wall_s,
        retraction: cfg.retraction,
        replicas: r,
        cores: effective_cores,
        best_bits: out.best_bits,
    })
}

pub fn solve_s3_f32_w8_with_color_graph(
    graph: &Graph,
    s3_graph: &S3ColorGraph,
    cfg: &S3FastConfig,
) -> Result<S3FastResult, String> {
    solve_s3_f32_w8_inner(graph, None, s3_graph, cfg, None, false, false)
}

pub fn solve_s3_f32_w8_with_ref_and_target(
    graph: &Graph,
    coloring: &VertexColoring,
    s3_graph: &S3ColorGraph,
    cfg: &S3FastConfig,
    target_cut: Option<i64>,
    stop_on_target: bool,
) -> Result<S3FastResult, String> {
    solve_s3_f32_w8_inner(
        graph,
        Some(coloring),
        s3_graph,
        cfg,
        target_cut,
        stop_on_target,
        false,
    )
}

pub fn solve_s3_f32_w8_in_current_pool_with_ref_and_target(
    graph: &Graph,
    coloring: &VertexColoring,
    s3_graph: &S3ColorGraph,
    cfg: &S3FastConfig,
    target_cut: Option<i64>,
    stop_on_target: bool,
) -> Result<S3FastResult, String> {
    solve_s3_f32_w8_inner(
        graph,
        Some(coloring),
        s3_graph,
        cfg,
        target_cut,
        stop_on_target,
        true,
    )
}

pub fn solve_s3_f32_w8(
    graph: &Graph,
    coloring: &VertexColoring,
    cfg: &S3FastConfig,
) -> Result<S3FastResult, String> {
    if cfg.replicas == 0 {
        return Err("replicas must be >= 1".to_string());
    }
    if cfg.sweeps == 0 {
        return Err("sweeps must be >= 1".to_string());
    }
    if cfg.interval == 0 {
        return Err("interval must be >= 1".to_string());
    }
    if !cfg.alpha_deg.is_finite() || cfg.alpha_deg <= 0.0 {
        return Err(format!(
            "alpha_deg must be finite and > 0, got {}",
            cfg.alpha_deg
        ));
    }
    if coloring.graph_id() != graph.graph_id() {
        return Err(format!(
            "coloring graph_id {} does not match graph graph_id {}",
            coloring.graph_id(),
            graph.graph_id()
        ));
    }
    let s3_graph = S3ColorGraph::from_graph_ref(graph, coloring);
    solve_s3_f32_w8_inner(graph, Some(coloring), &s3_graph, cfg, None, false, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{generate_torus_edges, TorusDim};

    fn dot_arr(a: &[f64; 4], b: &[f64; 4]) -> f64 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
    }

    #[test]
    fn two_node_edge_repels_positive_and_attracts_negative() {
        let g_pos = Graph::from_edges(2, vec![(0, 1, 1)]).unwrap();
        let g_neg = Graph::from_edges(2, vec![(0, 1, -1)]).unwrap();
        let vc_pos = VertexColoring::compute(&g_pos);
        let vc_neg = VertexColoring::compute(&g_neg);
        let s3_pos = S3ColorGraph::from_graph(&g_pos, &vc_pos);
        let s3_neg = S3ColorGraph::from_graph(&g_neg, &vc_neg);

        let p0 = [1.0, 0.0, 0.0, 0.0];
        let p1 = [0.6, 0.8, 0.0, 0.0];
        let init_dot = dot_arr(&p0, &p1);

        let mut st_pos = S3StateF64::new(2, &[1, 2]);
        let mut st_neg = S3StateF64::new(2, &[1, 2]);
        let init_slice = [p0, p1];
        st_pos.pack_from(&[&init_slice, &init_slice]);
        st_neg.pack_from(&[&init_slice, &init_slice]);

        st_pos.step_sweeps(&s3_pos, 1, 10.0_f64.to_radians());
        st_neg.step_sweeps(&s3_neg, 1, 10.0_f64.to_radians());

        let mut out_pos0 = vec![[0.0; 4]; 2];
        let mut out_pos1 = vec![[0.0; 4]; 2];
        st_pos.unpack_into(&mut [&mut out_pos0, &mut out_pos1]);
        let mut out_neg0 = vec![[0.0; 4]; 2];
        let mut out_neg1 = vec![[0.0; 4]; 2];
        st_neg.unpack_into(&mut [&mut out_neg0, &mut out_neg1]);

        assert!(dot_arr(&out_pos0[0], &out_pos0[1]) < init_dot);
        assert!(dot_arr(&out_neg0[0], &out_neg0[1]) > init_dot);
        assert_eq!(out_pos0, out_pos1);
        assert_eq!(out_neg0, out_neg1);
    }

    #[test]
    fn s3_w2_and_w4_are_deterministic_and_match() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 6, 31).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        let vc = VertexColoring::compute(&g);
        let s3g = S3ColorGraph::from_graph(&g, &vc);

        let mut w2_a = S3StateF64::new(n, &[11, 22]);
        let mut w2_b = S3StateF64::new(n, &[33, 44]);
        let mut w4 = S3StateF64W4::new(n, &[11, 22, 33, 44]);

        let alpha = 14.0_f64.to_radians();
        w2_a.step_sweeps(&s3g, 25, alpha);
        w2_b.step_sweeps(&s3g, 25, alpha);
        w4.step_sweeps(&s3g, 25, alpha);

        let mut b2 = vec![vec![[0.0; 4]; n]; 4];
        let mut b4 = vec![vec![[0.0; 4]; n]; 4];
        {
            let (s0, s1) = b2.split_at_mut(2);
            let (a0, a1) = s0.split_at_mut(1);
            let (a2, a3) = s1.split_at_mut(1);
            w2_a.unpack_into(&mut [&mut a0[0], &mut a1[0]]);
            w2_b.unpack_into(&mut [&mut a2[0], &mut a3[0]]);
        }
        {
            let mut refs: Vec<&mut [[f64; 4]]> = b4.iter_mut().map(|v| v.as_mut_slice()).collect();
            w4.unpack_into(&mut refs);
        }

        for l in 0..4 {
            for i in 0..n {
                for c in 0..4 {
                    assert!((b2[l][i][c] - b4[l][i][c]).abs() < 1e-12);
                }
                let n2 = dot_arr(&b4[l][i], &b4[l][i]);
                assert!((n2 - 1.0).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn emergent_plane_alignment_preserves_inner_products_and_cut() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 6, 44).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        let vc = VertexColoring::compute(&g);
        let s3g = S3ColorGraph::from_graph(&g, &vc);
        let mut st = S3StateF64::new(n, &[7, 8]);
        st.step_sweeps(&s3g, 40, 14.0_f64.to_radians());

        let mut vecs = vec![[0.0; 4]; n];
        st.unpack_into(&mut [&mut vecs]);
        let before_dot = dot_arr(&vecs[0], &vecs[5]);

        let mut rep = RgcxReplica::new(vec![0u64; g.num_words()], 0, S3ReplicaF64(vecs));
        let mut rng = ChaCha8Rng::seed_from_u64(99);
        let mut scratch = S3AlignScratch::default();
        align_and_binarize_s3_emergent_plane(&g, &mut rep, 4, &mut rng, &mut scratch);

        let after_dot = dot_arr(&rep.state().0[0], &rep.state().0[5]);
        assert!((before_dot - after_dot).abs() < 1e-12);
        assert_eq!(rep.cut(), g.calculate_cut_bits(rep.bits()));
    }

    #[test]
    fn s3_linear_field_pulls_toward_pinned_e0_and_balances_exact_tie() {
        let g_pos = Graph::from_edges_and_fields(1, vec![], vec![1]).unwrap();
        let g_neg = Graph::from_edges_and_fields(1, vec![], vec![-1]).unwrap();
        let s3_pos = S3ColorGraph::from_graph(&g_pos, &VertexColoring::compute(&g_pos));
        let s3_neg = S3ColorGraph::from_graph(&g_neg, &VertexColoring::compute(&g_neg));

        let init = [[0.0_f64, 1.0, 0.0, 0.0]];
        let mut st_pos = S3StateF64::new(1, &[1, 2]);
        let mut st_neg = S3StateF64::new(1, &[1, 2]);
        st_pos.pack_from(&[&init, &init]);
        st_neg.pack_from(&[&init, &init]);

        st_pos.step_sweeps(&s3_pos, 10, 5.0_f64.to_radians());
        st_neg.step_sweeps(&s3_neg, 10, 5.0_f64.to_radians());

        let mut out_pos = vec![[0.0; 4]; 1];
        let mut out_neg = vec![[0.0; 4]; 1];
        st_pos.unpack_into(&mut [&mut out_pos]);
        st_neg.unpack_into(&mut [&mut out_neg]);
        assert!(out_pos[0][0] < -0.5);
        assert!(out_neg[0][0] > 0.5);

        let mut rep_pos = RgcxReplica::new(vec![0u64; 1], 0, S3ReplicaF64(out_pos.clone()));
        let mut rng = ChaCha8Rng::seed_from_u64(17);
        let mut scratch = S3AlignScratch::default();
        align_and_binarize_s3_emergent_plane(&g_pos, &mut rep_pos, 4, &mut rng, &mut scratch);
        assert_eq!(rep_pos.state().0, out_pos);
        assert_eq!(rep_pos.cut(), 1);
        assert_eq!(g_pos.ising_energy_from_objective(rep_pos.cut()), -1);
        assert_eq!(rep_pos.bits()[0] & 1, 0);

        let mut rep_neg = RgcxReplica::new(vec![0u64; 1], 0, S3ReplicaF64(out_neg.clone()));
        align_and_binarize_s3_emergent_plane(&g_neg, &mut rep_neg, 4, &mut rng, &mut scratch);
        assert_eq!(rep_neg.state().0, out_neg);
        assert_eq!(rep_neg.cut(), 1);
        assert_eq!(g_neg.ising_energy_from_objective(rep_neg.cut()), -1);
        assert_eq!(rep_neg.bits()[0] & 1, 1);

        let g_tie = Graph::from_edges_and_fields(2, vec![(0, 1, 1)], vec![-1, 0]).unwrap();
        let s3_tie = S3ColorGraph::from_graph(&g_tie, &VertexColoring::compute(&g_tie));
        let p0 = [0.6_f64, 0.8, 0.0, 0.0];
        let e0 = [1.0_f64, 0.0, 0.0, 0.0];
        let mut st_tie = S3StateF64::new(2, &[3, 4]);
        let init_tie = [p0, e0];
        st_tie.pack_from(&[&init_tie, &init_tie]);
        st_tie.step_sweeps(&s3_tie, 1, 10.0_f64.to_radians());
        let mut out_tie = vec![[0.0; 4]; 2];
        st_tie.unpack_into(&mut [&mut out_tie]);
        for (&a, &b) in out_tie[0].iter().zip(p0.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    fn s3_continuous_energy(graph: &Graph, q: &[[f64; 4]]) -> f64 {
        let mut e = 0.0_f64;
        for &(u, v, w) in graph.edges() {
            e += f64::from(w) * dot_arr(&q[u as usize], &q[v as usize]);
        }
        if graph.has_fields() {
            for (i, &h) in graph.fields().iter().enumerate() {
                if h != 0 {
                    e += f64::from(h) * q[i][0];
                }
            }
        }
        e
    }

    #[test]
    fn s3_f32_w8_stays_on_unit_sphere_and_matches_f64_descent_direction() {
        let (n_torus, edges_torus) = generate_torus_edges(TorusDim::D2, 6, 73).unwrap();
        let g_torus = Graph::from_edges(n_torus, edges_torus).unwrap();
        let vc_torus = VertexColoring::compute(&g_torus);
        let s3_torus = S3ColorGraph::from_graph(&g_torus, &vc_torus);

        let g_csr = Graph::from_edges_and_fields(
            8,
            vec![
                (0, 1, 3),
                (1, 2, -2),
                (2, 3, 4),
                (3, 4, -3),
                (4, 5, 2),
                (5, 6, -4),
                (6, 7, 1),
                (7, 0, -2),
                (0, 4, 2),
                (1, 5, -1),
            ],
            vec![2, -1, 0, 3, -2, 1, 0, -3],
        )
        .unwrap();
        let vc_csr = VertexColoring::compute(&g_csr);
        let s3_csr = S3ColorGraph::from_graph(&g_csr, &vc_csr);

        let seeds8 = [101u64, 102, 103, 104, 105, 106, 107, 108];
        let alpha_small = 2.0_f64.to_radians();

        for (graph, s3g) in [(&g_torus, &s3_torus), (&g_csr, &s3_csr)] {
            let n = graph.num_nodes();
            let mut f64_a = S3StateF64W4::new(n, &seeds8[0..4]);
            let mut f64_b = S3StateF64W4::new(n, &seeds8[4..8]);
            let mut init_vecs = vec![vec![[0.0_f64; 4]; n]; 8];
            {
                let (lo, hi) = init_vecs.split_at_mut(4);
                let mut r0: Vec<&mut [[f64; 4]]> = lo.iter_mut().map(|v| v.as_mut_slice()).collect();
                let mut r1: Vec<&mut [[f64; 4]]> = hi.iter_mut().map(|v| v.as_mut_slice()).collect();
                f64_a.unpack_into(&mut r0);
                f64_b.unpack_into(&mut r1);
            }

            f64_a.step_sweeps(s3g, 1, alpha_small);
            f64_b.step_sweeps(s3g, 1, alpha_small);
            let mut out_f64 = vec![vec![[0.0_f64; 4]; n]; 8];
            {
                let (lo, hi) = out_f64.split_at_mut(4);
                let mut r0: Vec<&mut [[f64; 4]]> = lo.iter_mut().map(|v| v.as_mut_slice()).collect();
                let mut r1: Vec<&mut [[f64; 4]]> = hi.iter_mut().map(|v| v.as_mut_slice()).collect();
                f64_a.unpack_into(&mut r0);
                f64_b.unpack_into(&mut r1);
            }

            for mode in [S3RetractionMode::Cayley, S3RetractionMode::Projective] {
                let mut st32 = S3StateF32W8::new(n, &seeds8);
                st32.step_sweeps_with_mode(s3g, 1, alpha_small, mode);
                let mut out_f32 = vec![vec![[0.0_f64; 4]; n]; 8];
                {
                    let mut refs: Vec<&mut [[f64; 4]]> =
                        out_f32.iter_mut().map(|v| v.as_mut_slice()).collect();
                    st32.unpack_into(&mut refs);
                }

                for l in 0..8 {
                    let e_init = s3_continuous_energy(graph, &init_vecs[l]);
                    let e_f64 = s3_continuous_energy(graph, &out_f64[l]);
                    let e_f32 = s3_continuous_energy(graph, &out_f32[l]);
                    assert!(
                        e_f32 < e_init && e_f64 < e_init,
                        "mode {:?} lane {} did not descend: init={} f64={} f32={}",
                        mode,
                        l,
                        e_init,
                        e_f64,
                        e_f32
                    );

                    let mut dot_dir = 0.0_f64;
                    let mut n64_sq = 0.0_f64;
                    let mut n32_sq = 0.0_f64;
                    for i in 0..n {
                        let norm = dot_arr(&out_f32[l][i], &out_f32[l][i]).sqrt();
                        assert!(
                            (norm - 1.0).abs() < 1e-5,
                            "unit sphere violation after 1 sweep: |norm-1|={}",
                            (norm - 1.0).abs()
                        );
                        for c in 0..4 {
                            let d64 = out_f64[l][i][c] - init_vecs[l][i][c];
                            let d32 = out_f32[l][i][c] - init_vecs[l][i][c];
                            dot_dir += d64 * d32;
                            n64_sq += d64 * d64;
                            n32_sq += d32 * d32;
                        }
                    }
                    let cos_sim = dot_dir / (n64_sq.sqrt() * n32_sq.sqrt());
                    assert!(
                        cos_sim > 0.999,
                        "mode {:?} lane {} descent direction mismatch: cos_sim={}",
                        mode,
                        l,
                        cos_sim
                    );
                }

                st32.step_sweeps_with_mode(s3g, 37, 10.0_f64.to_radians(), mode);
                let mut out_long = vec![vec![[0.0_f64; 4]; n]; 8];
                {
                    let mut refs: Vec<&mut [[f64; 4]]> =
                        out_long.iter_mut().map(|v| v.as_mut_slice()).collect();
                    st32.unpack_into(&mut refs);
                }
                for lane in &out_long {
                    for q in lane {
                        let norm = dot_arr(q, q).sqrt();
                        assert!(
                            (norm - 1.0).abs() < 1e-5,
                            "unit sphere violation after 38 sweeps: |norm-1|={}",
                            (norm - 1.0).abs()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn s3_f32_w4_and_w8_match_bitwise() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 6, 51).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        let vc = VertexColoring::compute(&g);
        let s3g = S3ColorGraph::from_graph(&g, &vc);
        let seeds = [11u64, 22, 33, 44, 55, 66, 77, 88];
        let alpha = 12.0_f64.to_radians();

        for mode in [S3RetractionMode::Cayley, S3RetractionMode::Projective] {
            let mut w4_a = S3StateF32W4::new(n, &seeds[0..4]);
            let mut w4_b = S3StateF32W4::new(n, &seeds[4..8]);
            let mut w8 = S3StateF32W8::new(n, &seeds);

            w4_a.step_sweeps_with_mode(&s3g, 23, alpha, mode);
            w4_b.step_sweeps_with_mode(&s3g, 23, alpha, mode);
            w8.step_sweeps_with_mode(&s3g, 23, alpha, mode);

            let mut out4 = vec![vec![[0.0_f64; 4]; n]; 8];
            let mut out8 = vec![vec![[0.0_f64; 4]; n]; 8];
            {
                let (lo, hi) = out4.split_at_mut(4);
                let mut r0: Vec<&mut [[f64; 4]]> = lo.iter_mut().map(|v| v.as_mut_slice()).collect();
                let mut r1: Vec<&mut [[f64; 4]]> = hi.iter_mut().map(|v| v.as_mut_slice()).collect();
                w4_a.unpack_into(&mut r0);
                w4_b.unpack_into(&mut r1);
            }
            {
                let mut refs: Vec<&mut [[f64; 4]]> =
                    out8.iter_mut().map(|v| v.as_mut_slice()).collect();
                w8.unpack_into(&mut refs);
            }
            assert_eq!(out4, out8);
        }
    }

    #[test]
    fn s3_f32_w8_solve_is_bit_deterministic_across_cores_1_vs_4() {
        let (n_t, e_t) = generate_torus_edges(TorusDim::D2, 8, 29).unwrap();
        let g_torus = Graph::from_edges(n_t, e_t).unwrap();
        let vc_torus = VertexColoring::compute(&g_torus);

        let mut e_w = Vec::new();
        for i in 0..16u32 {
            e_w.push((i, (i + 1) % 16, if i % 2 == 0 { 3 } else { -2 }));
            e_w.push((i, (i + 4) % 16, if i % 3 == 0 { -4 } else { 2 }));
        }
        let f_w: Vec<i32> = (0..16).map(|i| if i % 2 == 0 { 1 } else { -1 }).collect();
        let g_csr = Graph::from_edges_and_fields(16, e_w, f_w).unwrap();
        let vc_csr = VertexColoring::compute(&g_csr);

        for (graph, vc) in [(&g_torus, &vc_torus), (&g_csr, &vc_csr)] {
            for (replicas, mode) in [
                (16usize, S3RetractionMode::Cayley),
                (12usize, S3RetractionMode::Projective),
            ] {
                let cfg1 = S3FastConfig {
                    replicas,
                    sweeps: 64,
                    warmup_sweeps: 16,
                    interval: 16,
                    alpha_deg: 2.0,
                    retraction: mode,
                    no_rgcx: false,
                    pair_schedule: PairSchedule::Butterfly2,
                    s3_random_cuts: 4,
                    seed: 42,
                    cores: 1,
                };
                let mut cfg4 = cfg1.clone();
                cfg4.cores = 4;

                let r1 = solve_s3_f32_w8(graph, vc, &cfg1).expect("cores=1 solve");
                let r4 = solve_s3_f32_w8(graph, vc, &cfg4).expect("cores=4 solve");
                assert_eq!(r1.best_cut, r4.best_cut);
                assert_eq!(r1.best_ising_energy, r4.best_ising_energy);
                assert_eq!(r1.best_bits, r4.best_bits);
                assert_eq!(r1.cuts, r4.cuts);
                assert_eq!(r1.rgcx_calls, r4.rgcx_calls);
                assert_eq!(r1.best_cut, graph.calculate_cut_bits(&r1.best_bits));
            }
        }
    }

    #[test]
    fn s3_f64_batch_ro_and_fill_lane_match_full_unpack_w2_and_w4() {
        let (n, raw_edges) = generate_torus_edges(TorusDim::D2, 9, 53).unwrap();
        let g = Graph::from_edges(n, raw_edges.clone()).unwrap();
        let vc = VertexColoring::compute(&g);
        let s3g = S3ColorGraph::from_graph(&g, &vc);
        let fields: Vec<i32> = (0..n).map(|i| ((i % 5) as i32) - 2).collect();
        let gf = Graph::from_edges_and_fields(n, raw_edges, fields).unwrap();

        let seeds4 = [91u64, 92, 93, 94];
        let mut st4 = S3StateF64W4::new(n, &seeds4);
        let mut st4_ref = S3StateF64W4::new(n, &seeds4);
        st4.fill_lane(2, |i| {
            if i % 2 == 0 {
                [1.0, 0.0, 0.0, 0.0]
            } else {
                [-1.0, 0.0, 0.0, 0.0]
            }
        });
        let mut bufs4: Vec<Vec<[f64; 4]>> = (0..4).map(|_| vec![[0.0; 4]; n]).collect();
        {
            let mut dst: Vec<&mut [[f64; 4]]> =
                bufs4.iter_mut().map(|v| v.as_mut_slice()).collect();
            st4_ref.unpack_into(&mut dst);
        }
        for (i, slot) in bufs4[2].iter_mut().enumerate() {
            *slot = if i % 2 == 0 {
                [1.0, 0.0, 0.0, 0.0]
            } else {
                [-1.0, 0.0, 0.0, 0.0]
            };
        }
        let refs4: Vec<&[[f64; 4]]> = bufs4.iter().map(|v| v.as_slice()).collect();
        st4_ref.pack_from(&refs4);
        for i in 0..n {
            let mut a = [0.0; 4];
            let mut b = [0.0; 4];
            for c in 0..4 {
                st4.phases[i][c].store_array(&mut a);
                st4_ref.phases[i][c].store_array(&mut b);
                assert_eq!(a, b);
            }
        }

        st4.step_sweeps(&s3g, 8, 2.0_f64.to_radians());

        let mut shared_scratches: Vec<S3AlignScratch> =
            (0..4).map(|_| S3AlignScratch::default()).collect();
        for graph in [&g, &gf] {
            for &count in &[3usize, 4] {
                for &rc in &[0usize, 4, 8, 70] {
                    let mut ref_reps: Vec<RgcxReplica<S3ReplicaF64>> = (0..count)
                        .map(|_| {
                            RgcxReplica::new(
                                vec![0u64; graph.num_words()],
                                i64::MIN,
                                S3ReplicaF64(vec![[0.0; 4]; n]),
                            )
                        })
                        .collect();
                    {
                        let mut dst: Vec<&mut [[f64; 4]]> = ref_reps
                            .iter_mut()
                            .map(|r| r.state_mut().0.as_mut_slice())
                            .collect();
                        st4.unpack_into(&mut dst);
                    }
                    let mut sc_ref = S3AlignScratch::default();
                    let seeds = [501u64, 502, 503, 504];
                    for (rep, &sd) in ref_reps.iter_mut().zip(seeds[..count].iter()) {
                        let mut rng = ChaCha8Rng::seed_from_u64(sd);
                        align_and_binarize_s3_emergent_plane(graph, rep, rc, &mut rng, &mut sc_ref);
                    }

                    for &par in &[false, true] {
                        let mut ro_reps: Vec<RgcxReplica<()>> = (0..count)
                            .map(|_| {
                                RgcxReplica::new(vec![u64::MAX; graph.num_words()], i64::MIN, ())
                            })
                            .collect();
                        align_and_binarize_s3_f64_batch_ro(
                            graph,
                            &st4,
                            &mut ro_reps,
                            &seeds[..count],
                            rc,
                            &mut shared_scratches[..count],
                            par,
                        );
                        for (rr, rf) in ro_reps.iter().zip(ref_reps.iter()) {
                            assert_eq!(rr.cut(), rf.cut());
                            assert_eq!(rr.bits(), rf.bits());
                            assert_eq!(rr.cut(), graph.calculate_cut_bits(rr.bits()));
                        }
                    }
                }
            }
        }

        let seeds2 = [71u64, 72];
        let mut st2 = S3StateF64::new(n, &seeds2);
        st2.step_sweeps(&s3g, 8, 2.0_f64.to_radians());
        let mut shared_scratches2: Vec<S3AlignScratch> =
            (0..2).map(|_| S3AlignScratch::default()).collect();
        for &count in &[1usize, 2] {
            for &rc in &[0usize, 8] {
                let mut ref_reps2: Vec<RgcxReplica<S3ReplicaF64>> = (0..count)
                    .map(|_| {
                        RgcxReplica::new(
                            vec![0u64; g.num_words()],
                            i64::MIN,
                            S3ReplicaF64(vec![[0.0; 4]; n]),
                        )
                    })
                    .collect();
                {
                    let mut dst: Vec<&mut [[f64; 4]]> = ref_reps2
                        .iter_mut()
                        .map(|r| r.state_mut().0.as_mut_slice())
                        .collect();
                    st2.unpack_into(&mut dst);
                }
                let mut sc_ref2 = S3AlignScratch::default();
                let align_seeds2 = [801u64, 802];
                for (rep, &sd) in ref_reps2.iter_mut().zip(align_seeds2[..count].iter()) {
                    let mut rng = ChaCha8Rng::seed_from_u64(sd);
                    align_and_binarize_s3_emergent_plane(&g, rep, rc, &mut rng, &mut sc_ref2);
                }
                for &par in &[false, true] {
                    let mut ro_reps2: Vec<RgcxReplica<()>> = (0..count)
                        .map(|_| RgcxReplica::new(vec![u64::MAX; g.num_words()], i64::MIN, ()))
                        .collect();
                    align_and_binarize_s3_f64_batch_ro(
                        &g,
                        &st2,
                        &mut ro_reps2,
                        &align_seeds2[..count],
                        rc,
                        &mut shared_scratches2[..count],
                        par,
                    );
                    for (rr, rf) in ro_reps2.iter().zip(ref_reps2.iter()) {
                        assert_eq!(rr.cut(), rf.cut());
                        assert_eq!(rr.bits(), rf.bits());
                    }
                }
            }
        }

        let g_empty = Graph::from_edges_csr(0, vec![]).unwrap();
        let st4_empty = S3StateF64W4::new(0, &[1, 2, 3, 4]);
        let mut empty_reps: Vec<RgcxReplica<()>> = (0..3)
            .map(|_| RgcxReplica::new(vec![u64::MAX; 1], i64::MIN, ()))
            .collect();
        align_and_binarize_s3_f64_batch_ro(
            &g_empty,
            &st4_empty,
            &mut empty_reps,
            &[11, 12, 13],
            4,
            &mut shared_scratches[..3],
            false,
        );
        for rep in &empty_reps {
            assert_eq!(rep.cut(), 0);
            assert_eq!(rep.bits(), &[0u64]);
        }

        let n_small = 17usize;
        let e_small: Vec<(u32, u32, i32)> = (0..n_small)
            .map(|i| (i as u32, ((i + 1) % n_small) as u32, if i % 2 == 0 { 1 } else { -1 }))
            .collect();
        let g_small = Graph::from_edges_csr(n_small, e_small).unwrap();
        let st4_small = S3StateF64W4::new(n_small, &[21, 22, 23, 24]);
        let mut ref_sm: Vec<RgcxReplica<S3ReplicaF64>> = (0..4)
            .map(|_| {
                RgcxReplica::new(
                    vec![0u64; g_small.num_words()],
                    i64::MIN,
                    S3ReplicaF64(vec![[0.0; 4]; n_small]),
                )
            })
            .collect();
        {
            let mut dst: Vec<&mut [[f64; 4]]> = ref_sm
                .iter_mut()
                .map(|r| r.state_mut().0.as_mut_slice())
                .collect();
            st4_small.unpack_into(&mut dst);
        }
        let sd_sm = [31u64, 32, 33, 34];
        let mut sc_sm = S3AlignScratch::default();
        for (rep, &sd) in ref_sm.iter_mut().zip(sd_sm.iter()) {
            let mut rng = ChaCha8Rng::seed_from_u64(sd);
            align_and_binarize_s3_emergent_plane(&g_small, rep, 0, &mut rng, &mut sc_sm);
        }
        let mut ro_sm: Vec<RgcxReplica<()>> = (0..4)
            .map(|_| RgcxReplica::new(vec![u64::MAX; g_small.num_words()], i64::MIN, ()))
            .collect();
        align_and_binarize_s3_f64_batch_ro(
            &g_small,
            &st4_small,
            &mut ro_sm,
            &sd_sm,
            0,
            &mut shared_scratches,
            true,
        );
        for (rr, rf) in ro_sm.iter().zip(ref_sm.iter()) {
            assert_eq!(rr.cut(), rf.cut());
            assert_eq!(rr.bits(), rf.bits());
        }

        let (n_multi, e_multi) = generate_torus_edges(TorusDim::D2, 66, 23).unwrap();
        assert!(n_multi > 4096);
        let g_multi = Graph::from_edges(n_multi, e_multi).unwrap();
        let st4_multi = S3StateF64W4::new(n_multi, &[1, 2, 3, 4]);
        let mut ro_seq: Vec<RgcxReplica<()>> = (0..4)
            .map(|_| RgcxReplica::new(vec![u64::MAX; g_multi.num_words()], i64::MIN, ()))
            .collect();
        let mut ro_par: Vec<RgcxReplica<()>> = (0..4)
            .map(|_| RgcxReplica::new(vec![u64::MAX; g_multi.num_words()], i64::MIN, ()))
            .collect();
        let mut sc_s: Vec<S3AlignScratch> = (0..4).map(|_| S3AlignScratch::default()).collect();
        let mut sc_p: Vec<S3AlignScratch> = (0..4).map(|_| S3AlignScratch::default()).collect();
        let sd4 = [901u64, 902, 903, 904];
        align_and_binarize_s3_f64_batch_ro(
            &g_multi,
            &st4_multi,
            &mut ro_seq,
            &sd4,
            10,
            &mut sc_s,
            false,
        );
        align_and_binarize_s3_f64_batch_ro(
            &g_multi,
            &st4_multi,
            &mut ro_par,
            &sd4,
            10,
            &mut sc_p,
            true,
        );
        for (a, b) in ro_seq.iter().zip(ro_par.iter()) {
            assert_eq!(a.cut(), b.cut());
            assert_eq!(a.bits(), b.bits());
            assert_eq!(a.cut(), g_multi.calculate_cut_bits(a.bits()));
        }
    }

    #[test]
    fn adaptive_s3_f32_matches_w8_reference_end_to_end_r1_to_15() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 8, 44_901).unwrap();
        let graph = Graph::from_edges(n, edges).unwrap();
        let vc = VertexColoring::compute(&graph);
        let s3_graph = S3ColorGraph::from_graph_ref(&graph, &vc);
        let num_words = graph.num_words();

        for no_rgcx in [true, false] {
            for r in 1usize..=15usize {
                let cfg = S3FastConfig {
                    replicas: r,
                    sweeps: 32,
                    warmup_sweeps: 8,
                    interval: 8,
                    alpha_deg: 2.5,
                    retraction: S3RetractionMode::Projective,
                    no_rgcx,
                    pair_schedule: PairSchedule::Butterfly2,
                    s3_random_cuts: 4,
                    seed: 44_950,
                    cores: 1,
                };
                let adaptive =
                    solve_s3_f32_w8_with_ref_and_target(&graph, &vc, &s3_graph, &cfg, None, false)
                        .expect("adaptive s3 solve");

                let alpha_rad = cfg.alpha_deg.to_radians();
                let ref_specs: Vec<(usize, usize)> = if no_rgcx || r < 2 {
                    let nb_w8 = r.div_ceil(8);
                    (0..nb_w8)
                        .map(|b| (b * 8, (r - b * 8).min(8)))
                        .collect()
                } else {
                    decompose_s3_f32_batches(r)
                };
                let mut ref_batches: Vec<S3StateF32W8> = ref_specs
                    .iter()
                    .map(|&(start, width)| {
                        let mut s = [0u64; 8];
                        for (l, slot) in s.iter_mut().enumerate() {
                            let rep_idx = start + l.min(width - 1);
                            *slot = cfg.seed.wrapping_add(rep_idx as u64);
                        }
                        S3StateF32W8::new(n, &s)
                    })
                    .collect();

                let mut best_cut = i64::MIN;
                let mut best_bits = vec![0u64; num_words];
                let mut ref_stats = RgcxPassStats::default();
                let mut sweep = 0usize;
                let mut first = true;
                let mut pass_idx = 0usize;

                let ref_cuts: Vec<i64> = if no_rgcx || r < 2 {
                    let mut reps: Vec<RgcxReplica<()>> = (0..r)
                        .map(|_| RgcxReplica::new(vec![0u64; num_words], i64::MIN, ()))
                        .collect();
                    let mut scratches: Vec<S3AlignScratch> =
                        (0..r.min(8)).map(|_| S3AlignScratch::default()).collect();
                    while sweep < cfg.sweeps {
                        let step_len = if first {
                            first = false;
                            cfg.warmup_sweeps.max(cfg.interval).min(cfg.sweeps - sweep)
                        } else {
                            cfg.interval.min(cfg.sweeps - sweep)
                        };
                        sweep += step_len;
                        for b in &mut ref_batches {
                            b.step_sweeps_with_mode_and_graph(
                                &s3_graph,
                                &graph,
                                &vc,
                                step_len,
                                alpha_rad,
                                cfg.retraction,
                            );
                        }
                        for (b_idx, (batch, chunk)) in
                            ref_batches.iter().zip(reps.chunks_mut(8)).enumerate()
                        {
                            let count = chunk.len();
                            let mut seeds = [0u64; 8];
                            for (l, slot) in seeds.iter_mut().take(count).enumerate() {
                                *slot = derive_s3_fast_align_seed(cfg.seed, pass_idx, b_idx * 8 + l);
                            }
                            align_and_binarize_s3_f32_batch_ro(
                                &graph,
                                batch,
                                chunk,
                                &seeds[..count],
                                cfg.s3_random_cuts,
                                &mut scratches[..count],
                                false,
                            );
                        }
                        for rep in &reps {
                            if rep.cut() > best_cut {
                                best_cut = rep.cut();
                                best_bits.clear();
                                best_bits.extend_from_slice(rep.bits());
                            }
                        }
                        pass_idx += 1;
                    }
                    reps.iter().map(|rep| rep.cut()).collect()
                } else {
                    let mut reps: Vec<RgcxReplica<S3ReplicaF32>> = (0..r)
                        .map(|_| {
                            RgcxReplica::new(
                                vec![0u64; num_words],
                                i64::MIN,
                                S3ReplicaF32(vec![[0.0_f32; 4]; n]),
                            )
                        })
                        .collect();
                    let mut engine = RgcxEngine::<S3ReplicaF32>::new(&graph, r, false);
                    let mut scratch = S3AlignScratch::default();
                    while sweep < cfg.sweeps {
                        let step_len = if first {
                            first = false;
                            cfg.warmup_sweeps.max(cfg.interval).min(cfg.sweeps - sweep)
                        } else {
                            cfg.interval.min(cfg.sweeps - sweep)
                        };
                        sweep += step_len;
                        for b in &mut ref_batches {
                            b.step_sweeps_with_mode_and_graph(
                                &s3_graph,
                                &graph,
                                &vc,
                                step_len,
                                alpha_rad,
                                cfg.retraction,
                            );
                        }
                        for (batch, &(start, count)) in ref_batches.iter().zip(ref_specs.iter()) {
                            let chunk = &mut reps[start..start + count];
                            let mut dst: [&mut [[f32; 4]]; 8] = Default::default();
                            for (slot, rep) in dst.iter_mut().zip(chunk.iter_mut()) {
                                *slot = rep.state_mut().0.as_mut_slice();
                            }
                            batch.unpack_into_f32(&mut dst[..count]);
                        }
                        for (rep_idx, rep) in reps.iter_mut().enumerate() {
                            let mut rng = ChaCha8Rng::seed_from_u64(derive_s3_fast_align_seed(
                                cfg.seed, pass_idx, rep_idx,
                            ));
                            align_and_binarize_s3_emergent_plane_f32(
                                &graph,
                                rep,
                                cfg.s3_random_cuts,
                                &mut rng,
                                &mut scratch,
                            );
                        }
                        for rep in &reps {
                            if rep.cut() > best_cut {
                                best_cut = rep.cut();
                                best_bits.clear();
                                best_bits.extend_from_slice(rep.bits());
                            }
                        }
                        let (cur_pass, dirty) =
                            engine.run_pass_with_continuous(
                                &graph,
                                &mut reps,
                                false,
                                cfg.pair_schedule,
                                sweep < cfg.sweeps,
                            );
                        ref_stats.accumulate(cur_pass);
                        for rep in &reps {
                            if rep.cut() > best_cut {
                                best_cut = rep.cut();
                                best_bits.clear();
                                best_bits.extend_from_slice(rep.bits());
                            }
                        }
                        if sweep < cfg.sweeps && cur_pass.exchanged_clusters > 0 {
                            for (batch, &(lo, count)) in ref_batches.iter_mut().zip(ref_specs.iter())
                            {
                                let chunk = &reps[lo..lo + count];
                                if !dirty[lo..lo + count].iter().any(|e| e.needs_repack()) {
                                    continue;
                                }
                                let mut src: [&[[f32; 4]]; 8] = [&[]; 8];
                                for (slot, rep) in src.iter_mut().zip(chunk.iter()) {
                                    *slot = rep.state().0.as_slice();
                                }
                                batch.pack_from_f32(&src[..count]);
                            }
                        }
                        pass_idx += 1;
                    }
                    reps.iter().map(|rep| rep.cut()).collect()
                };

                assert_eq!(
                    adaptive.best_cut, best_cut,
                    "S3 W8 parity best_cut no_rgcx={} r={}",
                    no_rgcx, r
                );
                assert_eq!(adaptive.cuts, ref_cuts);
                assert_eq!(adaptive.best_bits, best_bits);
                assert_eq!(adaptive.pass_stats, ref_stats);
            }
        }
    }

    #[test]
    fn unit_deg4_ref_matches_owned_for_indexed_and_contiguous_colorings() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 16, 505).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        assert!(matches!(g.adj(), Adjacency::UnitDeg4(_)));
        let vc = VertexColoring::compute(&g);
        let (g_rcm, _map) = g.clone().into_reordered_color_contiguous_rcm_guarded(&vc);
        let vc_rcm_indexed = VertexColoring::compute(&g_rcm);
        let vc_rcm_ranges = vc.to_rcm_contiguous_ranges(g_rcm.graph_id());
        assert!(vc_rcm_ranges.is_stored_contiguous());

        let seeds2: [u64; 2] = [11, 22];
        let seeds8: [u64; 8] = std::array::from_fn(|k| 30 + k as u64);
        let alpha = 3.0_f64.to_radians();

        for (graph, vc_idx, vc_rng) in [(&g_rcm, &vc_rcm_indexed, &vc_rcm_ranges), (&g, &vc, &vc)] {
            let owned = S3ColorGraph::from_graph(graph, vc_idx);
            let borrowed = S3ColorGraph::from_graph_ref(graph, vc_rng);
            assert!(borrowed.is_borrowed());
            assert!(!borrowed.is_borrowed_csr());
            assert_eq!(borrowed.heap_bytes(), 0);
            assert!(owned.heap_bytes() > 0);
            assert_eq!(borrowed.num_colors(), owned.num_colors());

            let nn = graph.num_nodes();
            let mut a64 = S3StateF64::new(nn, &seeds2);
            let mut b64 = S3StateF64::new(nn, &seeds2);
            let mut c64 = S3StateF64::new(nn, &seeds2);
            a64.step_sweeps(&owned, 16, alpha);
            b64.step_sweeps_with_graph(&borrowed, graph, vc_idx, 16, alpha);
            c64.step_sweeps_with_graph(&borrowed, graph, vc_rng, 16, alpha);
            let mut pa = vec![vec![[0.0_f64; 4]; nn]; 2];
            let mut pb = vec![vec![[0.0_f64; 4]; nn]; 2];
            let mut pc = vec![vec![[0.0_f64; 4]; nn]; 2];
            {
                let mut sa: Vec<&mut [[f64; 4]]> = pa.iter_mut().map(|v| v.as_mut_slice()).collect();
                let mut sb: Vec<&mut [[f64; 4]]> = pb.iter_mut().map(|v| v.as_mut_slice()).collect();
                let mut sc: Vec<&mut [[f64; 4]]> = pc.iter_mut().map(|v| v.as_mut_slice()).collect();
                a64.unpack_into(&mut sa);
                b64.unpack_into(&mut sb);
                c64.unpack_into(&mut sc);
            }
            assert_eq!(pa, pb);
            assert_eq!(pa, pc);

            for mode in [S3RetractionMode::Cayley, S3RetractionMode::Projective] {
                let mut a32 = S3StateF32W8::new(nn, &seeds8);
                let mut b32 = S3StateF32W8::new(nn, &seeds8);
                let mut c32 = S3StateF32W8::new(nn, &seeds8);
                a32.step_sweeps_with_mode(&owned, 16, alpha, mode);
                b32.step_sweeps_with_mode_and_graph(&borrowed, graph, vc_idx, 16, alpha, mode);
                c32.step_sweeps_with_mode_and_graph(&borrowed, graph, vc_rng, 16, alpha, mode);
                let mut qa = vec![vec![[0.0_f32; 4]; nn]; 8];
                let mut qb = vec![vec![[0.0_f32; 4]; nn]; 8];
                let mut qc = vec![vec![[0.0_f32; 4]; nn]; 8];
                {
                    let mut sa: Vec<&mut [[f32; 4]]> =
                        qa.iter_mut().map(|v| v.as_mut_slice()).collect();
                    let mut sb: Vec<&mut [[f32; 4]]> =
                        qb.iter_mut().map(|v| v.as_mut_slice()).collect();
                    let mut sc: Vec<&mut [[f32; 4]]> =
                        qc.iter_mut().map(|v| v.as_mut_slice()).collect();
                    a32.unpack_into_f32(&mut sa);
                    b32.unpack_into_f32(&mut sb);
                    c32.unpack_into_f32(&mut sc);
                }
                assert_eq!(qa, qb);
                assert_eq!(qa, qc);
            }
        }
    }

    #[test]
    fn unit_deg4_ref_edge_cases_and_api_guards() {
        let g_empty = Graph::from_edges(0, Vec::new()).unwrap();
        let vc_empty = VertexColoring::from_contiguous_ranges(g_empty.graph_id(), 0, true, vec![]);
        let s3_empty = S3ColorGraph::from_graph_ref(&g_empty, &vc_empty);
        assert!(s3_empty.is_borrowed());
        assert_eq!(s3_empty.heap_bytes(), 0);
        let mut st64_e = S3StateF64::new(0, &[1, 2]);
        st64_e.step_sweeps_with_graph(&s3_empty, &g_empty, &vc_empty, 2, 0.1);

        let (n6, e6) = generate_torus_edges(TorusDim::D2, 6, 909).unwrap();
        let g6 = Graph::from_edges(n6, e6).unwrap();
        let (g6_rcm, _) = g6.reorder_color_contiguous_rcm();
        let vc6_idx = VertexColoring::compute(&g6_rcm);
        let vc6_empty_mid = VertexColoring::from_contiguous_ranges(
            g6_rcm.graph_id(),
            n6,
            true,
            vec![(0, 18), (18, 0), (18, 18)],
        );
        let owned = S3ColorGraph::from_graph(&g6_rcm, &vc6_idx);
        let borrowed = S3ColorGraph::from_graph_ref(&g6_rcm, &vc6_empty_mid);
        let mut a64 = S3StateF64::new(n6, &[3, 4]);
        let mut b64 = S3StateF64::new(n6, &[3, 4]);
        a64.step_sweeps(&owned, 6, 0.05);
        b64.step_sweeps_with_graph(&borrowed, &g6_rcm, &vc6_empty_mid, 6, 0.05);
        let mut pa = vec![vec![[0.0_f64; 4]; n6]; 2];
        let mut pb = vec![vec![[0.0_f64; 4]; n6]; 2];
        {
            let mut sa: Vec<&mut [[f64; 4]]> = pa.iter_mut().map(|v| v.as_mut_slice()).collect();
            let mut sb: Vec<&mut [[f64; 4]]> = pb.iter_mut().map(|v| v.as_mut_slice()).collect();
            a64.unpack_into(&mut sa);
            b64.unpack_into(&mut sb);
        }
        assert_eq!(pa, pb);

        let cfg = S3FastConfig::default();
        assert!(solve_s3_f32_w8_with_color_graph(&g6_rcm, &borrowed, &cfg).is_err());
    }

    #[test]
    #[should_panic(expected = "step_sweeps_with_graph")]
    fn unit_deg4_ref_step_sweeps_without_graph_panics() {
        let (n, e) = generate_torus_edges(TorusDim::D2, 6, 910).unwrap();
        let g = Graph::from_edges(n, e).unwrap();
        let vc = VertexColoring::compute(&g);
        let s3_ref = S3ColorGraph::from_graph_ref(&g, &vc);
        let mut st64 = S3StateF64::new(n, &[1, 2]);
        st64.step_sweeps(&s3_ref, 1, 0.1);
    }
}

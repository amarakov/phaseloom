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


#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod arch {
    use super::VecF32;
    use std::arch::aarch64::*;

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

#[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
mod arch {
    use super::VecF32;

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

pub use arch::{F32x1, F32x2, F32x4, F32x8};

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

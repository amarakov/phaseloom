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


#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod arch {
    use super::VecF64;
    use std::arch::aarch64::*;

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

}

#[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
mod arch {
    use super::VecF64;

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

}

pub use arch::{F64x2, F64x4};

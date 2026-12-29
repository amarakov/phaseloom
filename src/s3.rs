use crate::graph::{Adjacency, Graph, VertexColoring, INDEX_MASK_U32, SIGN_BIT_U32};
use crate::rgcx::{
    PairSchedule, RgcxEngine, RgcxPassStats, RgcxReplica, S3ReplicaF64, ScratchPool,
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

pub use arch::{F32x4, F32x8, F64x2, F64x4};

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
    Csr {
        colors: Vec<Vec<u32>>,
        offsets: Vec<u32>,
        nbr_idx: Vec<u32>,
        nbr_w: Vec<i32>,
        fields: Vec<i32>,
    },
}

#[derive(Debug, Clone)]
pub struct S3ColorGraph {
    num_nodes: usize,
    is_bipartite: bool,
    storage: S3ColorStorage,
}

impl S3ColorGraph {
    pub fn from_graph(graph: &Graph, coloring: &VertexColoring) -> Self {
        let n = graph.num_nodes();
        let storage = match graph.adj() {
            Adjacency::UnitDeg4(adj4) => {
                let mut colors = Vec::with_capacity(coloring.num_colors());
                for verts in coloring.colors() {
                    let mut idxs = Vec::with_capacity(verts.len());
                    let mut nbrs = Vec::with_capacity(verts.len());
                    for &u in verts {
                        let ui = u as usize;
                        assert!(ui < n);
                        let row = adj4[ui];
                        for entry in row {
                            assert!(((entry & INDEX_MASK_U32) as usize) < n);
                        }
                        idxs.push(u);
                        nbrs.push(row);
                    }
                    colors.push((idxs, nbrs));
                }
                S3ColorStorage::UnitDeg4 { colors }
            }
            Adjacency::Csr {
                offsets,
                nbr_idx,
                nbr_w,
            } => {
                assert_eq!(offsets.len(), n + 1);
                assert_eq!(nbr_idx.len(), nbr_w.len());
                for &v in nbr_idx {
                    assert!((v as usize) < n);
                }
                S3ColorStorage::Csr {
                    colors: coloring.colors().to_vec(),
                    offsets: offsets.clone(),
                    nbr_idx: nbr_idx.clone(),
                    nbr_w: nbr_w.clone(),
                    fields: graph.fields().to_vec(),
                }
            }
        };
        Self {
            num_nodes: n,
            is_bipartite: coloring.is_bipartite(),
            storage,
        }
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
    pub fn num_colors(&self) -> usize {
        match &self.storage {
            S3ColorStorage::UnitDeg4 { colors } => colors.len(),
            S3ColorStorage::Csr { colors, .. } => colors.len(),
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
        let mut init_lanes: Vec<Vec<[f64; 4]>> = Vec::with_capacity(V::LANES);
        for &seed in seeds {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let mut lane = Vec::with_capacity(num_nodes);
            for _ in 0..num_nodes {
                lane.push(random_unit_4d(&mut rng));
            }
            init_lanes.push(lane);
        }

        let mut phases = Vec::with_capacity(num_nodes);
        #[allow(clippy::needless_range_loop)]
        for i in 0..num_nodes {
            let mut node = [V::splat(0.0); 4];
            for (coord, slot) in node.iter_mut().enumerate() {
                let mut arr = V::LaneArray::default();
                let slice = arr.as_mut();
                for l in 0..V::LANES {
                    slice[l] = init_lanes[l][i][coord];
                }
                *slot = V::load_array(&arr);
            }
            phases.push(node);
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
        assert_eq!(self.phases.len(), graph.num_nodes);
        if num_sweeps == 0 || alpha_rad == 0.0 {
            return;
        }
        const NORMALIZE_PERIOD: usize = 10;
        let one = V::splat(1.0);
        let neg_one = V::splat(-1.0);
        let zero = V::splat(0.0);
        let eps_sq = V::splat(1e-24);
        let alpha_v = V::splat(alpha_rad);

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
                S3ColorStorage::Csr {
                    colors,
                    offsets,
                    nbr_idx,
                    nbr_w,
                    fields,
                } => {
                    let has_fields = !fields.is_empty();
                    let e0 = [one, zero, zero, zero];
                    for idxs in colors {
                        for &u in idxs {
                            let ui = u as usize;
                            let pi = self.phases[ui];
                            let mut vel = [zero; 4];
                            let lo = offsets[ui] as usize;
                            let hi = offsets[ui + 1] as usize;
                            for e in lo..hi {
                                let j = nbr_idx[e] as usize;
                                let w = nbr_w[e];
                                let pj = self.phases[j];
                                let coeff = if w == 1 {
                                    neg_one
                                } else if w == -1 {
                                    one
                                } else {
                                    V::splat(-(w as f64))
                                };
                                accumulate_unit_tangent(
                                    &mut vel, &pi, &pj, coeff, one, zero, eps_sq,
                                );
                            }
                            if has_fields {
                                let h = fields[ui];
                                if h != 0 {
                                    let f_coeff = V::splat(-(h as f64));
                                    accumulate_unit_tangent(
                                        &mut vel, &pi, &e0, f_coeff, one, zero, eps_sq,
                                    );
                                }
                            }
                            self.phases[ui] = exp_map_s3(pi, vel, alpha_v, one, eps_sq);
                        }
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

    pub fn unpack_into(&self, dst: &mut [&mut [[f64; 4]]]) {
        let count = dst.len().min(V::LANES);
        for slice in dst.iter().take(count) {
            assert_eq!(slice.len(), self.phases.len());
        }
        for (i, node) in self.phases.iter().enumerate() {
            for (coord, &val) in node.iter().enumerate() {
                let mut arr = V::LaneArray::default();
                val.store_array(&mut arr);
                let slice = arr.as_ref();
                for l in 0..count {
                    dst[l][i][coord] = slice[l];
                }
            }
        }
    }

    pub fn pack_from(&mut self, src: &[&[[f64; 4]]]) {
        let count = src.len().min(V::LANES);
        assert!(count > 0);
        for slice in src.iter().take(count) {
            assert_eq!(slice.len(), self.phases.len());
        }
        for (i, node) in self.phases.iter_mut().enumerate() {
            for (coord, slot) in node.iter_mut().enumerate() {
                let mut arr = V::LaneArray::default();
                let out = arr.as_mut();
                for l in 0..count {
                    out[l] = src[l][i][coord];
                }
                for slot_out in out.iter_mut().take(V::LANES).skip(count) {
                    *slot_out = src[0][i][coord];
                }
                *slot = V::load_array(&arr);
            }
        }
    }
}

#[derive(Default)]
pub struct S3AlignScratch {
    k_flip: Vec<u8>,
    tmp_bits: Vec<u64>,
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

pub fn householder_align_to_e0_f64(vecs: &mut [[f64; 4]], n: [f64; 4]) {
    let norm = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2] + n[3] * n[3]).sqrt();
    if !(norm >= 1e-15 && norm.is_finite()) {
        return;
    }
    let mut m = [n[0] / norm, n[1] / norm, n[2] / norm, n[3] / norm];
    if m[0].abs() > 1.0 - 1e-13 {
        if m[0] < 0.0 {
            for v in vecs.iter_mut() {
                v[0] = -v[0];
                v[1] = -v[1];
                v[2] = -v[2];
                v[3] = -v[3];
            }
        }
        return;
    }
    if m[0] > 0.0 {
        m = [-m[0], -m[1], -m[2], -m[3]];
    }
    let w = [m[0] - 1.0, m[1], m[2], m[3]];
    let inv_half_w2 = 2.0 / (w[0] * w[0] + w[1] * w[1] + w[2] * w[2] + w[3] * w[3]);
    for v in vecs.iter_mut() {
        let dot = w[0] * v[0] + w[1] * v[1] + w[2] * v[2] + w[3] * v[3];
        let scale = dot * inv_half_w2;
        v[0] -= scale * w[0];
        v[1] -= scale * w[1];
        v[2] -= scale * w[2];
        v[3] -= scale * w[3];
    }
}

fn best_cut_in_plane_f64(
    graph: &Graph,
    vecs: &[[f64; 4]],
    v1: [f64; 4],
    v2: [f64; 4],
    scratch: &mut S3AlignScratch,
) -> (i64, [f64; 4]) {
    const K: usize = 64;
    const RAD_TO_U16_F64: f64 = 65536.0 / (2.0 * std::f64::consts::PI);
    let n = graph.num_nodes();
    if scratch.k_flip.len() < n {
        scratch.k_flip.resize(n, 0);
    }
    if scratch.tmp_bits.len() < graph.num_words() {
        scratch.tmp_bits.resize(graph.num_words(), 0);
    }
    scratch.tmp_bits.fill(0);

    for (i, p) in vecs.iter().enumerate() {
        let x = p[0] * v1[0] + p[1] * v1[1] + p[2] * v1[2] + p[3] * v1[3];
        let y = p[0] * v2[0] + p[1] * v2[1] + p[2] * v2[2] + p[3] * v2[3];
        if x == 0.0 && y == 0.0 {
            scratch.tmp_bits[i >> 6] |= 1u64 << (i & 63);
            scratch.k_flip[i] = K as u8;
            continue;
        }
        let ang = y.atan2(x);
        let ang_pos = if ang < 0.0 {
            ang + 2.0 * std::f64::consts::PI
        } else {
            ang
        };
        let p_u16 = (ang_pos * RAD_TO_U16_F64) as u32 as u16;
        if p_u16 < U16_HALF_TURN {
            scratch.tmp_bits[i >> 6] |= 1u64 << (i & 63);
        }
        let q = p_u16 & 0x7FFF;
        scratch.k_flip[i] = ((q >> 9) + 1) as u8;
    }

    let mut diff = [0i64; K + 1];
    for &(u, v, w) in graph.edges() {
        let ui = u as usize;
        let vi = v as usize;
        let w64 = i64::from(w);
        let su = (scratch.tmp_bits[ui >> 6] >> (ui & 63)) & 1;
        let sv = (scratch.tmp_bits[vi >> 6] >> (vi & 63)) & 1;
        let ku = scratch.k_flip[ui] as usize;
        let kv = scratch.k_flip[vi] as usize;
        let (ka, kb) = if ku <= kv { (ku, kv) } else { (kv, ku) };
        if su != sv {
            diff[0] += w64;
            if ka < kb {
                diff[ka] -= w64;
                diff[kb] += w64;
            }
        } else if ka < kb {
            diff[ka] += w64;
            diff[kb] -= w64;
        }
    }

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
    let normal = [
        -st * v1[0] + ct * v2[0],
        -st * v1[1] + ct * v2[1],
        -st * v1[2] + ct * v2[2],
        -st * v1[3] + ct * v2[3],
    ];
    (best, normal)
}

pub fn align_and_binarize_s3_emergent_plane(
    graph: &Graph,
    rep: &mut RgcxReplica<S3ReplicaF64>,
    num_random_cuts: usize,
    rng: &mut ChaCha8Rng,
    scratch: &mut S3AlignScratch,
) {
    let vecs = &mut rep.cont.0;
    assert_eq!(vecs.len(), graph.num_nodes());
    if scratch.tmp_bits.len() < graph.num_words() {
        scratch.tmp_bits.resize(graph.num_words(), 0);
    }

    rep.bits.fill(0);
    for (i, v) in vecs.iter().enumerate() {
        if v[0] >= 0.0 {
            rep.bits[i >> 6] |= 1u64 << (i & 63);
        }
    }
    if graph.has_fields() {
        rep.cut = graph.calculate_cut_bits(&rep.bits);
        rep.cont_flipped = false;
        return;
    }
    let mut best_cut = graph.calculate_cut_bits(&rep.bits);
    let mut best_normal = [1.0_f64, 0.0, 0.0, 0.0];
    let mut need_householder = false;

    let mut cov = [[0.0_f64; 4]; 4];
    for v in vecs.iter() {
        for r in 0..4 {
            for c in r..4 {
                cov[r][c] += v[r] * v[c];
            }
        }
    }
    for r in 0..4 {
        for c in 0..r {
            cov[r][c] = cov[c][r];
        }
    }
    let (_evals, evecs) = jacobi_eigen_4x4(cov);
    let (_est, plane_normal) = best_cut_in_plane_f64(graph, vecs, evecs[0], evecs[1], scratch);
    let pnorm = (plane_normal[0] * plane_normal[0]
        + plane_normal[1] * plane_normal[1]
        + plane_normal[2] * plane_normal[2]
        + plane_normal[3] * plane_normal[3])
    .sqrt();
    if pnorm >= 1e-15 && pnorm.is_finite() {
        let m = [
            plane_normal[0] / pnorm,
            plane_normal[1] / pnorm,
            plane_normal[2] / pnorm,
            plane_normal[3] / pnorm,
        ];
        let eval_n = if m[0] > 0.0 && m[0] <= 1.0 - 1e-13 {
            [-m[0], -m[1], -m[2], -m[3]]
        } else {
            m
        };
        scratch.tmp_bits.fill(0);
        for (i, v) in vecs.iter().enumerate() {
            let dot =
                v[0] * eval_n[0] + v[1] * eval_n[1] + v[2] * eval_n[2] + v[3] * eval_n[3];
            if dot >= 0.0 {
                scratch.tmp_bits[i >> 6] |= 1u64 << (i & 63);
            }
        }
        let exact_plane_cut = graph.calculate_cut_bits(&scratch.tmp_bits);
        if exact_plane_cut > best_cut {
            best_cut = exact_plane_cut;
            best_normal = eval_n;
            need_householder = true;
        }
    }

    for _ in 0..num_random_cuts {
        let n_rand = random_unit_4d(rng);
        scratch.tmp_bits.fill(0);
        for (i, v) in vecs.iter().enumerate() {
            let dot =
                v[0] * n_rand[0] + v[1] * n_rand[1] + v[2] * n_rand[2] + v[3] * n_rand[3];
            if dot >= 0.0 {
                scratch.tmp_bits[i >> 6] |= 1u64 << (i & 63);
            }
        }
        let c = graph.calculate_cut_bits(&scratch.tmp_bits);
        if c > best_cut {
            best_cut = c;
            best_normal = n_rand;
            need_householder = true;
        }
    }

    if need_householder {
        householder_align_to_e0_f64(vecs, best_normal);
        rep.bits.fill(0);
        for (i, v) in vecs.iter().enumerate() {
            if v[0] >= 0.0 {
                rep.bits[i >> 6] |= 1u64 << (i & 63);
            }
        }
        rep.cut = graph.calculate_cut_bits(&rep.bits);
    } else {
        rep.cut = best_cut;
    }
    rep.cont_flipped = false;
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

pub type S3StateF32W4 = S3StateF32<F32x4>;
pub type S3StateF32W8 = S3StateF32<F32x8>;

impl<V: VecF32> S3StateF32<V> {
    pub fn new(num_nodes: usize, seeds: &[u64]) -> Self {
        assert_eq!(seeds.len(), V::LANES);
        let mut init_lanes: Vec<Vec<[f32; 4]>> = Vec::with_capacity(V::LANES);
        for &seed in seeds {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let mut lane = Vec::with_capacity(num_nodes);
            for _ in 0..num_nodes {
                let v = random_unit_4d(&mut rng);
                let x0 = v[0] as f32;
                let x1 = v[1] as f32;
                let x2 = v[2] as f32;
                let x3 = v[3] as f32;
                let inv = 1.0_f32 / (x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3).sqrt();
                lane.push([x0 * inv, x1 * inv, x2 * inv, x3 * inv]);
            }
            init_lanes.push(lane);
        }

        let mut phases = Vec::with_capacity(num_nodes);
        #[allow(clippy::needless_range_loop)]
        for i in 0..num_nodes {
            let mut node = [V::splat(0.0); 4];
            for (coord, slot) in node.iter_mut().enumerate() {
                let mut arr = V::LaneArray::default();
                let slice = arr.as_mut();
                for l in 0..V::LANES {
                    slice[l] = init_lanes[l][i][coord];
                }
                *slot = V::load_array(&arr);
            }
            phases.push(node);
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
            S3RetractionMode::Cayley => self.step_sweeps_inner::<false>(graph, num_sweeps, alpha_rad),
            S3RetractionMode::Projective => {
                self.step_sweeps_inner::<true>(graph, num_sweeps, alpha_rad)
            }
        }
    }

    fn step_sweeps_inner<const PROJECTIVE: bool>(
        &mut self,
        graph: &S3ColorGraph,
        num_sweeps: usize,
        alpha_rad: f64,
    ) {
        assert_eq!(self.phases.len(), graph.num_nodes);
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
                S3ColorStorage::Csr {
                    colors,
                    offsets,
                    nbr_idx,
                    nbr_w,
                    fields,
                } => {
                    let has_fields = !fields.is_empty();
                    let e0 = [one, zero, zero, zero];
                    for idxs in colors {
                        for &u in idxs {
                            let ui = u as usize;
                            let pi = self.phases[ui];
                            let mut vel = [zero; 4];
                            let lo = offsets[ui] as usize;
                            let hi = offsets[ui + 1] as usize;
                            for e in lo..hi {
                                let j = nbr_idx[e] as usize;
                                let w = nbr_w[e];
                                let pj = self.phases[j];
                                let coeff = if w == 1 {
                                    neg_one
                                } else if w == -1 {
                                    one
                                } else {
                                    V::splat(-(w as f32))
                                };
                                accumulate_unit_tangent_f32(
                                    &mut vel, &pi, &pj, coeff, one, zero, eps_sq,
                                );
                            }
                            if has_fields {
                                let h = fields[ui];
                                if h != 0 {
                                    let f_coeff = V::splat(-(h as f32));
                                    accumulate_unit_tangent_f32(
                                        &mut vel, &pi, &e0, f_coeff, one, zero, eps_sq,
                                    );
                                }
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

            let is_last = step_pos + 1 == num_sweeps;
            if self.sweep_idx % NORMALIZE_PERIOD == 0 || is_last {
                normalize_all_f32(&mut self.phases);
            }
            self.sweep_idx += 1;
        }
    }

    pub fn unpack_into(&self, dst: &mut [&mut [[f64; 4]]]) {
        let count = dst.len().min(V::LANES);
        for slice in dst.iter().take(count) {
            assert_eq!(slice.len(), self.phases.len());
        }
        for (i, node) in self.phases.iter().enumerate() {
            for (coord, &val) in node.iter().enumerate() {
                let mut arr = V::LaneArray::default();
                val.store_array(&mut arr);
                let slice = arr.as_ref();
                for l in 0..count {
                    dst[l][i][coord] = f64::from(slice[l]);
                }
            }
        }
    }

    pub fn pack_from(&mut self, src: &[&[[f64; 4]]]) {
        let count = src.len().min(V::LANES);
        assert!(count > 0);
        for slice in src.iter().take(count) {
            assert_eq!(slice.len(), self.phases.len());
        }
        for (i, node) in self.phases.iter_mut().enumerate() {
            for (coord, slot) in node.iter_mut().enumerate() {
                let mut arr = V::LaneArray::default();
                let out = arr.as_mut();
                for l in 0..count {
                    out[l] = src[l][i][coord] as f32;
                }
                for slot_out in out.iter_mut().take(V::LANES).skip(count) {
                    *slot_out = src[0][i][coord] as f32;
                }
                *slot = V::load_array(&arr);
            }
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

fn derive_s3_fast_align_seed(run_seed: u64, pass_idx: usize, rep_idx: usize) -> u64 {
    run_seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((pass_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .wrapping_add((rep_idx as u64).wrapping_mul(0x94D0_49BB_1331_11EB))
        ^ 0x517C_C1B7_2722_0A95
}

pub fn solve_s3_f32_w8(
    graph: &Graph,
    coloring: &VertexColoring,
    cfg: &S3FastConfig,
) -> Result<S3FastResult, String> {
    if cfg.replicas == 0 {
        return Err("replicas must be >= 1".to_string());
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
    let s3_graph = S3ColorGraph::from_graph(graph, coloring);
    let n = graph.num_nodes();
    let r = cfg.replicas;
    let alpha_rad = cfg.alpha_deg.to_radians();
    let effective_cores = cfg.cores.max(1).min(r.max(1));
    let parallel = effective_cores > 1 && r > 1;

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(effective_cores)
        .build()
        .map_err(|e| format!("failed to build rayon thread pool: {}", e))?;

    let t_wall = Instant::now();
    let (best_cut, best_bits, cuts, sweeps_executed, rgcx_calls, pass_stats, dynamics_s, align_s, rgcx_s) =
        pool.install(|| {
            let num_batches = r.div_ceil(8);
            let mut batches: Vec<S3StateF32W8> = (0..num_batches)
                .map(|b| {
                    let mut s = [0u64; 8];
                    for (l, slot) in s.iter_mut().enumerate() {
                        let rep_idx = (b * 8 + l).min(r - 1);
                        *slot = cfg.seed.wrapping_add(rep_idx as u64);
                    }
                    S3StateF32W8::new(n, &s)
                })
                .collect();

            let mut replicas: Vec<RgcxReplica<S3ReplicaF64>> = (0..r)
                .map(|_| {
                    RgcxReplica::new(
                        vec![0u64; graph.num_words()],
                        i64::MIN,
                        S3ReplicaF64(vec![[0.0; 4]; n]),
                    )
                })
                .collect();

            let mut engine = RgcxEngine::new(graph, r, parallel);
            let align_cap = if parallel {
                effective_cores.min(r).max(1)
            } else {
                1
            };
            let align_pool =
                ScratchPool::new((0..align_cap).map(|_| S3AlignScratch::default()).collect());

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
                        b.step_sweeps_with_mode(&s3_graph, step_len, alpha_rad, cfg.retraction);
                    });
                } else {
                    for b in batches.iter_mut() {
                        b.step_sweeps_with_mode(&s3_graph, step_len, alpha_rad, cfg.retraction);
                    }
                }
                dynamics_s += t0.elapsed().as_secs_f64();

                let t1 = Instant::now();
                for (batch, rep_chunk) in batches.iter().zip(replicas.chunks_mut(8)) {
                    let mut dst: Vec<&mut [[f64; 4]]> = rep_chunk
                        .iter_mut()
                        .map(|rep| rep.cont.0.as_mut_slice())
                        .collect();
                    batch.unpack_into(&mut dst);
                }

                let s3_rc = cfg.s3_random_cuts;
                if parallel && r > 1 {
                    replicas.par_iter_mut().enumerate().for_each_init(
                        || align_pool.checkout(S3AlignScratch::default),
                        |scratch, (rep_idx, rep)| {
                            let mut rng = ChaCha8Rng::seed_from_u64(derive_s3_fast_align_seed(
                                cfg.seed, pass_idx, rep_idx,
                            ));
                            align_and_binarize_s3_emergent_plane(
                                graph, rep, s3_rc, &mut rng, scratch,
                            );
                        },
                    );
                } else {
                    let mut scratch = align_pool.checkout(S3AlignScratch::default);
                    for (rep_idx, rep) in replicas.iter_mut().enumerate() {
                        let mut rng = ChaCha8Rng::seed_from_u64(derive_s3_fast_align_seed(
                            cfg.seed, pass_idx, rep_idx,
                        ));
                        align_and_binarize_s3_emergent_plane(
                            graph,
                            rep,
                            s3_rc,
                            &mut rng,
                            &mut scratch,
                        );
                    }
                }
                align_s += t1.elapsed().as_secs_f64();

                for rep in &replicas {
                    if rep.cut > best_cut_overall {
                        best_cut_overall = rep.cut;
                        best_bits_overall.clone_from(&rep.bits);
                    }
                }

                if !cfg.no_rgcx && r >= 2 {
                    let t2 = Instant::now();
                    let (cur_pass, _) =
                        engine.run_pass(graph, &mut replicas, parallel, cfg.pair_schedule);
                    rgcx_calls += 1;
                    pass_stats.accumulate(cur_pass);
                    rgcx_s += t2.elapsed().as_secs_f64();

                    for rep in &replicas {
                        if rep.cut > best_cut_overall {
                            best_cut_overall = rep.cut;
                            best_bits_overall.clone_from(&rep.bits);
                        }
                    }

                    if sweep < cfg.sweeps {
                        let t3 = Instant::now();
                        for (batch, rep_chunk) in batches.iter_mut().zip(replicas.chunks(8)) {
                            let src: Vec<&[[f64; 4]]> =
                                rep_chunk.iter().map(|rep| rep.cont.0.as_slice()).collect();
                            batch.pack_from(&src);
                        }
                        align_s += t3.elapsed().as_secs_f64();
                    }
                }
                pass_idx += 1;
            }

            let cuts: Vec<i64> = replicas.iter().map(|rep| rep.cut).collect();
            (
                best_cut_overall,
                best_bits_overall,
                cuts,
                sweep,
                rgcx_calls,
                pass_stats,
                dynamics_s,
                align_s,
                rgcx_s,
            )
        });

    let wall_s = t_wall.elapsed().as_secs_f64();
    let best_ising_energy = graph.ising_energy_from_objective(best_cut);
    Ok(S3FastResult {
        best_cut,
        best_ising_energy,
        cuts,
        sweeps_executed,
        rgcx_calls,
        pass_stats,
        dynamics_s,
        align_s,
        rgcx_s,
        wall_s,
        retraction: cfg.retraction,
        replicas: r,
        cores: effective_cores,
        best_bits,
    })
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

        let after_dot = dot_arr(&rep.cont.0[0], &rep.cont.0[5]);
        assert!((before_dot - after_dot).abs() < 1e-12);
        assert_eq!(rep.cut, g.calculate_cut_bits(&rep.bits));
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
        assert_eq!(rep_pos.cont.0, out_pos);
        assert_eq!(rep_pos.cut, 1);
        assert_eq!(g_pos.ising_energy_from_objective(rep_pos.cut), -1);
        assert_eq!(rep_pos.bits[0] & 1, 0);

        let mut rep_neg = RgcxReplica::new(vec![0u64; 1], 0, S3ReplicaF64(out_neg.clone()));
        align_and_binarize_s3_emergent_plane(&g_neg, &mut rep_neg, 4, &mut rng, &mut scratch);
        assert_eq!(rep_neg.cont.0, out_neg);
        assert_eq!(rep_neg.cut, 1);
        assert_eq!(g_neg.ising_energy_from_objective(rep_neg.cut), -1);
        assert_eq!(rep_neg.bits[0] & 1, 1);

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
}

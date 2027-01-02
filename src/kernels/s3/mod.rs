mod align;
mod batch_ro;
mod fast_solver;
mod layout;
mod state_f32;
mod state_f64;

#[doc(hidden)]
pub use crate::kernels::simd::{F32x1, F32x2, F32x4, F32x8, F64x2, F64x4};
#[doc(hidden)]
pub use crate::kernels::simd::{VecF32, VecF64};
pub use align::{
    align_and_binarize_s3_emergent_plane, align_and_binarize_s3_emergent_plane_f32,
    householder_align_to_e0_f32, householder_align_to_e0_f64, S3AlignScratch,
};
pub(crate) use batch_ro::align_and_binarize_s3_f64_batch_ro;
pub(crate) use fast_solver::{
    decompose_s3_f32_batches, derive_s3_fast_align_seed, s3_f32_max_batch_width, S3F32Batch,
};
pub use fast_solver::{
    solve_s3_f32_w8, solve_s3_f32_w8_in_current_pool_with_ref_and_target,
    solve_s3_f32_w8_with_color_graph, solve_s3_f32_w8_with_ref_and_target, S3FastConfig,
    S3FastResult,
};
pub(crate) use layout::random_unit_4d;
pub use layout::{S3ColorGraph, S3RetractionMode};
pub use state_f32::{S3StateF32, S3StateF32W1, S3StateF32W2, S3StateF32W4, S3StateF32W8};
pub use state_f64::{S3State, S3StateF64, S3StateF64W4};

#[cfg(test)]
mod tests;

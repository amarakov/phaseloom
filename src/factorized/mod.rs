mod batches;
mod candidate;
mod exchange;
mod explicit;
mod fields;
mod model;
mod plf;
mod quench;
mod replica;
mod resources;
#[doc(hidden)]
mod simd;
mod solve;

pub const PLF_MAGIC: &[u8; 8] = b"PLFACT01";
pub(crate) const REFRESH_PERIOD: usize = 16;
pub(crate) const F32_REFRESH_PERIOD: usize = 8;
pub(crate) const MAX_PLF_ELEMS: u64 = 1_000_000_000;
pub const FACTORIZED_RAM_BUDGET_BYTES: usize = 4 * 1024 * 1024 * 1024;
pub const FACTORIZED_RESIDUAL_BLOCK_ROWS: usize = 65_536;
pub(crate) const F64_SCRATCH_RAM_BUDGET_BYTES: usize = 512 * 1024 * 1024;
pub(crate) const MAX_RESIDUAL_CURSOR_BYTES: usize = F64_SCRATCH_RAM_BUDGET_BYTES / 2;
pub(crate) const MAX_LINEAR_CURSOR_BLOCKS: usize = 32;
pub(crate) const SCRATCH_MUTEX_RELEASE_THRESHOLD: usize = 16_384;

#[doc(hidden)]
pub use simd::{F32x1, F32x2, F32x4, F32x8, FactorizedVecF32};
pub use batches::{
    FactorizedBatchS1, FactorizedBatchS1F32, FactorizedBatchS1F32W1, FactorizedBatchS1F32W2,
    FactorizedBatchS1F32W4, FactorizedBatchS3, FactorizedBatchS3F32, FactorizedBatchS3F32W1,
    FactorizedBatchS3F32W2, FactorizedBatchS3F32W4,
};
pub use candidate::{BinaryCandidate, FactorizedEnergy, FactorizedEnergyBreakdown};
pub use exchange::{butterfly2_recombine_binary_pair, ButterflyWorkspace, FactorizedRgcxStats};
pub use explicit::ExplicitIsingQubo;
pub use model::FactorizedIsing;
pub use resources::{
    check_factorized_ram_budget, estimate_factorized_working_set_bytes,
    estimate_factorized_working_set_bytes_with_rgcx_slots,
    factorized_residual_scratch_slot_bytes, FactorizedKernel, FactorizedPrecision,
};
pub use solve::{
    format_binary_spins, solve_factorized, solve_factorized_with_ram_budget,
    FactorizedSolveConfig, FactorizedSolveResult,
};

#[cfg(test)]
mod tests;

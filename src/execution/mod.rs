mod batch;
mod prepared;
mod resources;
#[cfg(not(feature = "torus-cert"))]
mod torus_stub;
mod trial;
mod types;

pub use batch::{build_checkpoint_curve, run_solve_batch, run_solve_batch_with_ram_policy};
pub use prepared::PreparedSolver;
#[cfg(not(feature = "torus-cert"))]
pub use torus_stub::TorusMatchingRepair;
pub use resources::{
    check_batch_ram_budget, check_trial_ram_budget, estimate_batch_retained_output_bytes,
    estimate_s3_f32_working_set_bytes, ResourcePlan, TRIAL_RAM_BUDGET_BYTES,
};
pub use trial::{bits_to_spin_string, run_single_trial};
pub use types::{
    BatchRunOptions, CertificationOutcome, CertificationSummary, CheckpointSummary, FirstHit,
    HitSource, HitStatistics, SolveBatchReport, TimingSplit, TrialCheckpoint, TrialResult,
    TrialSummary,
};

#[cfg(test)]
mod tests;

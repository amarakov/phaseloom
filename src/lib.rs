pub mod exchange;
pub mod execution;
pub mod factorized;
pub mod graph;
pub mod kernels;
pub mod optimization;
#[cfg(feature = "torus-cert")]
pub mod torus;

pub use exchange as rgcx;
pub use execution as solver;
pub use kernels::{metropolis as msc, s1, s3};
pub use optimization::profile;
#[cfg(feature = "torus-cert")]
pub use torus::{bit_torus, kw_window, torus_cert};

pub use execution::{
    BatchRunOptions, PreparedSolver, ResourcePlan, SolveBatchReport, TrialResult,
};
pub use factorized::{
    format_binary_spins, solve_factorized, BinaryCandidate, FactorizedEnergy,
    FactorizedEnergyBreakdown, FactorizedIsing, FactorizedKernel, FactorizedPrecision,
    FactorizedSolveConfig, FactorizedSolveResult,
};
pub use graph::{
    CutValue, Graph, GraphObjective, IsingEnergy, ObjectiveConvention, TorusDim, VertexColoring,
};
pub use optimization::{
    GraphProfile, KernelKind, ParallelMode, S3Dynamics, SolveConfig,
};

pub use factorized::{
    butterfly2_recombine_binary_pair, ButterflyWorkspace, ExplicitIsingQubo,
    FactorizedBatchS1F32, FactorizedBatchS3F32, FactorizedRgcxStats,
};
pub use kernels::s3::{
    solve_s3_f32_w8, S3FastConfig, S3FastResult, S3RetractionMode, S3StateF32W1, S3StateF32W2,
    S3StateF32W4, S3StateF32W8,
};

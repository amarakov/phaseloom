mod engine;
mod schedule;
mod workspace;

pub use engine::{
    best_cut_and_idx, pair_exchange, pair_exchange_with_continuous, ContinuousReplica,
    PairExchangeStats, ReplicaEffect, RgcxEngine, RgcxPassStats, RgcxReplica, S1Replica,
    S3ReplicaF32, S3ReplicaF64,
};
pub(crate) use schedule::fill_all_pairs_round;
pub use schedule::{build_butterfly_rounds, PairSchedule};
pub use workspace::{estimate_rgcx_workspace_bytes, RgcxWorkspace};
pub(crate) use workspace::ScratchPool;

#[cfg(test)]
mod tests;

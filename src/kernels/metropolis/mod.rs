mod packed64;
mod scalar;
mod schedule;

pub use packed64::{MscBatchState, MscBipartiteGraph};
pub use scalar::GeneralMetropolisGraph;
pub(crate) use schedule::MSC_PAR_CHUNKS;
pub use schedule::{FastXoshiro256Pp, MscAcceptParams};

#[cfg(test)]
mod tests;

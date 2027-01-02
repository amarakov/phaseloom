use crate::graph::{CutValue, Graph, GraphObjective, IsingEnergy, ObjectiveConvention};
use crate::optimization::profile::{GraphProfile, ParallelMode, S3Dynamics, SolveConfig};
use crate::exchange::RgcxPassStats;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HitSource {
    Dynamics,
    Rgcx,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FirstHit {
    pub sweep: usize,
    pub wall_s: f64,
    pub source: HitSource,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TrialCheckpoint {
    pub sweep: usize,
    pub elapsed_s: f64,
    pub best_cut_post_dynamics: i64,
    pub best_cut_post_rgcx: i64,
    pub mean_clusters_per_pair: f64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct TimingSplit {
    pub total_s: f64,
    pub dynamics_s: f64,
    pub align_s: f64,
    pub rgcx_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrialResult {
    pub trial_idx: usize,
    pub seed: u64,
    pub best_cut: i64,
    pub best_edge_cut: CutValue,
    pub best_bits: Vec<u64>,
    pub state_fingerprint: String,
    pub first_hit: Option<FirstHit>,
    pub sweeps_executed: usize,
    pub rgcx_calls: usize,
    pub timing: TimingSplit,
    pub pass_stats: RgcxPassStats,
    pub checkpoints: Vec<TrialCheckpoint>,
}

impl TrialResult {
    #[inline]
    pub fn best_objective(&self) -> GraphObjective {
        GraphObjective(self.best_cut)
    }

    #[inline]
    pub fn pure_cut(&self) -> CutValue {
        self.best_edge_cut
    }

    #[inline]
    pub fn ising_energy(&self, graph: &Graph) -> IsingEnergy {
        graph.ising_energy_from_typed_objective(self.best_objective())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointSummary {
    pub sweep: usize,
    pub mean_elapsed_s: f64,
    pub mean_cut_post_dynamics: f64,
    pub mean_cut_post_rgcx: f64,
    pub mean_clusters_per_pair: f64,
    pub hit_rate: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CertificationOutcome {
    CertifiedDirect,
    CertifiedSeam,
    CertifiedKw,
    CertifiedByHeuristic,
    NotCertified,
}

impl CertificationOutcome {
    pub fn as_str(self) -> &'static str {
        match self {
            CertificationOutcome::CertifiedDirect => "certified_direct",
            CertificationOutcome::CertifiedSeam => "certified_seam",
            CertificationOutcome::CertifiedKw => "certified_kw",
            CertificationOutcome::CertifiedByHeuristic => "certified_by_heuristic",
            CertificationOutcome::NotCertified => "not_certified",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HitStatistics {
    pub hits: usize,
    pub trials: usize,
    pub hit_rate: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CertificationSummary {
    pub supported_torus: bool,
    pub width: Option<usize>,
    pub height: Option<usize>,
    pub odd_faces: Option<usize>,
    pub upper_bound: Option<i64>,
    pub attempts_requested: usize,
    pub attempts_run: usize,
    pub certify_time_s: f64,
    pub certified_direct: bool,
    pub certified_optimal: bool,
    pub outcome: CertificationOutcome,
    pub optimality_gap: Option<i64>,
    pub first_feasible_try: Option<usize>,
    pub winding: Option<[bool; 2]>,
    pub warm_start_used: bool,
    pub warm_start_replicas: usize,
    pub kw_windows_requested: usize,
    pub kw_windows_run: usize,
    pub kw_time_s: f64,
    pub kw_init_cut: Option<i64>,
    pub kw_best_cut: Option<i64>,
    pub kw_certified: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolveBatchReport {
    pub profile: GraphProfile,
    pub config: SolveConfig,
    pub executed_kernel: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved_s3_dynamics: Option<S3Dynamics>,
    pub cores_requested: usize,
    pub cores_effective: usize,
    pub parallel_mode: ParallelMode,
    pub trials: usize,
    pub base_seed: u64,
    pub target_cut: Option<i64>,
    pub requested_target: Option<i64>,
    pub effective_stop_target: Option<i64>,
    pub stop_on_target: bool,
    pub batch_wall_s: f64,
    pub mean_trial_wall_s: f64,
    pub objective_convention: ObjectiveConvention,
    pub best_objective: GraphObjective,
    pub best_edge_cut: Option<CutValue>,
    pub best_cut: i64,
    pub best_ising_energy: i64,
    pub mean_cut: f64,
    pub min_cut: i64,
    pub hits: usize,
    pub hit_rate: f64,
    pub hit_statistics: Option<HitStatistics>,
    pub dynamics_pct: f64,
    pub align_pct: f64,
    pub rgcx_pct: f64,
    pub mean_clusters_per_pair: f64,
    pub certification: Option<CertificationSummary>,
    pub checkpoint_curve: Vec<CheckpointSummary>,
    pub trial_records: Vec<TrialSummary>,
    #[serde(skip)]
    pub best_witness_bits: Option<Vec<u64>>,
}

impl SolveBatchReport {
    #[inline]
    pub fn best_ising_energy_typed(&self) -> IsingEnergy {
        IsingEnergy(self.best_ising_energy)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrialSummary {
    pub trial_idx: usize,
    pub seed: u64,
    pub objective_convention: ObjectiveConvention,
    pub best_objective: GraphObjective,
    pub best_edge_cut: Option<CutValue>,
    pub best_cut: i64,
    pub state_fingerprint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_spins: Option<String>,
    pub first_hit: Option<FirstHit>,
    pub sweeps_executed: usize,
    pub rgcx_calls: usize,
    pub total_s: f64,
    pub dynamics_s: f64,
    pub align_s: f64,
    pub rgcx_s: f64,
}

#[derive(Debug, Clone)]
pub struct BatchRunOptions {
    pub trials: usize,
    pub seed: u64,
    pub cores: usize,
    pub parallel_mode: ParallelMode,
    pub target_cut: Option<i64>,
    pub stop_on_target: bool,
    pub emit_spins: bool,
}

use crate::bit_torus::project_seam_spins_packed;
use crate::graph::{
    permute_bits_new_to_old, permute_bits_old_to_new, CutValue, Graph, GraphObjective,
    IsingEnergy, ObjectiveConvention, VertexColoring, RCM_MIN_NODES,
};
use crate::kw_window::solve_kw_from_repair_with_warm;
use crate::msc::{
    FastXoshiro256Pp, GeneralMetropolisGraph, MscAcceptParams, MscBatchState, MscBipartiteGraph,
    MSC_PAR_CHUNKS,
};
use crate::profile::{
    GraphProfile, KernelKind, ParallelMode, S3Dynamics, SolveConfig, TopologyClass,
};
use crate::rgcx::{
    best_cut_and_idx, estimate_rgcx_workspace_bytes, PairSchedule, ReplicaEffect, RgcxEngine,
    RgcxPassStats, RgcxReplica, S1Replica, S3ReplicaF32, S3ReplicaF64, ScratchPool,
};
use crate::s1::{S1ColorGraph, S1StateW16, S1StateW8};
use crate::s3::{
    align_and_binarize_s3_emergent_plane, align_and_binarize_s3_emergent_plane_f32,
    align_and_binarize_s3_f64_batch_ro, decompose_s3_f32_batches,
    derive_s3_fast_align_seed as derive_s3_align_seed, s3_f32_max_batch_width, S3AlignScratch,
    S3ColorGraph, S3F32Batch, S3RetractionMode, S3StateF64, S3StateF64W4,
};
use crate::torus_cert::{
    certify_torus_graph_with_dims, project_mwpm_seam_spins, warm_start_seam_coords,
    TorusMatchingRepair,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::time::Instant;

pub const TRIAL_RAM_BUDGET_BYTES: usize = 4 * 1024 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HitSource {
    Dynamics,
    Rgcx,
    DirectCert,
    KwWindow,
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
    pub fn pure_cut(&self, graph: &Graph) -> CutValue {
        graph.evaluate_edge_cut_bits(&self.best_bits)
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

enum PreparedBackend {
    S1 {
        s1_graph: S1ColorGraph,
        coloring: Option<VertexColoring>,
    },
    S3F32 {
        s3_graph: S3ColorGraph,
        coloring: VertexColoring,
        retraction: S3RetractionMode,
    },
    S3F64 {
        s3_graph: S3ColorGraph,
        coloring: VertexColoring,
    },
    Msc64 {
        msc_graph: MscBipartiteGraph,
    },
    Metropolis {
        metro_graph: GeneralMetropolisGraph,
        coloring: VertexColoring,
    },
}

impl PreparedBackend {
    #[inline]
    fn kernel(&self) -> KernelKind {
        match self {
            Self::S1 { .. } => KernelKind::S1,
            Self::S3F32 { .. } | Self::S3F64 { .. } => KernelKind::S3,
            Self::Msc64 { .. } | Self::Metropolis { .. } => KernelKind::MetropolisMsc,
        }
    }

    #[inline]
    fn variant_name(&self) -> &'static str {
        match self {
            Self::S1 { .. } => "s1",
            Self::S3F32 { .. } => "s3-f32",
            Self::S3F64 { .. } => "s3-f64",
            Self::Msc64 { .. } => "msc64",
            Self::Metropolis { .. } => "metropolis",
        }
    }

    #[inline]
    fn lane_width(&self) -> usize {
        match self {
            Self::S1 { .. } => 8,
            Self::S3F32 { .. } => 1,
            Self::S3F64 { .. } => 2,
            Self::Msc64 { .. } => 64,
            Self::Metropolis { .. } => 1,
        }
    }

    #[inline]
    fn borrows_graph_coloring(&self) -> bool {
        match self {
            Self::S1 { s1_graph, .. } => s1_graph.is_borrowed(),
            Self::S3F32 { s3_graph, .. } | Self::S3F64 { s3_graph, .. } => s3_graph.is_borrowed(),
            Self::Msc64 { .. } => false,
            Self::Metropolis { metro_graph, .. } => metro_graph.is_borrowed(),
        }
    }

    fn heap_bytes(&self) -> usize {
        match self {
            Self::S1 { s1_graph, coloring } => s1_graph
                .heap_bytes()
                .saturating_add(coloring.as_ref().map_or(0, VertexColoring::heap_bytes)),
            Self::S3F32 { s3_graph, coloring, .. } | Self::S3F64 { s3_graph, coloring } => {
                s3_graph.heap_bytes().saturating_add(coloring.heap_bytes())
            }
            Self::Msc64 { msc_graph } => msc_graph.heap_bytes(),
            Self::Metropolis {
                metro_graph,
                coloring,
            } => metro_graph
                .heap_bytes()
                .saturating_add(coloring.heap_bytes()),
        }
    }
}

pub struct PreparedSolver {
    graph: Graph,
    profile: GraphProfile,
    new_to_old: Option<Vec<u32>>,
    backend: PreparedBackend,
    prepared_config: Option<SolveConfig>,
    torus_repair: Option<TorusMatchingRepair>,
    kw_seed_bits: Option<Vec<u64>>,
    kw_seed_cut: Option<i64>,
}

impl PreparedSolver {
    pub fn prepare(
        graph: Graph,
        coloring: VertexColoring,
        profile: GraphProfile,
        config: &SolveConfig,
        torus_repair: Option<TorusMatchingRepair>,
    ) -> Result<Self, String> {
        let pre_lane_width = config.pre_prepare_lane_width();
        config.validate_with_lane_width(pre_lane_width)?;
        let resolved_s3 = config.s3_dynamics.resolve(config.replicas);
        let mut solver = Self::build_inner(
            graph,
            coloring,
            profile,
            config.kernel,
            resolved_s3,
            torus_repair,
            config.enable_rcm_reorder,
        )?;
        config.validate_with_lane_width(solver.backend.lane_width())?;
        solver.prepared_config = Some(config.clone());
        Ok(solver)
    }

    pub fn build(
        graph: Graph,
        coloring: VertexColoring,
        profile: GraphProfile,
        kernel: KernelKind,
        torus_repair: Option<TorusMatchingRepair>,
    ) -> Result<Self, String> {
        let enable_rcm = graph.num_nodes() >= RCM_MIN_NODES;
        Self::build_with_rcm(graph, coloring, profile, kernel, torus_repair, enable_rcm)
    }

    pub fn build_with_rcm(
        graph: Graph,
        coloring: VertexColoring,
        profile: GraphProfile,
        kernel: KernelKind,
        torus_repair: Option<TorusMatchingRepair>,
        enable_rcm_reorder: bool,
    ) -> Result<Self, String> {
        Self::build_inner(
            graph,
            coloring,
            profile,
            kernel,
            S3Dynamics::F64Exp,
            torus_repair,
            enable_rcm_reorder,
        )
    }

    fn build_inner(
        graph: Graph,
        coloring: VertexColoring,
        profile: GraphProfile,
        kernel: KernelKind,
        s3_dynamics: S3Dynamics,
        torus_repair: Option<TorusMatchingRepair>,
        enable_rcm_reorder: bool,
    ) -> Result<Self, String> {
        if coloring.graph_id() != graph.graph_id() {
            return Err(format!(
                "coloring graph_id {} does not match graph graph_id {}",
                coloring.graph_id(),
                graph.graph_id()
            ));
        }
        if let Some(ref repair) = torus_repair {
            repair.verify_matches_graph(&graph)?;
        }
        let (graph, coloring, new_to_old) = if enable_rcm_reorder {
            let (maybe_reordered, map) =
                graph.into_reordered_color_contiguous_rcm_guarded(&coloring);
            if let Some(map) = map {
                let reordered_coloring =
                    coloring.to_rcm_contiguous_ranges(maybe_reordered.graph_id());
                drop(coloring);
                (maybe_reordered, reordered_coloring, Some(map))
            } else {
                (maybe_reordered, coloring, None)
            }
        } else {
            (graph, coloring, None)
        };
        let coloring = coloring.into_compact_if_contiguous();

        let backend = match kernel {
            KernelKind::S1 => {
                let s1_graph = S1ColorGraph::from_graph_ref(&graph, &coloring);
                let coloring = if s1_graph.is_borrowed() {
                    Some(coloring)
                } else {
                    drop(coloring);
                    None
                };
                PreparedBackend::S1 { s1_graph, coloring }
            }
            KernelKind::S3 => {
                let s3_graph = S3ColorGraph::from_graph_ref(&graph, &coloring);
                debug_assert!(s3_graph.is_borrowed());
                match s3_dynamics {
                    S3Dynamics::F32Cayley => PreparedBackend::S3F32 {
                        s3_graph,
                        coloring,
                        retraction: S3RetractionMode::Cayley,
                    },
                    S3Dynamics::F32Projective => PreparedBackend::S3F32 {
                        s3_graph,
                        coloring,
                        retraction: S3RetractionMode::Projective,
                    },
                    S3Dynamics::F64Exp | S3Dynamics::Auto => {
                        PreparedBackend::S3F64 { s3_graph, coloring }
                    }
                }
            }
            KernelKind::MetropolisMsc => {
                match MscBipartiteGraph::try_from_graph_with_coloring(&graph, &coloring) {
                    Ok(msc_graph) => {
                        drop(coloring);
                        PreparedBackend::Msc64 { msc_graph }
                    }
                    Err(_) => {
                        let metro_graph = GeneralMetropolisGraph::from_graph_ref(&graph, &coloring);
                        debug_assert!(metro_graph.is_borrowed());
                        PreparedBackend::Metropolis {
                            metro_graph,
                            coloring,
                        }
                    }
                }
            }
        };
        let torus_repair = if kernel == KernelKind::S3 {
            None
        } else {
            torus_repair
        };
        Ok(Self {
            graph,
            profile,
            new_to_old,
            backend,
            prepared_config: None,
            torus_repair,
            kw_seed_bits: None,
            kw_seed_cut: None,
        })
    }

    #[inline]
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    #[inline]
    pub fn coloring(&self) -> Option<&VertexColoring> {
        match &self.backend {
            PreparedBackend::S1 { coloring, .. } => coloring.as_ref(),
            PreparedBackend::S3F32 { coloring, .. }
            | PreparedBackend::S3F64 { coloring, .. }
            | PreparedBackend::Metropolis { coloring, .. } => Some(coloring),
            PreparedBackend::Msc64 { .. } => None,
        }
    }

    #[inline]
    pub fn profile(&self) -> &GraphProfile {
        &self.profile
    }

    #[inline]
    pub fn new_to_old(&self) -> Option<&[u32]> {
        self.new_to_old.as_deref()
    }

    #[inline]
    pub fn torus_repair(&self) -> Option<&TorusMatchingRepair> {
        self.torus_repair.as_ref()
    }

    #[inline]
    pub fn s1_graph(&self) -> Option<&S1ColorGraph> {
        match &self.backend {
            PreparedBackend::S1 { s1_graph, .. } => Some(s1_graph),
            _ => None,
        }
    }

    #[inline]
    pub fn s3_graph(&self) -> Option<&S3ColorGraph> {
        match &self.backend {
            PreparedBackend::S3F32 { s3_graph, .. } | PreparedBackend::S3F64 { s3_graph, .. } => {
                Some(s3_graph)
            }
            _ => None,
        }
    }

    #[inline]
    pub fn msc_graph(&self) -> Option<&MscBipartiteGraph> {
        match &self.backend {
            PreparedBackend::Msc64 { msc_graph } => Some(msc_graph),
            _ => None,
        }
    }

    #[inline]
    pub fn general_metro_graph(&self) -> Option<&GeneralMetropolisGraph> {
        match &self.backend {
            PreparedBackend::Metropolis { metro_graph, .. } => Some(metro_graph),
            _ => None,
        }
    }

    #[inline]
    pub fn kernel(&self) -> KernelKind {
        self.backend.kernel()
    }

    #[inline]
    pub fn backend_kind_name(&self) -> &'static str {
        self.backend.variant_name()
    }

    #[inline]
    pub fn prepared_config(&self) -> Option<&SolveConfig> {
        self.prepared_config.as_ref()
    }

    #[inline]
    pub fn resolved_s3_dynamics(&self) -> Option<S3Dynamics> {
        match &self.backend {
            PreparedBackend::S3F32 { retraction, .. } => {
                Some(S3Dynamics::from_retraction(*retraction))
            }
            PreparedBackend::S3F64 { .. } => Some(S3Dynamics::F64Exp),
            _ => None,
        }
    }

    #[inline]
    pub fn is_s3_f32(&self) -> bool {
        matches!(self.backend, PreparedBackend::S3F32 { .. })
    }

    pub fn shared_bytes(&self) -> usize {
        let graph_bytes = self.graph.heap_bytes();
        let perm_bytes = self
            .new_to_old
            .as_ref()
            .map_or(0, |v| v.len() * std::mem::size_of::<u32>());
        let backend_bytes = self.backend.heap_bytes();
        let repair_bytes = self
            .torus_repair
            .as_ref()
            .map_or(0, TorusMatchingRepair::heap_bytes);
        let kw_bytes = self
            .kw_seed_bits
            .as_ref()
            .map_or(0, |v| v.len() * std::mem::size_of::<u64>());
        graph_bytes
            .saturating_add(perm_bytes)
            .saturating_add(backend_bytes)
            .saturating_add(repair_bytes)
            .saturating_add(kw_bytes)
    }

    pub fn check_config_compatible(&self, cfg: &SolveConfig) -> Result<(), String> {
        if cfg.kernel != self.backend.kernel() {
            return Err(format!(
                "config kernel '{}' does not match prepared backend '{}'",
                cfg.kernel.as_str(),
                self.backend.variant_name()
            ));
        }
        let eff_lane_width = if self.prepared_config.is_none()
            && matches!(self.backend, PreparedBackend::S3F64 { .. })
            && cfg.s3_dynamics.resolve(cfg.replicas).is_f32()
        {
            1
        } else {
            self.backend.lane_width()
        };
        cfg.validate_with_lane_width(eff_lane_width)?;
        if self.prepared_config.is_some() {
            match &self.backend {
                PreparedBackend::S3F32 { retraction, .. } => {
                    let resolved = cfg.s3_dynamics.resolve(cfg.replicas);
                    let expected = S3Dynamics::from_retraction(*retraction);
                    if resolved != expected {
                        return Err(format!(
                            "prepared backend 's3-f32' (retraction '{}') does not match resolved s3_dynamics '{}'",
                            retraction.as_str(),
                            resolved.as_str()
                        ));
                    }
                }
                PreparedBackend::S3F64 { .. } => {
                    let resolved = cfg.s3_dynamics.resolve(cfg.replicas);
                    if resolved != S3Dynamics::F64Exp {
                        return Err(format!(
                            "prepared backend 's3-f64' does not match resolved s3_dynamics '{}'",
                            resolved.as_str()
                        ));
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    pub fn run_trial(
        &self,
        trial_idx: usize,
        seed: u64,
        target_cut: Option<i64>,
        stop_on_target: bool,
        parallel_inside: bool,
    ) -> Result<TrialResult, String> {
        let cfg = self.prepared_config.as_ref().ok_or_else(|| {
            "PreparedSolver was built without a SolveConfig; use PreparedSolver::prepare or run_single_trial"
                .to_string()
        })?;
        self.dispatch_validated_trial(
            cfg,
            trial_idx,
            seed,
            target_cut,
            stop_on_target,
            parallel_inside,
        )
    }

    fn dispatch_validated_trial(
        &self,
        cfg: &SolveConfig,
        trial_idx: usize,
        seed: u64,
        target_cut: Option<i64>,
        stop_on_target: bool,
        parallel_inside: bool,
    ) -> Result<TrialResult, String> {
        let res = match &self.backend {
            PreparedBackend::S1 { s1_graph, coloring } => run_s1_trial(
                self,
                s1_graph,
                coloring.as_ref(),
                cfg,
                trial_idx,
                seed,
                target_cut,
                stop_on_target,
                parallel_inside,
            ),
            PreparedBackend::S3F32 {
                s3_graph,
                coloring,
                retraction,
            } => run_s3_f32_w8_trial(
                self,
                s3_graph,
                coloring,
                cfg,
                *retraction,
                trial_idx,
                seed,
                target_cut,
                stop_on_target,
                parallel_inside,
            ),
            PreparedBackend::S3F64 { s3_graph, coloring } => {
                let resolved_dyn = cfg.s3_dynamics.resolve(cfg.replicas);
                if self.prepared_config.is_none() && resolved_dyn.is_f32() {
                    run_s3_f32_w8_trial(
                        self,
                        s3_graph,
                        coloring,
                        cfg,
                        resolved_dyn
                            .retraction_mode()
                            .unwrap_or(S3RetractionMode::Projective),
                        trial_idx,
                        seed,
                        target_cut,
                        stop_on_target,
                        parallel_inside,
                    )
                } else {
                    run_s3_f64_trial(
                        self,
                        s3_graph,
                        coloring,
                        cfg,
                        trial_idx,
                        seed,
                        target_cut,
                        stop_on_target,
                        parallel_inside,
                    )
                }
            }
            PreparedBackend::Msc64 { msc_graph } => run_msc_trial(
                self,
                msc_graph,
                cfg,
                trial_idx,
                seed,
                target_cut,
                stop_on_target,
                parallel_inside,
            ),
            PreparedBackend::Metropolis {
                metro_graph,
                coloring,
            } => run_general_metropolis_trial(
                self,
                metro_graph,
                coloring,
                cfg,
                trial_idx,
                seed,
                target_cut,
                stop_on_target,
                parallel_inside,
            ),
        };
        Ok(res)
    }

    pub fn warm_start_replicas(&self, cfg: &SolveConfig) -> usize {
        let r = cfg.replicas;
        if r == 0 {
            return 0;
        }
        match &self.backend {
            PreparedBackend::S3F32 { .. } | PreparedBackend::S3F64 { .. } => {
                if self.kw_seed_bits.is_some() {
                    r.min(2)
                } else {
                    0
                }
            }
            PreparedBackend::S1 { .. }
            | PreparedBackend::Msc64 { .. }
            | PreparedBackend::Metropolis { .. } => {
                let n_mwpm = if cfg.warm_start_mwpm && self.torus_repair.is_some() {
                    let rand_frac = cfg.warm_start_random_frac.clamp(0.0, 1.0);
                    (((1.0 - rand_frac) * (r as f64)).round() as usize).min(r)
                } else {
                    0
                };
                let n_kw = usize::from(self.kw_seed_bits.is_some());
                n_mwpm.max(n_kw)
            }
        }
    }

    pub fn borrows_graph_coloring(&self) -> bool {
        self.backend.borrows_graph_coloring()
    }

    pub fn max_inside_parallelism(&self, cfg: &SolveConfig) -> usize {
        let r = cfg.replicas.max(1);
        match &self.backend {
            PreparedBackend::S1 { .. } => {
                let nb = if r % 16 == 0 {
                    r / 16
                } else {
                    r.div_ceil(8)
                };
                if cfg.no_rgcx || r < 2 {
                    nb.max(1)
                } else {
                    r
                }
            }
            PreparedBackend::S3F32 { .. } | PreparedBackend::S3F64 { .. } => {
                if cfg.no_rgcx || r < 2 {
                    r.max(self.graph.num_nodes().div_ceil(4096)).max(1)
                } else {
                    r
                }
            }
            PreparedBackend::Msc64 { .. } => {
                let num_batches = r.div_ceil(64).max(1);
                r.max(num_batches.saturating_mul(MSC_PAR_CHUNKS))
            }
            PreparedBackend::Metropolis { .. } => r,
        }
    }

    pub fn estimate_trial_working_set_bytes(
        &self,
        cfg: &SolveConfig,
        workers_per_trial: usize,
    ) -> usize {
        let num_nodes = self.graph.num_nodes();
        let replicas = cfg.replicas;
        let is_s3_f32 = matches!(self.backend, PreparedBackend::S3F32 { .. })
            || (matches!(self.backend, PreparedBackend::S3F64 { .. })
                && self.prepared_config.is_none()
                && replicas > 0
                && cfg.s3_dynamics.resolve(replicas).is_f32());
        if is_s3_f32 {
            return estimate_s3_f32_working_set_bytes(
                num_nodes,
                self.graph.has_fields(),
                replicas,
                cfg.no_rgcx,
                cfg.s3_random_cuts,
                workers_per_trial,
            );
        }
        let words = num_nodes.div_ceil(64);
        let workers = workers_per_trial.max(1);
        let bits_bytes = if matches!(self.backend, PreparedBackend::Msc64 { .. })
            && (cfg.no_rgcx || replicas < 2)
        {
            let warm_scratch_vecs = if cfg.warm_start_mwpm && self.torus_repair.is_some() {
                let rand_frac = cfg.warm_start_random_frac.clamp(0.0, 1.0);
                let n_warm =
                    (((1.0 - rand_frac) * (replicas as f64)).round() as usize).min(replicas);
                let warm_workers = workers.min(n_warm.div_ceil(64));
                let vecs_per_worker = if self.new_to_old.is_some() { 2 } else { 1 };
                warm_workers.saturating_mul(vecs_per_worker)
            } else {
                0
            };
            1usize
                .saturating_add(warm_scratch_vecs)
                .saturating_mul(words.saturating_mul(8))
        } else {
            replicas
                .saturating_add(1)
                .saturating_mul(words.saturating_mul(8))
        };
        let dyn_bytes = match &self.backend {
            PreparedBackend::S1 { .. } => {
                let batch_bytes = replicas.saturating_mul(num_nodes.saturating_mul(2));
                let rep_cont_bytes = if cfg.no_rgcx || replicas < 2 {
                    0
                } else {
                    replicas.saturating_mul(num_nodes.saturating_mul(2))
                };
                batch_bytes.saturating_add(rep_cont_bytes)
            }
            PreparedBackend::S3F32 { .. } | PreparedBackend::S3F64 { .. } => {
                let batch_bytes = replicas.saturating_mul(num_nodes.saturating_mul(32));
                let rep_cont_bytes = if cfg.no_rgcx || replicas < 2 {
                    0
                } else {
                    replicas.saturating_mul(num_nodes.saturating_mul(32))
                };
                let scratch_node_bytes = if cfg.s3_random_cuts <= 7 { 2 } else { 9 };
                let align_workers = if cfg.no_rgcx || replicas < 2 {
                    let max_batch_lanes = if replicas % 4 == 0 { 4 } else { 2 };
                    replicas.min(max_batch_lanes)
                } else {
                    workers.min(replicas).max(1)
                };
                let scratch_per_worker = num_nodes
                    .saturating_mul(scratch_node_bytes)
                    .saturating_add(words.saturating_mul(8))
                    .saturating_add(cfg.s3_random_cuts.saturating_mul(32));
                let chunk_desc_bytes = if cfg.no_rgcx || replicas < 2 {
                    num_nodes.div_ceil(4096).saturating_mul(144 + 320)
                } else {
                    0
                };
                let align_bytes = align_workers
                    .saturating_mul(scratch_per_worker)
                    .saturating_add(chunk_desc_bytes);
                batch_bytes
                    .saturating_add(rep_cont_bytes)
                    .saturating_add(align_bytes)
            }
            PreparedBackend::Msc64 { .. } => replicas
                .div_ceil(64)
                .saturating_mul(num_nodes.saturating_mul(8)),
            PreparedBackend::Metropolis { .. } => {
                let h_eff_slots = workers.min(replicas).max(1);
                h_eff_slots.saturating_mul(num_nodes.saturating_mul(8))
            }
        };
        let rgcx_ws_bytes = if cfg.no_rgcx || replicas < 2 {
            0
        } else {
            let one_ws = estimate_rgcx_workspace_bytes(num_nodes, self.graph.has_fields());
            let num_ws = if workers > 1 {
                workers.min((replicas / 2).max(1)).max(1)
            } else {
                1
            };
            num_ws.saturating_mul(one_ws)
        };
        bits_bytes
            .saturating_add(dyn_bytes)
            .saturating_add(rgcx_ws_bytes)
            .max(1)
    }

    pub fn permute_old_bits_to_internal(&self, old_bits: &[u64]) -> Vec<u64> {
        match &self.new_to_old {
            Some(map) => permute_bits_old_to_new(old_bits, map, self.graph.last_word_mask()),
            None => {
                let mut out = old_bits.to_vec();
                if let Some(last) = out.last_mut() {
                    *last &= self.graph.last_word_mask();
                }
                out
            }
        }
    }

    pub fn unpermute_internal_bits_to_old(&self, internal_bits: &[u64]) -> Vec<u64> {
        let num_words = self.graph.num_words();
        let mask = self.graph.last_word_mask();
        match &self.new_to_old {
            Some(map) => permute_bits_new_to_old(internal_bits, map, mask),
            None => {
                assert!(
                    internal_bits.len() >= num_words,
                    "internal_bits length {} < required words {}",
                    internal_bits.len(),
                    num_words
                );
                let mut out = internal_bits[..num_words].to_vec();
                if let Some(last) = out.last_mut() {
                    *last &= mask;
                }
                out
            }
        }
    }

    pub fn into_unpermuted_old_bits(&self, mut internal_bits: Vec<u64>) -> Vec<u64> {
        let num_words = self.graph.num_words();
        let mask = self.graph.last_word_mask();
        match &self.new_to_old {
            Some(map) => permute_bits_new_to_old(&internal_bits, map, mask),
            None => {
                assert!(
                    internal_bits.len() >= num_words,
                    "internal_bits length {} < required words {}",
                    internal_bits.len(),
                    num_words
                );
                internal_bits.truncate(num_words);
                if let Some(last) = internal_bits.last_mut() {
                    *last &= mask;
                }
                internal_bits
            }
        }
    }

    #[inline]
    pub fn kw_seed_bits(&self) -> Option<&[u64]> {
        self.kw_seed_bits.as_deref()
    }

    #[inline]
    pub fn kw_seed_cut(&self) -> Option<i64> {
        self.kw_seed_cut
    }

    pub fn with_kw_seed(self, kw_seed_bits: Option<Vec<u64>>) -> Self {
        self.with_kw_seed_and_cut(kw_seed_bits, None)
    }

    pub(crate) fn with_kw_seed_and_cut(
        mut self,
        kw_seed_bits: Option<Vec<u64>>,
        kw_seed_cut: Option<i64>,
    ) -> Self {
        match kw_seed_bits {
            Some(bits) => {
                let internal = self.permute_old_bits_to_internal(&bits);
                let cut = match kw_seed_cut {
                    Some(c) => {
                        debug_assert_eq!(c, self.graph.calculate_cut_bits(&internal));
                        c
                    }
                    None => self.graph.calculate_cut_bits(&internal),
                };
                self.kw_seed_bits = Some(internal);
                self.kw_seed_cut = Some(cut);
            }
            None => {
                self.kw_seed_bits = None;
                self.kw_seed_cut = None;
            }
        }
        self
    }

    fn initial_kw_incumbent(&self, num_words: usize) -> (i64, Vec<u64>) {
        if let Some(kw_bits) = self.kw_seed_bits.as_deref() {
            let mut bits = kw_bits.to_vec();
            if let Some(last) = bits.last_mut() {
                *last &= self.graph.last_word_mask();
            }
            let cut = self
                .kw_seed_cut
                .unwrap_or_else(|| self.graph.calculate_cut_bits(&bits));
            debug_assert_eq!(cut, self.graph.calculate_cut_bits(&bits));
            (cut, bits)
        } else {
            (i64::MIN, vec![0u64; num_words])
        }
    }

    pub fn executed_kernel_name(&self, cfg: &SolveConfig) -> &'static str {
        match &self.backend {
            PreparedBackend::S1 { .. } => "s1",
            PreparedBackend::S3F32 {
                retraction: S3RetractionMode::Cayley,
                ..
            } => "s3-f32-cayley",
            PreparedBackend::S3F32 {
                retraction: S3RetractionMode::Projective,
                ..
            } => "s3-f32-projective",
            PreparedBackend::S3F64 { .. } => {
                if self.prepared_config.is_none() {
                    cfg.s3_dynamics.resolve(cfg.replicas).executed_kernel_str()
                } else {
                    S3Dynamics::F64Exp.executed_kernel_str()
                }
            }
            PreparedBackend::Msc64 { .. } => {
                if cfg.is_sa_cooling() {
                    "sa-msc-64way"
                } else {
                    "metropolis-msc"
                }
            }
            PreparedBackend::Metropolis { .. } => {
                if cfg.is_sa_cooling() {
                    "sa-csr-scalar"
                } else {
                    "metropolis-csr-scalar"
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourcePlan {
    pub shared_bytes: usize,
    pub retained_output_bytes: usize,
    pub per_trial_bytes: usize,
    pub transient_bytes: usize,
    pub concurrent_trials: usize,
    pub workers_per_trial: usize,
}

impl ResourcePlan {
    #[inline]
    pub fn peak_bytes(&self) -> usize {
        self.shared_bytes.saturating_add(self.trial_footprint_bytes())
    }

    #[inline]
    pub fn trial_footprint_bytes(&self) -> usize {
        self.retained_output_bytes
            .saturating_add(self.concurrent_trials.saturating_mul(self.per_trial_bytes))
            .saturating_add(self.transient_bytes)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compile(
        prepared: &PreparedSolver,
        cfg: &SolveConfig,
        trials: usize,
        cores: usize,
        parallel_mode: ParallelMode,
        keep_witness_bits: bool,
        budget_bytes: usize,
        allow_oversized: bool,
    ) -> Result<Self, String> {
        prepared.check_config_compatible(cfg)?;
        let shared_bytes = prepared.shared_bytes();
        if trials == 0 {
            return Ok(Self {
                shared_bytes,
                retained_output_bytes: 0,
                per_trial_bytes: 0,
                transient_bytes: 0,
                concurrent_trials: 0,
                workers_per_trial: 0,
            });
        }
        let num_nodes = prepared.graph.num_nodes();
        let retained_output_bytes =
            estimate_batch_retained_output_bytes(num_nodes, trials, keep_witness_bits);
        let transient_bytes = trials.saturating_mul(std::mem::size_of::<u64>());
        let batch_fixed_bytes = retained_output_bytes.saturating_add(transient_bytes);
        let requested_cores = cores.max(1);
        match parallel_mode {
            ParallelMode::Trials => {
                let per_trial_bytes = prepared.estimate_trial_working_set_bytes(cfg, 1);
                let max_concurrent = check_batch_ram_budget(
                    per_trial_bytes,
                    batch_fixed_bytes,
                    budget_bytes,
                    allow_oversized,
                )?;
                let wanted = requested_cores.min(trials).max(1);
                Ok(Self {
                    shared_bytes,
                    retained_output_bytes,
                    per_trial_bytes,
                    transient_bytes,
                    concurrent_trials: wanted.min(max_concurrent).max(1),
                    workers_per_trial: 1,
                })
            }
            ParallelMode::Inside => {
                let max_inside = prepared.max_inside_parallelism(cfg);
                let wanted = requested_cores.min(max_inside).max(1);
                let mut capped = wanted;
                while capped > 1
                    && prepared
                        .estimate_trial_working_set_bytes(cfg, capped)
                        .saturating_add(batch_fixed_bytes)
                        > budget_bytes
                {
                    capped -= 1;
                }
                let per_trial_bytes = prepared.estimate_trial_working_set_bytes(cfg, capped);
                check_batch_ram_budget(
                    per_trial_bytes,
                    batch_fixed_bytes,
                    budget_bytes,
                    allow_oversized,
                )?;
                if per_trial_bytes.saturating_add(batch_fixed_bytes) > budget_bytes {
                    capped = wanted;
                    while capped > 1
                        && prepared.estimate_trial_working_set_bytes(cfg, capped) > per_trial_bytes
                    {
                        capped -= 1;
                    }
                }
                Ok(Self {
                    shared_bytes,
                    retained_output_bytes,
                    per_trial_bytes,
                    transient_bytes,
                    concurrent_trials: 1,
                    workers_per_trial: capped,
                })
            }
        }
    }
}

pub fn estimate_s3_f32_working_set_bytes(
    num_nodes: usize,
    has_fields: bool,
    replicas: usize,
    no_rgcx: bool,
    s3_random_cuts: usize,
    workers_per_trial: usize,
) -> usize {
    let words = num_nodes.div_ceil(64);
    let workers = workers_per_trial.max(1);
    let bits_bytes = replicas
        .saturating_add(1)
        .saturating_mul(words.saturating_mul(8));
    let batch_bytes = replicas.saturating_mul(num_nodes.saturating_mul(16));
    let rep_cont_bytes = if no_rgcx || replicas < 2 {
        0
    } else {
        replicas.saturating_mul(num_nodes.saturating_mul(16))
    };
    let scratch_node_bytes = if s3_random_cuts <= 7 { 2 } else { 9 };
    let align_workers = if no_rgcx || replicas < 2 {
        crate::s3::s3_f32_max_batch_width(replicas)
    } else {
        workers.min(replicas).max(1)
    };
    let scratch_per_worker = num_nodes
        .saturating_mul(scratch_node_bytes)
        .saturating_add(words.saturating_mul(8));
    let normals_bytes = align_workers.saturating_mul(s3_random_cuts.saturating_mul(32));
    let chunk_desc_bytes = if no_rgcx || replicas < 2 {
        num_nodes.div_ceil(4096).saturating_mul(272 + 640)
    } else {
        0
    };
    let align_bytes = align_workers
        .saturating_mul(scratch_per_worker)
        .saturating_add(normals_bytes)
        .saturating_add(chunk_desc_bytes);
    let rgcx_ws_bytes = if no_rgcx || replicas < 2 {
        0
    } else {
        let one_ws = estimate_rgcx_workspace_bytes(num_nodes, has_fields);
        let num_ws = if workers > 1 {
            workers.min((replicas / 2).max(1)).max(1)
        } else {
            1
        };
        num_ws.saturating_mul(one_ws)
    };
    bits_bytes
        .saturating_add(batch_bytes)
        .saturating_add(rep_cont_bytes)
        .saturating_add(align_bytes)
        .saturating_add(rgcx_ws_bytes)
        .max(1)
}

pub fn estimate_batch_retained_output_bytes(
    num_nodes: usize,
    trials: usize,
    emit_spins: bool,
) -> usize {
    if trials == 0 {
        return 0;
    }
    let witness_bytes = num_nodes.div_ceil(64).saturating_mul(8);
    if emit_spins {
        trials
            .saturating_mul(num_nodes)
            .saturating_add(witness_bytes)
    } else {
        witness_bytes
    }
}

pub fn check_batch_ram_budget(
    per_trial_bytes: usize,
    retained_output_bytes: usize,
    budget_bytes: usize,
    allow_oversized: bool,
) -> Result<usize, String> {
    if per_trial_bytes == 0 {
        return Err("trial working set estimate must be >= 1 byte".to_string());
    }
    if retained_output_bytes >= budget_bytes {
        if allow_oversized {
            return Ok(1);
        }
        return Err(format!(
            "batch estimated retained output plus trial metadata ({:.1} MiB) with trial working set ({:.1} MiB) exceeds RAM budget ({:.1} MiB); reduce trials/problem size, disable --emit-spins, or pass --allow-oversized-trial to override",
            (retained_output_bytes as f64) / (1024.0 * 1024.0),
            (per_trial_bytes as f64) / (1024.0 * 1024.0),
            (budget_bytes as f64) / (1024.0 * 1024.0),
        ));
    }
    let avail = budget_bytes - retained_output_bytes;
    let max_concurrent = avail / per_trial_bytes;
    if max_concurrent == 0 {
        if allow_oversized {
            return Ok(1);
        }
        return Err(format!(
            "single trial estimated working set ({:.1} MiB) plus retained output and trial metadata ({:.1} MiB) exceeds RAM budget ({:.1} MiB); reduce problem size/replicas/trials or pass --allow-oversized-trial to override",
            (per_trial_bytes as f64) / (1024.0 * 1024.0),
            (retained_output_bytes as f64) / (1024.0 * 1024.0),
            (budget_bytes as f64) / (1024.0 * 1024.0),
        ));
    }
    Ok(max_concurrent)
}

pub fn check_trial_ram_budget(
    per_trial_bytes: usize,
    budget_bytes: usize,
    allow_oversized: bool,
) -> Result<usize, String> {
    if per_trial_bytes == 0 {
        return Err("trial working set estimate must be >= 1 byte".to_string());
    }
    let max_concurrent = budget_bytes / per_trial_bytes;
    if max_concurrent == 0 {
        if allow_oversized {
            return Ok(1);
        }
        return Err(format!(
            "single trial estimated working set ({:.1} MiB) exceeds RAM budget ({:.1} MiB); reduce problem size/replicas or pass --allow-oversized-trial to override",
            (per_trial_bytes as f64) / (1024.0 * 1024.0),
            (budget_bytes as f64) / (1024.0 * 1024.0),
        ));
    }
    Ok(max_concurrent)
}

pub fn bits_to_spin_string(bits: &[u64], num_nodes: usize) -> String {
    assert!(
        bits.len() >= num_nodes.div_ceil(64),
        "bits length {} < required words {}",
        bits.len(),
        num_nodes.div_ceil(64)
    );
    let mut out = String::with_capacity(num_nodes);
    for u in 0..num_nodes {
        let bit = (bits[u >> 6] >> (u & 63)) & 1;
        out.push(if bit != 0 { '1' } else { '0' });
    }
    out
}

fn compute_state_fingerprint(best_cut: i64, cuts: &[i64], best_bits: &[u64]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(best_cut.to_le_bytes());
    for &c in cuts {
        hasher.update(c.to_le_bytes());
    }
    for &w in best_bits {
        hasher.update(w.to_le_bytes());
    }
    format!("{:x}", hasher.finalize())
}

pub fn run_single_trial(
    prepared: &PreparedSolver,
    cfg: &SolveConfig,
    trial_idx: usize,
    seed: u64,
    target_cut: Option<i64>,
    stop_on_target: bool,
    parallel_inside: bool,
) -> Result<TrialResult, String> {
    prepared.check_config_compatible(cfg)?;
    prepared.dispatch_validated_trial(
        cfg,
        trial_idx,
        seed,
        target_cut,
        stop_on_target,
        parallel_inside,
    )
}

enum S1Batches {
    W16(Vec<S1StateW16>),
    W8(Vec<S1StateW8>),
}

fn pack_s1_batches(
    batches: &mut S1Batches,
    replicas: &[RgcxReplica<S1Replica>],
    dirty: Option<&[bool]>,
    parallel: bool,
) {
    match batches {
        S1Batches::W16(vec) => {
            if parallel && vec.len() > 1 {
                vec.par_iter_mut()
                    .enumerate()
                    .zip(replicas.par_chunks(16))
                    .for_each(|((b, batch), rep_chunk)| {
                        if let Some(d) = dirty {
                            let lo = b * 16;
                            if !d[lo..lo + 16].iter().any(|&flag| flag) {
                                return;
                            }
                        }
                        let src: [&[u16]; 16] = [
                            rep_chunk[0].state().0.as_slice(),
                            rep_chunk[1].state().0.as_slice(),
                            rep_chunk[2].state().0.as_slice(),
                            rep_chunk[3].state().0.as_slice(),
                            rep_chunk[4].state().0.as_slice(),
                            rep_chunk[5].state().0.as_slice(),
                            rep_chunk[6].state().0.as_slice(),
                            rep_chunk[7].state().0.as_slice(),
                            rep_chunk[8].state().0.as_slice(),
                            rep_chunk[9].state().0.as_slice(),
                            rep_chunk[10].state().0.as_slice(),
                            rep_chunk[11].state().0.as_slice(),
                            rep_chunk[12].state().0.as_slice(),
                            rep_chunk[13].state().0.as_slice(),
                            rep_chunk[14].state().0.as_slice(),
                            rep_chunk[15].state().0.as_slice(),
                        ];
                        batch.pack_from(&src);
                    });
            } else {
                for (b, (batch, rep_chunk)) in vec.iter_mut().zip(replicas.chunks(16)).enumerate() {
                    if let Some(d) = dirty {
                        let lo = b * 16;
                        if !d[lo..lo + 16].iter().any(|&flag| flag) {
                            continue;
                        }
                    }
                    let src: [&[u16]; 16] = [
                        rep_chunk[0].state().0.as_slice(),
                        rep_chunk[1].state().0.as_slice(),
                        rep_chunk[2].state().0.as_slice(),
                        rep_chunk[3].state().0.as_slice(),
                        rep_chunk[4].state().0.as_slice(),
                        rep_chunk[5].state().0.as_slice(),
                        rep_chunk[6].state().0.as_slice(),
                        rep_chunk[7].state().0.as_slice(),
                        rep_chunk[8].state().0.as_slice(),
                        rep_chunk[9].state().0.as_slice(),
                        rep_chunk[10].state().0.as_slice(),
                        rep_chunk[11].state().0.as_slice(),
                        rep_chunk[12].state().0.as_slice(),
                        rep_chunk[13].state().0.as_slice(),
                        rep_chunk[14].state().0.as_slice(),
                        rep_chunk[15].state().0.as_slice(),
                    ];
                    batch.pack_from(&src);
                }
            }
        }
        S1Batches::W8(vec) => {
            if parallel && vec.len() > 1 {
                vec.par_iter_mut()
                    .enumerate()
                    .zip(replicas.par_chunks(8))
                    .for_each(|((b, batch), rep_chunk)| {
                        if let Some(d) = dirty {
                            let lo = b * 8;
                            if !d[lo..lo + 8].iter().any(|&flag| flag) {
                                return;
                            }
                        }
                        let src: [&[u16]; 8] = [
                            rep_chunk[0].state().0.as_slice(),
                            rep_chunk[1].state().0.as_slice(),
                            rep_chunk[2].state().0.as_slice(),
                            rep_chunk[3].state().0.as_slice(),
                            rep_chunk[4].state().0.as_slice(),
                            rep_chunk[5].state().0.as_slice(),
                            rep_chunk[6].state().0.as_slice(),
                            rep_chunk[7].state().0.as_slice(),
                        ];
                        batch.pack_from(&src);
                    });
            } else {
                for (b, (batch, rep_chunk)) in vec.iter_mut().zip(replicas.chunks(8)).enumerate() {
                    if let Some(d) = dirty {
                        let lo = b * 8;
                        if !d[lo..lo + 8].iter().any(|&flag| flag) {
                            continue;
                        }
                    }
                    let src: [&[u16]; 8] = [
                        rep_chunk[0].state().0.as_slice(),
                        rep_chunk[1].state().0.as_slice(),
                        rep_chunk[2].state().0.as_slice(),
                        rep_chunk[3].state().0.as_slice(),
                        rep_chunk[4].state().0.as_slice(),
                        rep_chunk[5].state().0.as_slice(),
                        rep_chunk[6].state().0.as_slice(),
                        rep_chunk[7].state().0.as_slice(),
                    ];
                    batch.pack_from(&src);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_s1_trial(
    prepared: &PreparedSolver,
    s1_graph: &S1ColorGraph,
    coloring: Option<&VertexColoring>,
    cfg: &SolveConfig,
    trial_idx: usize,
    seed: u64,
    target_cut: Option<i64>,
    stop_on_target: bool,
    parallel: bool,
) -> TrialResult {
    let t_run = Instant::now();
    let graph = &prepared.graph;
    let n = graph.num_nodes();
    let r = cfg.replicas;
    let alpha_rad = cfg.alpha_deg.to_radians();

    let mut batches = if r % 16 == 0 {
        let nb = r / 16;
        let make_b = |b: usize| {
            let mut bseeds = [0u64; 16];
            for (l, slot) in bseeds.iter_mut().enumerate() {
                *slot = seed.wrapping_add((b * 16 + l) as u64);
            }
            S1StateW16::new(n, &bseeds)
        };
        let vec = if parallel && nb > 1 {
            (0..nb).into_par_iter().map(make_b).collect()
        } else {
            (0..nb).map(make_b).collect()
        };
        S1Batches::W16(vec)
    } else {
        let nb = r / 8;
        let make_b = |b: usize| {
            let mut bseeds = [0u64; 8];
            for (l, slot) in bseeds.iter_mut().enumerate() {
                *slot = seed.wrapping_add((b * 8 + l) as u64);
            }
            S1StateW8::new(n, &bseeds)
        };
        let vec = if parallel && nb > 1 {
            (0..nb).into_par_iter().map(make_b).collect()
        } else {
            (0..nb).map(make_b).collect()
        };
        S1Batches::W8(vec)
    };

    let num_words = graph.num_words();
    let (pos_phase, neg_phase): (u16, u16) = if graph.has_fields() {
        (0x0000, 0x8000)
    } else {
        (0x4000, 0xC000)
    };

    if cfg.no_rgcx || r < 2 {
        let mut kw_injected = false;
        if cfg.warm_start_mwpm {
            if let Some(repair) = prepared.torus_repair.as_ref() {
                let rand_frac = cfg.warm_start_random_frac.clamp(0.0, 1.0);
                let n_warm = (((1.0 - rand_frac) * (r as f64)).round() as usize).min(r);
                if n_warm > 0 {
                    kw_injected = prepared.kw_seed_bits.is_some();
                    let ws_jitter_u16: i32 = if cfg.warm_start_jitter_deg > 0.0 {
                        ((cfg.warm_start_jitter_deg * (65536.0 / 360.0)).round() as i32).max(1)
                    } else {
                        0
                    };
                    let kw_seed = prepared.kw_seed_bits.as_deref();
                    match &mut batches {
                        S1Batches::W16(vec) => {
                            let fill_batch = |(b, batch): (usize, &mut S1StateW16)| {
                                let lo = b * 16;
                                if lo >= n_warm {
                                    return;
                                }
                                let hi = (lo + 16).min(n_warm);
                                for idx in lo..hi {
                                    let lane = idx - lo;
                                    if idx == 0 {
                                        if let Some(kw_bits) = kw_seed {
                                            batch.fill_lane(lane, |u| {
                                                let bit = (kw_bits[u >> 6] >> (u & 63)) & 1;
                                                if bit != 0 {
                                                    pos_phase
                                                } else {
                                                    neg_phase
                                                }
                                            });
                                            continue;
                                        }
                                    }
                                    let (sx, sy) = warm_start_seam_coords(
                                        repair.width(),
                                        repair.height(),
                                        repair.winding(),
                                        idx,
                                        n_warm,
                                    );
                                    let raw_bits = project_mwpm_seam_spins(repair, sx, sy);
                                    let bits = prepared.permute_old_bits_to_internal(&raw_bits);
                                    let mut wrng = ChaCha8Rng::seed_from_u64(
                                        seed.wrapping_mul(0xD1B5_4A32_D192_ED03)
                                            .wrapping_add((idx as u64) ^ 0x5741_524D_5354_4152),
                                    );
                                    batch.fill_lane(lane, |u| {
                                        let bit = (bits[u >> 6] >> (u & 63)) & 1;
                                        let base: u16 = if bit != 0 { pos_phase } else { neg_phase };
                                        if ws_jitter_u16 > 0 {
                                            let d = wrng.random_range(-ws_jitter_u16..=ws_jitter_u16)
                                                as i16
                                                as u16;
                                            base.wrapping_add(d)
                                        } else {
                                            base
                                        }
                                    });
                                }
                            };
                            if parallel && vec.len() > 1 {
                                vec.par_iter_mut().enumerate().for_each(fill_batch);
                            } else {
                                for pair in vec.iter_mut().enumerate() {
                                    fill_batch(pair);
                                }
                            }
                        }
                        S1Batches::W8(vec) => {
                            let fill_batch = |(b, batch): (usize, &mut S1StateW8)| {
                                let lo = b * 8;
                                if lo >= n_warm {
                                    return;
                                }
                                let hi = (lo + 8).min(n_warm);
                                for idx in lo..hi {
                                    let lane = idx - lo;
                                    if idx == 0 {
                                        if let Some(kw_bits) = kw_seed {
                                            batch.fill_lane(lane, |u| {
                                                let bit = (kw_bits[u >> 6] >> (u & 63)) & 1;
                                                if bit != 0 {
                                                    pos_phase
                                                } else {
                                                    neg_phase
                                                }
                                            });
                                            continue;
                                        }
                                    }
                                    let (sx, sy) = warm_start_seam_coords(
                                        repair.width(),
                                        repair.height(),
                                        repair.winding(),
                                        idx,
                                        n_warm,
                                    );
                                    let raw_bits = project_mwpm_seam_spins(repair, sx, sy);
                                    let bits = prepared.permute_old_bits_to_internal(&raw_bits);
                                    let mut wrng = ChaCha8Rng::seed_from_u64(
                                        seed.wrapping_mul(0xD1B5_4A32_D192_ED03)
                                            .wrapping_add((idx as u64) ^ 0x5741_524D_5354_4152),
                                    );
                                    batch.fill_lane(lane, |u| {
                                        let bit = (bits[u >> 6] >> (u & 63)) & 1;
                                        let base: u16 = if bit != 0 { pos_phase } else { neg_phase };
                                        if ws_jitter_u16 > 0 {
                                            let d = wrng.random_range(-ws_jitter_u16..=ws_jitter_u16)
                                                as i16
                                                as u16;
                                            base.wrapping_add(d)
                                        } else {
                                            base
                                        }
                                    });
                                }
                            };
                            if parallel && vec.len() > 1 {
                                vec.par_iter_mut().enumerate().for_each(fill_batch);
                            } else {
                                for pair in vec.iter_mut().enumerate() {
                                    fill_batch(pair);
                                }
                            }
                        }
                    }
                }
            }
        }
        if !kw_injected {
            if let Some(kw_bits) = prepared.kw_seed_bits.as_deref() {
                let mut fill_kw = |u: usize| {
                    let bit = (kw_bits[u >> 6] >> (u & 63)) & 1;
                    if bit != 0 {
                        pos_phase
                    } else {
                        neg_phase
                    }
                };
                match &mut batches {
                    S1Batches::W16(vec) => vec[0].fill_lane(0, &mut fill_kw),
                    S1Batches::W8(vec) => vec[0].fill_lane(0, &mut fill_kw),
                }
            }
        }

        let mut replicas: Vec<RgcxReplica<()>> = (0..r)
            .map(|_| RgcxReplica::new(vec![0u64; num_words], i64::MIN, ()))
            .collect();

        let mut timing = TimingSplit::default();
        let pass_stats = RgcxPassStats::default();
        let mut checkpoints = Vec::new();
        let mut first_hit: Option<FirstHit> = None;
        let (mut best_cut_overall, mut best_bits_overall) =
            prepared.initial_kw_incumbent(num_words);

        let mut sweep = 0usize;
        let total_sweeps = cfg.sweeps;
        let mut first_chunk = true;

        while sweep < total_sweeps {
            let step_len = if first_chunk {
                first_chunk = false;
                cfg.warmup_sweeps.max(cfg.interval).min(total_sweeps - sweep)
            } else {
                cfg.interval.min(total_sweeps - sweep)
            };
            sweep += step_len;

            let t0 = Instant::now();
            match &mut batches {
                S1Batches::W16(vec) => {
                    if parallel && vec.len() > 1 {
                        vec.par_iter_mut().for_each(|batch| match coloring {
                            Some(c) => {
                                batch.step_sweeps_with_graph(s1_graph, graph, c, step_len, alpha_rad);
                            }
                            None => {
                                batch.step_sweeps(s1_graph, step_len, alpha_rad);
                            }
                        });
                    } else {
                        for batch in vec.iter_mut() {
                            match coloring {
                                Some(c) => {
                                    batch.step_sweeps_with_graph(
                                        s1_graph, graph, c, step_len, alpha_rad,
                                    );
                                }
                                None => {
                                    batch.step_sweeps(s1_graph, step_len, alpha_rad);
                                }
                            }
                        }
                    }
                }
                S1Batches::W8(vec) => {
                    if parallel && vec.len() > 1 {
                        vec.par_iter_mut().for_each(|batch| match coloring {
                            Some(c) => {
                                batch.step_sweeps_with_graph(s1_graph, graph, c, step_len, alpha_rad);
                            }
                            None => {
                                batch.step_sweeps(s1_graph, step_len, alpha_rad);
                            }
                        });
                    } else {
                        for batch in vec.iter_mut() {
                            match coloring {
                                Some(c) => {
                                    batch.step_sweeps_with_graph(
                                        s1_graph, graph, c, step_len, alpha_rad,
                                    );
                                }
                                None => {
                                    batch.step_sweeps(s1_graph, step_len, alpha_rad);
                                }
                            }
                        }
                    }
                }
            }
            timing.dynamics_s += t0.elapsed().as_secs_f64();

            let t1 = Instant::now();
            match &batches {
                S1Batches::W16(vec) => {
                    let align_batch =
                        |(batch, rep_chunk): (&S1StateW16, &mut [RgcxReplica<()>])| {
                            let [r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15] =
                                rep_chunk
                            else {
                                unreachable!()
                            };
                            let mut b_slices = [
                                r0.bits_mut(),
                                r1.bits_mut(),
                                r2.bits_mut(),
                                r3.bits_mut(),
                                r4.bits_mut(),
                                r5.bits_mut(),
                                r6.bits_mut(),
                                r7.bits_mut(),
                                r8.bits_mut(),
                                r9.bits_mut(),
                                r10.bits_mut(),
                                r11.bits_mut(),
                                r12.bits_mut(),
                                r13.bits_mut(),
                                r14.bits_mut(),
                                r15.bits_mut(),
                            ];
                            let cuts = if graph.has_fields() {
                                batch.binarize_pinned_axis_bits_only(graph, &mut b_slices)
                            } else {
                                batch.align_and_binarize_bisector64_bits_only(graph, &mut b_slices)
                            };
                            for (rep, &cut) in rep_chunk.iter_mut().zip(cuts.iter()) {
                                *rep.bits_cut_mut().1 = cut;
                                rep.clear_lazy_flip();
                            }
                        };
                    if parallel && vec.len() > 1 {
                        vec.par_iter()
                            .zip(replicas.par_chunks_mut(16))
                            .for_each(align_batch);
                    } else {
                        for pair in vec.iter().zip(replicas.chunks_mut(16)) {
                            align_batch(pair);
                        }
                    }
                }
                S1Batches::W8(vec) => {
                    let align_batch =
                        |(batch, rep_chunk): (&S1StateW8, &mut [RgcxReplica<()>])| {
                            let [r0, r1, r2, r3, r4, r5, r6, r7] = rep_chunk else {
                                unreachable!()
                            };
                            let mut b_slices = [
                                r0.bits_mut(),
                                r1.bits_mut(),
                                r2.bits_mut(),
                                r3.bits_mut(),
                                r4.bits_mut(),
                                r5.bits_mut(),
                                r6.bits_mut(),
                                r7.bits_mut(),
                            ];
                            let cuts = if graph.has_fields() {
                                batch.binarize_pinned_axis_bits_only(graph, &mut b_slices)
                            } else {
                                batch.align_and_binarize_bisector64_bits_only(graph, &mut b_slices)
                            };
                            for (rep, &cut) in rep_chunk.iter_mut().zip(cuts.iter()) {
                                *rep.bits_cut_mut().1 = cut;
                                rep.clear_lazy_flip();
                            }
                        };
                    if parallel && vec.len() > 1 {
                        vec.par_iter()
                            .zip(replicas.par_chunks_mut(8))
                            .for_each(align_batch);
                    } else {
                        for pair in vec.iter().zip(replicas.chunks_mut(8)) {
                            align_batch(pair);
                        }
                    }
                }
            }
            timing.align_s += t1.elapsed().as_secs_f64();

            let (post_dyn_best, post_dyn_idx) = best_cut_and_idx(&replicas);
            if post_dyn_best > best_cut_overall {
                best_cut_overall = post_dyn_best;
                best_bits_overall.clear();
                best_bits_overall.extend_from_slice(replicas[post_dyn_idx].bits());
            }
            if first_hit.is_none() {
                if let Some(target) = target_cut {
                    if post_dyn_best >= target {
                        first_hit = Some(FirstHit {
                            sweep,
                            wall_s: t_run.elapsed().as_secs_f64(),
                            source: HitSource::Dynamics,
                        });
                    }
                }
            }

            checkpoints.push(TrialCheckpoint {
                sweep,
                elapsed_s: t_run.elapsed().as_secs_f64(),
                best_cut_post_dynamics: post_dyn_best,
                best_cut_post_rgcx: post_dyn_best,
                mean_clusters_per_pair: 0.0,
            });

            if stop_on_target && first_hit.is_some() {
                break;
            }
        }

        if best_cut_overall == i64::MIN {
            best_cut_overall = graph.calculate_cut_bits(&best_bits_overall);
        }
        timing.total_s = t_run.elapsed().as_secs_f64();
        let best_bits_orig = prepared.into_unpermuted_old_bits(best_bits_overall);
        let cuts: Vec<i64> = replicas.iter().map(|rep| rep.cut()).collect();
        let fingerprint = compute_state_fingerprint(best_cut_overall, &cuts, &best_bits_orig);

        return TrialResult {
            trial_idx,
            seed,
            best_cut: best_cut_overall,
            best_bits: best_bits_orig,
            state_fingerprint: fingerprint,
            first_hit,
            sweeps_executed: sweep,
            rgcx_calls: 0,
            timing,
            pass_stats,
            checkpoints,
        };
    }

    let mut replicas: Vec<RgcxReplica<S1Replica>> = if parallel && r > 1 {
        (0..r)
            .into_par_iter()
            .map(|_| RgcxReplica::new(vec![0u64; num_words], i64::MIN, S1Replica(vec![0u16; n])))
            .collect()
    } else {
        (0..r)
            .map(|_| RgcxReplica::new(vec![0u64; num_words], i64::MIN, S1Replica(vec![0u16; n])))
            .collect()
    };

    let mut kw_injected = false;
    if cfg.warm_start_mwpm {
        if let Some(repair) = prepared.torus_repair.as_ref() {
            let rand_frac = cfg.warm_start_random_frac.clamp(0.0, 1.0);
            let n_warm = (((1.0 - rand_frac) * (r as f64)).round() as usize).min(r);
            if n_warm > 0 {
                kw_injected = prepared.kw_seed_bits.is_some();
                let ws_jitter_u16: i32 = if cfg.warm_start_jitter_deg > 0.0 {
                    ((cfg.warm_start_jitter_deg * (65536.0 / 360.0)).round() as i32).max(1)
                } else {
                    0
                };
                match &batches {
                    S1Batches::W16(vec) => {
                        if n_warm % 16 != 0 {
                            let b_partial = n_warm / 16;
                            let lo = b_partial * 16;
                            let [r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15] =
                                &mut replicas[lo..lo + 16]
                            else {
                                unreachable!()
                            };
                            let mut dst_slices = [
                                r0.state_mut().0.as_mut_slice(),
                                r1.state_mut().0.as_mut_slice(),
                                r2.state_mut().0.as_mut_slice(),
                                r3.state_mut().0.as_mut_slice(),
                                r4.state_mut().0.as_mut_slice(),
                                r5.state_mut().0.as_mut_slice(),
                                r6.state_mut().0.as_mut_slice(),
                                r7.state_mut().0.as_mut_slice(),
                                r8.state_mut().0.as_mut_slice(),
                                r9.state_mut().0.as_mut_slice(),
                                r10.state_mut().0.as_mut_slice(),
                                r11.state_mut().0.as_mut_slice(),
                                r12.state_mut().0.as_mut_slice(),
                                r13.state_mut().0.as_mut_slice(),
                                r14.state_mut().0.as_mut_slice(),
                                r15.state_mut().0.as_mut_slice(),
                            ];
                            vec[b_partial].unpack_into(&mut dst_slices);
                        }
                    }
                    S1Batches::W8(vec) => {
                        if n_warm % 8 != 0 {
                            let b_partial = n_warm / 8;
                            let lo = b_partial * 8;
                            let [r0, r1, r2, r3, r4, r5, r6, r7] = &mut replicas[lo..lo + 8] else {
                                unreachable!()
                            };
                            let mut dst_slices = [
                                r0.state_mut().0.as_mut_slice(),
                                r1.state_mut().0.as_mut_slice(),
                                r2.state_mut().0.as_mut_slice(),
                                r3.state_mut().0.as_mut_slice(),
                                r4.state_mut().0.as_mut_slice(),
                                r5.state_mut().0.as_mut_slice(),
                                r6.state_mut().0.as_mut_slice(),
                                r7.state_mut().0.as_mut_slice(),
                            ];
                            vec[b_partial].unpack_into(&mut dst_slices);
                        }
                    }
                }

                let kw_seed = prepared.kw_seed_bits.as_deref();
                let init_warm = |idx: usize, rep: &mut RgcxReplica<S1Replica>| {
                    if idx == 0 {
                        if let Some(kw_bits) = kw_seed {
                            for (u, phase_slot) in rep.state_mut().0.iter_mut().enumerate() {
                                let bit = (kw_bits[u >> 6] >> (u & 63)) & 1;
                                *phase_slot = if bit != 0 { pos_phase } else { neg_phase };
                            }
                            return;
                        }
                    }
                    let (sx, sy) = warm_start_seam_coords(
                        repair.width(),
                        repair.height(),
                        repair.winding(),
                        idx,
                        n_warm,
                    );
                    let raw_bits = project_mwpm_seam_spins(repair, sx, sy);
                    let bits = prepared.permute_old_bits_to_internal(&raw_bits);
                    let mut wrng = ChaCha8Rng::seed_from_u64(
                        seed.wrapping_mul(0xD1B5_4A32_D192_ED03)
                            .wrapping_add((idx as u64) ^ 0x5741_524D_5354_4152),
                    );
                    for (u, phase_slot) in rep.state_mut().0.iter_mut().enumerate() {
                        let bit = (bits[u >> 6] >> (u & 63)) & 1;
                        let base: u16 = if bit != 0 { pos_phase } else { neg_phase };
                        *phase_slot = if ws_jitter_u16 > 0 {
                            let d = wrng.random_range(-ws_jitter_u16..=ws_jitter_u16) as i16 as u16;
                            base.wrapping_add(d)
                        } else {
                            base
                        };
                    }
                };

                if parallel && n_warm > 1 {
                    replicas[..n_warm]
                        .par_iter_mut()
                        .enumerate()
                        .for_each(|(idx, rep)| init_warm(idx, rep));
                } else {
                    for (idx, rep) in replicas[..n_warm].iter_mut().enumerate() {
                        init_warm(idx, rep);
                    }
                }

                let mut warm_dirty = vec![false; r];
                for flag in warm_dirty.iter_mut().take(n_warm) {
                    *flag = true;
                }
                pack_s1_batches(&mut batches, &replicas, Some(&warm_dirty), parallel);
            }
        }
    }
    if !kw_injected {
        if let Some(kw_bits) = prepared.kw_seed_bits.as_deref() {
            match &mut batches {
                S1Batches::W16(vec) => {
                    let [r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15] =
                        &mut replicas[..16]
                    else {
                        unreachable!()
                    };
                    let mut dst_slices = [
                        r0.state_mut().0.as_mut_slice(),
                        r1.state_mut().0.as_mut_slice(),
                        r2.state_mut().0.as_mut_slice(),
                        r3.state_mut().0.as_mut_slice(),
                        r4.state_mut().0.as_mut_slice(),
                        r5.state_mut().0.as_mut_slice(),
                        r6.state_mut().0.as_mut_slice(),
                        r7.state_mut().0.as_mut_slice(),
                        r8.state_mut().0.as_mut_slice(),
                        r9.state_mut().0.as_mut_slice(),
                        r10.state_mut().0.as_mut_slice(),
                        r11.state_mut().0.as_mut_slice(),
                        r12.state_mut().0.as_mut_slice(),
                        r13.state_mut().0.as_mut_slice(),
                        r14.state_mut().0.as_mut_slice(),
                        r15.state_mut().0.as_mut_slice(),
                    ];
                    vec[0].unpack_into(&mut dst_slices);
                    for (u, phase_slot) in replicas[0].state_mut().0.iter_mut().enumerate() {
                        let bit = (kw_bits[u >> 6] >> (u & 63)) & 1;
                        *phase_slot = if bit != 0 { pos_phase } else { neg_phase };
                    }
                    let src: [&[u16]; 16] = [
                        replicas[0].state().0.as_slice(),
                        replicas[1].state().0.as_slice(),
                        replicas[2].state().0.as_slice(),
                        replicas[3].state().0.as_slice(),
                        replicas[4].state().0.as_slice(),
                        replicas[5].state().0.as_slice(),
                        replicas[6].state().0.as_slice(),
                        replicas[7].state().0.as_slice(),
                        replicas[8].state().0.as_slice(),
                        replicas[9].state().0.as_slice(),
                        replicas[10].state().0.as_slice(),
                        replicas[11].state().0.as_slice(),
                        replicas[12].state().0.as_slice(),
                        replicas[13].state().0.as_slice(),
                        replicas[14].state().0.as_slice(),
                        replicas[15].state().0.as_slice(),
                    ];
                    vec[0].pack_from(&src);
                }
                S1Batches::W8(vec) => {
                    let [r0, r1, r2, r3, r4, r5, r6, r7] = &mut replicas[..8] else {
                        unreachable!()
                    };
                    let mut dst_slices = [
                        r0.state_mut().0.as_mut_slice(),
                        r1.state_mut().0.as_mut_slice(),
                        r2.state_mut().0.as_mut_slice(),
                        r3.state_mut().0.as_mut_slice(),
                        r4.state_mut().0.as_mut_slice(),
                        r5.state_mut().0.as_mut_slice(),
                        r6.state_mut().0.as_mut_slice(),
                        r7.state_mut().0.as_mut_slice(),
                    ];
                    vec[0].unpack_into(&mut dst_slices);
                    for (u, phase_slot) in replicas[0].state_mut().0.iter_mut().enumerate() {
                        let bit = (kw_bits[u >> 6] >> (u & 63)) & 1;
                        *phase_slot = if bit != 0 { pos_phase } else { neg_phase };
                    }
                    let src: [&[u16]; 8] = [
                        replicas[0].state().0.as_slice(),
                        replicas[1].state().0.as_slice(),
                        replicas[2].state().0.as_slice(),
                        replicas[3].state().0.as_slice(),
                        replicas[4].state().0.as_slice(),
                        replicas[5].state().0.as_slice(),
                        replicas[6].state().0.as_slice(),
                        replicas[7].state().0.as_slice(),
                    ];
                    vec[0].pack_from(&src);
                }
            }
        }
    }

    let mut engine: Option<RgcxEngine<S1Replica>> = None;
    let mut timing = TimingSplit::default();
    let mut pass_stats = RgcxPassStats::default();
    let mut checkpoints = Vec::new();
    let mut first_hit: Option<FirstHit> = None;
    let (mut best_cut_overall, mut best_bits_overall) = prepared.initial_kw_incumbent(num_words);
    let mut rgcx_calls = 0usize;

    let mut sweep = 0usize;
    let total_sweeps = cfg.sweeps;
    let mut first_chunk = true;

    while sweep < total_sweeps {
        let step_len = if first_chunk {
            first_chunk = false;
            cfg.warmup_sweeps.max(cfg.interval).min(total_sweeps - sweep)
        } else {
            cfg.interval.min(total_sweeps - sweep)
        };
        sweep += step_len;

        let t0 = Instant::now();
        match &mut batches {
            S1Batches::W16(vec) => {
                if parallel && vec.len() > 1 {
                    vec.par_iter_mut().for_each(|batch| match coloring {
                        Some(c) => {
                            batch.step_sweeps_with_graph(s1_graph, graph, c, step_len, alpha_rad);
                        }
                        None => {
                            batch.step_sweeps(s1_graph, step_len, alpha_rad);
                        }
                    });
                } else {
                    for batch in vec.iter_mut() {
                        match coloring {
                            Some(c) => {
                                batch.step_sweeps_with_graph(
                                    s1_graph, graph, c, step_len, alpha_rad,
                                );
                            }
                            None => {
                                batch.step_sweeps(s1_graph, step_len, alpha_rad);
                            }
                        }
                    }
                }
            }
            S1Batches::W8(vec) => {
                if parallel && vec.len() > 1 {
                    vec.par_iter_mut().for_each(|batch| match coloring {
                        Some(c) => {
                            batch.step_sweeps_with_graph(s1_graph, graph, c, step_len, alpha_rad);
                        }
                        None => {
                            batch.step_sweeps(s1_graph, step_len, alpha_rad);
                        }
                    });
                } else {
                    for batch in vec.iter_mut() {
                        match coloring {
                            Some(c) => {
                                batch.step_sweeps_with_graph(
                                    s1_graph, graph, c, step_len, alpha_rad,
                                );
                            }
                            None => {
                                batch.step_sweeps(s1_graph, step_len, alpha_rad);
                            }
                        }
                    }
                }
            }
        }
        timing.dynamics_s += t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        match &batches {
            S1Batches::W16(vec) => {
                let align_batch =
                    |(batch, rep_chunk): (&S1StateW16, &mut [RgcxReplica<S1Replica>])| {
                        let [r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15] =
                            rep_chunk
                        else {
                            unreachable!()
                        };
                        let (b0, p0) = r0.bits_and_state_mut();
                        let (b1, p1) = r1.bits_and_state_mut();
                        let (b2, p2) = r2.bits_and_state_mut();
                        let (b3, p3) = r3.bits_and_state_mut();
                        let (b4, p4) = r4.bits_and_state_mut();
                        let (b5, p5) = r5.bits_and_state_mut();
                        let (b6, p6) = r6.bits_and_state_mut();
                        let (b7, p7) = r7.bits_and_state_mut();
                        let (b8, p8) = r8.bits_and_state_mut();
                        let (b9, p9) = r9.bits_and_state_mut();
                        let (b10, p10) = r10.bits_and_state_mut();
                        let (b11, p11) = r11.bits_and_state_mut();
                        let (b12, p12) = r12.bits_and_state_mut();
                        let (b13, p13) = r13.bits_and_state_mut();
                        let (b14, p14) = r14.bits_and_state_mut();
                        let (b15, p15) = r15.bits_and_state_mut();
                        let mut p_slices = [
                            p0.0.as_mut_slice(),
                            p1.0.as_mut_slice(),
                            p2.0.as_mut_slice(),
                            p3.0.as_mut_slice(),
                            p4.0.as_mut_slice(),
                            p5.0.as_mut_slice(),
                            p6.0.as_mut_slice(),
                            p7.0.as_mut_slice(),
                            p8.0.as_mut_slice(),
                            p9.0.as_mut_slice(),
                            p10.0.as_mut_slice(),
                            p11.0.as_mut_slice(),
                            p12.0.as_mut_slice(),
                            p13.0.as_mut_slice(),
                            p14.0.as_mut_slice(),
                            p15.0.as_mut_slice(),
                        ];
                        let mut b_slices = [
                            b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15,
                        ];
                        let cuts = if graph.has_fields() {
                            batch.unpack_and_binarize_pinned_axis(
                                graph,
                                &mut p_slices,
                                &mut b_slices,
                            )
                        } else {
                            batch.align_and_binarize_bisector64(graph, &mut p_slices, &mut b_slices)
                        };
                        for (rep, &cut) in rep_chunk.iter_mut().zip(cuts.iter()) {
                            *rep.bits_cut_mut().1 = cut;
                            rep.clear_lazy_flip();
                        }
                    };
                if parallel && vec.len() > 1 {
                    vec.par_iter()
                        .zip(replicas.par_chunks_mut(16))
                        .for_each(align_batch);
                } else {
                    for pair in vec.iter().zip(replicas.chunks_mut(16)) {
                        align_batch(pair);
                    }
                }
            }
            S1Batches::W8(vec) => {
                let align_batch =
                    |(batch, rep_chunk): (&S1StateW8, &mut [RgcxReplica<S1Replica>])| {
                        let [r0, r1, r2, r3, r4, r5, r6, r7] = rep_chunk else {
                            unreachable!()
                        };
                        let (b0, p0) = r0.bits_and_state_mut();
                        let (b1, p1) = r1.bits_and_state_mut();
                        let (b2, p2) = r2.bits_and_state_mut();
                        let (b3, p3) = r3.bits_and_state_mut();
                        let (b4, p4) = r4.bits_and_state_mut();
                        let (b5, p5) = r5.bits_and_state_mut();
                        let (b6, p6) = r6.bits_and_state_mut();
                        let (b7, p7) = r7.bits_and_state_mut();
                        let mut p_slices = [
                            p0.0.as_mut_slice(),
                            p1.0.as_mut_slice(),
                            p2.0.as_mut_slice(),
                            p3.0.as_mut_slice(),
                            p4.0.as_mut_slice(),
                            p5.0.as_mut_slice(),
                            p6.0.as_mut_slice(),
                            p7.0.as_mut_slice(),
                        ];
                        let mut b_slices = [b0, b1, b2, b3, b4, b5, b6, b7];
                        let cuts = if graph.has_fields() {
                            batch.unpack_and_binarize_pinned_axis(
                                graph,
                                &mut p_slices,
                                &mut b_slices,
                            )
                        } else {
                            batch.align_and_binarize_bisector64(graph, &mut p_slices, &mut b_slices)
                        };
                        for (rep, &cut) in rep_chunk.iter_mut().zip(cuts.iter()) {
                            *rep.bits_cut_mut().1 = cut;
                            rep.clear_lazy_flip();
                        }
                    };
                if parallel && vec.len() > 1 {
                    vec.par_iter()
                        .zip(replicas.par_chunks_mut(8))
                        .for_each(align_batch);
                } else {
                    for pair in vec.iter().zip(replicas.chunks_mut(8)) {
                        align_batch(pair);
                    }
                }
            }
        }
        timing.align_s += t1.elapsed().as_secs_f64();

        let (post_dyn_best, post_dyn_idx) = best_cut_and_idx(&replicas);
        if post_dyn_best > best_cut_overall {
            best_cut_overall = post_dyn_best;
            best_bits_overall.clear();
            best_bits_overall.extend_from_slice(replicas[post_dyn_idx].bits());
        }
        if first_hit.is_none() {
            if let Some(target) = target_cut {
                if post_dyn_best >= target {
                    first_hit = Some(FirstHit {
                        sweep,
                        wall_s: t_run.elapsed().as_secs_f64(),
                        source: HitSource::Dynamics,
                    });
                }
            }
        }

        let mut cur_pass = RgcxPassStats::default();
        let mut effects: Vec<ReplicaEffect> = Vec::new();
        if !(cfg.no_rgcx || r < 2 || (stop_on_target && first_hit.is_some())) {
            let eng = engine.get_or_insert_with(|| RgcxEngine::new(graph, r, parallel));
            let t2 = Instant::now();
            let (ps, eff) = eng.run_pass_with_continuous(
                graph,
                &mut replicas,
                parallel,
                cfg.pair_schedule,
                sweep < total_sweeps,
            );
            cur_pass = ps;
            effects = eff;
            rgcx_calls += 1;
            pass_stats.accumulate(cur_pass);
            timing.rgcx_s += t2.elapsed().as_secs_f64();
        }

        let (post_rgcx_best, post_rgcx_idx) = best_cut_and_idx(&replicas);
        if post_rgcx_best > best_cut_overall {
            best_cut_overall = post_rgcx_best;
            best_bits_overall.clear();
            best_bits_overall.extend_from_slice(replicas[post_rgcx_idx].bits());
        }
        if first_hit.is_none() {
            if let Some(target) = target_cut {
                if post_rgcx_best >= target {
                    first_hit = Some(FirstHit {
                        sweep,
                        wall_s: t_run.elapsed().as_secs_f64(),
                        source: HitSource::Rgcx,
                    });
                }
            }
        }

        let cl_per_pair = if cur_pass.total_pairs > 0 {
            (cur_pass.total_clusters as f64) / (cur_pass.total_pairs as f64)
        } else {
            0.0
        };
        checkpoints.push(TrialCheckpoint {
            sweep,
            elapsed_s: t_run.elapsed().as_secs_f64(),
            best_cut_post_dynamics: post_dyn_best,
            best_cut_post_rgcx: post_rgcx_best,
            mean_clusters_per_pair: cl_per_pair,
        });

        if stop_on_target && first_hit.is_some() {
            break;
        }

        if sweep < total_sweeps && !cfg.no_rgcx && cur_pass.exchanged_clusters > 0 {
            let t3 = Instant::now();
            let dirty_flags: Vec<bool> = effects.iter().map(|e| e.needs_repack()).collect();
            pack_s1_batches(&mut batches, &replicas, Some(&dirty_flags), parallel);
            timing.align_s += t3.elapsed().as_secs_f64();
        }
    }

    if best_cut_overall == i64::MIN {
        best_cut_overall = graph.calculate_cut_bits(&best_bits_overall);
    }
    timing.total_s = t_run.elapsed().as_secs_f64();
    let best_bits_orig = prepared.into_unpermuted_old_bits(best_bits_overall);
    let cuts: Vec<i64> = replicas.iter().map(|rep| rep.cut()).collect();
    let fingerprint = compute_state_fingerprint(best_cut_overall, &cuts, &best_bits_orig);

    TrialResult {
        trial_idx,
        seed,
        best_cut: best_cut_overall,
        best_bits: best_bits_orig,
        state_fingerprint: fingerprint,
        first_hit,
        sweeps_executed: sweep,
        rgcx_calls,
        timing,
        pass_stats,
        checkpoints,
    }
}

enum S3F64Batches {
    W4(Vec<S3StateF64W4>),
    W2(Vec<S3StateF64>),
}

#[allow(clippy::too_many_arguments)]
fn run_s3_f32_w8_trial(
    prepared: &PreparedSolver,
    s3_graph: &S3ColorGraph,
    coloring: &VertexColoring,
    cfg: &SolveConfig,
    retraction: S3RetractionMode,
    trial_idx: usize,
    seed: u64,
    target_cut: Option<i64>,
    stop_on_target: bool,
    parallel: bool,
) -> TrialResult {
    let t_run = Instant::now();
    let graph = &prepared.graph;
    let n = graph.num_nodes();
    let r = cfg.replicas;
    let num_words = graph.num_words();
    let alpha_rad = cfg.alpha_deg.to_radians();

    let batch_specs = decompose_s3_f32_batches(r);
    let num_batches = batch_specs.len();
    let make_batch = |&(start, width): &(usize, usize)| {
        let mut s = [0u64; 8];
        for (l, slot) in s.iter_mut().take(width).enumerate() {
            *slot = seed.wrapping_add((start + l) as u64);
        }
        S3F32Batch::new_with_width(width, n, &s[..width])
    };
    let mut batches: Vec<S3F32Batch> = if parallel && num_batches > 1 {
        batch_specs.par_iter().map(make_batch).collect()
    } else {
        batch_specs.iter().map(make_batch).collect()
    };

    if let Some(kw_bits) = prepared.kw_seed_bits.as_deref() {
        batches[0].fill_lane_f32(0, |u| {
            let bit = (kw_bits[u >> 6] >> (u & 63)) & 1;
            if bit != 0 {
                [1.0_f32, 0.0, 0.0, 0.0]
            } else {
                [-1.0_f32, 0.0, 0.0, 0.0]
            }
        });
        if r >= 2 {
            let jitter_rad = 5.0_f64.to_radians();
            let cos_j = jitter_rad.cos();
            let sin_j = jitter_rad.sin();
            let mut wrng = ChaCha8Rng::seed_from_u64(
                seed.wrapping_mul(0xD1B5_4A32_D192_ED03) ^ 0x4B57_5333_5345_4544,
            );
            batches[0].fill_lane_f32(1, |u| {
                let bit = (kw_bits[u >> 6] >> (u & 63)) & 1;
                let sgn = if bit != 0 { 1.0 } else { -1.0 };
                let x1 = wrng.random_range(-1.0_f64..1.0_f64);
                let x2 = wrng.random_range(-1.0_f64..1.0_f64);
                let x3 = wrng.random_range(-1.0_f64..1.0_f64);
                let n2 = x1 * x1 + x2 * x2 + x3 * x3;
                let (d1, d2, d3) = if n2 > 1e-18 {
                    let inv = sin_j / n2.sqrt();
                    (x1 * inv, x2 * inv, x3 * inv)
                } else {
                    (sin_j, 0.0, 0.0)
                };
                [(sgn * cos_j) as f32, d1 as f32, d2 as f32, d3 as f32]
            });
        }
    }

    let mut timing = TimingSplit::default();
    let mut pass_stats = RgcxPassStats::default();
    let mut checkpoints = Vec::new();
    let mut first_hit: Option<FirstHit> = None;
    let (mut best_cut_overall, mut best_bits_overall) = prepared.initial_kw_incumbent(num_words);
    let mut rgcx_calls = 0usize;

    let mut sweep = 0usize;
    let total_sweeps = cfg.sweeps;
    let mut first_chunk = true;
    let mut pass_idx = 0usize;
    let s3_rc = cfg.s3_random_cuts;

    if cfg.no_rgcx || r < 2 {
        let mut replicas: Vec<RgcxReplica<()>> = (0..r)
            .map(|_| RgcxReplica::new(vec![0u64; num_words], i64::MIN, ()))
            .collect();
        let max_w = s3_f32_max_batch_width(r);
        let mut batch_scratches: Vec<S3AlignScratch> =
            (0..max_w).map(|_| S3AlignScratch::default()).collect();

        while sweep < total_sweeps {
            let step_len = if first_chunk {
                first_chunk = false;
                cfg.warmup_sweeps.max(cfg.interval).min(total_sweeps - sweep)
            } else {
                cfg.interval.min(total_sweeps - sweep)
            };
            sweep += step_len;

            let t0 = Instant::now();
            if parallel && batches.len() > 1 {
                batches.par_iter_mut().for_each(|b| {
                    b.step_sweeps(
                        graph,
                        Some(coloring),
                        s3_graph,
                        step_len,
                        alpha_rad,
                        retraction,
                    );
                });
            } else {
                for b in batches.iter_mut() {
                    b.step_sweeps(
                        graph,
                        Some(coloring),
                        s3_graph,
                        step_len,
                        alpha_rad,
                        retraction,
                    );
                }
            }
            timing.dynamics_s += t0.elapsed().as_secs_f64();

            let t1 = Instant::now();
            for (batch, &(start, width)) in batches.iter().zip(batch_specs.iter()) {
                let mut seeds = [0u64; 8];
                for (l, slot) in seeds.iter_mut().take(width).enumerate() {
                    *slot = derive_s3_align_seed(seed, pass_idx, start + l);
                }
                batch.align_ro(
                    graph,
                    &mut replicas[start..start + width],
                    &seeds[..width],
                    s3_rc,
                    &mut batch_scratches[..width],
                    parallel,
                );
            }
            timing.align_s += t1.elapsed().as_secs_f64();

            let (post_dyn_best, post_dyn_idx) = best_cut_and_idx(&replicas);
            if post_dyn_best > best_cut_overall {
                best_cut_overall = post_dyn_best;
                best_bits_overall.clear();
                best_bits_overall.extend_from_slice(replicas[post_dyn_idx].bits());
            }
            if first_hit.is_none() {
                if let Some(target) = target_cut {
                    if post_dyn_best >= target {
                        first_hit = Some(FirstHit {
                            sweep,
                            wall_s: t_run.elapsed().as_secs_f64(),
                            source: HitSource::Dynamics,
                        });
                    }
                }
            }

            checkpoints.push(TrialCheckpoint {
                sweep,
                elapsed_s: t_run.elapsed().as_secs_f64(),
                best_cut_post_dynamics: post_dyn_best,
                best_cut_post_rgcx: post_dyn_best,
                mean_clusters_per_pair: 0.0,
            });

            if stop_on_target && first_hit.is_some() {
                break;
            }
            pass_idx += 1;
        }

        if best_cut_overall == i64::MIN {
            best_cut_overall = graph.calculate_cut_bits(&best_bits_overall);
        }
        timing.total_s = t_run.elapsed().as_secs_f64();
        let best_bits_orig = prepared.into_unpermuted_old_bits(best_bits_overall);
        let cuts: Vec<i64> = replicas.iter().map(|rep| rep.cut()).collect();
        let fingerprint = compute_state_fingerprint(best_cut_overall, &cuts, &best_bits_orig);

        return TrialResult {
            trial_idx,
            seed,
            best_cut: best_cut_overall,
            best_bits: best_bits_orig,
            state_fingerprint: fingerprint,
            first_hit,
            sweeps_executed: sweep,
            rgcx_calls,
            timing,
            pass_stats,
            checkpoints,
        };
    }

    let mut replicas: Vec<RgcxReplica<S3ReplicaF32>> = if parallel && r > 1 {
        (0..r)
            .into_par_iter()
            .map(|_| {
                RgcxReplica::new(
                    vec![0u64; num_words],
                    i64::MIN,
                    S3ReplicaF32(vec![[0.0_f32; 4]; n]),
                )
            })
            .collect()
    } else {
        (0..r)
            .map(|_| {
                RgcxReplica::new(
                    vec![0u64; num_words],
                    i64::MIN,
                    S3ReplicaF32(vec![[0.0_f32; 4]; n]),
                )
            })
            .collect()
    };

    let mut engine: Option<RgcxEngine<S3ReplicaF32>> = None;
    let align_cap = if parallel {
        rayon::current_num_threads().min(r).max(1)
    } else {
        1
    };
    let align_pool = ScratchPool::new((0..align_cap).map(|_| S3AlignScratch::default()).collect());

    while sweep < total_sweeps {
        let step_len = if first_chunk {
            first_chunk = false;
            cfg.warmup_sweeps.max(cfg.interval).min(total_sweeps - sweep)
        } else {
            cfg.interval.min(total_sweeps - sweep)
        };
        sweep += step_len;

        let t0 = Instant::now();
        if parallel && batches.len() > 1 {
            batches.par_iter_mut().for_each(|b| {
                b.step_sweeps(
                    graph,
                    Some(coloring),
                    s3_graph,
                    step_len,
                    alpha_rad,
                    retraction,
                );
            });
        } else {
            for b in batches.iter_mut() {
                b.step_sweeps(
                    graph,
                    Some(coloring),
                    s3_graph,
                    step_len,
                    alpha_rad,
                    retraction,
                );
            }
        }
        timing.dynamics_s += t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        {
            let mut rem = replicas.as_mut_slice();
            let mut rep_slices: Vec<&mut [RgcxReplica<S3ReplicaF32>]> =
                Vec::with_capacity(num_batches);
            for &(_, width) in &batch_specs {
                let (head, tail) = rem.split_at_mut(width);
                rep_slices.push(head);
                rem = tail;
            }
            let unpack_batch =
                |(batch, rep_chunk): (&S3F32Batch, &mut &mut [RgcxReplica<S3ReplicaF32>])| {
                    let mut dst: [&mut [[f32; 4]]; 8] = Default::default();
                    let count = rep_chunk.len();
                    for (slot, rep) in dst.iter_mut().zip(rep_chunk.iter_mut()) {
                        *slot = rep.state_mut().0.as_mut_slice();
                    }
                    batch.unpack_into_f32(&mut dst[..count]);
                };
            if parallel && batches.len() > 1 {
                batches
                    .par_iter()
                    .zip(rep_slices.par_iter_mut())
                    .for_each(unpack_batch);
            } else {
                for pair in batches.iter().zip(rep_slices.iter_mut()) {
                    unpack_batch(pair);
                }
            }
        }

        if parallel && r > 1 {
            replicas.par_iter_mut().enumerate().for_each_init(
                || align_pool.checkout(S3AlignScratch::default),
                |scratch, (rep_idx, rep)| {
                    let mut rng = ChaCha8Rng::seed_from_u64(derive_s3_align_seed(
                        seed, pass_idx, rep_idx,
                    ));
                    align_and_binarize_s3_emergent_plane_f32(graph, rep, s3_rc, &mut rng, scratch);
                },
            );
        } else {
            let mut scratch = align_pool.checkout(S3AlignScratch::default);
            for (rep_idx, rep) in replicas.iter_mut().enumerate() {
                let mut rng =
                    ChaCha8Rng::seed_from_u64(derive_s3_align_seed(seed, pass_idx, rep_idx));
                align_and_binarize_s3_emergent_plane_f32(graph, rep, s3_rc, &mut rng, &mut scratch);
            }
        }
        timing.align_s += t1.elapsed().as_secs_f64();

        let (post_dyn_best, post_dyn_idx) = best_cut_and_idx(&replicas);
        if post_dyn_best > best_cut_overall {
            best_cut_overall = post_dyn_best;
            best_bits_overall.clear();
            best_bits_overall.extend_from_slice(replicas[post_dyn_idx].bits());
        }
        if first_hit.is_none() {
            if let Some(target) = target_cut {
                if post_dyn_best >= target {
                    first_hit = Some(FirstHit {
                        sweep,
                        wall_s: t_run.elapsed().as_secs_f64(),
                        source: HitSource::Dynamics,
                    });
                }
            }
        }

        let mut cur_pass = RgcxPassStats::default();
        let mut effects: Vec<ReplicaEffect> = Vec::new();
        if !(stop_on_target && first_hit.is_some()) {
            let eng = engine.get_or_insert_with(|| RgcxEngine::new(graph, r, parallel));
            let t2 = Instant::now();
            let (ps, eff) = eng.run_pass_with_continuous(
                graph,
                &mut replicas,
                parallel,
                cfg.pair_schedule,
                sweep < total_sweeps,
            );
            cur_pass = ps;
            effects = eff;
            rgcx_calls += 1;
            pass_stats.accumulate(cur_pass);
            timing.rgcx_s += t2.elapsed().as_secs_f64();
        }

        let (post_rgcx_best, post_rgcx_idx) = best_cut_and_idx(&replicas);
        if post_rgcx_best > best_cut_overall {
            best_cut_overall = post_rgcx_best;
            best_bits_overall.clear();
            best_bits_overall.extend_from_slice(replicas[post_rgcx_idx].bits());
        }
        if first_hit.is_none() {
            if let Some(target) = target_cut {
                if post_rgcx_best >= target {
                    first_hit = Some(FirstHit {
                        sweep,
                        wall_s: t_run.elapsed().as_secs_f64(),
                        source: HitSource::Rgcx,
                    });
                }
            }
        }

        let cl_per_pair = if cur_pass.total_pairs > 0 {
            (cur_pass.total_clusters as f64) / (cur_pass.total_pairs as f64)
        } else {
            0.0
        };
        checkpoints.push(TrialCheckpoint {
            sweep,
            elapsed_s: t_run.elapsed().as_secs_f64(),
            best_cut_post_dynamics: post_dyn_best,
            best_cut_post_rgcx: post_rgcx_best,
            mean_clusters_per_pair: cl_per_pair,
        });

        if stop_on_target && first_hit.is_some() {
            break;
        }

        if sweep < total_sweeps && cur_pass.exchanged_clusters > 0 {
            let t3 = Instant::now();
            let rep_slices: Vec<&[RgcxReplica<S3ReplicaF32>]> = batch_specs
                .iter()
                .map(|&(start, width)| &replicas[start..start + width])
                .collect();
            let pack_batch = |batch: &mut S3F32Batch,
                              start: usize,
                              width: usize,
                              rep_chunk: &[RgcxReplica<S3ReplicaF32>]| {
                if !effects[start..start + width].iter().any(|e| e.needs_repack()) {
                    return;
                }
                let mut src: [&[[f32; 4]]; 8] = [&[]; 8];
                for (slot, rep) in src.iter_mut().zip(rep_chunk.iter()) {
                    *slot = rep.state().0.as_slice();
                }
                batch.pack_from_f32(&src[..width]);
            };
            if parallel && batches.len() > 1 {
                batches
                    .par_iter_mut()
                    .zip(batch_specs.par_iter())
                    .zip(rep_slices.par_iter())
                    .for_each(|((batch, &(start, width)), rep_chunk)| {
                        pack_batch(batch, start, width, rep_chunk);
                    });
            } else {
                for ((batch, &(start, width)), rep_chunk) in batches
                    .iter_mut()
                    .zip(batch_specs.iter())
                    .zip(rep_slices.iter())
                {
                    pack_batch(batch, start, width, rep_chunk);
                }
            }
            timing.align_s += t3.elapsed().as_secs_f64();
        }
        pass_idx += 1;
    }

    if best_cut_overall == i64::MIN {
        best_cut_overall = graph.calculate_cut_bits(&best_bits_overall);
    }
    timing.total_s = t_run.elapsed().as_secs_f64();
    let best_bits_orig = prepared.into_unpermuted_old_bits(best_bits_overall);
    let cuts: Vec<i64> = replicas.iter().map(|rep| rep.cut()).collect();
    let fingerprint = compute_state_fingerprint(best_cut_overall, &cuts, &best_bits_orig);

    TrialResult {
        trial_idx,
        seed,
        best_cut: best_cut_overall,
        best_bits: best_bits_orig,
        state_fingerprint: fingerprint,
        first_hit,
        sweeps_executed: sweep,
        rgcx_calls,
        timing,
        pass_stats,
        checkpoints,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_s3_f64_trial(
    prepared: &PreparedSolver,
    s3_graph: &S3ColorGraph,
    coloring: &VertexColoring,
    cfg: &SolveConfig,
    trial_idx: usize,
    seed: u64,
    target_cut: Option<i64>,
    stop_on_target: bool,
    parallel: bool,
) -> TrialResult {
    let t_run = Instant::now();
    let graph = &prepared.graph;
    let n = graph.num_nodes();
    let r = cfg.replicas;
    let num_words = graph.num_words();
    let alpha_rad = cfg.alpha_deg.to_radians();

    let mut batches = if r % 4 == 0 {
        let nb = r / 4;
        let make_b = |b: usize| {
            let s = [
                seed.wrapping_add((b * 4) as u64),
                seed.wrapping_add((b * 4 + 1) as u64),
                seed.wrapping_add((b * 4 + 2) as u64),
                seed.wrapping_add((b * 4 + 3) as u64),
            ];
            S3StateF64W4::new(n, &s)
        };
        let vec = if parallel && nb > 1 {
            (0..nb).into_par_iter().map(make_b).collect()
        } else {
            (0..nb).map(make_b).collect()
        };
        S3F64Batches::W4(vec)
    } else {
        let nb = r / 2;
        let make_b = |b: usize| {
            let s = [
                seed.wrapping_add((b * 2) as u64),
                seed.wrapping_add((b * 2 + 1) as u64),
            ];
            S3StateF64::new(n, &s)
        };
        let vec = if parallel && nb > 1 {
            (0..nb).into_par_iter().map(make_b).collect()
        } else {
            (0..nb).map(make_b).collect()
        };
        S3F64Batches::W2(vec)
    };

    if cfg.no_rgcx || r < 2 {
        if let Some(kw_bits) = prepared.kw_seed_bits.as_deref() {
            let fill0 = |u: usize| {
                let bit = (kw_bits[u >> 6] >> (u & 63)) & 1;
                if bit != 0 {
                    [1.0, 0.0, 0.0, 0.0]
                } else {
                    [-1.0, 0.0, 0.0, 0.0]
                }
            };
            match &mut batches {
                S3F64Batches::W4(vec) => vec[0].fill_lane(0, fill0),
                S3F64Batches::W2(vec) => vec[0].fill_lane(0, fill0),
            }
            if r >= 2 {
                let jitter_rad = 5.0_f64.to_radians();
                let cos_j = jitter_rad.cos();
                let sin_j = jitter_rad.sin();
                let mut wrng = ChaCha8Rng::seed_from_u64(
                    seed.wrapping_mul(0xD1B5_4A32_D192_ED03) ^ 0x4B57_5333_5345_4544,
                );
                let fill1 = |u: usize| {
                    let bit = (kw_bits[u >> 6] >> (u & 63)) & 1;
                    let sgn = if bit != 0 { 1.0 } else { -1.0 };
                    let x1 = wrng.random_range(-1.0_f64..1.0_f64);
                    let x2 = wrng.random_range(-1.0_f64..1.0_f64);
                    let x3 = wrng.random_range(-1.0_f64..1.0_f64);
                    let n2 = x1 * x1 + x2 * x2 + x3 * x3;
                    let (d1, d2, d3) = if n2 > 1e-18 {
                        let inv = sin_j / n2.sqrt();
                        (x1 * inv, x2 * inv, x3 * inv)
                    } else {
                        (sin_j, 0.0, 0.0)
                    };
                    [sgn * cos_j, d1, d2, d3]
                };
                match &mut batches {
                    S3F64Batches::W4(vec) => vec[0].fill_lane(1, fill1),
                    S3F64Batches::W2(vec) => vec[0].fill_lane(1, fill1),
                }
            }
        }

        let max_batch_lanes = match &batches {
            S3F64Batches::W4(_) => 4,
            S3F64Batches::W2(_) => 2,
        };
        let mut replicas: Vec<RgcxReplica<()>> = (0..r)
            .map(|_| RgcxReplica::new(vec![0u64; num_words], i64::MIN, ()))
            .collect();
        let mut batch_scratches: Vec<S3AlignScratch> = (0..r.min(max_batch_lanes))
            .map(|_| S3AlignScratch::default())
            .collect();

        let mut timing = TimingSplit::default();
        let pass_stats = RgcxPassStats::default();
        let mut checkpoints = Vec::new();
        let mut first_hit: Option<FirstHit> = None;
        let (mut best_cut_overall, mut best_bits_overall) =
            prepared.initial_kw_incumbent(num_words);

        let mut sweep = 0usize;
        let total_sweeps = cfg.sweeps;
        let mut first_chunk = true;
        let mut pass_idx = 0usize;
        let s3_rc = cfg.s3_random_cuts;

        while sweep < total_sweeps {
            let step_len = if first_chunk {
                first_chunk = false;
                cfg.warmup_sweeps.max(cfg.interval).min(total_sweeps - sweep)
            } else {
                cfg.interval.min(total_sweeps - sweep)
            };
            sweep += step_len;

            let t0 = Instant::now();
            match &mut batches {
                S3F64Batches::W4(vec) => {
                    if parallel && vec.len() > 1 {
                        vec.par_iter_mut().for_each(|b| {
                            b.step_sweeps_with_graph(
                                s3_graph, graph, coloring, step_len, alpha_rad,
                            );
                        });
                    } else {
                        for b in vec.iter_mut() {
                            b.step_sweeps_with_graph(
                                s3_graph, graph, coloring, step_len, alpha_rad,
                            );
                        }
                    }
                }
                S3F64Batches::W2(vec) => {
                    if parallel && vec.len() > 1 {
                        vec.par_iter_mut().for_each(|b| {
                            b.step_sweeps_with_graph(
                                s3_graph, graph, coloring, step_len, alpha_rad,
                            );
                        });
                    } else {
                        for b in vec.iter_mut() {
                            b.step_sweeps_with_graph(
                                s3_graph, graph, coloring, step_len, alpha_rad,
                            );
                        }
                    }
                }
            }
            timing.dynamics_s += t0.elapsed().as_secs_f64();

            let t1 = Instant::now();
            match &batches {
                S3F64Batches::W4(vec) => {
                    for (b_idx, (batch, rep_chunk)) in
                        vec.iter().zip(replicas.chunks_mut(4)).enumerate()
                    {
                        let count = rep_chunk.len();
                        let mut seeds = [0u64; 4];
                        for (l, slot) in seeds.iter_mut().take(count).enumerate() {
                            *slot = derive_s3_align_seed(seed, pass_idx, b_idx * 4 + l);
                        }
                        align_and_binarize_s3_f64_batch_ro(
                            graph,
                            batch,
                            rep_chunk,
                            &seeds[..count],
                            s3_rc,
                            &mut batch_scratches[..count],
                            parallel,
                        );
                    }
                }
                S3F64Batches::W2(vec) => {
                    for (b_idx, (batch, rep_chunk)) in
                        vec.iter().zip(replicas.chunks_mut(2)).enumerate()
                    {
                        let count = rep_chunk.len();
                        let mut seeds = [0u64; 2];
                        for (l, slot) in seeds.iter_mut().take(count).enumerate() {
                            *slot = derive_s3_align_seed(seed, pass_idx, b_idx * 2 + l);
                        }
                        align_and_binarize_s3_f64_batch_ro(
                            graph,
                            batch,
                            rep_chunk,
                            &seeds[..count],
                            s3_rc,
                            &mut batch_scratches[..count],
                            parallel,
                        );
                    }
                }
            }
            timing.align_s += t1.elapsed().as_secs_f64();

            let (post_dyn_best, post_dyn_idx) = best_cut_and_idx(&replicas);
            if post_dyn_best > best_cut_overall {
                best_cut_overall = post_dyn_best;
                best_bits_overall.clear();
                best_bits_overall.extend_from_slice(replicas[post_dyn_idx].bits());
            }
            if first_hit.is_none() {
                if let Some(target) = target_cut {
                    if post_dyn_best >= target {
                        first_hit = Some(FirstHit {
                            sweep,
                            wall_s: t_run.elapsed().as_secs_f64(),
                            source: HitSource::Dynamics,
                        });
                    }
                }
            }

            checkpoints.push(TrialCheckpoint {
                sweep,
                elapsed_s: t_run.elapsed().as_secs_f64(),
                best_cut_post_dynamics: post_dyn_best,
                best_cut_post_rgcx: post_dyn_best,
                mean_clusters_per_pair: 0.0,
            });

            if stop_on_target && first_hit.is_some() {
                break;
            }
            pass_idx += 1;
        }

        if best_cut_overall == i64::MIN {
            best_cut_overall = graph.calculate_cut_bits(&best_bits_overall);
        }
        timing.total_s = t_run.elapsed().as_secs_f64();
        let best_bits_orig = prepared.into_unpermuted_old_bits(best_bits_overall);
        let cuts: Vec<i64> = replicas.iter().map(|rep| rep.cut()).collect();
        let fingerprint = compute_state_fingerprint(best_cut_overall, &cuts, &best_bits_orig);

        return TrialResult {
            trial_idx,
            seed,
            best_cut: best_cut_overall,
            best_bits: best_bits_orig,
            state_fingerprint: fingerprint,
            first_hit,
            sweeps_executed: sweep,
            rgcx_calls: 0,
            timing,
            pass_stats,
            checkpoints,
        };
    }

    let mut replicas: Vec<RgcxReplica<S3ReplicaF64>> = if parallel && r > 1 {
        (0..r)
            .into_par_iter()
            .map(|_| {
                RgcxReplica::new(
                    vec![0u64; num_words],
                    i64::MIN,
                    S3ReplicaF64(vec![[0.0; 4]; n]),
                )
            })
            .collect()
    } else {
        (0..r)
            .map(|_| {
                RgcxReplica::new(
                    vec![0u64; num_words],
                    i64::MIN,
                    S3ReplicaF64(vec![[0.0; 4]; n]),
                )
            })
            .collect()
    };

    if let Some(kw_bits) = prepared.kw_seed_bits.as_deref() {
        match &mut batches {
            S3F64Batches::W4(vec) => {
                let [r0, r1, r2, r3] = &mut replicas[..4] else {
                    unreachable!()
                };
                let mut dst = [
                    r0.state_mut().0.as_mut_slice(),
                    r1.state_mut().0.as_mut_slice(),
                    r2.state_mut().0.as_mut_slice(),
                    r3.state_mut().0.as_mut_slice(),
                ];
                vec[0].unpack_into(&mut dst);
            }
            S3F64Batches::W2(vec) => {
                let [r0, r1] = &mut replicas[..2] else {
                    unreachable!()
                };
                let mut dst = [r0.state_mut().0.as_mut_slice(), r1.state_mut().0.as_mut_slice()];
                vec[0].unpack_into(&mut dst);
            }
        }
        for (u, slot) in replicas[0].state_mut().0.iter_mut().enumerate() {
            let bit = (kw_bits[u >> 6] >> (u & 63)) & 1;
            *slot = if bit != 0 {
                [1.0, 0.0, 0.0, 0.0]
            } else {
                [-1.0, 0.0, 0.0, 0.0]
            };
        }
        if r >= 2 {
            let jitter_rad = 5.0_f64.to_radians();
            let cos_j = jitter_rad.cos();
            let sin_j = jitter_rad.sin();
            let mut wrng = ChaCha8Rng::seed_from_u64(
                seed.wrapping_mul(0xD1B5_4A32_D192_ED03) ^ 0x4B57_5333_5345_4544,
            );
            for (u, slot) in replicas[1].state_mut().0.iter_mut().enumerate() {
                let bit = (kw_bits[u >> 6] >> (u & 63)) & 1;
                let sgn = if bit != 0 { 1.0 } else { -1.0 };
                let x1 = wrng.random_range(-1.0_f64..1.0_f64);
                let x2 = wrng.random_range(-1.0_f64..1.0_f64);
                let x3 = wrng.random_range(-1.0_f64..1.0_f64);
                let n2 = x1 * x1 + x2 * x2 + x3 * x3;
                let (d1, d2, d3) = if n2 > 1e-18 {
                    let inv = sin_j / n2.sqrt();
                    (x1 * inv, x2 * inv, x3 * inv)
                } else {
                    (sin_j, 0.0, 0.0)
                };
                *slot = [sgn * cos_j, d1, d2, d3];
            }
        }
        match &mut batches {
            S3F64Batches::W4(vec) => {
                let src = [
                    replicas[0].state().0.as_slice(),
                    replicas[1].state().0.as_slice(),
                    replicas[2].state().0.as_slice(),
                    replicas[3].state().0.as_slice(),
                ];
                vec[0].pack_from(&src);
            }
            S3F64Batches::W2(vec) => {
                let src = [
                    replicas[0].state().0.as_slice(),
                    replicas[1].state().0.as_slice(),
                ];
                vec[0].pack_from(&src);
            }
        }
    }

    let mut engine: Option<RgcxEngine<S3ReplicaF64>> = None;
    let align_cap = if parallel {
        rayon::current_num_threads().min(r).max(1)
    } else {
        1
    };
    let align_pool = ScratchPool::new((0..align_cap).map(|_| S3AlignScratch::default()).collect());

    let mut timing = TimingSplit::default();
    let mut pass_stats = RgcxPassStats::default();
    let mut checkpoints = Vec::new();
    let mut first_hit: Option<FirstHit> = None;
    let (mut best_cut_overall, mut best_bits_overall) = prepared.initial_kw_incumbent(num_words);
    let mut rgcx_calls = 0usize;

    let mut sweep = 0usize;
    let total_sweeps = cfg.sweeps;
    let mut first_chunk = true;
    let mut pass_idx = 0usize;

    while sweep < total_sweeps {
        let step_len = if first_chunk {
            first_chunk = false;
            cfg.warmup_sweeps.max(cfg.interval).min(total_sweeps - sweep)
        } else {
            cfg.interval.min(total_sweeps - sweep)
        };
        sweep += step_len;

        let t0 = Instant::now();
        match &mut batches {
            S3F64Batches::W4(vec) => {
                if parallel && vec.len() > 1 {
                    vec.par_iter_mut().for_each(|b| {
                        b.step_sweeps_with_graph(s3_graph, graph, coloring, step_len, alpha_rad);
                    });
                } else {
                    for b in vec.iter_mut() {
                        b.step_sweeps_with_graph(s3_graph, graph, coloring, step_len, alpha_rad);
                    }
                }
            }
            S3F64Batches::W2(vec) => {
                if parallel && vec.len() > 1 {
                    vec.par_iter_mut().for_each(|b| {
                        b.step_sweeps_with_graph(s3_graph, graph, coloring, step_len, alpha_rad);
                    });
                } else {
                    for b in vec.iter_mut() {
                        b.step_sweeps_with_graph(s3_graph, graph, coloring, step_len, alpha_rad);
                    }
                }
            }
        }
        timing.dynamics_s += t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        match &batches {
            S3F64Batches::W4(vec) => {
                let unpack_batch =
                    |(batch, rep_chunk): (&S3StateF64W4, &mut [RgcxReplica<S3ReplicaF64>])| {
                        let [r0, r1, r2, r3] = rep_chunk else {
                            unreachable!()
                        };
                        let mut dst = [
                            r0.state_mut().0.as_mut_slice(),
                            r1.state_mut().0.as_mut_slice(),
                            r2.state_mut().0.as_mut_slice(),
                            r3.state_mut().0.as_mut_slice(),
                        ];
                        batch.unpack_into(&mut dst);
                    };
                if parallel && vec.len() > 1 {
                    vec.par_iter()
                        .zip(replicas.par_chunks_mut(4))
                        .for_each(unpack_batch);
                } else {
                    for pair in vec.iter().zip(replicas.chunks_mut(4)) {
                        unpack_batch(pair);
                    }
                }
            }
            S3F64Batches::W2(vec) => {
                let unpack_batch =
                    |(batch, rep_chunk): (&S3StateF64, &mut [RgcxReplica<S3ReplicaF64>])| {
                        let [r0, r1] = rep_chunk else { unreachable!() };
                        let mut dst = [r0.state_mut().0.as_mut_slice(), r1.state_mut().0.as_mut_slice()];
                        batch.unpack_into(&mut dst);
                    };
                if parallel && vec.len() > 1 {
                    vec.par_iter()
                        .zip(replicas.par_chunks_mut(2))
                        .for_each(unpack_batch);
                } else {
                    for pair in vec.iter().zip(replicas.chunks_mut(2)) {
                        unpack_batch(pair);
                    }
                }
            }
        }

        let s3_rc = cfg.s3_random_cuts;
        if parallel && r > 1 {
            replicas.par_iter_mut().enumerate().for_each_init(
                || align_pool.checkout(S3AlignScratch::default),
                |scratch, (rep_idx, rep)| {
                    let mut rng = ChaCha8Rng::seed_from_u64(derive_s3_align_seed(
                        seed, pass_idx, rep_idx,
                    ));
                    align_and_binarize_s3_emergent_plane(graph, rep, s3_rc, &mut rng, scratch);
                },
            );
        } else {
            let mut scratch = align_pool.checkout(S3AlignScratch::default);
            for (rep_idx, rep) in replicas.iter_mut().enumerate() {
                let mut rng =
                    ChaCha8Rng::seed_from_u64(derive_s3_align_seed(seed, pass_idx, rep_idx));
                align_and_binarize_s3_emergent_plane(graph, rep, s3_rc, &mut rng, &mut scratch);
            }
        }
        timing.align_s += t1.elapsed().as_secs_f64();

        let (post_dyn_best, post_dyn_idx) = best_cut_and_idx(&replicas);
        if post_dyn_best > best_cut_overall {
            best_cut_overall = post_dyn_best;
            best_bits_overall.clear();
            best_bits_overall.extend_from_slice(replicas[post_dyn_idx].bits());
        }
        if first_hit.is_none() {
            if let Some(target) = target_cut {
                if post_dyn_best >= target {
                    first_hit = Some(FirstHit {
                        sweep,
                        wall_s: t_run.elapsed().as_secs_f64(),
                        source: HitSource::Dynamics,
                    });
                }
            }
        }

        let mut cur_pass = RgcxPassStats::default();
        let mut effects: Vec<ReplicaEffect> = Vec::new();
        if !(cfg.no_rgcx || r < 2 || (stop_on_target && first_hit.is_some())) {
            let eng = engine.get_or_insert_with(|| RgcxEngine::new(graph, r, parallel));
            let t2 = Instant::now();
            let (ps, eff) = eng.run_pass_with_continuous(
                graph,
                &mut replicas,
                parallel,
                cfg.pair_schedule,
                sweep < total_sweeps,
            );
            cur_pass = ps;
            effects = eff;
            rgcx_calls += 1;
            pass_stats.accumulate(cur_pass);
            timing.rgcx_s += t2.elapsed().as_secs_f64();
        }

        let (post_rgcx_best, post_rgcx_idx) = best_cut_and_idx(&replicas);
        if post_rgcx_best > best_cut_overall {
            best_cut_overall = post_rgcx_best;
            best_bits_overall.clear();
            best_bits_overall.extend_from_slice(replicas[post_rgcx_idx].bits());
        }
        if first_hit.is_none() {
            if let Some(target) = target_cut {
                if post_rgcx_best >= target {
                    first_hit = Some(FirstHit {
                        sweep,
                        wall_s: t_run.elapsed().as_secs_f64(),
                        source: HitSource::Rgcx,
                    });
                }
            }
        }

        let cl_per_pair = if cur_pass.total_pairs > 0 {
            (cur_pass.total_clusters as f64) / (cur_pass.total_pairs as f64)
        } else {
            0.0
        };
        checkpoints.push(TrialCheckpoint {
            sweep,
            elapsed_s: t_run.elapsed().as_secs_f64(),
            best_cut_post_dynamics: post_dyn_best,
            best_cut_post_rgcx: post_rgcx_best,
            mean_clusters_per_pair: cl_per_pair,
        });

        if stop_on_target && first_hit.is_some() {
            break;
        }

        if sweep < total_sweeps && !cfg.no_rgcx && cur_pass.exchanged_clusters > 0 {
            let t3 = Instant::now();
            match &mut batches {
                S3F64Batches::W4(vec) => {
                    let pack_batch =
                        |((b, batch), rep_chunk): ((usize, &mut S3StateF64W4), &[RgcxReplica<S3ReplicaF64>])| {
                            let lo = b * 4;
                            if !effects[lo..lo + 4].iter().any(|e| e.needs_repack()) {
                                return;
                            }
                            let src = [
                                rep_chunk[0].state().0.as_slice(),
                                rep_chunk[1].state().0.as_slice(),
                                rep_chunk[2].state().0.as_slice(),
                                rep_chunk[3].state().0.as_slice(),
                            ];
                            batch.pack_from(&src);
                        };
                    if parallel && vec.len() > 1 {
                        vec.par_iter_mut()
                            .enumerate()
                            .zip(replicas.par_chunks(4))
                            .for_each(pack_batch);
                    } else {
                        for pair in vec.iter_mut().enumerate().zip(replicas.chunks(4)) {
                            pack_batch(pair);
                        }
                    }
                }
                S3F64Batches::W2(vec) => {
                    let pack_batch =
                        |((b, batch), rep_chunk): ((usize, &mut S3StateF64), &[RgcxReplica<S3ReplicaF64>])| {
                            let lo = b * 2;
                            if !effects[lo..lo + 2].iter().any(|e| e.needs_repack()) {
                                return;
                            }
                            let src = [
                                rep_chunk[0].state().0.as_slice(),
                                rep_chunk[1].state().0.as_slice(),
                            ];
                            batch.pack_from(&src);
                        };
                    if parallel && vec.len() > 1 {
                        vec.par_iter_mut()
                            .enumerate()
                            .zip(replicas.par_chunks(2))
                            .for_each(pack_batch);
                    } else {
                        for pair in vec.iter_mut().enumerate().zip(replicas.chunks(2)) {
                            pack_batch(pair);
                        }
                    }
                }
            }
            timing.align_s += t3.elapsed().as_secs_f64();
        }
        pass_idx += 1;
    }

    if best_cut_overall == i64::MIN {
        best_cut_overall = graph.calculate_cut_bits(&best_bits_overall);
    }
    timing.total_s = t_run.elapsed().as_secs_f64();
    let best_bits_orig = prepared.into_unpermuted_old_bits(best_bits_overall);
    let cuts: Vec<i64> = replicas.iter().map(|rep| rep.cut()).collect();
    let fingerprint = compute_state_fingerprint(best_cut_overall, &cuts, &best_bits_orig);

    TrialResult {
        trial_idx,
        seed,
        best_cut: best_cut_overall,
        best_bits: best_bits_orig,
        state_fingerprint: fingerprint,
        first_hit,
        sweeps_executed: sweep,
        rgcx_calls,
        timing,
        pass_stats,
        checkpoints,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_msc_trial_no_rgcx(
    prepared: &PreparedSolver,
    msc_graph: &MscBipartiteGraph,
    cfg: &SolveConfig,
    trial_idx: usize,
    seed: u64,
    target_cut: Option<i64>,
    stop_on_target: bool,
    parallel: bool,
) -> TrialResult {
    let t_run = Instant::now();
    let graph = &prepared.graph;
    let r = cfg.replicas;
    let num_words = graph.num_words();
    let last_mask = graph.last_word_mask();
    let num_batches = r.div_ceil(64);
    let params = MscAcceptParams::new(cfg.temperature);
    let par_sub = parallel
        && num_batches < rayon::current_num_threads()
        && (num_batches == 1 || graph.num_nodes() >= 8192);

    let warm_repair = if cfg.warm_start_mwpm {
        prepared.torus_repair.as_ref()
    } else {
        None
    };
    let n_warm = warm_repair.map_or(0, |_| {
        let rand_frac = cfg.warm_start_random_frac.clamp(0.0, 1.0);
        (((1.0 - rand_frac) * (r as f64)).round() as usize).min(r)
    });
    let kw_seed_opt = prepared.kw_seed_bits.as_deref();

    let make_batch = |b: usize| {
        let lo = b * 64;
        let hi = (lo + 64).min(r);
        let active = hi - lo;
        let mut st = MscBatchState::new(
            msc_graph,
            seed.wrapping_add(((b as u64) + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
        );
        let warm_hi = hi.min(n_warm);
        let mut rng_lane_mask = if active == 64 {
            u64::MAX
        } else {
            (1u64 << active) - 1
        };
        for idx in lo..warm_hi {
            rng_lane_mask &= !(1u64 << (idx - lo));
        }
        if lo == 0 && kw_seed_opt.is_some() {
            rng_lane_mask &= !1u64;
        }
        if rng_lane_mask != 0 {
            st.pack_random_lanes(msc_graph, seed, lo, active, rng_lane_mask, last_mask);
        }
        if let Some(repair) = warm_repair {
            for idx in lo..warm_hi {
                if idx == 0 && kw_seed_opt.is_some() {
                    continue;
                }
                let (sx, sy) = warm_start_seam_coords(
                    repair.width(),
                    repair.height(),
                    repair.winding(),
                    idx,
                    n_warm,
                );
                let raw_bits = project_mwpm_seam_spins(repair, sx, sy);
                let bits = if prepared.new_to_old.is_some() {
                    prepared.permute_old_bits_to_internal(&raw_bits)
                } else {
                    raw_bits
                };
                st.pack_single_lane_par(msc_graph, idx - lo, &bits, par_sub);
            }
        }
        if lo == 0 {
            if let Some(kw_bits) = kw_seed_opt {
                st.pack_single_lane_par(msc_graph, 0, kw_bits, par_sub);
            }
        }
        st
    };

    let mut batches: Vec<MscBatchState> = if parallel && num_batches > 1 {
        (0..num_batches).into_par_iter().map(make_batch).collect()
    } else {
        (0..num_batches).map(make_batch).collect()
    };

    let mut cuts = vec![i64::MIN; r];
    let mut timing = TimingSplit::default();
    let pass_stats = RgcxPassStats::default();
    let mut checkpoints = Vec::new();
    let mut first_hit: Option<FirstHit> = None;
    let (mut best_cut_overall, mut best_bits_overall) = prepared.initial_kw_incumbent(num_words);

    let mut sweep = 0usize;
    let total_sweeps = cfg.sweeps;
    let mut first_chunk = true;
    let sa_cooling = cfg.is_sa_cooling();
    let t_init = cfg.temperature;
    let t_final = cfg.temp_final.unwrap_or(t_init);

    while sweep < total_sweeps {
        let step_len = if first_chunk {
            first_chunk = false;
            cfg.warmup_sweeps.max(cfg.interval).min(total_sweeps - sweep)
        } else {
            cfg.interval.min(total_sweeps - sweep)
        };
        let sweep_start = sweep;
        sweep += step_len;
        let do_quench = cfg.quench && sweep >= total_sweeps;

        let t0 = Instant::now();
        if parallel && num_batches > 1 {
            batches.par_iter_mut().for_each(|batch| {
                if sa_cooling {
                    batch.run_sweeps_schedule(
                        msc_graph,
                        t_init,
                        t_final,
                        sweep_start,
                        total_sweeps,
                        step_len,
                        par_sub,
                    );
                } else {
                    batch.run_sweeps(msc_graph, &params, step_len, par_sub);
                }
                if do_quench {
                    batch.quench(msc_graph, par_sub);
                }
            });
        } else {
            for batch in batches.iter_mut() {
                if sa_cooling {
                    batch.run_sweeps_schedule(
                        msc_graph,
                        t_init,
                        t_final,
                        sweep_start,
                        total_sweeps,
                        step_len,
                        par_sub,
                    );
                } else {
                    batch.run_sweeps(msc_graph, &params, step_len, par_sub);
                }
                if do_quench {
                    batch.quench(msc_graph, par_sub);
                }
            }
        }
        timing.dynamics_s += t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        if parallel && num_batches > 1 {
            batches
                .par_iter()
                .zip(cuts.par_chunks_mut(64))
                .for_each(|(batch, cut_chunk)| {
                    let batch_cuts = batch.evaluate_cuts(msc_graph, par_sub);
                    for (slot, &c) in cut_chunk.iter_mut().zip(batch_cuts.iter()) {
                        *slot = c;
                    }
                });
        } else {
            for (batch, cut_chunk) in batches.iter().zip(cuts.chunks_mut(64)) {
                let batch_cuts = batch.evaluate_cuts(msc_graph, par_sub);
                for (slot, &c) in cut_chunk.iter_mut().zip(batch_cuts.iter()) {
                    *slot = c;
                }
            }
        }

        let mut post_dyn_best = i64::MIN;
        let mut post_dyn_idx = 0usize;
        for (idx, &c) in cuts.iter().enumerate() {
            if c > post_dyn_best {
                post_dyn_best = c;
                post_dyn_idx = idx;
            }
        }
        if post_dyn_best > best_cut_overall {
            best_cut_overall = post_dyn_best;
            batches[post_dyn_idx / 64].unpack_lane_into(
                msc_graph,
                post_dyn_idx % 64,
                &mut best_bits_overall,
                par_sub,
            );
        }
        timing.align_s += t1.elapsed().as_secs_f64();

        if first_hit.is_none() {
            if let Some(target) = target_cut {
                if post_dyn_best >= target {
                    first_hit = Some(FirstHit {
                        sweep,
                        wall_s: t_run.elapsed().as_secs_f64(),
                        source: HitSource::Dynamics,
                    });
                }
            }
        }

        checkpoints.push(TrialCheckpoint {
            sweep,
            elapsed_s: t_run.elapsed().as_secs_f64(),
            best_cut_post_dynamics: post_dyn_best,
            best_cut_post_rgcx: post_dyn_best,
            mean_clusters_per_pair: 0.0,
        });

        if stop_on_target && first_hit.is_some() {
            break;
        }
    }

    if cfg.quench && best_cut_overall != i64::MIN {
        let tq = Instant::now();
        let dq = msc_graph.quench_single_bits(graph, &mut best_bits_overall);
        best_cut_overall += dq;
        timing.dynamics_s += tq.elapsed().as_secs_f64();
        if dq > 0 && first_hit.is_none() {
            if let Some(target) = target_cut {
                if best_cut_overall >= target {
                    first_hit = Some(FirstHit {
                        sweep,
                        wall_s: t_run.elapsed().as_secs_f64(),
                        source: HitSource::Dynamics,
                    });
                }
            }
        }
    }

    if best_cut_overall == i64::MIN {
        best_cut_overall = graph.calculate_cut_bits(&best_bits_overall);
    }
    drop(batches);
    timing.total_s = t_run.elapsed().as_secs_f64();
    let best_bits_orig = prepared.into_unpermuted_old_bits(best_bits_overall);
    let fingerprint = compute_state_fingerprint(best_cut_overall, &cuts, &best_bits_orig);

    TrialResult {
        trial_idx,
        seed,
        best_cut: best_cut_overall,
        best_bits: best_bits_orig,
        state_fingerprint: fingerprint,
        first_hit,
        sweeps_executed: sweep,
        rgcx_calls: 0,
        timing,
        pass_stats,
        checkpoints,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_msc_trial(
    prepared: &PreparedSolver,
    msc_graph: &MscBipartiteGraph,
    cfg: &SolveConfig,
    trial_idx: usize,
    seed: u64,
    target_cut: Option<i64>,
    stop_on_target: bool,
    parallel: bool,
) -> TrialResult {
    if cfg.no_rgcx || cfg.replicas < 2 {
        return run_msc_trial_no_rgcx(
            prepared,
            msc_graph,
            cfg,
            trial_idx,
            seed,
            target_cut,
            stop_on_target,
            parallel,
        );
    }
    let t_run = Instant::now();
    let graph = &prepared.graph;
    let r = cfg.replicas;
    let num_words = graph.num_words();
    let last_mask = graph.last_word_mask();
    let num_batches = r.div_ceil(64);
    let params = MscAcceptParams::new(cfg.temperature);
    let par_sub = parallel
        && num_batches < rayon::current_num_threads()
        && (num_batches == 1 || graph.num_nodes() >= 8192);

    let make_replica = |idx: usize| {
        let mut rng = FastXoshiro256Pp::seed_from_u64(seed.wrapping_add(idx as u64));
        let mut bits = vec![0u64; num_words];
        for w in &mut bits {
            *w = rng.next_u64();
        }
        if let Some(last) = bits.last_mut() {
            *last &= last_mask;
        }
        RgcxReplica::new(bits, i64::MIN, ())
    };
    let mut replicas: Vec<RgcxReplica<()>> = if parallel && r > 1 {
        (0..r).into_par_iter().map(make_replica).collect()
    } else {
        (0..r).map(make_replica).collect()
    };

    if cfg.warm_start_mwpm {
        if let Some(repair) = prepared.torus_repair.as_ref() {
            let rand_frac = cfg.warm_start_random_frac.clamp(0.0, 1.0);
            let n_warm = (((1.0 - rand_frac) * (r as f64)).round() as usize).min(r);
            let init_warm = |(idx, rep): (usize, &mut RgcxReplica<()>)| {
                let (sx, sy) = warm_start_seam_coords(
                    repair.width(),
                    repair.height(),
                    repair.winding(),
                    idx,
                    n_warm,
                );
                let raw_bits = project_mwpm_seam_spins(repair, sx, sy);
                let bits = prepared.permute_old_bits_to_internal(&raw_bits);
                rep.set_bits_and_cut(bits, i64::MIN);
            };
            if parallel && n_warm > 1 {
                replicas[..n_warm]
                    .par_iter_mut()
                    .enumerate()
                    .for_each(init_warm);
            } else {
                for pair in replicas[..n_warm].iter_mut().enumerate() {
                    init_warm(pair);
                }
            }
        }
    }

    if let Some(kw_bits) = prepared.kw_seed_bits.as_deref() {
        let mut bits = kw_bits.to_vec();
        if let Some(last) = bits.last_mut() {
            *last &= last_mask;
        }
        replicas[0].set_bits_and_cut(bits, i64::MIN);
    }

    let make_batch = |b: usize| {
        let mut st = MscBatchState::new(
            msc_graph,
            seed.wrapping_add(((b as u64) + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
        );
        let lo = b * 64;
        let hi = (lo + 64).min(r);
        st.pack_from_replicas_par(msc_graph, num_words, &replicas[lo..hi], par_sub);
        st
    };
    let mut batches: Vec<MscBatchState> = if parallel && num_batches > 1 {
        (0..num_batches).into_par_iter().map(make_batch).collect()
    } else {
        (0..num_batches).map(make_batch).collect()
    };

    let mut engine: Option<RgcxEngine<()>> = None;
    let mut timing = TimingSplit::default();
    let mut pass_stats = RgcxPassStats::default();
    let mut checkpoints = Vec::new();
    let mut first_hit: Option<FirstHit> = None;
    let (mut best_cut_overall, mut best_bits_overall) = prepared.initial_kw_incumbent(num_words);
    let mut rgcx_calls = 0usize;

    let mut sweep = 0usize;
    let total_sweeps = cfg.sweeps;
    let mut first_chunk = true;
    let sa_cooling = cfg.is_sa_cooling();
    let t_init = cfg.temperature;
    let t_final = cfg.temp_final.unwrap_or(t_init);

    while sweep < total_sweeps {
        let step_len = if first_chunk {
            first_chunk = false;
            cfg.warmup_sweeps.max(cfg.interval).min(total_sweeps - sweep)
        } else {
            cfg.interval.min(total_sweeps - sweep)
        };
        let sweep_start = sweep;
        sweep += step_len;
        let do_quench = cfg.quench && sweep >= total_sweeps;

        let t0 = Instant::now();
        if parallel && num_batches > 1 {
            batches.par_iter_mut().for_each(|batch| {
                if sa_cooling {
                    batch.run_sweeps_schedule(
                        msc_graph,
                        t_init,
                        t_final,
                        sweep_start,
                        total_sweeps,
                        step_len,
                        par_sub,
                    );
                } else {
                    batch.run_sweeps(msc_graph, &params, step_len, par_sub);
                }
                if do_quench {
                    batch.quench(msc_graph, par_sub);
                }
            });
        } else {
            for batch in batches.iter_mut() {
                if sa_cooling {
                    batch.run_sweeps_schedule(
                        msc_graph,
                        t_init,
                        t_final,
                        sweep_start,
                        total_sweeps,
                        step_len,
                        par_sub,
                    );
                } else {
                    batch.run_sweeps(msc_graph, &params, step_len, par_sub);
                }
                if do_quench {
                    batch.quench(msc_graph, par_sub);
                }
            }
        }
        timing.dynamics_s += t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        let eval_and_unpack = |(batch, rep_chunk): (&MscBatchState, &mut [RgcxReplica<()>])| {
            let cuts = batch.evaluate_cuts(msc_graph, par_sub);
            batch.unpack_to_replicas_par(msc_graph, num_words, rep_chunk, par_sub);
            for (offset, rep) in rep_chunk.iter_mut().enumerate() {
                *rep.bits_cut_mut().1 = cuts[offset];
                rep.clear_lazy_flip();
            }
        };
        if parallel && num_batches > 1 {
            batches
                .par_iter()
                .zip(replicas.par_chunks_mut(64))
                .for_each(eval_and_unpack);
        } else {
            for pair in batches.iter().zip(replicas.chunks_mut(64)) {
                eval_and_unpack(pair);
            }
        }
        timing.align_s += t1.elapsed().as_secs_f64();

        let (post_dyn_best, post_dyn_idx) = best_cut_and_idx(&replicas);
        if post_dyn_best > best_cut_overall {
            best_cut_overall = post_dyn_best;
            best_bits_overall.clear();
            best_bits_overall.extend_from_slice(replicas[post_dyn_idx].bits());
        }
        if first_hit.is_none() {
            if let Some(target) = target_cut {
                if post_dyn_best >= target {
                    first_hit = Some(FirstHit {
                        sweep,
                        wall_s: t_run.elapsed().as_secs_f64(),
                        source: HitSource::Dynamics,
                    });
                }
            }
        }

        let mut cur_pass = RgcxPassStats::default();
        let mut effects: Vec<ReplicaEffect> = Vec::new();
        if !(stop_on_target && first_hit.is_some()) {
            let eng = engine.get_or_insert_with(|| RgcxEngine::new(graph, r, parallel));
            let t2 = Instant::now();
            let (ps, eff) = eng.run_pass(graph, &mut replicas, parallel, cfg.pair_schedule);
            cur_pass = ps;
            effects = eff;
            rgcx_calls += 1;
            pass_stats.accumulate(cur_pass);
            timing.rgcx_s += t2.elapsed().as_secs_f64();
        }

        let (post_rgcx_best, post_rgcx_idx) = best_cut_and_idx(&replicas);
        if post_rgcx_best > best_cut_overall {
            best_cut_overall = post_rgcx_best;
            best_bits_overall.clear();
            best_bits_overall.extend_from_slice(replicas[post_rgcx_idx].bits());
        }
        if first_hit.is_none() {
            if let Some(target) = target_cut {
                if post_rgcx_best >= target {
                    first_hit = Some(FirstHit {
                        sweep,
                        wall_s: t_run.elapsed().as_secs_f64(),
                        source: HitSource::Rgcx,
                    });
                }
            }
        }

        let cl_per_pair = if cur_pass.total_pairs > 0 {
            (cur_pass.total_clusters as f64) / (cur_pass.total_pairs as f64)
        } else {
            0.0
        };
        checkpoints.push(TrialCheckpoint {
            sweep,
            elapsed_s: t_run.elapsed().as_secs_f64(),
            best_cut_post_dynamics: post_dyn_best,
            best_cut_post_rgcx: post_rgcx_best,
            mean_clusters_per_pair: cl_per_pair,
        });

        if stop_on_target && first_hit.is_some() {
            break;
        }

        if sweep < total_sweeps && cur_pass.exchanged_clusters > 0 {
            let t3 = Instant::now();
            let pack_dirty =
                |((b, batch), rep_chunk): ((usize, &mut MscBatchState), &[RgcxReplica<()>])| {
                    let lo = b * 64;
                    let hi = (lo + 64).min(r);
                    if !effects[lo..hi].iter().any(|e| e.needs_repack()) {
                        return;
                    }
                    batch.pack_from_replicas_par(msc_graph, num_words, rep_chunk, par_sub);
                };
            if parallel && num_batches > 1 {
                batches
                    .par_iter_mut()
                    .enumerate()
                    .zip(replicas.par_chunks(64))
                    .for_each(pack_dirty);
            } else {
                for pair in batches.iter_mut().enumerate().zip(replicas.chunks(64)) {
                    pack_dirty(pair);
                }
            }
            timing.align_s += t3.elapsed().as_secs_f64();
        }
    }

    if cfg.quench && best_cut_overall != i64::MIN {
        let tq = Instant::now();
        let dq = msc_graph.quench_single_bits(graph, &mut best_bits_overall);
        best_cut_overall += dq;
        timing.dynamics_s += tq.elapsed().as_secs_f64();
        if dq > 0 && first_hit.is_none() {
            if let Some(target) = target_cut {
                if best_cut_overall >= target {
                    first_hit = Some(FirstHit {
                        sweep,
                        wall_s: t_run.elapsed().as_secs_f64(),
                        source: HitSource::Dynamics,
                    });
                }
            }
        }
    }

    if best_cut_overall == i64::MIN {
        best_cut_overall = graph.calculate_cut_bits(&best_bits_overall);
    }
    timing.total_s = t_run.elapsed().as_secs_f64();
    let best_bits_orig = prepared.into_unpermuted_old_bits(best_bits_overall);
    let cuts: Vec<i64> = replicas.iter().map(|rep| rep.cut()).collect();
    let fingerprint = compute_state_fingerprint(best_cut_overall, &cuts, &best_bits_orig);

    TrialResult {
        trial_idx,
        seed,
        best_cut: best_cut_overall,
        best_bits: best_bits_orig,
        state_fingerprint: fingerprint,
        first_hit,
        sweeps_executed: sweep,
        rgcx_calls,
        timing,
        pass_stats,
        checkpoints,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_general_metropolis_trial(
    prepared: &PreparedSolver,
    metro_graph: &GeneralMetropolisGraph,
    coloring: &VertexColoring,
    cfg: &SolveConfig,
    trial_idx: usize,
    seed: u64,
    target_cut: Option<i64>,
    stop_on_target: bool,
    parallel: bool,
) -> TrialResult {
    let t_run = Instant::now();
    let graph = &prepared.graph;
    let n = graph.num_nodes();
    let r = cfg.replicas;
    let num_words = graph.num_words();
    let last_mask = graph.last_word_mask();
    let temp = cfg.temperature;

    let warm_repair = if cfg.warm_start_mwpm {
        prepared.torus_repair.as_ref()
    } else {
        None
    };
    let n_warm = warm_repair.map_or(0, |_| {
        let rand_frac = cfg.warm_start_random_frac.clamp(0.0, 1.0);
        (((1.0 - rand_frac) * (r as f64)).round() as usize).min(r)
    });
    let kw_seed_opt = prepared.kw_seed_bits.as_deref();
    let kw_cut_cached = prepared.kw_seed_cut;

    let make_replica = |idx: usize| {
        if idx == 0 {
            if let Some(kw_bits) = kw_seed_opt {
                let mut bits = kw_bits.to_vec();
                if let Some(last) = bits.last_mut() {
                    *last &= last_mask;
                }
                let cut = kw_cut_cached.unwrap_or_else(|| graph.calculate_cut_bits(&bits));
                debug_assert_eq!(cut, graph.calculate_cut_bits(&bits));
                return RgcxReplica::new(bits, cut, ());
            }
        }
        if idx < n_warm {
            if let Some(repair) = warm_repair {
                let (sx, sy) = warm_start_seam_coords(
                    repair.width(),
                    repair.height(),
                    repair.winding(),
                    idx,
                    n_warm,
                );
                let raw_bits = project_mwpm_seam_spins(repair, sx, sy);
                let bits = prepared.permute_old_bits_to_internal(&raw_bits);
                let cut = graph.calculate_cut_bits(&bits);
                return RgcxReplica::new(bits, cut, ());
            }
        }
        let mut rng = FastXoshiro256Pp::seed_from_u64(seed.wrapping_add(idx as u64));
        let mut bits = vec![0u64; num_words];
        for w in &mut bits {
            *w = rng.next_u64();
        }
        if let Some(last) = bits.last_mut() {
            *last &= last_mask;
        }
        let cut = graph.calculate_cut_bits(&bits);
        RgcxReplica::new(bits, cut, ())
    };
    let mut replicas: Vec<RgcxReplica<()>> = if parallel && r > 1 {
        (0..r).into_par_iter().map(make_replica).collect()
    } else {
        (0..r).map(make_replica).collect()
    };

    let mut rngs: Vec<FastXoshiro256Pp> = (0..r)
        .map(|idx| {
            FastXoshiro256Pp::seed_from_u64(
                seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(((idx as u64) + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                    ^ 0xD1B5_4A32_D192_ED03,
            )
        })
        .collect();

    let mut engine: Option<RgcxEngine<()>> = None;
    let mut timing = TimingSplit::default();
    let mut pass_stats = RgcxPassStats::default();
    let mut checkpoints = Vec::new();
    let mut first_hit: Option<FirstHit> = None;
    let (mut best_cut_overall, mut best_bits_overall) = prepared.initial_kw_incumbent(num_words);
    let mut rgcx_calls = 0usize;

    let workers = if parallel {
        rayon::current_num_threads().min(r).max(1)
    } else {
        1
    };
    let keep_per_replica = r <= workers;
    let mut persistent_h_effs: Vec<Vec<i64>> = Vec::new();
    let mut fields_dirty: Vec<bool> = vec![true; r];
    let h_eff_pool: ScratchPool<Vec<i64>> = ScratchPool::new(Vec::new());

    let mut sweep = 0usize;
    let total_sweeps = cfg.sweeps;
    let mut first_chunk = true;
    let sa_cooling = cfg.is_sa_cooling();
    let t_final = cfg.temp_final.unwrap_or(temp);

    while sweep < total_sweeps {
        let step_len = if first_chunk {
            first_chunk = false;
            cfg.warmup_sweeps.max(cfg.interval).min(total_sweeps - sweep)
        } else {
            cfg.interval.min(total_sweeps - sweep)
        };
        let sweep_start = sweep;
        sweep += step_len;
        let do_quench = cfg.quench && sweep >= total_sweeps;

        let t0 = Instant::now();
        if keep_per_replica {
            if persistent_h_effs.is_empty() {
                persistent_h_effs = if parallel && r > 1 {
                    (0..r).into_par_iter().map(|_| vec![0i64; n]).collect()
                } else {
                    (0..r).map(|_| vec![0i64; n]).collect()
                };
            }
            let step_one = |rep: &mut RgcxReplica<()>,
                            rng: &mut FastXoshiro256Pp,
                            h_eff: &mut Vec<i64>,
                            dirty: &mut bool| {
                if *dirty {
                    metro_graph.init_local_fields_with_graph(graph, rep.bits(), h_eff);
                    *dirty = false;
                }
                let delta = if sa_cooling {
                    metro_graph.run_sweeps_schedule_with_fields_and_graph(
                        graph,
                        coloring,
                        rep.bits_mut(),
                        h_eff,
                        rng,
                        temp,
                        t_final,
                        sweep_start,
                        total_sweeps,
                        step_len,
                    )
                } else {
                    metro_graph.run_sweeps_with_fields_and_graph(
                        graph,
                        coloring,
                        rep.bits_mut(),
                        h_eff,
                        rng,
                        temp,
                        step_len,
                    )
                };
                rep.add_cut_delta(delta);
                if do_quench {
                    let qdelta = metro_graph.quench_with_fields_and_graph(
                        graph,
                        coloring,
                        rep.bits_mut(),
                        h_eff,
                    );
                    rep.add_cut_delta(qdelta);
                }
                rep.clear_lazy_flip();
                debug_assert_eq!(rep.cut(), graph.calculate_cut_bits(rep.bits()));
            };
            if parallel && r > 1 {
                replicas
                    .par_iter_mut()
                    .zip(rngs.par_iter_mut())
                    .zip(persistent_h_effs.par_iter_mut())
                    .zip(fields_dirty.par_iter_mut())
                    .for_each(|(((rep, rng), h_eff), dirty)| step_one(rep, rng, h_eff, dirty));
            } else {
                for (((rep, rng), h_eff), dirty) in replicas
                    .iter_mut()
                    .zip(rngs.iter_mut())
                    .zip(persistent_h_effs.iter_mut())
                    .zip(fields_dirty.iter_mut())
                {
                    step_one(rep, rng, h_eff, dirty);
                }
            }
        } else if parallel && r > 1 {
            replicas
                .par_iter_mut()
                .zip(rngs.par_iter_mut())
                .for_each_init(
                    || h_eff_pool.checkout(|| vec![0i64; n]),
                    |h_eff, (rep, rng)| {
                        metro_graph.init_local_fields_with_graph(graph, rep.bits(), h_eff);
                        let delta = if sa_cooling {
                            metro_graph.run_sweeps_schedule_with_fields_and_graph(
                                graph,
                                coloring,
                                rep.bits_mut(),
                                h_eff,
                                rng,
                                temp,
                                t_final,
                                sweep_start,
                                total_sweeps,
                                step_len,
                            )
                        } else {
                            metro_graph.run_sweeps_with_fields_and_graph(
                                graph,
                                coloring,
                                rep.bits_mut(),
                                h_eff,
                                rng,
                                temp,
                                step_len,
                            )
                        };
                        rep.add_cut_delta(delta);
                        if do_quench {
                            let qdelta = metro_graph.quench_with_fields_and_graph(
                                graph,
                                coloring,
                                rep.bits_mut(),
                                h_eff,
                            );
                            rep.add_cut_delta(qdelta);
                        }
                        rep.clear_lazy_flip();
                        debug_assert_eq!(rep.cut(), graph.calculate_cut_bits(rep.bits()));
                    },
                );
        } else {
            let mut h_eff = h_eff_pool.checkout(|| vec![0i64; n]);
            for (rep, rng) in replicas.iter_mut().zip(rngs.iter_mut()) {
                metro_graph.init_local_fields_with_graph(graph, rep.bits(), &mut h_eff);
                let delta = if sa_cooling {
                    metro_graph.run_sweeps_schedule_with_fields_and_graph(
                        graph,
                        coloring,
                        rep.bits_mut(),
                        &mut h_eff,
                        rng,
                        temp,
                        t_final,
                        sweep_start,
                        total_sweeps,
                        step_len,
                    )
                } else {
                    metro_graph.run_sweeps_with_fields_and_graph(
                        graph,
                        coloring,
                        rep.bits_mut(),
                        &mut h_eff,
                        rng,
                        temp,
                        step_len,
                    )
                };
                rep.add_cut_delta(delta);
                if do_quench {
                    let qdelta = metro_graph.quench_with_fields_and_graph(
                        graph,
                        coloring,
                        rep.bits_mut(),
                        &mut h_eff,
                    );
                    rep.add_cut_delta(qdelta);
                }
                rep.clear_lazy_flip();
                debug_assert_eq!(rep.cut(), graph.calculate_cut_bits(rep.bits()));
            }
        }
        timing.dynamics_s += t0.elapsed().as_secs_f64();

        let (post_dyn_best, post_dyn_idx) = best_cut_and_idx(&replicas);
        if post_dyn_best > best_cut_overall {
            best_cut_overall = post_dyn_best;
            best_bits_overall.clear();
            best_bits_overall.extend_from_slice(replicas[post_dyn_idx].bits());
        }
        if first_hit.is_none() {
            if let Some(target) = target_cut {
                if post_dyn_best >= target {
                    first_hit = Some(FirstHit {
                        sweep,
                        wall_s: t_run.elapsed().as_secs_f64(),
                        source: HitSource::Dynamics,
                    });
                }
            }
        }

        let mut cur_pass = RgcxPassStats::default();
        if !(cfg.no_rgcx || r < 2 || (stop_on_target && first_hit.is_some())) {
            let eng = engine.get_or_insert_with(|| RgcxEngine::new(graph, r, parallel));
            let t2 = Instant::now();
            let (ps, effects) = eng.run_pass(graph, &mut replicas, parallel, cfg.pair_schedule);
            cur_pass = ps;
            rgcx_calls += 1;
            pass_stats.accumulate(cur_pass);
            timing.rgcx_s += t2.elapsed().as_secs_f64();
            if keep_per_replica {
                for (idx, (slot, &effect)) in
                    fields_dirty.iter_mut().zip(effects.iter()).enumerate()
                {
                    match effect {
                        ReplicaEffect::Unchanged => {}
                        ReplicaEffect::GlobalFlip => {
                            if !graph.has_fields() {
                                for h in &mut persistent_h_effs[idx] {
                                    *h = -*h;
                                }
                            } else {
                                *slot = true;
                            }
                        }
                        ReplicaEffect::ClusterExchange => {
                            *slot = true;
                        }
                    }
                }
            }
        }

        let (post_rgcx_best, post_rgcx_idx) = best_cut_and_idx(&replicas);
        if post_rgcx_best > best_cut_overall {
            best_cut_overall = post_rgcx_best;
            best_bits_overall.clear();
            best_bits_overall.extend_from_slice(replicas[post_rgcx_idx].bits());
        }
        if first_hit.is_none() {
            if let Some(target) = target_cut {
                if post_rgcx_best >= target {
                    first_hit = Some(FirstHit {
                        sweep,
                        wall_s: t_run.elapsed().as_secs_f64(),
                        source: HitSource::Rgcx,
                    });
                }
            }
        }

        let cl_per_pair = if cur_pass.total_pairs > 0 {
            (cur_pass.total_clusters as f64) / (cur_pass.total_pairs as f64)
        } else {
            0.0
        };
        checkpoints.push(TrialCheckpoint {
            sweep,
            elapsed_s: t_run.elapsed().as_secs_f64(),
            best_cut_post_dynamics: post_dyn_best,
            best_cut_post_rgcx: post_rgcx_best,
            mean_clusters_per_pair: cl_per_pair,
        });

        if stop_on_target && first_hit.is_some() {
            break;
        }
    }

    if cfg.quench && best_cut_overall != i64::MIN {
        let tq = Instant::now();
        let mut h_eff = if let Some(v) = persistent_h_effs.pop() {
            v
        } else {
            h_eff_pool.into_inner().pop().unwrap_or_else(|| vec![0i64; n])
        };
        metro_graph.init_local_fields_with_graph(graph, &best_bits_overall, &mut h_eff);
        let dq = metro_graph.quench_with_fields_and_graph(
            graph,
            coloring,
            &mut best_bits_overall,
            &mut h_eff,
        );
        best_cut_overall += dq;
        timing.dynamics_s += tq.elapsed().as_secs_f64();
        debug_assert_eq!(best_cut_overall, graph.calculate_cut_bits(&best_bits_overall));
        if dq > 0 && first_hit.is_none() {
            if let Some(target) = target_cut {
                if best_cut_overall >= target {
                    first_hit = Some(FirstHit {
                        sweep,
                        wall_s: t_run.elapsed().as_secs_f64(),
                        source: HitSource::Dynamics,
                    });
                }
            }
        }
    }

    if best_cut_overall == i64::MIN {
        best_cut_overall = graph.calculate_cut_bits(&best_bits_overall);
    }
    timing.total_s = t_run.elapsed().as_secs_f64();
    let best_bits_orig = prepared.into_unpermuted_old_bits(best_bits_overall);
    let cuts: Vec<i64> = replicas.iter().map(|rep| rep.cut()).collect();
    let fingerprint = compute_state_fingerprint(best_cut_overall, &cuts, &best_bits_orig);

    TrialResult {
        trial_idx,
        seed,
        best_cut: best_cut_overall,
        best_bits: best_bits_orig,
        state_fingerprint: fingerprint,
        first_hit,
        sweeps_executed: sweep,
        rgcx_calls,
        timing,
        pass_stats,
        checkpoints,
    }
}

struct BatchTrialRecord {
    summary: TrialSummary,
    first_hit: Option<FirstHit>,
    pass_stats: RgcxPassStats,
    checkpoints: Vec<TrialCheckpoint>,
}

fn build_checkpoint_curve_from_refs(
    items: &[(&[TrialCheckpoint], Option<FirstHit>)],
) -> Vec<CheckpointSummary> {
    let ref_item = items.iter().max_by_key(|(ck, _)| ck.len());
    let max_ckpts = ref_item.map(|(ck, _)| ck.len()).unwrap_or(0);
    let mut curve = Vec::with_capacity(max_ckpts);
    let total_trials = items.len().max(1) as f64;

    if let Some((ref_cks, _)) = ref_item {
        for (c, ref_ck) in ref_cks.iter().enumerate().take(max_ckpts) {
            let sweep = ref_ck.sweep;
            let mut el_sum = 0.0_f64;
            let mut dyn_sum = 0.0_f64;
            let mut rgcx_sum = 0.0_f64;
            let mut cl_sum = 0.0_f64;
            let mut reached = 0usize;
            let mut cut_counted = 0usize;
            for (cks, _) in items {
                if let Some(ck) = cks.get(c) {
                    el_sum += ck.elapsed_s;
                    dyn_sum += ck.best_cut_post_dynamics as f64;
                    rgcx_sum += ck.best_cut_post_rgcx as f64;
                    cl_sum += ck.mean_clusters_per_pair;
                    reached += 1;
                    cut_counted += 1;
                } else if let Some(last_ck) = cks.last() {
                    dyn_sum += last_ck.best_cut_post_dynamics as f64;
                    rgcx_sum += last_ck.best_cut_post_rgcx as f64;
                    cut_counted += 1;
                }
            }
            if reached == 0 {
                continue;
            }
            let rf = reached as f64;
            let cf = cut_counted.max(1) as f64;
            let chits = items
                .iter()
                .filter(|(_, fh)| fh.map(|fh| fh.sweep <= sweep).unwrap_or(false))
                .count();
            curve.push(CheckpointSummary {
                sweep,
                mean_elapsed_s: el_sum / rf,
                mean_cut_post_dynamics: dyn_sum / cf,
                mean_cut_post_rgcx: rgcx_sum / cf,
                mean_clusters_per_pair: cl_sum / rf,
                hit_rate: (chits as f64) / total_trials,
            });
        }
    }
    curve
}

pub fn build_checkpoint_curve(results: &[TrialResult]) -> Vec<CheckpointSummary> {
    let refs: Vec<(&[TrialCheckpoint], Option<FirstHit>)> = results
        .iter()
        .map(|r| (r.checkpoints.as_slice(), r.first_hit))
        .collect();
    build_checkpoint_curve_from_refs(&refs)
}

pub fn run_solve_batch(
    graph: Graph,
    coloring: VertexColoring,
    profile: GraphProfile,
    config: SolveConfig,
    opts: BatchRunOptions,
) -> Result<SolveBatchReport, String> {
    run_solve_batch_with_ram_policy(graph, coloring, profile, config, opts, false)
}

fn finalize_certification_from_best_cut(
    cs: &mut CertificationSummary,
    best_cut: i64,
) -> Result<(), String> {
    if let Some(u) = cs.upper_bound {
        if best_cut > u {
            return Err(format!(
                "invariant violation: best_cut {} exceeds certified upper bound {}",
                best_cut, u
            ));
        }
        cs.optimality_gap = Some(u - best_cut);
        if best_cut == u {
            cs.certified_optimal = true;
            cs.outcome = CertificationOutcome::CertifiedByHeuristic;
        } else {
            cs.certified_optimal = false;
            cs.outcome = CertificationOutcome::NotCertified;
        }
    }
    Ok(())
}

pub fn run_solve_batch_with_ram_policy(
    graph: Graph,
    coloring: VertexColoring,
    profile: GraphProfile,
    mut config: SolveConfig,
    opts: BatchRunOptions,
    allow_oversized_trial: bool,
) -> Result<SolveBatchReport, String> {
    if coloring.graph_id() != graph.graph_id() {
        return Err(format!(
            "coloring graph_id {} does not match graph graph_id {}",
            coloring.graph_id(),
            graph.graph_id()
        ));
    }
    if coloring.num_nodes() != graph.num_nodes() {
        return Err(format!(
            "coloring num_nodes {} does not match graph num_nodes {}",
            coloring.num_nodes(),
            graph.num_nodes()
        ));
    }
    if graph.has_fields() {
        config.certify_torus = false;
        config.warm_start_mwpm = false;
        config.kw_windows = 0;
    }
    if !config.certify_torus {
        config.warm_start_mwpm = false;
        config.kw_windows = 0;
    }
    let pre_lane_width = config.pre_prepare_lane_width();
    config.validate_with_lane_width(pre_lane_width)?;
    if opts.trials == 0 {
        return Err("trials must be >= 1".to_string());
    }

    let mut cert_summary: Option<CertificationSummary> = None;
    let mut repair_opt: Option<TorusMatchingRepair> = None;
    let mut kw_seed_opt: Option<Vec<u64>> = None;
    let mut kw_seed_cut_opt: Option<i64> = None;
    let requested_target = opts.target_cut;
    let mut effective_stop_target = opts.target_cut;
    let mut effective_stop = opts.stop_on_target;

    if config.certify_torus {
        let t_cert = Instant::now();
        let cert_threads = opts.cores.max(1);
        let want_warm = config.kw_windows > 0;
        let known_dims = match profile.topology {
            TopologyClass::SignedTorus2D { width, height } => Some((width, height)),
            _ => None,
        };
        if let Some((dec, repair, torus_warm)) = certify_torus_graph_with_dims(
            &graph,
            known_dims,
            config.certify_attempts,
            opts.seed,
            true,
            cert_threads,
            want_warm,
        )? {
            let certify_time_s = t_cert.elapsed().as_secs_f64();
            let u = dec.upper_bound;
            let direct = dec.has_direct_witness;
            if effective_stop_target.is_none() {
                effective_stop_target = Some(u);
                effective_stop = true;
            }
            let mut summary = CertificationSummary {
                supported_torus: true,
                width: Some(dec.width),
                height: Some(dec.height),
                odd_faces: Some(dec.odd_faces),
                upper_bound: Some(u),
                attempts_requested: config.certify_attempts,
                attempts_run: dec.attempts.len(),
                certify_time_s,
                certified_direct: direct,
                certified_optimal: direct,
                outcome: if direct {
                    CertificationOutcome::CertifiedDirect
                } else {
                    CertificationOutcome::NotCertified
                },
                optimality_gap: if direct { Some(0) } else { None },
                first_feasible_try: dec.first_feasible_try,
                winding: Some(repair.winding()),
                warm_start_used: false,
                warm_start_replicas: 0,
                kw_windows_requested: config.kw_windows,
                kw_windows_run: 0,
                kw_time_s: 0.0,
                kw_init_cut: if direct { Some(u) } else { None },
                kw_best_cut: if direct { Some(u) } else { None },
                kw_certified: false,
            };
            if direct {
                let witness = project_seam_spins_packed(
                    repair.width(),
                    repair.height(),
                    repair.prefer_cut_h(),
                    repair.prefer_cut_v(),
                    repair.repaired_h(),
                    repair.repaired_v(),
                    repair.width() - 1,
                    repair.height() - 1,
                    false,
                );
                let witness_cut = graph.calculate_cut_bits(&witness);
                if witness_cut != u {
                    return Err(format!(
                        "invariant violation: direct certified witness cut {} != upper bound {}",
                        witness_cut, u
                    ));
                }
                let best_objective = GraphObjective(u);
                let best_edge_cut = Some(graph.evaluate_edge_cut_bits(&witness));
                let objective_convention = graph.objective_convention();
                let best_ising_energy = graph
                    .ising_energy_from_typed_objective(best_objective)
                    .raw();
                return Ok(SolveBatchReport {
                    profile,
                    config,
                    executed_kernel: "cert-direct".to_string(),
                    resolved_s3_dynamics: None,
                    cores_requested: opts.cores.max(1),
                    cores_effective: opts.cores.max(1),
                    parallel_mode: opts.parallel_mode,
                    trials: 0,
                    base_seed: opts.seed,
                    target_cut: effective_stop_target,
                    requested_target,
                    effective_stop_target,
                    stop_on_target: effective_stop,
                    batch_wall_s: certify_time_s,
                    mean_trial_wall_s: 0.0,
                    objective_convention,
                    best_objective,
                    best_edge_cut,
                    best_cut: u,
                    best_ising_energy,
                    mean_cut: u as f64,
                    min_cut: u,
                    hits: 0,
                    hit_rate: 0.0,
                    hit_statistics: None,
                    dynamics_pct: 0.0,
                    align_pct: 0.0,
                    rgcx_pct: 0.0,
                    mean_clusters_per_pair: 0.0,
                    certification: Some(summary),
                    checkpoint_curve: Vec::new(),
                    trial_records: Vec::new(),
                    best_witness_bits: Some(witness),
                });
            }
            let effective_kw_windows = if dec.width >= 4 && dec.height >= 4 {
                config.kw_windows
            } else {
                0
            };
            let kw = solve_kw_from_repair_with_warm(
                &graph,
                &repair,
                torus_warm,
                effective_kw_windows,
                cert_threads,
            )?;
            summary.kw_windows_run = kw.windows_run;
            summary.kw_time_s = kw.elapsed_s;
            summary.kw_init_cut = Some(kw.init_cut);
            summary.kw_best_cut = Some(kw.best_cut);
            summary.kw_certified = kw.certified_optimal && kw.windows_run > 0;
            if kw.certified_optimal {
                let mut witness = kw.best_bits;
                if let Some(last) = witness.last_mut() {
                    *last &= graph.last_word_mask();
                }
                let witness_cut = graph.calculate_cut_bits(&witness);
                if kw.best_cut != u || witness_cut != u {
                    return Err(format!(
                        "invariant violation: certified witness cut {}/{} != upper bound {}",
                        kw.best_cut, witness_cut, u
                    ));
                }
                summary.certified_optimal = true;
                summary.outcome = if kw.windows_run == 0 {
                    CertificationOutcome::CertifiedSeam
                } else {
                    CertificationOutcome::CertifiedKw
                };
                summary.optimality_gap = Some(0);
                let executed_kernel = if kw.windows_run == 0 {
                    "cert-seam"
                } else {
                    "cert-kw"
                };
                let best_objective = GraphObjective(u);
                let best_edge_cut = Some(graph.evaluate_edge_cut_bits(&witness));
                let objective_convention = graph.objective_convention();
                let best_ising_energy = graph
                    .ising_energy_from_typed_objective(best_objective)
                    .raw();
                return Ok(SolveBatchReport {
                    profile,
                    config,
                    executed_kernel: executed_kernel.to_string(),
                    resolved_s3_dynamics: None,
                    cores_requested: opts.cores.max(1),
                    cores_effective: opts.cores.max(1),
                    parallel_mode: opts.parallel_mode,
                    trials: 0,
                    base_seed: opts.seed,
                    target_cut: effective_stop_target,
                    requested_target,
                    effective_stop_target,
                    stop_on_target: effective_stop,
                    batch_wall_s: certify_time_s + kw.elapsed_s,
                    mean_trial_wall_s: 0.0,
                    objective_convention,
                    best_objective,
                    best_edge_cut,
                    best_cut: u,
                    best_ising_energy,
                    mean_cut: u as f64,
                    min_cut: u,
                    hits: 0,
                    hit_rate: 0.0,
                    hit_statistics: None,
                    dynamics_pct: 0.0,
                    align_pct: 0.0,
                    rgcx_pct: 0.0,
                    mean_clusters_per_pair: 0.0,
                    certification: Some(summary),
                    checkpoint_curve: Vec::new(),
                    trial_records: Vec::new(),
                    best_witness_bits: Some(witness),
                });
            }
            if config.kw_windows > 0 {
                kw_seed_opt = Some(kw.best_bits);
                kw_seed_cut_opt = Some(kw.best_cut);
            }
            cert_summary = Some(summary);
            if config.warm_start_mwpm && config.kernel != KernelKind::S3 {
                repair_opt = Some(repair);
            } else {
                drop(repair);
            }
        }
    }

    let num_nodes = graph.num_nodes();
    let prepared = PreparedSolver::prepare(
        graph,
        coloring,
        profile.clone(),
        &config,
        repair_opt,
    )?
    .with_kw_seed_and_cut(kw_seed_opt, kw_seed_cut_opt);
    let warm_start_replicas = prepared.warm_start_replicas(&config);
    if let Some(ref mut cs) = cert_summary {
        cs.warm_start_replicas = warm_start_replicas;
        cs.warm_start_used = warm_start_replicas > 0;
    }

    let resource_plan = ResourcePlan::compile(
        &prepared,
        &config,
        opts.trials,
        opts.cores,
        opts.parallel_mode,
        opts.emit_spins,
        TRIAL_RAM_BUDGET_BYTES,
        allow_oversized_trial,
    )?;
    let requested_cores = opts.cores.max(1);
    let effective_cores = match opts.parallel_mode {
        ParallelMode::Trials => {
            let wanted = requested_cores.min(opts.trials).max(1);
            let single_trial_footprint = resource_plan
                .retained_output_bytes
                .saturating_add(resource_plan.per_trial_bytes)
                .saturating_add(resource_plan.transient_bytes);
            if single_trial_footprint > TRIAL_RAM_BUDGET_BYTES {
                eprintln!(
                    "Warning: single trial footprint ({:.1} MiB dynamic, {:.1} MiB peak with shared) exceeds 4.0 GiB RAM guard; proceeding because --allow-oversized-trial is set.",
                    (single_trial_footprint as f64) / (1024.0 * 1024.0),
                    (resource_plan.shared_bytes.saturating_add(single_trial_footprint) as f64)
                        / (1024.0 * 1024.0),
                );
            }
            if wanted > resource_plan.concurrent_trials {
                eprintln!(
                    "Note: capping --parallel-mode trials concurrency from {} to {} workers (~{:.1} MiB/trial, ~{:.1} MiB shared, ~{:.1} MiB retained, 4.0 GiB RAM guard).",
                    wanted,
                    resource_plan.concurrent_trials,
                    (resource_plan.per_trial_bytes as f64) / (1024.0 * 1024.0),
                    (resource_plan.shared_bytes as f64) / (1024.0 * 1024.0),
                    (resource_plan.retained_output_bytes as f64) / (1024.0 * 1024.0),
                );
            }
            resource_plan.concurrent_trials
        }
        ParallelMode::Inside => {
            let max_inside = prepared.max_inside_parallelism(&config);
            let wanted = requested_cores.min(max_inside).max(1);
            let trial_footprint = resource_plan.trial_footprint_bytes();
            if trial_footprint > TRIAL_RAM_BUDGET_BYTES {
                eprintln!(
                    "Warning: single trial footprint ({:.1} MiB dynamic, {:.1} MiB peak with shared) exceeds 4.0 GiB RAM guard; proceeding because --allow-oversized-trial is set.",
                    (trial_footprint as f64) / (1024.0 * 1024.0),
                    (resource_plan.peak_bytes() as f64) / (1024.0 * 1024.0),
                );
            }
            if resource_plan.workers_per_trial < wanted {
                let per_trial = prepared.estimate_trial_working_set_bytes(&config, wanted);
                eprintln!(
                    "Note: capping --parallel-mode inside concurrency from {} to {} workers (~{:.1} MiB at {} workers, ~{:.1} MiB shared, ~{:.1} MiB retained, 4.0 GiB RAM guard).",
                    wanted,
                    resource_plan.workers_per_trial,
                    (per_trial as f64) / (1024.0 * 1024.0),
                    wanted,
                    (resource_plan.shared_bytes as f64) / (1024.0 * 1024.0),
                    (resource_plan.retained_output_bytes as f64) / (1024.0 * 1024.0),
                );
            }
            resource_plan.workers_per_trial
        }
    };

    let seed_stride = (config.replicas as u64).max(1000);
    let trial_seeds: Vec<u64> = (0..opts.trials)
        .map(|i| opts.seed.wrapping_add((i as u64).wrapping_mul(seed_stride)))
        .collect();

    let best_witness: std::sync::Mutex<(i64, usize, Option<Vec<u64>>)> =
        std::sync::Mutex::new((i64::MIN, usize::MAX, None));
    let finalize_trial = |mut r: TrialResult| -> BatchTrialRecord {
        let best_spins = if opts.emit_spins {
            Some(bits_to_spin_string(&r.best_bits, num_nodes))
        } else {
            None
        };
        let trial_objective = r.best_objective();
        let trial_edge_cut = Some(prepared.graph.evaluate_edge_cut_bits(&r.best_bits));
        let trial_convention = prepared.graph.objective_convention();
        {
            let mut guard = best_witness.lock().unwrap_or_else(|e| e.into_inner());
            if r.best_cut > guard.0 || (r.best_cut == guard.0 && r.trial_idx < guard.1) {
                guard.0 = r.best_cut;
                guard.1 = r.trial_idx;
                guard.2 = Some(std::mem::take(&mut r.best_bits));
            }
        }
        drop(r.best_bits);
        BatchTrialRecord {
            summary: TrialSummary {
                trial_idx: r.trial_idx,
                seed: r.seed,
                objective_convention: trial_convention,
                best_objective: trial_objective,
                best_edge_cut: trial_edge_cut,
                best_cut: r.best_cut,
                state_fingerprint: r.state_fingerprint,
                best_spins,
                first_hit: r.first_hit,
                sweeps_executed: r.sweeps_executed,
                rgcx_calls: r.rgcx_calls,
                total_s: r.timing.total_s,
                dynamics_s: r.timing.dynamics_s,
                align_s: r.timing.align_s,
                rgcx_s: r.timing.rgcx_s,
            },
            first_hit: r.first_hit,
            pass_stats: r.pass_stats,
            checkpoints: r.checkpoints,
        }
    };

    let run_trials = || -> Result<Vec<BatchTrialRecord>, String> {
        match opts.parallel_mode {
            ParallelMode::Inside => {
                let par_inside = effective_cores > 1;
                trial_seeds
                    .iter()
                    .enumerate()
                    .map(|(idx, &s)| {
                        prepared
                            .run_trial(idx, s, effective_stop_target, effective_stop, par_inside)
                            .map(finalize_trial)
                    })
                    .collect()
            }
            ParallelMode::Trials => {
                if effective_cores > 1 {
                    trial_seeds
                        .par_iter()
                        .enumerate()
                        .map(|(idx, &s)| {
                            prepared
                                .run_trial(idx, s, effective_stop_target, effective_stop, false)
                                .map(finalize_trial)
                        })
                        .collect()
                } else {
                    trial_seeds
                        .iter()
                        .enumerate()
                        .map(|(idx, &s)| {
                            prepared
                                .run_trial(idx, s, effective_stop_target, effective_stop, false)
                                .map(finalize_trial)
                        })
                        .collect()
                }
            }
        }
    };

    let t_batch = Instant::now();
    let batch_records: Vec<BatchTrialRecord> = if effective_cores <= 1 {
        run_trials()?
    } else {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(effective_cores)
            .build()
            .map_err(|e| format!("failed to build rayon thread pool: {}", e))?;
        pool.install(run_trials)?
    };
    let batch_wall_s = t_batch.elapsed().as_secs_f64();
    let best_witness_bits = best_witness
        .into_inner()
        .unwrap_or_else(|e| e.into_inner())
        .2;

    let best_cut = batch_records
        .iter()
        .map(|r| r.summary.best_cut)
        .max()
        .unwrap_or(i64::MIN);
    let best_ising_energy = prepared.graph.ising_energy_from_objective(best_cut);
    let min_cut = batch_records
        .iter()
        .map(|r| r.summary.best_cut)
        .min()
        .unwrap_or(i64::MIN);
    let mean_cut = batch_records
        .iter()
        .map(|r| r.summary.best_cut as f64)
        .sum::<f64>()
        / (batch_records.len() as f64);
    let mean_trial_wall_s = batch_records
        .iter()
        .map(|r| r.summary.total_s)
        .sum::<f64>()
        / (batch_records.len() as f64);

    let hits = if let Some(target) = effective_stop_target {
        batch_records
            .iter()
            .filter(|r| r.summary.best_cut >= target)
            .count()
    } else {
        batch_records
            .iter()
            .filter(|r| r.summary.best_cut == best_cut)
            .count()
    };
    let hit_rate = (hits as f64) / (batch_records.len() as f64);
    let hit_statistics = Some(HitStatistics {
        hits,
        trials: batch_records.len(),
        hit_rate,
    });

    if let Some(ref mut cs) = cert_summary {
        finalize_certification_from_best_cut(cs, best_cut)?;
    }

    let total_dyn: f64 = batch_records.iter().map(|r| r.summary.dynamics_s).sum();
    let total_align: f64 = batch_records.iter().map(|r| r.summary.align_s).sum();
    let total_rgcx: f64 = batch_records.iter().map(|r| r.summary.rgcx_s).sum();
    let total_t = (total_dyn + total_align + total_rgcx).max(1e-12);

    let sum_pairs: usize = batch_records.iter().map(|r| r.pass_stats.total_pairs).sum();
    let sum_clusters: usize = batch_records
        .iter()
        .map(|r| r.pass_stats.total_clusters)
        .sum();
    let mean_clusters_per_pair = if sum_pairs > 0 {
        (sum_clusters as f64) / (sum_pairs as f64)
    } else {
        0.0
    };

    let ckpt_refs: Vec<(&[TrialCheckpoint], Option<FirstHit>)> = batch_records
        .iter()
        .map(|r| (r.checkpoints.as_slice(), r.first_hit))
        .collect();
    let checkpoint_curve = build_checkpoint_curve_from_refs(&ckpt_refs);
    let trials_count = batch_records.len();
    let trial_records: Vec<TrialSummary> = batch_records.into_iter().map(|r| r.summary).collect();

    let executed_kernel = prepared.executed_kernel_name(&config).to_string();
    let resolved_s3_dynamics = prepared.resolved_s3_dynamics();
    let objective_convention = prepared.graph.objective_convention();
    let best_objective = GraphObjective(best_cut);
    let best_edge_cut = best_witness_bits
        .as_deref()
        .map(|bits| prepared.graph.evaluate_edge_cut_bits(bits))
        .or_else(|| prepared.graph.cut_value_from_objective(best_objective));
    Ok(SolveBatchReport {
        profile,
        config,
        executed_kernel,
        resolved_s3_dynamics,
        cores_requested: requested_cores,
        cores_effective: effective_cores,
        parallel_mode: opts.parallel_mode,
        trials: trials_count,
        base_seed: opts.seed,
        target_cut: effective_stop_target,
        requested_target,
        effective_stop_target,
        stop_on_target: effective_stop,
        batch_wall_s,
        mean_trial_wall_s,
        objective_convention,
        best_objective,
        best_edge_cut,
        best_cut,
        best_ising_energy,
        mean_cut,
        min_cut,
        hits,
        hit_rate,
        hit_statistics,
        dynamics_pct: 100.0 * total_dyn / total_t,
        align_pct: 100.0 * total_align / total_t,
        rgcx_pct: 100.0 * total_rgcx / total_t,
        mean_clusters_per_pair,
        certification: cert_summary,
        checkpoint_curve,
        trial_records,
        best_witness_bits,
    })
}

pub fn default_pair_schedule() -> PairSchedule {
    PairSchedule::Butterfly2
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{generate_torus_edges, TorusDim};
    use crate::kw_window::solve_kw_from_repair;
    use crate::torus_cert::certify_torus_graph;

    #[test]
    fn s1_s3_and_msc_are_seq_par_bit_identical() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 8, 21).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        let vc = VertexColoring::compute(&g);
        let prof = GraphProfile::analyze(&g, &vc);

        for (kernel, replicas) in [
            (KernelKind::S1, 16usize),
            (KernelKind::S3, 8usize),
            (KernelKind::MetropolisMsc, 64usize),
        ] {
            let prep = PreparedSolver::build(g.clone(), vc.clone(), prof.clone(), kernel, None)
                .unwrap();
            let cfg = SolveConfig {
                kernel,
                s3_dynamics: S3Dynamics::Auto,
                replicas,
                sweeps: 128,
                warmup_sweeps: 64,
                interval: 64,
                alpha_deg: 3.5,
                temperature: 0.46,
                temp_final: None,
                quench: false,
                no_rgcx: false,
                s3_random_cuts: 4,
                pair_schedule: PairSchedule::Butterfly2,
                certify_torus: false,
                certify_attempts: 1,
                warm_start_mwpm: false,
                warm_start_jitter_deg: 15.0,
                warm_start_random_frac: 0.5,
                kw_windows: 0,
                enable_rcm_reorder: false,
            };
            let seq = run_single_trial(&prep, &cfg, 0, 42, None, false, false).unwrap();
            let par = run_single_trial(&prep, &cfg, 0, 42, None, false, true).unwrap();
            assert_eq!(seq.best_cut, par.best_cut);
            assert_eq!(seq.state_fingerprint, par.state_fingerprint);
            assert_eq!(seq.best_bits, par.best_bits);
            assert_eq!(seq.best_cut, g.calculate_cut_bits(&seq.best_bits));
        }
    }

    #[test]
    fn brute_force_4x4_frustrated_torus_with_fields_exact_optimum_s1_s3_and_metropolis() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 4, 31415).unwrap();
        assert_eq!(n, 16);
        let fields: Vec<i32> = vec![
            1, -2, 0, 1, -1, 2, -1, 0, 2, -1, 1, -2, 0, 1, -1, 2,
        ];
        let g = Graph::from_edges_and_fields(n, edges.clone(), fields.clone()).unwrap();
        assert!(g.has_fields());

        let mut exact_opt_obj = i64::MIN;
        let mut exact_min_ising = i64::MAX;
        let mut saw_asymmetry = false;
        for state in 0u32..(1u32 << 16) {
            let bits = [state as u64];
            let obj = g.calculate_cut_bits(&bits);
            let mut direct_pair_cut = 0i64;
            let mut direct_ising = 0i64;
            for &(u, v, w) in &edges {
                let su = if ((state >> u) & 1) != 0 { 1i64 } else { -1i64 };
                let sv = if ((state >> v) & 1) != 0 { 1i64 } else { -1i64 };
                if su != sv {
                    direct_pair_cut += i64::from(w);
                }
                direct_ising += i64::from(w) * su * sv;
            }
            let mut direct_field_sum = 0i64;
            for (i, &h) in fields.iter().enumerate() {
                let si = if ((state >> i) & 1) != 0 { 1i64 } else { -1i64 };
                direct_field_sum += i64::from(h) * si;
            }
            let direct_obj = 2 * direct_pair_cut - direct_field_sum;
            direct_ising += direct_field_sum;
            assert_eq!(obj, direct_obj);
            assert_eq!(g.ising_energy_from_objective(obj), direct_ising);
            if obj > exact_opt_obj {
                exact_opt_obj = obj;
            }
            if direct_ising < exact_min_ising {
                exact_min_ising = direct_ising;
            }
            if state == 0 {
                let comp = g.calculate_cut_bits(&[0xFFFFu64]);
                if obj != comp {
                    saw_asymmetry = true;
                }
            }
        }
        assert!(saw_asymmetry);
        assert_eq!(g.ising_energy_from_objective(exact_opt_obj), exact_min_ising);

        let vc = VertexColoring::compute(&g);
        let prof = GraphProfile::analyze(&g, &vc);
        assert!(prof.has_fields);

        for (kernel, replicas, alpha_deg, temp) in [
            (KernelKind::S1, 32usize, 2.0, 0.9),
            (KernelKind::S3, 16usize, 2.0, 0.9),
            (KernelKind::MetropolisMsc, 64usize, 2.0, 0.9),
        ] {
            let prep = PreparedSolver::build(g.clone(), vc.clone(), prof.clone(), kernel, None)
                .unwrap();
            let cfg = SolveConfig {
                kernel,
                s3_dynamics: S3Dynamics::Auto,
                replicas,
                sweeps: 512,
                warmup_sweeps: 64,
                interval: 64,
                alpha_deg,
                temperature: temp,
                temp_final: None,
                quench: false,
                no_rgcx: false,
                s3_random_cuts: 4,
                pair_schedule: PairSchedule::Butterfly2,
                certify_torus: false,
                certify_attempts: 1,
                warm_start_mwpm: false,
                warm_start_jitter_deg: 15.0,
                warm_start_random_frac: 0.5,
                kw_windows: 0,
                enable_rcm_reorder: false,
            };
            let seq = run_single_trial(&prep, &cfg, 0, 77, None, false, false).unwrap();
            let par = run_single_trial(&prep, &cfg, 0, 77, None, false, true).unwrap();
            assert_eq!(seq.best_cut, par.best_cut);
            assert_eq!(seq.state_fingerprint, par.state_fingerprint);
            assert_eq!(seq.best_bits, par.best_bits);
            assert_eq!(seq.best_cut, g.calculate_cut_bits(&seq.best_bits));
            assert_eq!(
                seq.best_cut,
                exact_opt_obj,
                "kernel {} missed exact brute-force optimum {} (got {})",
                kernel.as_str(),
                exact_opt_obj,
                seq.best_cut
            );
        }

        let auto_cfg = SolveConfig::auto_for(&prof, true);
        assert!(!auto_cfg.certify_torus);
        assert!(!auto_cfg.warm_start_mwpm);
        assert_eq!(auto_cfg.kw_windows, 0);
        let mut quick_cfg = auto_cfg;
        quick_cfg.sweeps = 512;
        quick_cfg.warmup_sweeps = 64;
        quick_cfg.kw_windows = 4;
        let report = run_solve_batch(
            g,
            vc,
            prof,
            quick_cfg,
            BatchRunOptions {
                trials: 1,
                seed: 77,
                cores: 1,
                parallel_mode: ParallelMode::Inside,
                target_cut: Some(exact_opt_obj),
                stop_on_target: true,
                emit_spins: false,
            },
        )
        .unwrap();
        assert!(report.certification.is_none());
        assert_eq!(report.config.kw_windows, 0);
        assert_eq!(report.best_cut, exact_opt_obj);
        assert_eq!(report.best_ising_energy, exact_min_ising);
        assert_eq!(report.hits, 1);
    }

    #[test]
    fn scaled_i32_fixed_point_4x4_with_fields_exact_optimum_s1_and_s3() {
        let (n, raw_edges) = generate_torus_edges(TorusDim::D2, 4, 27182).unwrap();
        let edges: Vec<(u32, u32, i32)> = raw_edges
            .into_iter()
            .enumerate()
            .map(|(idx, (u, v, w))| {
                let jitter = ((idx as i32 % 5) - 2) * 75;
                (u, v, w * 1000 + jitter)
            })
            .collect();
        let fields: Vec<i32> = (0..n)
            .map(|i| match i % 4 {
                0 => 450,
                1 => -625,
                2 => 300,
                _ => -175,
            })
            .collect();
        let g = Graph::from_edges_and_fields(n, edges, fields).unwrap();
        assert!(g.has_fields());
        assert!(!g.weights_fit_i8());

        let mut exact_opt_obj = i64::MIN;
        for state in 0u32..(1u32 << 16) {
            let obj = g.calculate_cut_bits(&[state as u64]);
            if obj > exact_opt_obj {
                exact_opt_obj = obj;
            }
        }

        let vc = VertexColoring::compute(&g);
        let prof = GraphProfile::analyze(&g, &vc);
        let auto_cfg = SolveConfig::auto_for(&prof, true);
        assert_eq!(auto_cfg.kernel, KernelKind::S3);
        assert!(!auto_cfg.certify_torus);

        for (kernel, replicas) in [(KernelKind::S1, 32usize), (KernelKind::S3, 16usize)] {
            let prep = PreparedSolver::build(g.clone(), vc.clone(), prof.clone(), kernel, None)
                .unwrap();
            let cfg = SolveConfig {
                kernel,
                s3_dynamics: S3Dynamics::Auto,
                replicas,
                sweeps: 512,
                warmup_sweeps: 64,
                interval: 64,
                alpha_deg: auto_cfg.alpha_deg,
                temperature: 250.0,
                temp_final: None,
                quench: false,
                no_rgcx: false,
                s3_random_cuts: 4,
                pair_schedule: PairSchedule::Butterfly2,
                certify_torus: false,
                certify_attempts: 1,
                warm_start_mwpm: false,
                warm_start_jitter_deg: 15.0,
                warm_start_random_frac: 0.5,
                kw_windows: 0,
                enable_rcm_reorder: false,
            };
            let res = run_single_trial(&prep, &cfg, 0, 123, None, false, false).unwrap();
            assert_eq!(res.best_cut, g.calculate_cut_bits(&res.best_bits));
            assert_eq!(
                res.best_cut,
                exact_opt_obj,
                "scaled i32 kernel {} missed exact optimum {} (got {})",
                kernel.as_str(),
                exact_opt_obj,
                res.best_cut
            );
        }
    }

    #[test]
    fn kw_hybrid_run_solve_batch_certifies_and_falls_back_cleanly() {
        let mut saw_nontrivial = false;
        for seed in 1u64..=12 {
            let (n, edges) = generate_torus_edges(TorusDim::D2, 12, seed).unwrap();
            let g = Graph::from_edges(n, edges).unwrap();
            let vc = VertexColoring::compute(&g);
            let prof = GraphProfile::analyze(&g, &vc);
            let mut cfg = SolveConfig::auto_for(&prof, true);
            cfg.replicas = 16;
            cfg.sweeps = 128;
            cfg.kw_windows = 4;

            let rep = run_solve_batch(
                g,
                vc,
                prof,
                cfg,
                BatchRunOptions {
                    trials: 1,
                    seed,
                    cores: 1,
                    parallel_mode: ParallelMode::Inside,
                    target_cut: None,
                    stop_on_target: false,
                    emit_spins: false,
                },
            )
            .unwrap();

            let cert = rep.certification.as_ref().unwrap();
            let u = cert.upper_bound.unwrap();
            assert!(rep.best_cut <= u);
            if !cert.certified_direct {
                saw_nontrivial = true;
                assert!(cert.kw_windows_run >= 1);
                assert!(cert.kw_windows_run <= 4);
                let kw_best = cert.kw_best_cut.unwrap();
                assert!(rep.best_cut >= kw_best);
                if cert.kw_certified {
                    assert_eq!(rep.best_cut, u);
                    assert_eq!(rep.trials, 0);
                    assert!(cert.certified_optimal);
                    assert_eq!(cert.optimality_gap, Some(0));
                }
            }
        }
        assert!(saw_nontrivial);
    }

    #[test]
    fn raw_ising_energy_matches_exact_hamiltonian_zero_error() {
        let eval_raw_ising = |text: &str, bits: &[u64]| -> i64 {
            let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty());
            let _header = lines.next().expect("header");
            let mut energy = 0i64;
            for line in lines {
                let mut it = line.split_whitespace();
                let u = it.next().unwrap().parse::<usize>().unwrap() - 1;
                let v = it.next().unwrap().parse::<usize>().unwrap() - 1;
                let w = it.next().unwrap().parse::<i64>().unwrap();
                let su = if ((bits[u >> 6] >> (u & 63)) & 1) != 0 {
                    1i64
                } else {
                    -1i64
                };
                if u == v {
                    energy += w * su;
                } else {
                    let sv = if ((bits[v >> 6] >> (v & 63)) & 1) != 0 {
                        1i64
                    } else {
                        -1i64
                    };
                    energy += w * su * sv;
                }
            }
            energy
        };

        let sample = "4 6\n1 2 1000\n2 3 -500\n3 4 750\n4 1 -250\n1 1 300\n3 3 -450\n";
        let g = crate::graph::load_gset_reader(std::io::Cursor::new(sample), "sample").unwrap();
        let vc = VertexColoring::compute(&g);
        let prof = GraphProfile::analyze(&g, &vc);
        let prep = PreparedSolver::build(g.clone(), vc.clone(), prof.clone(), KernelKind::S1, None)
            .unwrap();
        let cfg = SolveConfig {
            kernel: KernelKind::S1,
            s3_dynamics: S3Dynamics::Auto,
            replicas: 8,
            sweeps: 64,
            warmup_sweeps: 16,
            interval: 16,
            alpha_deg: 0.002,
            temperature: 100.0,
            temp_final: None,
            quench: false,
            no_rgcx: false,
            s3_random_cuts: 4,
            pair_schedule: PairSchedule::Butterfly2,
            certify_torus: false,
            certify_attempts: 1,
            warm_start_mwpm: false,
            warm_start_jitter_deg: 15.0,
            warm_start_random_frac: 0.5,
            kw_windows: 0,
            enable_rcm_reorder: false,
        };
        let trial = run_single_trial(&prep, &cfg, 0, 1, None, false, false).unwrap();
        let raw_e = eval_raw_ising(sample, &trial.best_bits);
        assert_eq!(g.ising_energy_from_objective(trial.best_cut), raw_e);

        if let Ok(path) = std::env::var("PHASELOOM_VERIFY_ISING_FILE") {
            let text = std::fs::read_to_string(&path).expect("readable ising file");
            let gf = crate::graph::load_gset_reader(std::io::Cursor::new(text.as_str()), &path)
                .expect("valid ising graph");
            assert!(gf.has_fields());
            let vcf = VertexColoring::compute(&gf);
            let proff = GraphProfile::analyze(&gf, &vcf);
            let mut cfgf = SolveConfig::auto_for(&proff, true);
            cfgf.kernel = KernelKind::S1;
            cfgf.replicas = 8;
            cfgf.sweeps = 32;
            cfgf.warmup_sweeps = 16;
            cfgf.interval = 16;
            let prepf = PreparedSolver::build(
                gf.clone(),
                vcf.clone(),
                proff.clone(),
                cfgf.kernel,
                None,
            )
            .unwrap();
            let tr = run_single_trial(&prepf, &cfgf, 0, 1, None, false, false).unwrap();
            let expected_raw_e = eval_raw_ising(&text, &tr.best_bits);
            assert_eq!(gf.ising_energy_from_objective(tr.best_cut), expected_raw_e);
            let batch = run_solve_batch(
                gf,
                vcf,
                proff,
                cfgf,
                BatchRunOptions {
                    trials: 1,
                    seed: 1,
                    cores: 1,
                    parallel_mode: ParallelMode::Inside,
                    target_cut: None,
                    stop_on_target: false,
                    emit_spins: false,
                },
            )
            .unwrap();
            assert_eq!(batch.best_cut, tr.best_cut);
            assert_eq!(batch.best_ising_energy, expected_raw_e);
        }
    }

    #[test]
    fn emit_spins_matches_exact_energy_cut_and_preserves_fingerprint() {
        let eval_spin_string = |g: &Graph, spin_str: &str| -> (i64, i64) {
            assert_eq!(spin_str.len(), g.num_nodes());
            let spins: Vec<i64> = spin_str
                .bytes()
                .map(|b| match b {
                    b'1' => 1i64,
                    b'0' => -1i64,
                    other => panic!("unexpected spin char byte {}", other),
                })
                .collect();
            let mut pair_cut = 0i64;
            let mut ising_e = 0i64;
            for &(u, v, w) in g.edges() {
                let su = spins[u as usize];
                let sv = spins[v as usize];
                let wi = i64::from(w);
                if su != sv {
                    pair_cut += wi;
                }
                ising_e += wi * su * sv;
            }
            if !g.has_fields() {
                (pair_cut, ising_e)
            } else {
                let mut field_sum = 0i64;
                for (i, &h) in g.fields().iter().enumerate() {
                    field_sum += i64::from(h) * spins[i];
                }
                (2 * pair_cut - field_sum, ising_e + field_sum)
            }
        };

        let (n0, edges0) = generate_torus_edges(TorusDim::D2, 6, 99).unwrap();
        let g_no_field = Graph::from_edges(n0, edges0.clone()).unwrap();

        let fields1: Vec<i32> = (0..n0)
            .map(|i| match i % 5 {
                0 => 3,
                1 => -2,
                2 => 0,
                3 => 4,
                _ => -5,
            })
            .collect();
        let weighted_edges1: Vec<(u32, u32, i32)> = edges0
            .into_iter()
            .enumerate()
            .map(|(k, (u, v, w))| (u, v, w * (1 + (k as i32 % 3))))
            .collect();
        let g_with_field = Graph::from_edges_and_fields(n0, weighted_edges1, fields1).unwrap();

        for g in [g_no_field, g_with_field] {
            let vc = VertexColoring::compute(&g);
            let prof = GraphProfile::analyze(&g, &vc);
            let cfg = SolveConfig {
                kernel: KernelKind::S1,
                s3_dynamics: S3Dynamics::Auto,
                replicas: 16,
                sweeps: 128,
                warmup_sweeps: 64,
                interval: 64,
                alpha_deg: 2.5,
                temperature: 0.9,
                temp_final: None,
                quench: false,
                no_rgcx: false,
                s3_random_cuts: 4,
                pair_schedule: PairSchedule::Butterfly2,
                certify_torus: false,
                certify_attempts: 1,
                warm_start_mwpm: false,
                warm_start_jitter_deg: 15.0,
                warm_start_random_frac: 0.5,
                kw_windows: 0,
                enable_rcm_reorder: false,
            };

            let rep_without = run_solve_batch(
                g.clone(),
                vc.clone(),
                prof.clone(),
                cfg.clone(),
                BatchRunOptions {
                    trials: 2,
                    seed: 17,
                    cores: 2,
                    parallel_mode: ParallelMode::Inside,
                    target_cut: None,
                    stop_on_target: false,
                    emit_spins: false,
                },
            )
            .unwrap();

            let rep_with = run_solve_batch(
                g.clone(),
                vc,
                prof,
                cfg,
                BatchRunOptions {
                    trials: 2,
                    seed: 17,
                    cores: 2,
                    parallel_mode: ParallelMode::Inside,
                    target_cut: None,
                    stop_on_target: false,
                    emit_spins: true,
                },
            )
            .unwrap();

            assert_eq!(rep_without.best_cut, rep_with.best_cut);
            assert_eq!(rep_without.best_ising_energy, rep_with.best_ising_energy);
            assert_eq!(rep_without.trial_records.len(), 2);
            assert_eq!(rep_with.trial_records.len(), 2);

            let json_without = serde_json::to_string(&rep_without).unwrap();
            assert!(!json_without.contains("best_spins"));
            let json_with = serde_json::to_string(&rep_with).unwrap();
            assert!(json_with.contains("best_spins"));

            let mut best_eval_cut = i64::MIN;
            let mut best_eval_ising = i64::MAX;
            for (tr0, tr1) in rep_without
                .trial_records
                .iter()
                .zip(rep_with.trial_records.iter())
            {
                assert_eq!(tr0.best_cut, tr1.best_cut);
                assert_eq!(tr0.state_fingerprint, tr1.state_fingerprint);
                assert!(tr0.best_spins.is_none());
                let spin_str = tr1.best_spins.as_ref().expect("best_spins present");
                let (eval_cut, eval_ising) = eval_spin_string(&g, spin_str);
                assert_eq!(eval_cut, tr1.best_cut);
                assert_eq!(eval_ising, g.ising_energy_from_objective(tr1.best_cut));
                if eval_cut > best_eval_cut {
                    best_eval_cut = eval_cut;
                }
                if eval_ising < best_eval_ising {
                    best_eval_ising = eval_ising;
                }
            }
            assert_eq!(best_eval_cut, rep_with.best_cut);
            assert_eq!(best_eval_ising, rep_with.best_ising_energy);
        }
    }

    #[test]
    fn sa_cooling_and_quench_reach_local_minimum_and_report_honest_executed_kernel() {
        let assert_local_min = |g: &Graph, bits: &[u64]| {
            let base_e = g.ising_energy_from_objective(g.calculate_cut_bits(bits));
            let mut trial = bits.to_vec();
            for u in 0..g.num_nodes() {
                trial[u >> 6] ^= 1u64 << (u & 63);
                let flipped_e = g.ising_energy_from_objective(g.calculate_cut_bits(&trial));
                assert!(
                    flipped_e >= base_e,
                    "vertex {} flip lowered Ising energy from {} to {}",
                    u,
                    base_e,
                    flipped_e
                );
                trial[u >> 6] ^= 1u64 << (u & 63);
            }
        };

        let (n, edges) = generate_torus_edges(TorusDim::D2, 8, 53).unwrap();
        let g_torus = Graph::from_edges(n, edges.clone()).unwrap();
        let vc_torus = VertexColoring::compute(&g_torus);
        let prof_torus = GraphProfile::analyze(&g_torus, &vc_torus);

        let cfg_metro_msc = SolveConfig {
            kernel: KernelKind::MetropolisMsc,
            s3_dynamics: S3Dynamics::Auto,
            replicas: 64,
            sweeps: 64,
            warmup_sweeps: 32,
            interval: 32,
            alpha_deg: 1.5,
            temperature: 0.46,
            temp_final: None,
            quench: false,
            no_rgcx: false,
            s3_random_cuts: 4,
            pair_schedule: PairSchedule::Butterfly2,
            certify_torus: false,
            certify_attempts: 1,
            warm_start_mwpm: false,
            warm_start_jitter_deg: 15.0,
            warm_start_random_frac: 0.5,
            kw_windows: 0,
            enable_rcm_reorder: false,
        };
        let rep_msc = run_solve_batch(
            g_torus.clone(),
            vc_torus.clone(),
            prof_torus.clone(),
            cfg_metro_msc.clone(),
            BatchRunOptions {
                trials: 1,
                seed: 11,
                cores: 1,
                parallel_mode: ParallelMode::Inside,
                target_cut: None,
                stop_on_target: false,
                emit_spins: false,
            },
        )
        .unwrap();
        assert_eq!(rep_msc.executed_kernel, "metropolis-msc");

        let mut cfg_sa_msc = cfg_metro_msc;
        cfg_sa_msc.temperature = 4.0;
        cfg_sa_msc.temp_final = Some(0.2);
        cfg_sa_msc.quench = true;
        let prep_msc = PreparedSolver::build(
            g_torus.clone(),
            vc_torus.clone(),
            prof_torus.clone(),
            KernelKind::MetropolisMsc,
            None,
        )
        .unwrap();
        assert_eq!(prep_msc.executed_kernel_name(&cfg_sa_msc), "sa-msc-64way");
        let seq_msc = run_single_trial(&prep_msc, &cfg_sa_msc, 0, 11, None, false, false).unwrap();
        let par_msc = run_single_trial(&prep_msc, &cfg_sa_msc, 0, 11, None, false, true).unwrap();
        assert_eq!(seq_msc.best_cut, par_msc.best_cut);
        assert_eq!(seq_msc.best_bits, par_msc.best_bits);
        assert_eq!(seq_msc.state_fingerprint, par_msc.state_fingerprint);
        assert_eq!(seq_msc.best_cut, g_torus.calculate_cut_bits(&seq_msc.best_bits));
        assert_local_min(&g_torus, &seq_msc.best_bits);

        let fields: Vec<i32> = (0..n).map(|i| ((i as i32 % 5) - 2) * 2).collect();
        let g_field = Graph::from_edges_and_fields(n, edges, fields).unwrap();
        let vc_field = VertexColoring::compute(&g_field);
        let prof_field = GraphProfile::analyze(&g_field, &vc_field);

        let cfg_metro_scalar = SolveConfig {
            kernel: KernelKind::MetropolisMsc,
            s3_dynamics: S3Dynamics::Auto,
            replicas: 64,
            sweeps: 128,
            warmup_sweeps: 64,
            interval: 64,
            alpha_deg: 1.5,
            temperature: 8.0,
            temp_final: None,
            quench: false,
            no_rgcx: true,
            s3_random_cuts: 4,
            pair_schedule: PairSchedule::Butterfly2,
            certify_torus: false,
            certify_attempts: 1,
            warm_start_mwpm: false,
            warm_start_jitter_deg: 15.0,
            warm_start_random_frac: 0.5,
            kw_windows: 0,
            enable_rcm_reorder: false,
        };
        let rep_scalar = run_solve_batch(
            g_field.clone(),
            vc_field.clone(),
            prof_field.clone(),
            cfg_metro_scalar.clone(),
            BatchRunOptions {
                trials: 1,
                seed: 23,
                cores: 1,
                parallel_mode: ParallelMode::Inside,
                target_cut: None,
                stop_on_target: false,
                emit_spins: false,
            },
        )
        .unwrap();
        assert_eq!(rep_scalar.executed_kernel, "metropolis-csr-scalar");

        let mut cfg_sa_scalar = cfg_metro_scalar;
        cfg_sa_scalar.temp_final = Some(0.2);
        cfg_sa_scalar.quench = true;
        let rep_sa_scalar = run_solve_batch(
            g_field.clone(),
            vc_field.clone(),
            prof_field.clone(),
            cfg_sa_scalar.clone(),
            BatchRunOptions {
                trials: 1,
                seed: 23,
                cores: 1,
                parallel_mode: ParallelMode::Inside,
                target_cut: None,
                stop_on_target: false,
                emit_spins: false,
            },
        )
        .unwrap();
        assert_eq!(rep_sa_scalar.executed_kernel, "sa-csr-scalar");
        assert!(rep_sa_scalar.best_cut > rep_scalar.best_cut);

        let prep_scalar = PreparedSolver::build(
            g_field.clone(),
            vc_field,
            prof_field,
            KernelKind::MetropolisMsc,
            None,
        )
        .unwrap();
        let seq_s = run_single_trial(&prep_scalar, &cfg_sa_scalar, 0, 23, None, false, false).unwrap();
        let par_s = run_single_trial(&prep_scalar, &cfg_sa_scalar, 0, 23, None, false, true).unwrap();
        assert_eq!(seq_s.best_cut, par_s.best_cut);
        assert_eq!(seq_s.best_bits, par_s.best_bits);
        assert_eq!(seq_s.state_fingerprint, par_s.state_fingerprint);
        assert_eq!(seq_s.best_cut, g_field.calculate_cut_bits(&seq_s.best_bits));
        assert_local_min(&g_field, &seq_s.best_bits);
    }

    #[test]
    fn with_kw_seed_on_field_graph_preserves_exact_spin_bits_without_inversion() {
        let n = 16usize;
        let edges: Vec<(u32, u32, i32)> = (0..n)
            .map(|i| (i as u32, ((i + 1) % n) as u32, 1))
            .collect();
        let seed_word = 0b1011_0100_1101_0010u64;
        let fields: Vec<i32> = (0..n)
            .map(|i| {
                if ((seed_word >> i) & 1) != 0 {
                    -50
                } else {
                    50
                }
            })
            .collect();
        let g = Graph::from_edges_and_fields(n, edges, fields).unwrap();
        assert!(g.has_fields());

        let seed_bits = vec![seed_word];
        let seed_cut = g.calculate_cut_bits(&seed_bits);
        let inv_cut = g.calculate_cut_bits(&[(!seed_word) & g.last_word_mask()]);
        assert!(seed_cut > inv_cut + 1000);

        let vc = VertexColoring::compute(&g);
        let prof = GraphProfile::analyze(&g, &vc);
        let prep = PreparedSolver::build(g.clone(), vc, prof, KernelKind::S1, None)
            .unwrap()
            .with_kw_seed(Some(seed_bits.clone()));
        let cfg = SolveConfig {
            kernel: KernelKind::S1,
            s3_dynamics: S3Dynamics::Auto,
            replicas: 8,
            sweeps: 2,
            warmup_sweeps: 2,
            interval: 2,
            alpha_deg: 0.05,
            temperature: 0.46,
            temp_final: None,
            quench: false,
            no_rgcx: true,
            s3_random_cuts: 4,
            pair_schedule: PairSchedule::Butterfly2,
            certify_torus: false,
            certify_attempts: 1,
            warm_start_mwpm: false,
            warm_start_jitter_deg: 15.0,
            warm_start_random_frac: 0.5,
            kw_windows: 0,
            enable_rcm_reorder: false,
        };
        let res = run_single_trial(&prep, &cfg, 0, 99, None, false, false).unwrap();
        assert_eq!(res.checkpoints.len(), 1);
        assert_eq!(res.checkpoints[0].best_cut_post_dynamics, seed_cut);
        assert_eq!(res.best_cut, seed_cut);
        assert_eq!(res.best_bits, seed_bits);
    }

    #[test]
    fn no_rgcx_executes_zero_rgcx_passes_across_all_kernels() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 6, 61).unwrap();
        let g_torus = Graph::from_edges(n, edges.clone()).unwrap();
        let fields: Vec<i32> = (0..n).map(|i| if i % 2 == 0 { 1 } else { -1 }).collect();
        let g_field = Graph::from_edges_and_fields(n, edges, fields).unwrap();

        let cases = [
            (g_torus.clone(), KernelKind::S1, 16usize, "s1"),
            (g_torus.clone(), KernelKind::S3, 8usize, "s3-f32-projective"),
            (
                g_torus,
                KernelKind::MetropolisMsc,
                64usize,
                "metropolis-msc",
            ),
            (
                g_field,
                KernelKind::MetropolisMsc,
                64usize,
                "metropolis-csr-scalar",
            ),
        ];

        for (g, kernel, replicas, expected_exec) in cases {
            let vc = VertexColoring::compute(&g);
            let prof = GraphProfile::analyze(&g, &vc);
            let cfg = SolveConfig {
                kernel,
                s3_dynamics: S3Dynamics::Auto,
                replicas,
                sweeps: 128,
                warmup_sweeps: 32,
                interval: 32,
                alpha_deg: 2.0,
                temperature: 0.9,
                temp_final: None,
                quench: false,
                no_rgcx: true,
                s3_random_cuts: 4,
                pair_schedule: PairSchedule::Butterfly2,
                certify_torus: false,
                certify_attempts: 1,
                warm_start_mwpm: false,
                warm_start_jitter_deg: 15.0,
                warm_start_random_frac: 0.5,
                kw_windows: 0,
                enable_rcm_reorder: false,
            };
            let rep = run_solve_batch(
                g.clone(),
                vc,
                prof,
                cfg,
                BatchRunOptions {
                    trials: 2,
                    seed: 5,
                    cores: 1,
                    parallel_mode: ParallelMode::Inside,
                    target_cut: None,
                    stop_on_target: false,
                    emit_spins: true,
                },
            )
            .unwrap();
            assert_eq!(rep.executed_kernel, expected_exec);
            assert_eq!(rep.rgcx_pct, 0.0);
            assert_eq!(rep.mean_clusters_per_pair, 0.0);
            for tr in &rep.trial_records {
                assert_eq!(tr.rgcx_calls, 0);
                assert_eq!(tr.rgcx_s, 0.0);
            }
        }
    }

    #[test]
    fn kw_seed_never_regresses_below_kw_best_cut_across_all_four_kernels() {
        let find_non_certified_torus = |length: usize| -> (Graph, u64, i64, Vec<u64>) {
            for seed in 1u64..=64 {
                let (n, edges) = generate_torus_edges(TorusDim::D2, length, seed).unwrap();
                let g = Graph::from_edges(n, edges).unwrap();
                if let Some((dec, repair)) = certify_torus_graph(&g, 1, seed, true).unwrap() {
                    if !dec.has_direct_witness {
                        let kw = solve_kw_from_repair(&g, &repair, 1).unwrap();
                        if !kw.certified_optimal {
                            return (g, seed, kw.best_cut, kw.best_bits);
                        }
                    }
                }
            }
            panic!(
                "failed to find non-certified L={} torus with kw_windows=1",
                length
            );
        };

        let (g_even, seed_even, kw_cut_even, kw_bits_even) = find_non_certified_torus(12);
        let vc_even = VertexColoring::compute(&g_even);
        let prof_even = GraphProfile::analyze(&g_even, &vc_even);

        for (kernel, replicas, expected_exec) in [
            (KernelKind::S1, 16usize, "s1"),
            (KernelKind::S3, 8usize, "s3-f32-projective"),
            (KernelKind::MetropolisMsc, 64usize, "metropolis-msc"),
        ] {
            let mut cfg = SolveConfig::auto_for(&prof_even, true);
            cfg.kernel = kernel;
            cfg.replicas = replicas;
            cfg.sweeps = 8;
            cfg.warmup_sweeps = 8;
            cfg.interval = 8;
            cfg.alpha_deg = 60.0;
            cfg.temperature = 25.0;
            cfg.temp_final = None;
            cfg.quench = false;
            cfg.no_rgcx = true;
            cfg.warm_start_mwpm = false;
            cfg.kw_windows = 1;

            let rep = run_solve_batch(
                g_even.clone(),
                vc_even.clone(),
                prof_even.clone(),
                cfg.clone(),
                BatchRunOptions {
                    trials: 1,
                    seed: seed_even,
                    cores: 1,
                    parallel_mode: ParallelMode::Inside,
                    target_cut: None,
                    stop_on_target: false,
                    emit_spins: false,
                },
            )
            .unwrap();
            let cert = rep.certification.as_ref().unwrap();
            assert!(!cert.certified_direct);
            assert!(!cert.kw_certified);
            assert_eq!(rep.executed_kernel, expected_exec);
            assert_eq!(cert.kw_best_cut, Some(kw_cut_even));
            assert!(
                rep.best_cut >= kw_cut_even,
                "kernel {} returned best_cut {} < kw_best_cut {}",
                expected_exec,
                rep.best_cut,
                kw_cut_even
            );

            let prep = PreparedSolver::build(
                g_even.clone(),
                vc_even.clone(),
                prof_even.clone(),
                kernel,
                None,
            )
            .unwrap()
            .with_kw_seed(Some(kw_bits_even.clone()));
            let seq = run_single_trial(&prep, &cfg, 0, seed_even, None, false, false).unwrap();
            let par = run_single_trial(&prep, &cfg, 0, seed_even, None, false, true).unwrap();
            assert_eq!(seq.best_cut, par.best_cut);
            assert_eq!(seq.best_bits, par.best_bits);
            assert_eq!(seq.state_fingerprint, par.state_fingerprint);
            assert!(seq.best_cut >= kw_cut_even);
        }

        let (g_odd, seed_odd, kw_cut_odd, kw_bits_odd) = find_non_certified_torus(9);
        let vc_odd = VertexColoring::compute(&g_odd);
        let prof_odd = GraphProfile::analyze(&g_odd, &vc_odd);
        let mut cfg_sa = SolveConfig::auto_for(&prof_odd, true);
        cfg_sa.kernel = KernelKind::MetropolisMsc;
        cfg_sa.replicas = 64;
        cfg_sa.sweeps = 8;
        cfg_sa.warmup_sweeps = 8;
        cfg_sa.interval = 8;
        cfg_sa.temperature = 25.0;
        cfg_sa.temp_final = Some(10.0);
        cfg_sa.quench = false;
        cfg_sa.no_rgcx = true;
        cfg_sa.warm_start_mwpm = false;
        cfg_sa.kw_windows = 1;

        let rep_sa = run_solve_batch(
            g_odd.clone(),
            vc_odd.clone(),
            prof_odd.clone(),
            cfg_sa.clone(),
            BatchRunOptions {
                trials: 1,
                seed: seed_odd,
                cores: 1,
                parallel_mode: ParallelMode::Inside,
                target_cut: None,
                stop_on_target: false,
                emit_spins: false,
            },
        )
        .unwrap();
        let cert_sa = rep_sa.certification.as_ref().unwrap();
        assert!(!cert_sa.certified_direct);
        assert!(!cert_sa.kw_certified);
        assert_eq!(rep_sa.executed_kernel, "sa-csr-scalar");
        assert_eq!(cert_sa.kw_best_cut, Some(kw_cut_odd));
        assert!(
            rep_sa.best_cut >= kw_cut_odd,
            "kernel sa-csr-scalar returned best_cut {} < kw_best_cut {}",
            rep_sa.best_cut,
            kw_cut_odd
        );

        let prep_sa = PreparedSolver::build(
            g_odd,
            vc_odd,
            prof_odd,
            KernelKind::MetropolisMsc,
            None,
        )
        .unwrap()
        .with_kw_seed(Some(kw_bits_odd));
        let seq_sa = run_single_trial(&prep_sa, &cfg_sa, 0, seed_odd, None, false, false).unwrap();
        let par_sa = run_single_trial(&prep_sa, &cfg_sa, 0, seed_odd, None, false, true).unwrap();
        assert_eq!(seq_sa.best_cut, par_sa.best_cut);
        assert_eq!(seq_sa.best_bits, par_sa.best_bits);
        assert_eq!(seq_sa.state_fingerprint, par_sa.state_fingerprint);
        assert!(seq_sa.best_cut >= kw_cut_odd);
    }

    #[test]
    fn sa_quench_defers_until_final_checkpoint_with_rgcx() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 8, 71).unwrap();
        let g_torus = Graph::from_edges(n, edges.clone()).unwrap();
        let fields: Vec<i32> = (0..n).map(|i| ((i as i32 % 5) - 2) * 2).collect();
        let g_field = Graph::from_edges_and_fields(n, edges, fields).unwrap();

        for (g, expected_exec) in [
            (g_torus, "sa-msc-64way"),
            (g_field, "sa-csr-scalar"),
        ] {
            let vc = VertexColoring::compute(&g);
            let prof = GraphProfile::analyze(&g, &vc);
            let prep = PreparedSolver::build(
                g.clone(),
                vc,
                prof,
                KernelKind::MetropolisMsc,
                None,
            )
            .unwrap();
            let base_cfg = SolveConfig {
                kernel: KernelKind::MetropolisMsc,
                s3_dynamics: S3Dynamics::Auto,
                replicas: 64,
                sweeps: 128,
                warmup_sweeps: 32,
                interval: 32,
                alpha_deg: 1.5,
                temperature: 6.0,
                temp_final: Some(0.3),
                quench: false,
                no_rgcx: false,
                s3_random_cuts: 4,
                pair_schedule: PairSchedule::Butterfly2,
                certify_torus: false,
                certify_attempts: 1,
                warm_start_mwpm: false,
                warm_start_jitter_deg: 15.0,
                warm_start_random_frac: 0.5,
                kw_windows: 0,
                enable_rcm_reorder: false,
            };
            assert_eq!(prep.executed_kernel_name(&base_cfg), expected_exec);
            let mut quench_cfg = base_cfg.clone();
            quench_cfg.quench = true;

            let r_no_q = run_single_trial(&prep, &base_cfg, 0, 19, None, false, false).unwrap();
            let r_q = run_single_trial(&prep, &quench_cfg, 0, 19, None, false, false).unwrap();
            assert_eq!(r_no_q.checkpoints.len(), 4);
            assert_eq!(r_q.checkpoints.len(), 4);
            for c in 0..3 {
                assert_eq!(r_no_q.checkpoints[c].sweep, r_q.checkpoints[c].sweep);
                assert_eq!(
                    r_no_q.checkpoints[c].best_cut_post_dynamics,
                    r_q.checkpoints[c].best_cut_post_dynamics
                );
                assert_eq!(
                    r_no_q.checkpoints[c].best_cut_post_rgcx,
                    r_q.checkpoints[c].best_cut_post_rgcx
                );
            }
            assert!(r_q.best_cut >= r_no_q.best_cut);
            let base_e = g.ising_energy_from_objective(g.calculate_cut_bits(&r_q.best_bits));
            let mut trial = r_q.best_bits.clone();
            for u in 0..g.num_nodes() {
                trial[u >> 6] ^= 1u64 << (u & 63);
                let flipped_e = g.ising_energy_from_objective(g.calculate_cut_bits(&trial));
                assert!(flipped_e >= base_e);
                trial[u >> 6] ^= 1u64 << (u & 63);
            }
        }
    }

    #[test]
    fn s3_r16_uses_f32_w8_projective_improves_cut_and_matches_exact_bits() {
        let (n, raw_edges) = generate_torus_edges(TorusDim::D2, 8, 91).unwrap();
        let weighted_edges: Vec<(u32, u32, i32)> = raw_edges
            .iter()
            .enumerate()
            .map(|(k, &(u, v, w))| (u, v, w * if k % 3 == 0 { 2 } else { 1 }))
            .collect();
        let g_weighted = Graph::from_edges(n, weighted_edges).unwrap();
        let g_torus = Graph::from_edges(n, raw_edges).unwrap();

        for g in [g_weighted, g_torus] {
            let vc = VertexColoring::compute(&g);
            let prof = GraphProfile::analyze(&g, &vc);
            let mut cfg = SolveConfig::auto_for(&prof, false);
            cfg.kernel = KernelKind::S3;
            cfg.replicas = 16;
            cfg.sweeps = 128;
            cfg.warmup_sweeps = 32;
            cfg.interval = 32;
            cfg.alpha_deg = 2.0;
            cfg.enable_rcm_reorder = false;

            let prep = PreparedSolver::build_with_rcm(
                g.clone(),
                vc.clone(),
                prof.clone(),
                KernelKind::S3,
                None,
                false,
            )
            .unwrap();
            let seq = run_single_trial(&prep, &cfg, 0, 13, None, false, false).unwrap();
            let par = run_single_trial(&prep, &cfg, 0, 13, None, false, true).unwrap();
            assert_eq!(seq.best_cut, par.best_cut);
            assert_eq!(seq.best_bits, par.best_bits);
            assert_eq!(seq.state_fingerprint, par.state_fingerprint);
            assert_eq!(seq.best_cut, g.calculate_cut_bits(&seq.best_bits));
            let zero_cut = g.calculate_cut_bits(&vec![0u64; g.num_words()]);
            assert!(seq.best_cut > zero_cut);
            assert!(
                seq.checkpoints.last().unwrap().best_cut_post_rgcx
                    >= seq.checkpoints[0].best_cut_post_dynamics
            );

            let mut cfg_no_rgcx = cfg.clone();
            cfg_no_rgcx.no_rgcx = true;
            cfg_no_rgcx.sweeps = 32;
            let trial_proj = run_single_trial(&prep, &cfg_no_rgcx, 0, 13, None, false, false).unwrap();
            let direct_proj = crate::s3::solve_s3_f32_w8(
                &g,
                &vc,
                &crate::s3::S3FastConfig {
                    replicas: 16,
                    sweeps: 32,
                    warmup_sweeps: 32,
                    interval: 32,
                    alpha_deg: 2.0,
                    retraction: S3RetractionMode::Projective,
                    no_rgcx: true,
                    pair_schedule: PairSchedule::Butterfly2,
                    s3_random_cuts: cfg.s3_random_cuts,
                    seed: 13,
                    cores: 1,
                },
            )
            .unwrap();
            assert_eq!(trial_proj.best_cut, direct_proj.best_cut);
            assert_eq!(trial_proj.best_bits, direct_proj.best_bits);

            let batch = run_solve_batch(
                g.clone(),
                vc.clone(),
                prof.clone(),
                cfg.clone(),
                BatchRunOptions {
                    trials: 1,
                    seed: 13,
                    cores: 2,
                    parallel_mode: ParallelMode::Inside,
                    target_cut: None,
                    stop_on_target: false,
                    emit_spins: false,
                },
            )
            .unwrap();
            assert_eq!(batch.executed_kernel, "s3-f32-projective");
            assert_eq!(batch.resolved_s3_dynamics, Some(S3Dynamics::F32Projective));
            assert_eq!(batch.best_cut, seq.best_cut);

            let mut cfg_r4 = cfg;
            cfg_r4.replicas = 4;
            let res_r4 = run_single_trial(&prep, &cfg_r4, 0, 13, None, false, false).unwrap();
            assert_eq!(res_r4.best_cut, g.calculate_cut_bits(&res_r4.best_bits));
            assert!(res_r4.best_cut > zero_cut);
        }
    }

    #[test]
    fn finalize_certification_rejects_above_upper_bound_and_requires_exact_match() {
        let make_summary = || CertificationSummary {
            supported_torus: true,
            width: Some(8),
            height: Some(8),
            odd_faces: Some(4),
            upper_bound: Some(32),
            attempts_requested: 1,
            attempts_run: 1,
            certify_time_s: 0.0,
            certified_direct: false,
            certified_optimal: false,
            outcome: CertificationOutcome::NotCertified,
            optimality_gap: None,
            first_feasible_try: None,
            winding: Some([true, false]),
            warm_start_used: false,
            warm_start_replicas: 0,
            kw_windows_requested: 0,
            kw_windows_run: 0,
            kw_time_s: 0.0,
            kw_init_cut: None,
            kw_best_cut: None,
            kw_certified: false,
        };

        let mut cs_over = make_summary();
        let err = finalize_certification_from_best_cut(&mut cs_over, 33).unwrap_err();
        assert!(err.contains("invariant violation"), "unexpected err: {}", err);

        let mut cs_eq = make_summary();
        finalize_certification_from_best_cut(&mut cs_eq, 32).unwrap();
        assert!(cs_eq.certified_optimal);
        assert_eq!(cs_eq.optimality_gap, Some(0));
        assert_eq!(cs_eq.outcome, CertificationOutcome::CertifiedByHeuristic);

        let mut cs_under = make_summary();
        finalize_certification_from_best_cut(&mut cs_under, 30).unwrap();
        assert!(!cs_under.certified_optimal);
        assert_eq!(cs_under.optimality_gap, Some(2));
        assert_eq!(cs_under.outcome, CertificationOutcome::NotCertified);
    }

    #[test]
    fn small_3x3_nondirect_torus_evaluates_seam_without_kw_dim_error() {
        for seed in 1u64..=64 {
            let (n, edges) = generate_torus_edges(TorusDim::D2, 3, seed).unwrap();
            let g = Graph::from_edges(n, edges).unwrap();
            if let Some((dec, _)) = certify_torus_graph(&g, 1, seed, true).unwrap() {
                if !dec.has_direct_witness {
                    let vc = VertexColoring::compute(&g);
                    let prof = GraphProfile::analyze(&g, &vc);
                    let mut cfg = SolveConfig::auto_for(&prof, true);
                    cfg.replicas = 16;
                    cfg.sweeps = 8;
                    cfg.warmup_sweeps = 8;
                    cfg.interval = 8;
                    cfg.kw_windows = 2;
                    let rep = run_solve_batch(
                        g,
                        vc,
                        prof,
                        cfg,
                        BatchRunOptions {
                            trials: 1,
                            seed,
                            cores: 1,
                            parallel_mode: ParallelMode::Inside,
                            target_cut: None,
                            stop_on_target: false,
                            emit_spins: false,
                        },
                    )
                    .unwrap();
                    let cert = rep.certification.as_ref().unwrap();
                    assert_eq!(cert.kw_windows_run, 0);
                    assert!(cert.kw_init_cut.is_some());
                    assert!(cert.kw_best_cut.is_some());
                    if cert.kw_best_cut == cert.upper_bound {
                        assert_eq!(rep.executed_kernel, "cert-seam");
                        assert_eq!(cert.outcome, CertificationOutcome::CertifiedSeam);
                        assert!(cert.certified_optimal);
                        assert_eq!(rep.trials, 0);
                        assert!(rep.hit_statistics.is_none());
                    }
                    return;
                }
            }
        }
        panic!("failed to find non-direct 3x3 torus");
    }

    #[test]
    fn general_metropolis_warm_start_and_kw_seed_cut_cache_parity() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 7, 17).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        let (dec, repair) = certify_torus_graph(&g, 1, 17, true).unwrap().unwrap();
        let vc = VertexColoring::compute(&g);
        let prof = GraphProfile::analyze(&g, &vc);
        let kw_bits = project_mwpm_seam_spins(&repair, 2, 3);
        let kw_cut = g.calculate_cut_bits(&kw_bits);

        let eager_init_ref = |prepared: &PreparedSolver,
                              cfg: &SolveConfig,
                              seed: u64|
         -> Vec<RgcxReplica<()>> {
            let graph = &prepared.graph;
            let r = cfg.replicas;
            let num_words = graph.num_words();
            let last_mask = graph.last_word_mask();
            let mut replicas: Vec<RgcxReplica<()>> = (0..r)
                .map(|idx| {
                    let mut rng = FastXoshiro256Pp::seed_from_u64(seed.wrapping_add(idx as u64));
                    let mut bits = vec![0u64; num_words];
                    for w in &mut bits {
                        *w = rng.next_u64();
                    }
                    if let Some(last) = bits.last_mut() {
                        *last &= last_mask;
                    }
                    let cut = graph.calculate_cut_bits(&bits);
                    RgcxReplica::new(bits, cut, ())
                })
                .collect();
            if cfg.warm_start_mwpm {
                if let Some(rep) = prepared.torus_repair.as_ref() {
                    let rand_frac = cfg.warm_start_random_frac.clamp(0.0, 1.0);
                    let n_warm = (((1.0 - rand_frac) * (r as f64)).round() as usize).min(r);
                    for (idx, replica) in replicas[..n_warm].iter_mut().enumerate() {
                        let (sx, sy) = warm_start_seam_coords(
                            rep.width(),
                            rep.height(),
                            rep.winding(),
                            idx,
                            n_warm,
                        );
                        let raw_bits = project_mwpm_seam_spins(rep, sx, sy);
                        let bits = prepared.permute_old_bits_to_internal(&raw_bits);
                        let cut = graph.calculate_cut_bits(&bits);
                        replica.set_bits_and_cut(bits, cut);
                    }
                }
            }
            if let Some(kb) = prepared.kw_seed_bits() {
                let mut bits = kb.to_vec();
                if let Some(last) = bits.last_mut() {
                    *last &= last_mask;
                }
                let cut = graph.calculate_cut_bits(&bits);
                replicas[0].set_bits_and_cut(bits, cut);
            }
            replicas
        };

        let run_ref_trial = |prepared: &PreparedSolver,
                             cfg: &SolveConfig,
                             seed: u64|
         -> (i64, Vec<u64>, String) {
            let graph = &prepared.graph;
            let coloring = prepared.coloring().unwrap();
            let metro_graph = prepared.general_metro_graph().unwrap();
            let n = graph.num_nodes();
            let r = cfg.replicas;
            let num_words = graph.num_words();
            let mut replicas = eager_init_ref(prepared, cfg, seed);
            let mut rngs: Vec<FastXoshiro256Pp> = (0..r)
                .map(|idx| {
                    FastXoshiro256Pp::seed_from_u64(
                        seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            .wrapping_add(((idx as u64) + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                            ^ 0xD1B5_4A32_D192_ED03,
                    )
                })
                .collect();
            let mut best_cut = if let Some(kb) = prepared.kw_seed_bits() {
                let mut bits = kb.to_vec();
                if let Some(last) = bits.last_mut() {
                    *last &= graph.last_word_mask();
                }
                graph.calculate_cut_bits(&bits)
            } else {
                i64::MIN
            };
            let mut best_bits = if let Some(kb) = prepared.kw_seed_bits() {
                let mut bits = kb.to_vec();
                if let Some(last) = bits.last_mut() {
                    *last &= graph.last_word_mask();
                }
                bits
            } else {
                vec![0u64; num_words]
            };
            let mut engine: Option<RgcxEngine<()>> = None;
            let mut h_effs: Vec<Vec<i64>> = (0..r).map(|_| vec![0i64; n]).collect();
            let mut dirty = vec![true; r];
            let mut sweep = 0usize;
            let mut first_chunk = true;
            while sweep < cfg.sweeps {
                let step_len = if first_chunk {
                    first_chunk = false;
                    cfg.warmup_sweeps.max(cfg.interval).min(cfg.sweeps - sweep)
                } else {
                    cfg.interval.min(cfg.sweeps - sweep)
                };
                sweep += step_len;
                for idx in 0..r {
                    if dirty[idx] {
                        metro_graph.init_local_fields_with_graph(
                            graph,
                            replicas[idx].bits(),
                            &mut h_effs[idx],
                        );
                        dirty[idx] = false;
                    }
                    let delta = metro_graph.run_sweeps_with_fields_and_graph(
                        graph,
                        coloring,
                        replicas[idx].bits_mut(),
                        &mut h_effs[idx],
                        &mut rngs[idx],
                        cfg.temperature,
                        step_len,
                    );
                    replicas[idx].add_cut_delta(delta);
                }
                let (d_best, d_idx) = best_cut_and_idx(&replicas);
                if d_best > best_cut {
                    best_cut = d_best;
                    best_bits.clear();
                    best_bits.extend_from_slice(replicas[d_idx].bits());
                }
                let eng = engine.get_or_insert_with(|| RgcxEngine::new(graph, r, false));
                let (_ps, effects) = eng.run_pass(graph, &mut replicas, false, cfg.pair_schedule);
                for (idx, &effect) in effects.iter().enumerate() {
                    if effect.is_modified() {
                        dirty[idx] = true;
                    }
                }
                let (r_best, r_idx) = best_cut_and_idx(&replicas);
                if r_best > best_cut {
                    best_cut = r_best;
                    best_bits.clear();
                    best_bits.extend_from_slice(replicas[r_idx].bits());
                }
            }
            let best_orig = prepared.into_unpermuted_old_bits(best_bits);
            let cuts: Vec<i64> = replicas.iter().map(|rep| rep.cut()).collect();
            let fp = compute_state_fingerprint(best_cut, &cuts, &best_orig);
            (best_cut, best_orig, fp)
        };

        let prep_no_cut = PreparedSolver::build_with_rcm(
            g.clone(),
            vc.clone(),
            prof.clone(),
            KernelKind::MetropolisMsc,
            Some(repair.clone()),
            false,
        )
        .unwrap()
        .with_kw_seed(Some(kw_bits.clone()));
        let prep_with_cut = PreparedSolver::build_with_rcm(
            g.clone(),
            vc.clone(),
            prof.clone(),
            KernelKind::MetropolisMsc,
            Some(repair.clone()),
            false,
        )
        .unwrap()
        .with_kw_seed_and_cut(Some(kw_bits), Some(kw_cut));
        let prep_warm_no_kw = PreparedSolver::build_with_rcm(
            g.clone(),
            vc.clone(),
            prof.clone(),
            KernelKind::MetropolisMsc,
            Some(repair),
            false,
        )
        .unwrap();
        let prep_cold = PreparedSolver::build_with_rcm(
            g.clone(),
            vc,
            prof.clone(),
            KernelKind::MetropolisMsc,
            None,
            false,
        )
        .unwrap();

        for prep in [&prep_no_cut, &prep_with_cut, &prep_warm_no_kw, &prep_cold] {
            assert!(prep.general_metro_graph().is_some());
            assert!(prep.msc_graph().is_none());
        }
        assert_eq!(prep_no_cut.kw_seed_cut(), Some(kw_cut));
        assert_eq!(prep_with_cut.kw_seed_cut(), Some(kw_cut));
        assert_eq!(prep_warm_no_kw.kw_seed_cut(), None);
        assert_eq!(prep_cold.kw_seed_cut(), None);

        let mut base_cfg = SolveConfig::auto_for(&prof, false);
        base_cfg.kernel = KernelKind::MetropolisMsc;
        base_cfg.replicas = 8;
        base_cfg.sweeps = 16;
        base_cfg.interval = 4;
        base_cfg.warmup_sweeps = 4;
        base_cfg.temperature = 0.8;
        base_cfg.certify_torus = false;

        for &rand_frac in &[0.5_f64, 0.0_f64] {
            let mut cfg = base_cfg.clone();
            cfg.warm_start_mwpm = true;
            cfg.warm_start_random_frac = rand_frac;

            let (ref_kw_cut, ref_kw_bits, ref_kw_fp) = run_ref_trial(&prep_no_cut, &cfg, 99);
            let r_no_cut_seq = run_single_trial(&prep_no_cut, &cfg, 0, 99, None, false, false).unwrap();
            let r_no_cut_par = run_single_trial(&prep_no_cut, &cfg, 0, 99, None, false, true).unwrap();
            let r_with_cut_seq = run_single_trial(&prep_with_cut, &cfg, 0, 99, None, false, false).unwrap();
            let r_with_cut_par = run_single_trial(&prep_with_cut, &cfg, 0, 99, None, false, true).unwrap();
            for res in [&r_no_cut_seq, &r_no_cut_par, &r_with_cut_seq, &r_with_cut_par] {
                assert_eq!(res.best_cut, ref_kw_cut);
                assert_eq!(res.best_bits, ref_kw_bits);
                assert_eq!(res.state_fingerprint, ref_kw_fp);
                assert!(res.best_cut >= kw_cut);
                assert!(res.best_cut <= dec.upper_bound);
                assert_eq!(res.best_cut, g.calculate_cut_bits(&res.best_bits));
            }

            let (ref_w_cut, ref_w_bits, ref_w_fp) = run_ref_trial(&prep_warm_no_kw, &cfg, 99);
            let r_w_seq = run_single_trial(&prep_warm_no_kw, &cfg, 0, 99, None, false, false).unwrap();
            let r_w_par = run_single_trial(&prep_warm_no_kw, &cfg, 0, 99, None, false, true).unwrap();
            for res in [&r_w_seq, &r_w_par] {
                assert_eq!(res.best_cut, ref_w_cut);
                assert_eq!(res.best_bits, ref_w_bits);
                assert_eq!(res.state_fingerprint, ref_w_fp);
                assert_eq!(res.best_cut, g.calculate_cut_bits(&res.best_bits));
            }
        }

        let mut cfg_cold = base_cfg;
        cfg_cold.warm_start_mwpm = false;
        let (ref_c_cut, ref_c_bits, ref_c_fp) = run_ref_trial(&prep_cold, &cfg_cold, 99);
        let r_cold_seq = run_single_trial(&prep_cold, &cfg_cold, 0, 99, None, false, false).unwrap();
        let r_cold_par = run_single_trial(&prep_cold, &cfg_cold, 0, 99, None, false, true).unwrap();
        for res in [&r_cold_seq, &r_cold_par] {
            assert_eq!(res.best_cut, ref_c_cut);
            assert_eq!(res.best_bits, ref_c_bits);
            assert_eq!(res.state_fingerprint, ref_c_fp);
            assert_eq!(res.best_cut, g.calculate_cut_bits(&res.best_bits));
        }
    }
}

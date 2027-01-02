#[cfg(not(feature = "torus-cert"))]
use super::torus_stub::TorusMatchingRepair;
#[cfg(feature = "torus-cert")]
use crate::torus::matching::TorusMatchingRepair;
use crate::exchange::estimate_rgcx_workspace_bytes;
use crate::graph::{permute_bits_new_to_old, permute_bits_old_to_new, CutValue, Graph, GraphObjective, VertexColoring, RCM_MIN_NODES};
use crate::kernels::metropolis::{GeneralMetropolisGraph, MscBipartiteGraph, MSC_PAR_CHUNKS};
use crate::kernels::s1::S1ColorGraph;
use crate::kernels::s3::{S3ColorGraph, S3RetractionMode};
use super::resources::estimate_s3_f32_working_set_bytes;
use super::trial::{run_general_metropolis_trial, run_msc_trial, run_s1_trial, run_s3_f32_w8_trial, run_s3_f64_trial};
use super::types::TrialResult;
use crate::optimization::profile::{GraphProfile, KernelKind, S3Dynamics, SolveConfig};

pub(super) enum PreparedBackend {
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
    pub(super) fn kernel(&self) -> KernelKind {
        match self {
            Self::S1 { .. } => KernelKind::S1,
            Self::S3F32 { .. } | Self::S3F64 { .. } => KernelKind::S3,
            Self::Msc64 { .. } | Self::Metropolis { .. } => KernelKind::MetropolisMsc,
        }
    }

    #[inline]
    pub(super) fn variant_name(&self) -> &'static str {
        match self {
            Self::S1 { .. } => "s1",
            Self::S3F32 { .. } => "s3-f32",
            Self::S3F64 { .. } => "s3-f64",
            Self::Msc64 { .. } => "msc64",
            Self::Metropolis { .. } => "metropolis",
        }
    }

    #[inline]
    pub(super) fn lane_width(&self) -> usize {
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

    pub(super) fn heap_bytes(&self) -> usize {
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
    pub(super) graph: Graph,
    pub(super) profile: GraphProfile,
    pub(super) new_to_old: Option<Vec<u32>>,
    pub(super) backend: PreparedBackend,
    pub(super) prepared_config: Option<SolveConfig>,
    pub(super) torus_repair: Option<TorusMatchingRepair>,
    pub(super) kw_seed_bits: Option<Vec<u64>>,
    pub(super) kw_seed_cut: Option<i64>,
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

    pub(super) fn dispatch_validated_trial(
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

    #[inline]
    pub(super) fn edge_cut_for_internal_bits(&self, objective: i64, internal_bits: &[u64]) -> CutValue {
        self.graph
            .cut_value_from_objective(GraphObjective(objective))
            .unwrap_or_else(|| self.graph.evaluate_edge_cut_bits(internal_bits))
    }

    pub fn evaluate_old_bits_edge_cut(&self, old_bits: &[u64]) -> CutValue {
        let num_words = self.graph.num_words();
        assert!(
            old_bits.len() >= num_words,
            "old_bits length {} < required words {}",
            old_bits.len(),
            num_words
        );
        match &self.new_to_old {
            Some(map) => {
                let mut pair_cut = 0i64;
                for &(u, v, w) in self.graph.edges() {
                    let ou = map[u as usize] as usize;
                    let ov = map[v as usize] as usize;
                    let su = (old_bits[ou >> 6] >> (ou & 63)) & 1;
                    let sv = (old_bits[ov >> 6] >> (ov & 63)) & 1;
                    if su != sv {
                        pair_cut += i64::from(w);
                    }
                }
                CutValue(pair_cut)
            }
            None => self.graph.evaluate_edge_cut_bits(old_bits),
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

    pub(super) fn initial_kw_incumbent(&self, num_words: usize) -> (i64, Vec<u64>) {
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

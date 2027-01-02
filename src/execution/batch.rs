use super::prepared::PreparedSolver;
use super::resources::{ResourcePlan, TRIAL_RAM_BUDGET_BYTES};
#[cfg(not(feature = "torus-cert"))]
use super::torus_stub::TorusMatchingRepair;
use super::trial::bits_to_spin_string;
use super::types::{
    BatchRunOptions, CertificationOutcome, CertificationSummary, CheckpointSummary, FirstHit,
    HitStatistics, SolveBatchReport, TrialCheckpoint, TrialResult, TrialSummary,
};
use crate::exchange::RgcxPassStats;
use crate::graph::{CutValue, Graph, GraphObjective, VertexColoring};
use crate::optimization::profile::{GraphProfile, ParallelMode, SolveConfig};
#[cfg(feature = "torus-cert")]
use crate::optimization::profile::{KernelKind, TopologyClass};
#[cfg(feature = "torus-cert")]
use crate::torus::bit_torus::project_seam_spins_packed;
#[cfg(feature = "torus-cert")]
use crate::torus::kw_window::solve_kw_from_repair_with_warm;
#[cfg(feature = "torus-cert")]
use crate::torus::torus_cert::{certify_torus_graph_with_dims, TorusMatchingRepair};
use rayon::prelude::*;
use std::time::Instant;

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
        for (c, ref_ck) in ref_cks.iter().enumerate() {
            let sweep = ref_ck.sweep;
            let mut el_sum = 0.0_f64;
            let mut dyn_sum = 0.0_f64;
            let mut rgcx_sum = 0.0_f64;
            let mut cl_sum = 0.0_f64;
            let mut reached = 0usize;
            let mut cut_counted = 0usize;
            let mut chits = 0usize;
            for (cks, fh) in items {
                if fh.is_some_and(|h| h.sweep <= sweep) {
                    chits += 1;
                }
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
            debug_assert!(reached > 0);
            let rf = reached as f64;
            let cf = cut_counted as f64;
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

pub(super) fn finalize_certification_from_best_cut(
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
    #[cfg(not(feature = "torus-cert"))]
    {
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

    #[cfg_attr(not(feature = "torus-cert"), allow(unused_mut))]
    let mut cert_summary: Option<CertificationSummary> = None;
    #[cfg_attr(not(feature = "torus-cert"), allow(unused_mut))]
    let mut repair_opt: Option<TorusMatchingRepair> = None;
    #[cfg_attr(not(feature = "torus-cert"), allow(unused_mut))]
    let mut kw_seed_opt: Option<Vec<u64>> = None;
    #[cfg_attr(not(feature = "torus-cert"), allow(unused_mut))]
    let mut kw_seed_cut_opt: Option<i64> = None;
    let requested_target = opts.target_cut;
    #[cfg_attr(not(feature = "torus-cert"), allow(unused_mut))]
    let mut effective_stop_target = opts.target_cut;
    #[cfg_attr(not(feature = "torus-cert"), allow(unused_mut))]
    let mut effective_stop = opts.stop_on_target;

    #[cfg(feature = "torus-cert")]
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
                let best_edge_cut = Some(CutValue(u));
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
                let best_edge_cut = Some(CutValue(u));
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

    struct BestWitnessTracker {
        best_cut: i64,
        trial_idx: usize,
        bits: Option<Vec<u64>>,
        edge_cut: Option<CutValue>,
    }
    let best_witness = std::sync::Mutex::new(BestWitnessTracker {
        best_cut: i64::MIN,
        trial_idx: usize::MAX,
        bits: None,
        edge_cut: None,
    });
    let finalize_trial = |mut r: TrialResult| -> BatchTrialRecord {
        let best_spins = if opts.emit_spins {
            Some(bits_to_spin_string(&r.best_bits, num_nodes))
        } else {
            None
        };
        let trial_objective = r.best_objective();
        let trial_edge_cut = Some(r.best_edge_cut);
        let trial_convention = prepared.graph.objective_convention();
        {
            let mut guard = best_witness.lock().unwrap_or_else(|e| e.into_inner());
            if r.best_cut > guard.best_cut
                || (r.best_cut == guard.best_cut && r.trial_idx < guard.trial_idx)
            {
                guard.best_cut = r.best_cut;
                guard.trial_idx = r.trial_idx;
                guard.bits = Some(std::mem::take(&mut r.best_bits));
                guard.edge_cut = Some(r.best_edge_cut);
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
    let BestWitnessTracker {
        bits: best_witness_bits,
        edge_cut: winning_edge_cut,
        ..
    } = best_witness
        .into_inner()
        .unwrap_or_else(|e| e.into_inner());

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
    let best_edge_cut =
        winning_edge_cut.or_else(|| prepared.graph.cut_value_from_objective(best_objective));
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

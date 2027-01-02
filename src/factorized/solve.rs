use super::batches::ResidualBlockScratch;
use super::batches::{derive_factorized_batch_seed, AdaptiveBatchS1, AdaptiveBatchS3};
use super::exchange::{run_rgcx_pass, ButterflyWorkspace, FactorizedRgcxSchedule, FactorizedRgcxStats};
use super::candidate::FactorizedEnergy;
use super::model::FactorizedIsing;
use super::quench::SwapQuenchScratch;
use super::replica::{BoundedScratchPool, ContState, FactorizedReplica, ReplicaContInit};
use super::resources::{
    check_factorized_ram_budget, decompose_batch_specs, factorized_residual_scratch_slot_bytes,
    max_decomposed_batch_width, FactorizedKernel,
};
use super::{
    F64_SCRATCH_RAM_BUDGET_BYTES, FACTORIZED_RAM_BUDGET_BYTES, FACTORIZED_RESIDUAL_BLOCK_ROWS,
    SCRATCH_MUTEX_RELEASE_THRESHOLD,
};
use crate::exchange::PairSchedule;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FactorizedSolveConfig {
    pub kernel: FactorizedKernel,
    pub replicas: usize,
    pub sweeps: usize,
    pub warmup: usize,
    pub interval: usize,
    pub alpha_deg: Option<f64>,
    pub temperature: Option<f64>,
    pub temp_final: Option<f64>,
    pub quench: bool,
    pub no_rgcx: bool,
    pub pair_schedule: PairSchedule,
    pub time_limit_s: Option<f64>,
    pub seed: u64,
    pub cores: usize,
    #[serde(default)]
    pub exact_f64: bool,
}

impl Default for FactorizedSolveConfig {
    fn default() -> Self {
        Self {
            kernel: FactorizedKernel::S1,
            replicas: 16,
            sweeps: 128,
            warmup: 32,
            interval: 32,
            alpha_deg: None,
            temperature: None,
            temp_final: None,
            quench: false,
            no_rgcx: false,
            pair_schedule: PairSchedule::Butterfly2,
            time_limit_s: None,
            seed: 1,
            cores: 1,
            exact_f64: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FactorizedSolveResult {
    pub kernel: FactorizedKernel,
    pub replicas: usize,
    pub sweeps_executed: usize,
    pub rgcx_enabled: bool,
    pub pair_schedule: PairSchedule,
    pub quench: bool,
    pub seed: u64,
    pub cores: usize,
    pub alpha_deg_used: f64,
    pub f32_simd_used: bool,
    pub temp_init_used: f64,
    pub temp_final_used: f64,
    pub num_vars: usize,
    pub num_meas: usize,
    pub nnz_a: usize,
    pub num_reg_edges: usize,
    pub best_energy: f64,
    pub best_data_energy: f64,
    pub best_reg_energy: f64,
    pub best_linear_energy: f64,
    pub best_rel_residual: f64,
    pub wall_s: f64,
    pub dynamics_s: f64,
    pub rgcx_s: f64,
    pub quench_s: f64,
    pub rgcx_passes: usize,
    pub rgcx_stats: FactorizedRgcxStats,
    pub quench_flips: usize,
    #[serde(skip_serializing)]
    pub best_x: Vec<u8>,
}

impl FactorizedSolveResult {
    #[inline]
    pub fn best_factorized_energy(&self) -> FactorizedEnergy {
        FactorizedEnergy(self.best_energy)
    }
}

pub(super) fn update_global_best(
    replicas: &[FactorizedReplica],
    best_energy: &mut f64,
    best_x: &mut Vec<u8>,
) {
    let mut best_idx: Option<usize> = None;
    for (idx, rep) in replicas.iter().enumerate() {
        if rep.best_energy < *best_energy {
            *best_energy = rep.best_energy;
            best_idx = Some(idx);
        }
    }
    if best_idx.is_none() && best_x.is_empty() && !replicas.is_empty() {
        *best_energy = replicas[0].best_energy;
        best_idx = Some(0);
    }
    if let Some(idx) = best_idx {
        best_x.clone_from(&replicas[idx].best_x);
    }
}

pub fn solve_factorized(
    model: &FactorizedIsing,
    cfg: &FactorizedSolveConfig,
) -> Result<FactorizedSolveResult, String> {
    solve_factorized_with_ram_budget(model, cfg, FACTORIZED_RAM_BUDGET_BYTES, false)
}

pub fn solve_factorized_with_ram_budget(
    model: &FactorizedIsing,
    cfg: &FactorizedSolveConfig,
    budget_bytes: usize,
    allow_oversized: bool,
) -> Result<FactorizedSolveResult, String> {
    if cfg.replicas == 0 {
        return Err("replicas must be >= 1".to_string());
    }
    if let Some(limit) = cfg.time_limit_s {
        if !limit.is_finite() || limit <= 0.0 {
            return Err("time_limit_s must be finite and > 0".to_string());
        }
    }
    let alpha_deg = cfg.alpha_deg.unwrap_or(45.0);
    if !alpha_deg.is_finite() || alpha_deg <= 0.0 {
        return Err("alpha must be finite and > 0".to_string());
    }
    let alpha_rad = alpha_deg.to_radians();

    let t_init = cfg
        .temperature
        .unwrap_or_else(|| 2.0 * model.energy_scale.max(1e-12));
    let t_final = cfg
        .temp_final
        .unwrap_or_else(|| (0.005 * model.energy_scale.max(1e-12)).min(t_init));
    if !t_init.is_finite() || t_init <= 0.0 || !t_final.is_finite() || t_final <= 0.0 {
        return Err("temperatures must be finite and > 0".to_string());
    }
    let t_final = t_final.min(t_init);

    let alpha_eff_f64 = alpha_rad / model.field_scale.max(1e-15);
    let use_f32_w8 = !cfg.exact_f64
        && model.f32_ready
        && alpha_eff_f64.is_finite()
        && alpha_eff_f64 <= 1e6
        && matches!(cfg.kernel, FactorizedKernel::S1 | FactorizedKernel::S3);

    let t_start = Instant::now();
    let rgcx_enabled = !cfg.no_rgcx && cfg.replicas >= 2;
    let batch_specs = decompose_batch_specs(cfg.replicas);
    let num_batches = batch_specs.len();
    let max_work_threads = if cfg.sweeps > 0 && use_f32_w8 && !rgcx_enabled && !cfg.quench {
        num_batches.max(1)
    } else {
        cfg.replicas.max(1)
    };
    let effective_cores = cfg.cores.max(1).min(max_work_threads);
    let need_pool = effective_cores > 1 && cfg.replicas > 1;
    let max_batch_w = max_decomposed_batch_width(cfg.replicas);
    let f64_scratch_max_slots = |elem_bytes: usize| -> usize {
        let max_par = effective_cores.min(num_batches).max(1);
        let slot_bytes = factorized_residual_scratch_slot_bytes(
            model.num_meas,
            model.num_vars,
            elem_bytes,
            FACTORIZED_RESIDUAL_BLOCK_ROWS,
        );
        F64_SCRATCH_RAM_BUDGET_BYTES
            .checked_div(slot_bytes)
            .map_or(max_par, |slots| slots.clamp(1, max_par))
    };
    let s1_scratch_slots = f64_scratch_max_slots(2 * max_batch_w * 8);
    let s3_scratch_slots = f64_scratch_max_slots(4 * max_batch_w * 8);
    let admission_slots = match cfg.kernel {
        FactorizedKernel::S1 => s1_scratch_slots,
        FactorizedKernel::S3 => s3_scratch_slots,
        FactorizedKernel::Sa => effective_cores,
    };
    let rgcx_ws_slots = if rgcx_enabled && cfg.sweeps > 0 {
        effective_cores.min((cfg.replicas / 2).max(1)).max(1)
    } else {
        0
    };
    let estimated_ws_bytes = model.estimate_working_set_bytes(cfg, admission_slots);
    check_factorized_ram_budget(estimated_ws_bytes, budget_bytes, allow_oversized)?;

    if use_f32_w8 && cfg.sweeps > 0 {
        let _ = model.f32_shadows();
    }

    let run_solve = || {
        let seeds: Vec<u64> = (0..cfg.replicas)
            .map(|r| {
                cfg.seed
                    .wrapping_add((r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            })
            .collect();

        let mut s1_batches: Vec<AdaptiveBatchS1> = Vec::new();
        let mut s3_batches: Vec<AdaptiveBatchS3> = Vec::new();
        let mut replicas: Vec<FactorizedReplica> = if cfg.sweeps == 0 {
            if need_pool {
                seeds
                    .par_iter()
                    .map(|&s| {
                        FactorizedReplica::new(
                            model,
                            cfg.kernel,
                            s,
                            ReplicaContInit::None,
                            false,
                        )
                    })
                    .collect()
            } else {
                seeds
                    .iter()
                    .map(|&s| {
                        FactorizedReplica::new(
                            model,
                            cfg.kernel,
                            s,
                            ReplicaContInit::None,
                            false,
                        )
                    })
                    .collect()
            }
        } else if use_f32_w8 && !rgcx_enabled {
            match cfg.kernel {
                FactorizedKernel::S1 => {
                    let batch_inits: Vec<(AdaptiveBatchS1, Vec<FactorizedReplica>)> =
                        if need_pool && num_batches > 1 {
                            batch_specs
                                .par_iter()
                                .map(|&(start, width)| {
                                    AdaptiveBatchS1::init_no_rgcx(
                                        model,
                                        width,
                                        derive_factorized_batch_seed(cfg.seed, start / 8),
                                        &seeds[start..start + width],
                                    )
                                })
                                .collect()
                        } else {
                            batch_specs
                                .iter()
                                .map(|&(start, width)| {
                                    AdaptiveBatchS1::init_no_rgcx(
                                        model,
                                        width,
                                        derive_factorized_batch_seed(cfg.seed, start / 8),
                                        &seeds[start..start + width],
                                    )
                                })
                                .collect()
                        };
                    let mut reps = Vec::with_capacity(cfg.replicas);
                    s1_batches.reserve(num_batches);
                    for (batch, mut chunk) in batch_inits {
                        s1_batches.push(batch);
                        reps.append(&mut chunk);
                    }
                    reps
                }
                FactorizedKernel::S3 => {
                    let batch_inits: Vec<(AdaptiveBatchS3, Vec<FactorizedReplica>)> =
                        if need_pool && num_batches > 1 {
                            batch_specs
                                .par_iter()
                                .map(|&(start, width)| {
                                    AdaptiveBatchS3::init_no_rgcx(
                                        model,
                                        width,
                                        derive_factorized_batch_seed(cfg.seed, start / 8),
                                        &seeds[start..start + width],
                                    )
                                })
                                .collect()
                        } else {
                            batch_specs
                                .iter()
                                .map(|&(start, width)| {
                                    AdaptiveBatchS3::init_no_rgcx(
                                        model,
                                        width,
                                        derive_factorized_batch_seed(cfg.seed, start / 8),
                                        &seeds[start..start + width],
                                    )
                                })
                                .collect()
                        };
                    let mut reps = Vec::with_capacity(cfg.replicas);
                    s3_batches.reserve(num_batches);
                    for (batch, mut chunk) in batch_inits {
                        s3_batches.push(batch);
                        reps.append(&mut chunk);
                    }
                    reps
                }
                FactorizedKernel::Sa => unreachable!(),
            }
        } else {
            let cont_init = if use_f32_w8 {
                ReplicaContInit::F32
            } else {
                ReplicaContInit::F64
            };
            let alloc_order = !use_f32_w8;
            let reps = if need_pool {
                seeds
                    .par_iter()
                    .map(|&s| FactorizedReplica::new(model, cfg.kernel, s, cont_init, alloc_order))
                    .collect()
            } else {
                seeds
                    .iter()
                    .map(|&s| FactorizedReplica::new(model, cfg.kernel, s, cont_init, alloc_order))
                    .collect()
            };
            if use_f32_w8 && cfg.kernel == FactorizedKernel::S1 {
                s1_batches = batch_specs
                    .iter()
                    .map(|&(start, width)| {
                        AdaptiveBatchS1::new_with_width(
                            model,
                            width,
                            derive_factorized_batch_seed(cfg.seed, start / 8),
                        )
                    })
                    .collect();
            } else if use_f32_w8 && cfg.kernel == FactorizedKernel::S3 {
                s3_batches = batch_specs
                    .iter()
                    .map(|&(start, width)| {
                        AdaptiveBatchS3::new_with_width(
                            model,
                            width,
                            derive_factorized_batch_seed(cfg.seed, start / 8),
                        )
                    })
                    .collect();
            }
            reps
        };

        let s1_f64_scratch: BoundedScratchPool<ResidualBlockScratch<2>> =
            BoundedScratchPool::new(s1_scratch_slots);
        let s3_f64_scratch: BoundedScratchPool<ResidualBlockScratch<4>> =
            BoundedScratchPool::new(s3_scratch_slots);
        let large_scratch_release = use_f32_w8
            && (model.num_meas >= SCRATCH_MUTEX_RELEASE_THRESHOLD
                || model.num_vars >= SCRATCH_MUTEX_RELEASE_THRESHOLD);

        let mut ws_pool: Option<BoundedScratchPool<ButterflyWorkspace>> = None;
        let rgcx_schedule: Option<FactorizedRgcxSchedule> = if rgcx_enabled && cfg.sweeps > 0 {
            Some(FactorizedRgcxSchedule::new(cfg.replicas, cfg.pair_schedule))
        } else {
            None
        };
        let mut rgcx_order: Vec<usize> = if rgcx_enabled && cfg.sweeps > 0 {
            Vec::with_capacity(cfg.replicas)
        } else {
            Vec::new()
        };

        let mut best_energy = f64::INFINITY;
        let mut best_x = Vec::new();
        update_global_best(&replicas, &mut best_energy, &mut best_x);

        let mut sweep = 0usize;
        let mut first_chunk = true;
        let mut dynamics_s = 0.0_f64;
        let mut rgcx_s = 0.0_f64;
        let mut rgcx_passes = 0usize;
        let mut rgcx_stats = FactorizedRgcxStats::default();
        let interval = cfg.interval.max(1);
        let warmup = cfg.warmup;

        while sweep < cfg.sweeps {
            if let Some(limit) = cfg.time_limit_s {
                if sweep > 0 && t_start.elapsed().as_secs_f64() >= limit {
                    break;
                }
            }
            let remaining = cfg.sweeps - sweep;
            let step_len = if first_chunk {
                first_chunk = false;
                if rgcx_enabled {
                    warmup.max(interval).min(remaining)
                } else if cfg.time_limit_s.is_some() {
                    interval.min(remaining)
                } else {
                    remaining
                }
            } else {
                interval.min(remaining)
            };

            let time_frac_range = cfg.time_limit_s.and_then(|limit| {
                if sweep == 0 {
                    None
                } else {
                    let elapsed = t_start.elapsed().as_secs_f64();
                    let sec_per_sweep = elapsed / (sweep as f64);
                    let start_f = (elapsed / limit).clamp(0.0, 1.0);
                    let end_f = ((elapsed + (step_len as f64) * sec_per_sweep) / limit)
                        .clamp(start_f, 1.0);
                    Some((start_f, end_f))
                }
            });

            let t_dyn = Instant::now();
            match cfg.kernel {
                FactorizedKernel::S1 => {
                    if use_f32_w8 {
                        let mut rem = replicas.as_mut_slice();
                        let mut rep_slices: Vec<&mut [FactorizedReplica]> =
                            Vec::with_capacity(s1_batches.len());
                        for &(_, width) in &batch_specs {
                            let (head, tail) = rem.split_at_mut(width);
                            rep_slices.push(head);
                            rem = tail;
                        }
                        let run_batch = |(batch, rep_chunk): (
                            &mut AdaptiveBatchS1,
                            &mut &mut [FactorizedReplica],
                        )| {
                            if rgcx_enabled {
                                batch.step_rgcx(
                                    model,
                                    rep_chunk,
                                    step_len,
                                    alpha_rad,
                                    &s1_f64_scratch,
                                    max_batch_w,
                                );
                            } else {
                                batch.step_no_rgcx(
                                    model,
                                    rep_chunk,
                                    step_len,
                                    alpha_rad,
                                    &s1_f64_scratch,
                                    max_batch_w,
                                );
                            }
                        };
                        if need_pool && s1_batches.len() > 1 {
                            s1_batches
                                .par_iter_mut()
                                .zip(rep_slices.par_iter_mut())
                                .for_each(run_batch);
                        } else {
                            for pair in s1_batches.iter_mut().zip(rep_slices.iter_mut()) {
                                run_batch(pair);
                            }
                        }
                    } else if need_pool {
                        replicas.par_iter_mut().for_each(|rep| {
                            rep.step_s1_sweeps(model, step_len, alpha_rad);
                        });
                    } else {
                        for rep in &mut replicas {
                            rep.step_s1_sweeps(model, step_len, alpha_rad);
                        }
                    }
                }
                FactorizedKernel::S3 => {
                    if use_f32_w8 {
                        let mut rem = replicas.as_mut_slice();
                        let mut rep_slices: Vec<&mut [FactorizedReplica]> =
                            Vec::with_capacity(s3_batches.len());
                        for &(_, width) in &batch_specs {
                            let (head, tail) = rem.split_at_mut(width);
                            rep_slices.push(head);
                            rem = tail;
                        }
                        let run_batch = |(batch, rep_chunk): (
                            &mut AdaptiveBatchS3,
                            &mut &mut [FactorizedReplica],
                        )| {
                            if rgcx_enabled {
                                batch.step_rgcx(
                                    model,
                                    rep_chunk,
                                    step_len,
                                    alpha_rad,
                                    &s3_f64_scratch,
                                    max_batch_w,
                                );
                            } else {
                                batch.step_no_rgcx(
                                    model,
                                    rep_chunk,
                                    step_len,
                                    alpha_rad,
                                    &s3_f64_scratch,
                                    max_batch_w,
                                );
                            }
                        };
                        if need_pool && s3_batches.len() > 1 {
                            s3_batches
                                .par_iter_mut()
                                .zip(rep_slices.par_iter_mut())
                                .for_each(run_batch);
                        } else {
                            for pair in s3_batches.iter_mut().zip(rep_slices.iter_mut()) {
                                run_batch(pair);
                            }
                        }
                    } else if need_pool {
                        replicas.par_iter_mut().for_each(|rep| {
                            rep.step_s3_sweeps(model, step_len, alpha_rad);
                        });
                    } else {
                        for rep in &mut replicas {
                            rep.step_s3_sweeps(model, step_len, alpha_rad);
                        }
                    }
                }
                FactorizedKernel::Sa => {
                    if need_pool {
                        replicas.par_iter_mut().for_each(|rep| {
                            rep.step_sa_sweeps(
                                model,
                                step_len,
                                sweep,
                                cfg.sweeps,
                                t_init,
                                t_final,
                                time_frac_range,
                            );
                        });
                    } else {
                        for rep in &mut replicas {
                            rep.step_sa_sweeps(
                                model,
                                step_len,
                                sweep,
                                cfg.sweeps,
                                t_init,
                                t_final,
                                time_frac_range,
                            );
                        }
                    }
                }
            }
            dynamics_s += t_dyn.elapsed().as_secs_f64();
            sweep += step_len;

            update_global_best(&replicas, &mut best_energy, &mut best_x);

            let final_sweep = sweep >= cfg.sweeps;
            if final_sweep {
                s1_batches.clear();
                s1_batches.shrink_to_fit();
                s3_batches.clear();
                s3_batches.shrink_to_fit();
                s1_f64_scratch.clear();
                s3_f64_scratch.clear();
                for rep in &mut replicas {
                    rep.cont = ContState::None;
                    rep.order = Vec::new();
                }
            }

            if let Some(schedule_ref) = &rgcx_schedule {
                if large_scratch_release && !final_sweep {
                    s1_f64_scratch.clear();
                    s3_f64_scratch.clear();
                }
                let ws_pool_ref = ws_pool
                    .get_or_insert_with(|| BoundedScratchPool::new(rgcx_ws_slots.max(1)));
                let t_r = Instant::now();
                let pass_st = run_rgcx_pass(
                    model,
                    &mut replicas,
                    ws_pool_ref,
                    schedule_ref,
                    &mut rgcx_order,
                    need_pool,
                );
                rgcx_s += t_r.elapsed().as_secs_f64();
                rgcx_passes += 1;
                rgcx_stats.merge(pass_st);
                if large_scratch_release || final_sweep {
                    ws_pool = None;
                }

                update_global_best(&replicas, &mut best_energy, &mut best_x);
            }
        }

        drop(s1_batches);
        drop(s3_batches);
        drop(s1_f64_scratch);
        drop(s3_f64_scratch);
        drop(ws_pool);
        drop(rgcx_schedule);
        drop(rgcx_order);

        let mut quench_s = 0.0_f64;
        let mut quench_flips = 0usize;
        if cfg.quench {
            for rep in &mut replicas {
                rep.cont = ContState::None;
                rep.order = Vec::new();
                rep.best_x = Vec::new();
            }
            let t_q = Instant::now();
            let q_results: Vec<(f64, usize)> = if need_pool {
                replicas
                    .par_iter_mut()
                    .map_init(SwapQuenchScratch::new, |swap_scratch, rep| {
                        model.quench_binary_with_scratch(&mut rep.x, &mut rep.res, 16, swap_scratch)
                    })
                    .collect()
            } else {
                let mut swap_scratch = SwapQuenchScratch::new();
                replicas
                    .iter_mut()
                    .map(|rep| {
                        model.quench_binary_with_scratch(
                            &mut rep.x,
                            &mut rep.res,
                            16,
                            &mut swap_scratch,
                        )
                    })
                    .collect()
            };
            let mut best_rep_idx: Option<usize> = None;
            for (idx, (eq, flips)) in q_results.into_iter().enumerate() {
                quench_flips += flips;
                if eq < best_energy {
                    best_energy = eq;
                    best_rep_idx = Some(idx);
                }
            }
            let mut best_res = if let Some(idx) = best_rep_idx {
                best_x = std::mem::take(&mut replicas[idx].x);
                std::mem::take(&mut replicas[idx].res)
            } else {
                let mut res = replicas
                    .pop()
                    .map(|r| r.res)
                    .unwrap_or_else(|| vec![0.0_f64; model.num_meas]);
                model.refresh_scalar_residual_raw(&best_x, &mut res);
                res
            };
            drop(replicas);
            let mut best_xq = best_x.clone();
            let mut swap_scratch = SwapQuenchScratch::new();
            let (eq_b, flips_b) = model.quench_binary_with_scratch(
                &mut best_xq,
                &mut best_res,
                16,
                &mut swap_scratch,
            );
            quench_flips += flips_b;
            if eq_b < best_energy {
                best_x = best_xq;
            }
            quench_s = t_q.elapsed().as_secs_f64();
        }

        (
            best_x,
            sweep,
            dynamics_s,
            rgcx_s,
            quench_s,
            rgcx_passes,
            rgcx_stats,
            quench_flips,
        )
    };

    let (
        best_x,
        sweeps_executed,
        dynamics_s,
        rgcx_s,
        quench_s,
        rgcx_passes,
        rgcx_stats,
        quench_flips,
    ) = if need_pool {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(effective_cores)
            .build()
            .map_err(|e| format!("failed to build rayon thread pool: {}", e))?;
        pool.install(run_solve)
    } else {
        run_solve()
    };

    let wall_s = t_start.elapsed().as_secs_f64();
    let breakdown = model.eval_binary_breakdown(&best_x);

    Ok(FactorizedSolveResult {
        kernel: cfg.kernel,
        replicas: cfg.replicas,
        sweeps_executed,
        rgcx_enabled,
        pair_schedule: cfg.pair_schedule,
        quench: cfg.quench,
        seed: cfg.seed,
        cores: effective_cores,
        alpha_deg_used: alpha_deg,
        f32_simd_used: use_f32_w8,
        temp_init_used: t_init,
        temp_final_used: t_final,
        num_vars: model.num_vars,
        num_meas: model.num_meas,
        nnz_a: model.values.len(),
        num_reg_edges: model.reg_edges.len(),
        best_energy: breakdown.total,
        best_data_energy: breakdown.data,
        best_reg_energy: breakdown.reg,
        best_linear_energy: breakdown.linear,
        best_rel_residual: breakdown.rel_residual,
        wall_s,
        dynamics_s,
        rgcx_s,
        quench_s,
        rgcx_passes,
        rgcx_stats,
        quench_flips,
        best_x,
    })
}

pub fn format_binary_spins(x: &[u8]) -> String {
    let mut s = String::with_capacity(x.len());
    for &b in x {
        s.push(if b != 0 { '1' } else { '0' });
    }
    s
}

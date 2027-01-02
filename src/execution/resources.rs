use super::prepared::PreparedSolver;
use crate::exchange::estimate_rgcx_workspace_bytes;
use crate::kernels::s3::s3_f32_max_batch_width;
use crate::optimization::profile::{ParallelMode, SolveConfig};

pub const TRIAL_RAM_BUDGET_BYTES: usize = 4 * 1024 * 1024 * 1024;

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
        s3_f32_max_batch_width(replicas)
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

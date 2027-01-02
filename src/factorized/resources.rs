use super::{FACTORIZED_RESIDUAL_BLOCK_ROWS, F64_SCRATCH_RAM_BUDGET_BYTES, MAX_LINEAR_CURSOR_BLOCKS, MAX_RESIDUAL_CURSOR_BYTES};
use serde::{Deserialize, Serialize};

pub(super) fn decompose_batch_specs(replicas: usize) -> Vec<(usize, usize)> {
    let mut specs = Vec::new();
    let mut start = 0usize;
    let n8 = replicas / 8;
    for _ in 0..n8 {
        specs.push((start, 8));
        start += 8;
    }
    let rem = replicas & 7;
    if (rem & 4) != 0 {
        specs.push((start, 4));
        start += 4;
    }
    if (rem & 2) != 0 {
        specs.push((start, 2));
        start += 2;
    }
    if (rem & 1) != 0 {
        specs.push((start, 1));
    }
    specs
}

pub(super) fn decompose_batch_count(replicas: usize) -> usize {
    let n8 = replicas / 8;
    let rem = replicas & 7;
    n8 + usize::from((rem & 4) != 0)
        + usize::from((rem & 2) != 0)
        + usize::from((rem & 1) != 0)
}

pub(crate) fn max_decomposed_batch_width(replicas: usize) -> usize {
    if replicas >= 8 {
        8
    } else if replicas >= 4 {
        4
    } else if replicas >= 2 {
        2
    } else {
        1
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FactorizedKernel {
    S1,
    S3,
    Sa,
}

impl FactorizedKernel {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "s1" => Ok(Self::S1),
            "s3" => Ok(Self::S3),
            "sa" | "metropolis" => Ok(Self::Sa),
            other => Err(format!(
                "invalid factorized kernel '{}': expected s1, s3, or sa",
                other
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::S1 => "s1",
            Self::S3 => "s3",
            Self::Sa => "sa",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FactorizedPrecision {
    F32,
    F64,
}

pub(super) struct ResidualScratchPlan {
    pub(super) buf_rows: usize,
    pub(super) use_cursor: bool,
    pub(super) use_buckets: bool,
    pub(super) num_blocks: usize,
}

pub(super) fn plan_residual_scratch(
    num_meas: usize,
    num_vars: usize,
    elem_bytes: usize,
    block_rows_cap: usize,
) -> ResidualScratchPlan {
    if num_meas == 0 {
        return ResidualScratchPlan {
            buf_rows: 0,
            use_cursor: false,
            use_buckets: false,
            num_blocks: 0,
        };
    }
    let cap = block_rows_cap.max(1);
    let buf_rows = num_meas.min(cap);
    if num_meas <= cap {
        return ResidualScratchPlan {
            buf_rows,
            use_cursor: false,
            use_buckets: false,
            num_blocks: 1,
        };
    }
    let buf_bytes = buf_rows.saturating_mul(elem_bytes);
    let num_blocks = num_meas.div_ceil(cap);
    let u32_bytes = std::mem::size_of::<u32>();
    let cursor_bytes = num_vars.saturating_mul(u32_bytes);
    let use_cursor = num_vars <= u32::MAX as usize
        && cursor_bytes <= MAX_RESIDUAL_CURSOR_BYTES
        && buf_bytes.saturating_add(cursor_bytes) <= F64_SCRATCH_RAM_BUDGET_BYTES;
    let bucket_meta_bytes = num_blocks
        .saturating_add(num_vars.saturating_mul(2))
        .saturating_mul(u32_bytes);
    let total_bucket_meta = cursor_bytes.saturating_add(bucket_meta_bytes);
    let use_buckets = use_cursor
        && num_blocks > MAX_LINEAR_CURSOR_BLOCKS
        && num_vars < u32::MAX as usize
        && total_bucket_meta <= MAX_RESIDUAL_CURSOR_BYTES
        && buf_bytes.saturating_add(total_bucket_meta) <= F64_SCRATCH_RAM_BUDGET_BYTES;
    ResidualScratchPlan {
        buf_rows,
        use_cursor,
        use_buckets,
        num_blocks,
    }
}

pub fn factorized_residual_scratch_slot_bytes(
    num_meas: usize,
    num_vars: usize,
    elem_bytes: usize,
    block_rows_cap: usize,
) -> usize {
    let plan = plan_residual_scratch(num_meas, num_vars, elem_bytes, block_rows_cap);
    if plan.buf_rows == 0 {
        return 0;
    }
    let u32_bytes = std::mem::size_of::<u32>();
    let buf_bytes = plan.buf_rows.saturating_mul(elem_bytes);
    let cursor_bytes = if plan.use_cursor {
        num_vars.saturating_mul(u32_bytes)
    } else {
        0
    };
    let bucket_bytes = if plan.use_buckets {
        plan.num_blocks
            .saturating_add(num_vars.saturating_mul(2))
            .saturating_mul(u32_bytes)
    } else {
        0
    };
    buf_bytes
        .saturating_add(cursor_bytes)
        .saturating_add(bucket_bytes)
}

#[allow(clippy::too_many_arguments)]
pub fn estimate_factorized_working_set_bytes(
    num_vars: usize,
    num_meas: usize,
    nnz: usize,
    num_reg_edges: usize,
    kernel: FactorizedKernel,
    replicas: usize,
    lanes: usize,
    precision: FactorizedPrecision,
    rgcx_enabled: bool,
    scratch_slots: usize,
) -> usize {
    let r = replicas.max(1);
    let rgcx_ws_slots = if rgcx_enabled && r >= 2 {
        scratch_slots.max(1).min((r / 2).max(1))
    } else {
        0
    };
    estimate_factorized_working_set_bytes_with_rgcx_slots(
        num_vars,
        num_meas,
        nnz,
        num_reg_edges,
        kernel,
        replicas,
        lanes,
        precision,
        rgcx_enabled,
        scratch_slots,
        rgcx_ws_slots,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn estimate_factorized_working_set_bytes_with_rgcx_slots(
    num_vars: usize,
    num_meas: usize,
    nnz: usize,
    num_reg_edges: usize,
    kernel: FactorizedKernel,
    replicas: usize,
    lanes: usize,
    precision: FactorizedPrecision,
    rgcx_enabled: bool,
    scratch_slots: usize,
    rgcx_ws_slots: usize,
) -> usize {
    let r = replicas.max(1);
    let use_f32 = precision == FactorizedPrecision::F32
        && matches!(kernel, FactorizedKernel::S1 | FactorizedKernel::S3);
    let rep_base_bytes = r.saturating_mul(
        num_vars
            .saturating_mul(2)
            .saturating_add(num_meas.saturating_mul(8)),
    );
    let dynamics_bytes = if use_f32 {
        let comp = if kernel == FactorizedKernel::S1 {
            2usize
        } else {
            4usize
        };
        let (num_batches, total_lanes, max_batch_width) = if lanes == 8 {
            (
                decompose_batch_count(r),
                r,
                max_decomposed_batch_width(r),
            )
        } else {
            let batch_width = lanes.clamp(1, 8);
            let nb = r.div_ceil(batch_width);
            (nb, nb.saturating_mul(batch_width), batch_width)
        };
        let state_bytes = total_lanes
            .saturating_mul(num_vars.saturating_add(num_meas))
            .saturating_mul(comp.saturating_mul(4));
        let order_bytes = num_batches.saturating_mul(num_vars.saturating_mul(4));
        let batches_bytes = state_bytes.saturating_add(order_bytes);
        let rep_cont_bytes = if rgcx_enabled {
            r.saturating_mul(num_vars.saturating_mul(comp.saturating_mul(4)))
        } else {
            0
        };
        let f64_elem_bytes = comp.saturating_mul(max_batch_width.saturating_mul(8));
        let scratch_slot = factorized_residual_scratch_slot_bytes(
            num_meas,
            num_vars,
            f64_elem_bytes,
            FACTORIZED_RESIDUAL_BLOCK_ROWS,
        );
        let scratch_bytes = scratch_slots.max(1).saturating_mul(scratch_slot);
        let shadows_bytes = nnz
            .saturating_mul(4)
            .saturating_add(num_vars.saturating_mul(8))
            .saturating_add(num_reg_edges.saturating_mul(8));
        batches_bytes
            .saturating_add(rep_cont_bytes)
            .saturating_add(scratch_bytes)
            .saturating_add(shadows_bytes)
    } else {
        let per_rep = match kernel {
            FactorizedKernel::S1 => num_vars
                .saturating_mul(20)
                .saturating_add(num_meas.saturating_mul(16)),
            FactorizedKernel::S3 => num_vars
                .saturating_mul(36)
                .saturating_add(num_meas.saturating_mul(32)),
            FactorizedKernel::Sa => num_vars.saturating_mul(4),
        };
        r.saturating_mul(per_rep)
    };
    let rgcx_bytes = if rgcx_enabled && r >= 2 {
        let order_bytes = r.saturating_mul(std::mem::size_of::<usize>());
        let one_ws = num_vars
            .saturating_mul(7)
            .saturating_add(num_meas.saturating_mul(14));
        let ws_count = rgcx_ws_slots.max(1).min((r / 2).max(1));
        order_bytes.saturating_add(ws_count.saturating_mul(one_ws))
    } else {
        0
    };
    rep_base_bytes
        .saturating_add(dynamics_bytes)
        .saturating_add(rgcx_bytes)
        .max(1)
}

pub fn check_factorized_ram_budget(
    estimated_bytes: usize,
    budget_bytes: usize,
    allow_oversized: bool,
) -> Result<usize, String> {
    if estimated_bytes == 0 {
        return Err("factorized working set estimate must be >= 1 byte".to_string());
    }
    let max_concurrent = budget_bytes / estimated_bytes;
    if max_concurrent == 0 {
        if allow_oversized {
            return Ok(1);
        }
        return Err(format!(
            "factorized estimated working set ({:.1} MiB) exceeds RAM budget ({:.1} MiB); reduce problem size/replicas or allow oversized solve to override",
            (estimated_bytes as f64) / (1024.0 * 1024.0),
            (budget_bytes as f64) / (1024.0 * 1024.0),
        ));
    }
    Ok(max_concurrent)
}

use super::align::{align_and_binarize_s3_emergent_plane_f32, S3AlignScratch};
use super::batch_ro::align_and_binarize_s3_f32_batch_ro;
use super::layout::{S3ColorGraph, S3RetractionMode};
use super::state_f32::{S3StateF32W1, S3StateF32W2, S3StateF32W4, S3StateF32W8};
use crate::exchange::{PairSchedule, RgcxEngine, RgcxPassStats, RgcxReplica, S3ReplicaF32, ScratchPool};
use crate::graph::{Graph, VertexColoring};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct S3FastConfig {
    pub replicas: usize,
    pub sweeps: usize,
    pub warmup_sweeps: usize,
    pub interval: usize,
    pub alpha_deg: f64,
    pub retraction: S3RetractionMode,
    pub no_rgcx: bool,
    pub pair_schedule: PairSchedule,
    pub s3_random_cuts: usize,
    pub seed: u64,
    pub cores: usize,
}

impl Default for S3FastConfig {
    fn default() -> Self {
        Self {
            replicas: 48,
            sweeps: 256,
            warmup_sweeps: 64,
            interval: 64,
            alpha_deg: 2.0,
            retraction: S3RetractionMode::Cayley,
            no_rgcx: false,
            pair_schedule: PairSchedule::Butterfly2,
            s3_random_cuts: 4,
            seed: 1,
            cores: 1,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct S3FastResult {
    pub best_cut: i64,
    pub best_ising_energy: i64,
    pub cuts: Vec<i64>,
    pub sweeps_executed: usize,
    pub rgcx_calls: usize,
    pub pass_stats: RgcxPassStats,
    pub dynamics_s: f64,
    pub align_s: f64,
    pub rgcx_s: f64,
    pub wall_s: f64,
    pub retraction: S3RetractionMode,
    pub replicas: usize,
    pub cores: usize,
    #[serde(skip_serializing)]
    pub best_bits: Vec<u64>,
}

pub(crate) fn derive_s3_fast_align_seed(run_seed: u64, pass_idx: usize, rep_idx: usize) -> u64 {
    run_seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((pass_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .wrapping_add((rep_idx as u64).wrapping_mul(0x94D0_49BB_1331_11EB))
        ^ 0x517C_C1B7_2722_0A95
}

struct S3FastLoopOutput {
    best_cut: i64,
    best_bits: Vec<u64>,
    cuts: Vec<i64>,
    sweeps_executed: usize,
    rgcx_calls: usize,
    pass_stats: RgcxPassStats,
    dynamics_s: f64,
    align_s: f64,
    rgcx_s: f64,
}

pub(crate) fn s3_f32_max_batch_width(replicas: usize) -> usize {
    if replicas >= 8 {
        8
    } else if replicas >= 4 {
        4
    } else if replicas >= 2 {
        2
    } else {
        replicas
    }
}

pub(crate) fn decompose_s3_f32_batches(replicas: usize) -> Vec<(usize, usize)> {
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

pub(crate) enum S3F32Batch {
    W1(S3StateF32W1),
    W2(S3StateF32W2),
    W4(S3StateF32W4),
    W8(S3StateF32W8),
}

impl S3F32Batch {
    pub(crate) fn new_with_width(width: usize, num_nodes: usize, seeds: &[u64]) -> Self {
        match width {
            1 => Self::W1(S3StateF32W1::new(num_nodes, seeds)),
            2 => Self::W2(S3StateF32W2::new(num_nodes, seeds)),
            4 => Self::W4(S3StateF32W4::new(num_nodes, seeds)),
            8 => Self::W8(S3StateF32W8::new(num_nodes, seeds)),
            _ => unreachable!("unsupported S3-f32 batch width {}", width),
        }
    }

    pub(crate) fn fill_lane_f32(&mut self, lane: usize, f: impl FnMut(usize) -> [f32; 4]) {
        match self {
            Self::W1(b) => b.fill_lane_f32(lane, f),
            Self::W2(b) => b.fill_lane_f32(lane, f),
            Self::W4(b) => b.fill_lane_f32(lane, f),
            Self::W8(b) => b.fill_lane_f32(lane, f),
        }
    }

    pub(crate) fn step_sweeps(
        &mut self,
        graph: &Graph,
        coloring: Option<&VertexColoring>,
        s3_graph: &S3ColorGraph,
        step_len: usize,
        alpha_rad: f64,
        mode: S3RetractionMode,
    ) {
        match (self, coloring) {
            (Self::W1(b), Some(vc)) => {
                b.step_sweeps_with_mode_and_graph(s3_graph, graph, vc, step_len, alpha_rad, mode)
            }
            (Self::W2(b), Some(vc)) => {
                b.step_sweeps_with_mode_and_graph(s3_graph, graph, vc, step_len, alpha_rad, mode)
            }
            (Self::W4(b), Some(vc)) => {
                b.step_sweeps_with_mode_and_graph(s3_graph, graph, vc, step_len, alpha_rad, mode)
            }
            (Self::W8(b), Some(vc)) => {
                b.step_sweeps_with_mode_and_graph(s3_graph, graph, vc, step_len, alpha_rad, mode)
            }
            (Self::W1(b), None) => b.step_sweeps_with_mode(s3_graph, step_len, alpha_rad, mode),
            (Self::W2(b), None) => b.step_sweeps_with_mode(s3_graph, step_len, alpha_rad, mode),
            (Self::W4(b), None) => b.step_sweeps_with_mode(s3_graph, step_len, alpha_rad, mode),
            (Self::W8(b), None) => b.step_sweeps_with_mode(s3_graph, step_len, alpha_rad, mode),
        }
    }

    pub(crate) fn align_ro(
        &self,
        graph: &Graph,
        rep_chunk: &mut [RgcxReplica<()>],
        seeds: &[u64],
        num_random_cuts: usize,
        scratches: &mut [S3AlignScratch],
        parallel: bool,
    ) {
        match self {
            Self::W1(b) => align_and_binarize_s3_f32_batch_ro(
                graph,
                b,
                rep_chunk,
                seeds,
                num_random_cuts,
                scratches,
                parallel,
            ),
            Self::W2(b) => align_and_binarize_s3_f32_batch_ro(
                graph,
                b,
                rep_chunk,
                seeds,
                num_random_cuts,
                scratches,
                parallel,
            ),
            Self::W4(b) => align_and_binarize_s3_f32_batch_ro(
                graph,
                b,
                rep_chunk,
                seeds,
                num_random_cuts,
                scratches,
                parallel,
            ),
            Self::W8(b) => align_and_binarize_s3_f32_batch_ro(
                graph,
                b,
                rep_chunk,
                seeds,
                num_random_cuts,
                scratches,
                parallel,
            ),
        }
    }

    pub(crate) fn unpack_into_f32(&self, dst: &mut [&mut [[f32; 4]]]) {
        match self {
            Self::W1(b) => b.unpack_into_f32(dst),
            Self::W2(b) => b.unpack_into_f32(dst),
            Self::W4(b) => b.unpack_into_f32(dst),
            Self::W8(b) => b.unpack_into_f32(dst),
        }
    }

    pub(crate) fn pack_from_f32(&mut self, src: &[&[[f32; 4]]]) {
        match self {
            Self::W1(b) => b.pack_from_f32(src),
            Self::W2(b) => b.pack_from_f32(src),
            Self::W4(b) => b.pack_from_f32(src),
            Self::W8(b) => b.pack_from_f32(src),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_s3_f32_w8_loop(
    graph: &Graph,
    coloring: Option<&VertexColoring>,
    s3_graph: &S3ColorGraph,
    cfg: &S3FastConfig,
    effective_cores: usize,
    parallel: bool,
    target_cut: Option<i64>,
    stop_on_target: bool,
) -> S3FastLoopOutput {
    let n = graph.num_nodes();
    let r = cfg.replicas;
    let alpha_rad = cfg.alpha_deg.to_radians();
    let batch_specs = decompose_s3_f32_batches(r);
    let num_batches = batch_specs.len();
    let make_batch = |&(start, width): &(usize, usize)| {
        let mut s = [0u64; 8];
        for (l, slot) in s.iter_mut().take(width).enumerate() {
            *slot = cfg.seed.wrapping_add((start + l) as u64);
        }
        S3F32Batch::new_with_width(width, n, &s[..width])
    };
    let mut batches: Vec<S3F32Batch> = if parallel && num_batches > 1 {
        batch_specs.par_iter().map(make_batch).collect()
    } else {
        batch_specs.iter().map(make_batch).collect()
    };

    let step_batch = |b: &mut S3F32Batch, step_len: usize| {
        b.step_sweeps(graph, coloring, s3_graph, step_len, alpha_rad, cfg.retraction);
    };

    let mut best_cut_overall = i64::MIN;
    let mut best_bits_overall = vec![0u64; graph.num_words()];
    let mut dynamics_s = 0.0_f64;
    let mut align_s = 0.0_f64;
    let mut rgcx_s = 0.0_f64;
    let mut rgcx_calls = 0usize;
    let mut pass_stats = RgcxPassStats::default();

    let mut sweep = 0usize;
    let mut first_chunk = true;
    let mut pass_idx = 0usize;
    let s3_rc = cfg.s3_random_cuts;

    if cfg.no_rgcx || r < 2 {
        let mut replicas: Vec<RgcxReplica<()>> = (0..r)
            .map(|_| RgcxReplica::new(vec![0u64; graph.num_words()], i64::MIN, ()))
            .collect();
        let max_w = s3_f32_max_batch_width(r);
        let mut batch_scratches: Vec<S3AlignScratch> =
            (0..max_w).map(|_| S3AlignScratch::default()).collect();

        while sweep < cfg.sweeps {
            let step_len = if first_chunk {
                first_chunk = false;
                cfg.warmup_sweeps.max(cfg.interval).min(cfg.sweeps - sweep)
            } else {
                cfg.interval.min(cfg.sweeps - sweep)
            };
            sweep += step_len;

            let t0 = Instant::now();
            if parallel && batches.len() > 1 {
                batches.par_iter_mut().for_each(|b| {
                    step_batch(b, step_len);
                });
            } else {
                for b in batches.iter_mut() {
                    step_batch(b, step_len);
                }
            }
            dynamics_s += t0.elapsed().as_secs_f64();

            let t1 = Instant::now();
            for (batch, &(start, width)) in batches.iter().zip(batch_specs.iter()) {
                let mut seeds = [0u64; 8];
                for (l, slot) in seeds.iter_mut().take(width).enumerate() {
                    *slot = derive_s3_fast_align_seed(cfg.seed, pass_idx, start + l);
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
            align_s += t1.elapsed().as_secs_f64();

            for rep in &replicas {
                if rep.cut() > best_cut_overall {
                    best_cut_overall = rep.cut();
                    best_bits_overall.clear();
                    best_bits_overall.extend_from_slice(rep.bits());
                }
            }
            if stop_on_target && target_cut.is_some_and(|t| best_cut_overall >= t) {
                break;
            }
            pass_idx += 1;
        }

        let cuts: Vec<i64> = replicas.iter().map(|rep| rep.cut()).collect();
        return S3FastLoopOutput {
            best_cut: best_cut_overall,
            best_bits: best_bits_overall,
            cuts,
            sweeps_executed: sweep,
            rgcx_calls,
            pass_stats,
            dynamics_s,
            align_s,
            rgcx_s,
        };
    }

    let align_cap = if parallel {
        effective_cores.min(r).max(1)
    } else {
        1
    };
    let align_pool = ScratchPool::new((0..align_cap).map(|_| S3AlignScratch::default()).collect());

    let num_words = graph.num_words();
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

    while sweep < cfg.sweeps {
        let step_len = if first_chunk {
            first_chunk = false;
            cfg.warmup_sweeps.max(cfg.interval).min(cfg.sweeps - sweep)
        } else {
            cfg.interval.min(cfg.sweeps - sweep)
        };
        sweep += step_len;

        let t0 = Instant::now();
        if parallel && batches.len() > 1 {
            batches.par_iter_mut().for_each(|b| {
                step_batch(b, step_len);
            });
        } else {
            for b in batches.iter_mut() {
                step_batch(b, step_len);
            }
        }
        dynamics_s += t0.elapsed().as_secs_f64();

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
                    let mut rng = ChaCha8Rng::seed_from_u64(derive_s3_fast_align_seed(
                        cfg.seed, pass_idx, rep_idx,
                    ));
                    align_and_binarize_s3_emergent_plane_f32(graph, rep, s3_rc, &mut rng, scratch);
                },
            );
        } else {
            let mut scratch = align_pool.checkout(S3AlignScratch::default);
            for (rep_idx, rep) in replicas.iter_mut().enumerate() {
                let mut rng = ChaCha8Rng::seed_from_u64(derive_s3_fast_align_seed(
                    cfg.seed, pass_idx, rep_idx,
                ));
                align_and_binarize_s3_emergent_plane_f32(graph, rep, s3_rc, &mut rng, &mut scratch);
            }
        }
        align_s += t1.elapsed().as_secs_f64();

        for rep in &replicas {
            if rep.cut() > best_cut_overall {
                best_cut_overall = rep.cut();
                best_bits_overall.clear();
                best_bits_overall.extend_from_slice(rep.bits());
            }
        }
        if stop_on_target && target_cut.is_some_and(|t| best_cut_overall >= t) {
            break;
        }

        let eng = engine.get_or_insert_with(|| RgcxEngine::<S3ReplicaF32>::new(graph, r, parallel));
        let t2 = Instant::now();
        let (cur_pass, effects) = eng.run_pass_with_continuous(
            graph,
            &mut replicas,
            parallel,
            cfg.pair_schedule,
            sweep < cfg.sweeps,
        );
        rgcx_calls += 1;
        pass_stats.accumulate(cur_pass);
        rgcx_s += t2.elapsed().as_secs_f64();

        for rep in &replicas {
            if rep.cut() > best_cut_overall {
                best_cut_overall = rep.cut();
                best_bits_overall.clear();
                best_bits_overall.extend_from_slice(rep.bits());
            }
        }
        if stop_on_target && target_cut.is_some_and(|t| best_cut_overall >= t) {
            break;
        }

        if sweep < cfg.sweeps && cur_pass.exchanged_clusters > 0 {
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
            align_s += t3.elapsed().as_secs_f64();
        }
        pass_idx += 1;
    }

    let cuts: Vec<i64> = replicas.iter().map(|rep| rep.cut()).collect();
    S3FastLoopOutput {
        best_cut: best_cut_overall,
        best_bits: best_bits_overall,
        cuts,
        sweeps_executed: sweep,
        rgcx_calls,
        pass_stats,
        dynamics_s,
        align_s,
        rgcx_s,
    }
}

fn solve_s3_f32_w8_inner(
    graph: &Graph,
    coloring: Option<&VertexColoring>,
    s3_graph: &S3ColorGraph,
    cfg: &S3FastConfig,
    target_cut: Option<i64>,
    stop_on_target: bool,
    use_current_pool: bool,
) -> Result<S3FastResult, String> {
    if cfg.replicas == 0 {
        return Err("replicas must be >= 1".to_string());
    }
    if cfg.sweeps == 0 {
        return Err("sweeps must be >= 1".to_string());
    }
    if cfg.interval == 0 {
        return Err("interval must be >= 1".to_string());
    }
    if !cfg.alpha_deg.is_finite() || cfg.alpha_deg <= 0.0 {
        return Err(format!(
            "alpha_deg must be finite and > 0, got {}",
            cfg.alpha_deg
        ));
    }
    if s3_graph.num_nodes() != graph.num_nodes() {
        return Err(format!(
            "s3_graph node count {} does not match graph node count {}",
            s3_graph.num_nodes(),
            graph.num_nodes()
        ));
    }
    if s3_graph.graph_id() != graph.graph_id() {
        return Err(format!(
            "s3_graph graph_id {} does not match graph graph_id {}",
            s3_graph.graph_id(),
            graph.graph_id()
        ));
    }
    if s3_graph.is_borrowed() {
        match coloring {
            None => {
                return Err(
                    "borrowed S3ColorGraph requires VertexColoring; use solve_s3_f32_w8 or solve_s3_f32_w8_with_ref_and_target"
                        .to_string(),
                );
            }
            Some(vc) if vc.graph_id() != graph.graph_id() => {
                return Err(format!(
                    "coloring graph_id {} does not match graph graph_id {}",
                    vc.graph_id(),
                    graph.graph_id()
                ));
            }
            Some(_) => {}
        }
    }
    let r = cfg.replicas;
    let max_work = if cfg.no_rgcx || r < 2 {
        r.max(graph.num_nodes().div_ceil(4096)).max(1)
    } else {
        r.max(1)
    };
    let effective_cores = cfg.cores.max(1).min(max_work);
    let parallel = effective_cores > 1;

    let t_wall = Instant::now();
    let out = if effective_cores <= 1 || use_current_pool {
        run_s3_f32_w8_loop(
            graph,
            coloring,
            s3_graph,
            cfg,
            effective_cores,
            parallel,
            target_cut,
            stop_on_target,
        )
    } else {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(effective_cores)
            .build()
            .map_err(|e| format!("failed to build rayon thread pool: {}", e))?;
        pool.install(|| {
            run_s3_f32_w8_loop(
                graph,
                coloring,
                s3_graph,
                cfg,
                effective_cores,
                parallel,
                target_cut,
                stop_on_target,
            )
        })
    };

    let wall_s = t_wall.elapsed().as_secs_f64();
    let best_ising_energy = graph.ising_energy_from_objective(out.best_cut);
    Ok(S3FastResult {
        best_cut: out.best_cut,
        best_ising_energy,
        cuts: out.cuts,
        sweeps_executed: out.sweeps_executed,
        rgcx_calls: out.rgcx_calls,
        pass_stats: out.pass_stats,
        dynamics_s: out.dynamics_s,
        align_s: out.align_s,
        rgcx_s: out.rgcx_s,
        wall_s,
        retraction: cfg.retraction,
        replicas: r,
        cores: effective_cores,
        best_bits: out.best_bits,
    })
}

pub fn solve_s3_f32_w8_with_color_graph(
    graph: &Graph,
    s3_graph: &S3ColorGraph,
    cfg: &S3FastConfig,
) -> Result<S3FastResult, String> {
    solve_s3_f32_w8_inner(graph, None, s3_graph, cfg, None, false, false)
}

pub fn solve_s3_f32_w8_with_ref_and_target(
    graph: &Graph,
    coloring: &VertexColoring,
    s3_graph: &S3ColorGraph,
    cfg: &S3FastConfig,
    target_cut: Option<i64>,
    stop_on_target: bool,
) -> Result<S3FastResult, String> {
    solve_s3_f32_w8_inner(
        graph,
        Some(coloring),
        s3_graph,
        cfg,
        target_cut,
        stop_on_target,
        false,
    )
}

pub fn solve_s3_f32_w8_in_current_pool_with_ref_and_target(
    graph: &Graph,
    coloring: &VertexColoring,
    s3_graph: &S3ColorGraph,
    cfg: &S3FastConfig,
    target_cut: Option<i64>,
    stop_on_target: bool,
) -> Result<S3FastResult, String> {
    solve_s3_f32_w8_inner(
        graph,
        Some(coloring),
        s3_graph,
        cfg,
        target_cut,
        stop_on_target,
        true,
    )
}

pub fn solve_s3_f32_w8(
    graph: &Graph,
    coloring: &VertexColoring,
    cfg: &S3FastConfig,
) -> Result<S3FastResult, String> {
    if cfg.replicas == 0 {
        return Err("replicas must be >= 1".to_string());
    }
    if cfg.sweeps == 0 {
        return Err("sweeps must be >= 1".to_string());
    }
    if cfg.interval == 0 {
        return Err("interval must be >= 1".to_string());
    }
    if !cfg.alpha_deg.is_finite() || cfg.alpha_deg <= 0.0 {
        return Err(format!(
            "alpha_deg must be finite and > 0, got {}",
            cfg.alpha_deg
        ));
    }
    if coloring.graph_id() != graph.graph_id() {
        return Err(format!(
            "coloring graph_id {} does not match graph graph_id {}",
            coloring.graph_id(),
            graph.graph_id()
        ));
    }
    let s3_graph = S3ColorGraph::from_graph_ref(graph, coloring);
    solve_s3_f32_w8_inner(graph, Some(coloring), &s3_graph, cfg, None, false, false)
}

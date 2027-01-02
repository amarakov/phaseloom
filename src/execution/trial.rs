use super::prepared::PreparedSolver;
use super::types::{
    FirstHit, HitSource, TimingSplit, TrialCheckpoint, TrialResult,
};
use crate::exchange::{
    best_cut_and_idx, ContinuousReplica, ReplicaEffect, RgcxEngine, RgcxPassStats, RgcxReplica,
    S1Replica, S3ReplicaF32, S3ReplicaF64, ScratchPool,
};
use crate::graph::{
    Graph,
    VertexColoring,
};
use crate::kernels::metropolis::{
    FastXoshiro256Pp, GeneralMetropolisGraph, MscAcceptParams, MscBatchState, MscBipartiteGraph,
};
use crate::kernels::s1::{S1ColorGraph, S1StateW16, S1StateW8};
use crate::kernels::s3::{
    align_and_binarize_s3_emergent_plane, align_and_binarize_s3_emergent_plane_f32,
    align_and_binarize_s3_f64_batch_ro, decompose_s3_f32_batches,
    derive_s3_fast_align_seed as derive_s3_align_seed, s3_f32_max_batch_width, S3AlignScratch,
    S3ColorGraph, S3F32Batch, S3RetractionMode, S3StateF64, S3StateF64W4,
};
use crate::optimization::profile::SolveConfig;
#[cfg(feature = "torus-cert")]
use crate::torus::matching::{project_mwpm_seam_spins, warm_start_seam_coords};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::time::Instant;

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

pub(super) fn compute_state_fingerprint(best_cut: i64, cuts: &[i64], best_bits: &[u64]) -> String {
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

struct TrialProgress {
    trial_idx: usize,
    seed: u64,
    t_run: Instant,
    target_cut: Option<i64>,
    stop_on_target: bool,
    best_cut: i64,
    best_bits: Vec<u64>,
    first_hit: Option<FirstHit>,
    rgcx_calls: usize,
    timing: TimingSplit,
    pass_stats: RgcxPassStats,
    checkpoints: Vec<TrialCheckpoint>,
}

impl TrialProgress {
    #[inline]
    fn new(
        prepared: &PreparedSolver,
        num_words: usize,
        trial_idx: usize,
        seed: u64,
        target_cut: Option<i64>,
        stop_on_target: bool,
        t_run: Instant,
    ) -> Self {
        let (best_cut, best_bits) = prepared.initial_kw_incumbent(num_words);
        Self {
            trial_idx,
            seed,
            t_run,
            target_cut,
            stop_on_target,
            best_cut,
            best_bits,
            first_hit: None,
            rgcx_calls: 0,
            timing: TimingSplit::default(),
            pass_stats: RgcxPassStats::default(),
            checkpoints: Vec::new(),
        }
    }

    #[inline]
    fn observe_cut_bits(&mut self, cut: i64, bits: &[u64]) {
        if cut > self.best_cut {
            self.best_cut = cut;
            self.best_bits.clear();
            self.best_bits.extend_from_slice(bits);
        }
    }

    #[inline]
    fn maybe_record_hit(&mut self, sweep: usize, cut: i64, source: HitSource) {
        if self.first_hit.is_none() {
            if let Some(target) = self.target_cut {
                if cut >= target {
                    self.first_hit = Some(FirstHit {
                        sweep,
                        wall_s: self.t_run.elapsed().as_secs_f64(),
                        source,
                    });
                }
            }
        }
    }

    #[inline]
    fn observe_phase<C: ContinuousReplica>(
        &mut self,
        sweep: usize,
        replicas: &[RgcxReplica<C>],
        source: HitSource,
    ) -> i64 {
        let (best, idx) = best_cut_and_idx(replicas);
        self.observe_cut_bits(best, replicas[idx].bits());
        self.maybe_record_hit(sweep, best, source);
        best
    }

    #[inline]
    fn record_checkpoint(
        &mut self,
        sweep: usize,
        post_dyn_best: i64,
        post_rgcx_best: i64,
        cur_pass: &RgcxPassStats,
    ) {
        let cl_per_pair = if cur_pass.total_pairs > 0 {
            (cur_pass.total_clusters as f64) / (cur_pass.total_pairs as f64)
        } else {
            0.0
        };
        self.checkpoints.push(TrialCheckpoint {
            sweep,
            elapsed_s: self.t_run.elapsed().as_secs_f64(),
            best_cut_post_dynamics: post_dyn_best,
            best_cut_post_rgcx: post_rgcx_best,
            mean_clusters_per_pair: cl_per_pair,
        });
    }

    #[inline]
    fn should_stop(&self) -> bool {
        self.stop_on_target && self.first_hit.is_some()
    }

    #[inline]
    fn finalize(mut self, prepared: &PreparedSolver, sweep: usize, cuts: &[i64]) -> TrialResult {
        if self.best_cut == i64::MIN {
            self.best_cut = prepared.graph.calculate_cut_bits(&self.best_bits);
        }
        let best_edge_cut = prepared.edge_cut_for_internal_bits(self.best_cut, &self.best_bits);
        self.timing.total_s = self.t_run.elapsed().as_secs_f64();
        let best_bits_orig = prepared.into_unpermuted_old_bits(self.best_bits);
        let state_fingerprint = compute_state_fingerprint(self.best_cut, cuts, &best_bits_orig);
        TrialResult {
            trial_idx: self.trial_idx,
            seed: self.seed,
            best_cut: self.best_cut,
            best_edge_cut,
            best_bits: best_bits_orig,
            state_fingerprint,
            first_hit: self.first_hit,
            sweeps_executed: sweep,
            rgcx_calls: self.rgcx_calls,
            timing: self.timing,
            pass_stats: self.pass_stats,
            checkpoints: self.checkpoints,
        }
    }
}

fn pack_s1_batches(
    batches: &mut S1Batches,
    replicas: &[RgcxReplica<S1Replica>],
    dirty: &[bool],
    parallel: bool,
) {
    match batches {
        S1Batches::W16(vec) => {
            let pack = |((b, batch), rep_chunk): (
                (usize, &mut S1StateW16),
                &[RgcxReplica<S1Replica>],
            )| {
                let lo = b * 16;
                if !dirty[lo..lo + 16].iter().any(|&flag| flag) {
                    return;
                }
                let src: [&[u16]; 16] = std::array::from_fn(|l| rep_chunk[l].state().0.as_slice());
                batch.pack_from(&src);
            };
            if parallel && vec.len() > 1 {
                vec.par_iter_mut()
                    .enumerate()
                    .zip(replicas.par_chunks(16))
                    .for_each(pack);
            } else {
                for item in vec.iter_mut().enumerate().zip(replicas.chunks(16)) {
                    pack(item);
                }
            }
        }
        S1Batches::W8(vec) => {
            let pack = |((b, batch), rep_chunk): (
                (usize, &mut S1StateW8),
                &[RgcxReplica<S1Replica>],
            )| {
                let lo = b * 8;
                if !dirty[lo..lo + 8].iter().any(|&flag| flag) {
                    return;
                }
                let src: [&[u16]; 8] = std::array::from_fn(|l| rep_chunk[l].state().0.as_slice());
                batch.pack_from(&src);
            };
            if parallel && vec.len() > 1 {
                vec.par_iter_mut()
                    .enumerate()
                    .zip(replicas.par_chunks(8))
                    .for_each(pack);
            } else {
                for item in vec.iter_mut().enumerate().zip(replicas.chunks(8)) {
                    pack(item);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn step_s1_batches(
    batches: &mut S1Batches,
    s1_graph: &S1ColorGraph,
    graph: &Graph,
    coloring: Option<&VertexColoring>,
    step_len: usize,
    alpha_rad: f64,
    parallel: bool,
) {
    match batches {
        S1Batches::W16(vec) => {
            let step = |batch: &mut S1StateW16| match coloring {
                Some(c) => batch.step_sweeps_with_graph(s1_graph, graph, c, step_len, alpha_rad),
                None => batch.step_sweeps(s1_graph, step_len, alpha_rad),
            };
            if parallel && vec.len() > 1 {
                vec.par_iter_mut().for_each(step);
            } else {
                for batch in vec.iter_mut() {
                    step(batch);
                }
            }
        }
        S1Batches::W8(vec) => {
            let step = |batch: &mut S1StateW8| match coloring {
                Some(c) => batch.step_sweeps_with_graph(s1_graph, graph, c, step_len, alpha_rad),
                None => batch.step_sweeps(s1_graph, step_len, alpha_rad),
            };
            if parallel && vec.len() > 1 {
                vec.par_iter_mut().for_each(step);
            } else {
                for batch in vec.iter_mut() {
                    step(batch);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_s1_trial(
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
        #[cfg_attr(not(feature = "torus-cert"), allow(unused_mut))]
        let mut kw_injected = false;
        if cfg.warm_start_mwpm {
            #[cfg(feature = "torus-cert")]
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

        let mut progress = TrialProgress::new(
            prepared,
            num_words,
            trial_idx,
            seed,
            target_cut,
            stop_on_target,
            t_run,
        );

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
            step_s1_batches(&mut batches, s1_graph, graph, coloring, step_len, alpha_rad, parallel);
            progress.timing.dynamics_s += t0.elapsed().as_secs_f64();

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
            progress.timing.align_s += t1.elapsed().as_secs_f64();

            let post_dyn_best = progress.observe_phase(sweep, &replicas, HitSource::Dynamics);
            progress.record_checkpoint(sweep, post_dyn_best, post_dyn_best, &RgcxPassStats::default());

            if progress.should_stop() {
                break;
            }
        }

        let cuts: Vec<i64> = replicas.iter().map(|rep| rep.cut()).collect();
        return progress.finalize(prepared, sweep, &cuts);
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

    #[cfg_attr(not(feature = "torus-cert"), allow(unused_mut))]
    let mut kw_injected = false;
    if cfg.warm_start_mwpm {
        #[cfg(feature = "torus-cert")]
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
                pack_s1_batches(&mut batches, &replicas, &warm_dirty, parallel);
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
    let mut progress = TrialProgress::new(
        prepared,
        num_words,
        trial_idx,
        seed,
        target_cut,
        stop_on_target,
        t_run,
    );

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
        step_s1_batches(&mut batches, s1_graph, graph, coloring, step_len, alpha_rad, parallel);
        progress.timing.dynamics_s += t0.elapsed().as_secs_f64();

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
        progress.timing.align_s += t1.elapsed().as_secs_f64();

        let post_dyn_best = progress.observe_phase(sweep, &replicas, HitSource::Dynamics);

        let mut cur_pass = RgcxPassStats::default();
        let mut effects: Vec<ReplicaEffect> = Vec::new();
        if !(cfg.no_rgcx || r < 2 || progress.should_stop()) {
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
            progress.rgcx_calls += 1;
            progress.pass_stats.accumulate(cur_pass);
            progress.timing.rgcx_s += t2.elapsed().as_secs_f64();
        }

        let post_rgcx_best = progress.observe_phase(sweep, &replicas, HitSource::Rgcx);
        progress.record_checkpoint(sweep, post_dyn_best, post_rgcx_best, &cur_pass);

        if progress.should_stop() {
            break;
        }

        if sweep < total_sweeps && !cfg.no_rgcx && cur_pass.exchanged_clusters > 0 {
            let t3 = Instant::now();
            let dirty_flags: Vec<bool> = effects.iter().map(|e| e.needs_repack()).collect();
            pack_s1_batches(&mut batches, &replicas, &dirty_flags, parallel);
            progress.timing.align_s += t3.elapsed().as_secs_f64();
        }
    }

    let cuts: Vec<i64> = replicas.iter().map(|rep| rep.cut()).collect();
    progress.finalize(prepared, sweep, &cuts)
}

enum S3F64Batches {
    W4(Vec<S3StateF64W4>),
    W2(Vec<S3StateF64>),
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_s3_f32_w8_trial(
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
        let best_edge_cut =
            prepared.edge_cut_for_internal_bits(best_cut_overall, &best_bits_overall);
        timing.total_s = t_run.elapsed().as_secs_f64();
        let best_bits_orig = prepared.into_unpermuted_old_bits(best_bits_overall);
        let cuts: Vec<i64> = replicas.iter().map(|rep| rep.cut()).collect();
        let fingerprint = compute_state_fingerprint(best_cut_overall, &cuts, &best_bits_orig);

        return TrialResult {
            trial_idx,
            seed,
            best_cut: best_cut_overall,
            best_edge_cut,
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
    let best_edge_cut = prepared.edge_cut_for_internal_bits(best_cut_overall, &best_bits_overall);
    timing.total_s = t_run.elapsed().as_secs_f64();
    let best_bits_orig = prepared.into_unpermuted_old_bits(best_bits_overall);
    let cuts: Vec<i64> = replicas.iter().map(|rep| rep.cut()).collect();
    let fingerprint = compute_state_fingerprint(best_cut_overall, &cuts, &best_bits_orig);

    TrialResult {
        trial_idx,
        seed,
        best_cut: best_cut_overall,
        best_edge_cut,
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
pub(super) fn run_s3_f64_trial(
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
        let best_edge_cut =
            prepared.edge_cut_for_internal_bits(best_cut_overall, &best_bits_overall);
        timing.total_s = t_run.elapsed().as_secs_f64();
        let best_bits_orig = prepared.into_unpermuted_old_bits(best_bits_overall);
        let cuts: Vec<i64> = replicas.iter().map(|rep| rep.cut()).collect();
        let fingerprint = compute_state_fingerprint(best_cut_overall, &cuts, &best_bits_orig);

        return TrialResult {
            trial_idx,
            seed,
            best_cut: best_cut_overall,
            best_edge_cut,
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
    let best_edge_cut = prepared.edge_cut_for_internal_bits(best_cut_overall, &best_bits_overall);
    timing.total_s = t_run.elapsed().as_secs_f64();
    let best_bits_orig = prepared.into_unpermuted_old_bits(best_bits_overall);
    let cuts: Vec<i64> = replicas.iter().map(|rep| rep.cut()).collect();
    let fingerprint = compute_state_fingerprint(best_cut_overall, &cuts, &best_bits_orig);

    TrialResult {
        trial_idx,
        seed,
        best_cut: best_cut_overall,
        best_edge_cut,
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
pub(super) fn run_msc_trial_no_rgcx(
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
    #[cfg_attr(not(feature = "torus-cert"), allow(unused_variables))]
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
        #[cfg(feature = "torus-cert")]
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
    let mut progress = TrialProgress::new(
        prepared,
        num_words,
        trial_idx,
        seed,
        target_cut,
        stop_on_target,
        t_run,
    );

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
        progress.timing.dynamics_s += t0.elapsed().as_secs_f64();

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
        if post_dyn_best > progress.best_cut {
            progress.best_cut = post_dyn_best;
            batches[post_dyn_idx / 64].unpack_lane_into(
                msc_graph,
                post_dyn_idx % 64,
                &mut progress.best_bits,
                par_sub,
            );
        }
        progress.timing.align_s += t1.elapsed().as_secs_f64();

        progress.maybe_record_hit(sweep, post_dyn_best, HitSource::Dynamics);
        progress.record_checkpoint(sweep, post_dyn_best, post_dyn_best, &RgcxPassStats::default());

        if progress.should_stop() {
            break;
        }
    }

    if cfg.quench && progress.best_cut != i64::MIN {
        let tq = Instant::now();
        let dq = msc_graph.quench_single_bits(graph, &mut progress.best_bits);
        progress.best_cut += dq;
        progress.timing.dynamics_s += tq.elapsed().as_secs_f64();
        if dq > 0 {
            progress.maybe_record_hit(sweep, progress.best_cut, HitSource::Dynamics);
        }
    }

    drop(batches);
    progress.finalize(prepared, sweep, &cuts)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_msc_trial(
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
        #[cfg(feature = "torus-cert")]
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
    let mut progress = TrialProgress::new(
        prepared,
        num_words,
        trial_idx,
        seed,
        target_cut,
        stop_on_target,
        t_run,
    );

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
        progress.timing.dynamics_s += t0.elapsed().as_secs_f64();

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
        progress.timing.align_s += t1.elapsed().as_secs_f64();

        let post_dyn_best = progress.observe_phase(sweep, &replicas, HitSource::Dynamics);

        let mut cur_pass = RgcxPassStats::default();
        let mut effects: Vec<ReplicaEffect> = Vec::new();
        if !progress.should_stop() {
            let eng = engine.get_or_insert_with(|| RgcxEngine::new(graph, r, parallel));
            let t2 = Instant::now();
            let (ps, eff) = eng.run_pass(graph, &mut replicas, parallel, cfg.pair_schedule);
            cur_pass = ps;
            effects = eff;
            progress.rgcx_calls += 1;
            progress.pass_stats.accumulate(cur_pass);
            progress.timing.rgcx_s += t2.elapsed().as_secs_f64();
        }

        let post_rgcx_best = progress.observe_phase(sweep, &replicas, HitSource::Rgcx);
        progress.record_checkpoint(sweep, post_dyn_best, post_rgcx_best, &cur_pass);

        if progress.should_stop() {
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
            progress.timing.align_s += t3.elapsed().as_secs_f64();
        }
    }

    if cfg.quench && progress.best_cut != i64::MIN {
        let tq = Instant::now();
        let dq = msc_graph.quench_single_bits(graph, &mut progress.best_bits);
        progress.best_cut += dq;
        progress.timing.dynamics_s += tq.elapsed().as_secs_f64();
        if dq > 0 {
            progress.maybe_record_hit(sweep, progress.best_cut, HitSource::Dynamics);
        }
    }

    let cuts: Vec<i64> = replicas.iter().map(|rep| rep.cut()).collect();
    progress.finalize(prepared, sweep, &cuts)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_general_metropolis_trial(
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
    #[cfg_attr(not(feature = "torus-cert"), allow(unused_variables))]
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
        #[cfg(feature = "torus-cert")]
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
    let mut progress = TrialProgress::new(
        prepared,
        num_words,
        trial_idx,
        seed,
        target_cut,
        stop_on_target,
        t_run,
    );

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
        progress.timing.dynamics_s += t0.elapsed().as_secs_f64();

        let post_dyn_best = progress.observe_phase(sweep, &replicas, HitSource::Dynamics);

        let mut cur_pass = RgcxPassStats::default();
        if !(cfg.no_rgcx || r < 2 || progress.should_stop()) {
            let eng = engine.get_or_insert_with(|| RgcxEngine::new(graph, r, parallel));
            let t2 = Instant::now();
            let (ps, effects) = eng.run_pass(graph, &mut replicas, parallel, cfg.pair_schedule);
            cur_pass = ps;
            progress.rgcx_calls += 1;
            progress.pass_stats.accumulate(cur_pass);
            progress.timing.rgcx_s += t2.elapsed().as_secs_f64();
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

        let post_rgcx_best = progress.observe_phase(sweep, &replicas, HitSource::Rgcx);
        progress.record_checkpoint(sweep, post_dyn_best, post_rgcx_best, &cur_pass);

        if progress.should_stop() {
            break;
        }
    }

    if cfg.quench && progress.best_cut != i64::MIN {
        let tq = Instant::now();
        let mut h_eff = if let Some(v) = persistent_h_effs.pop() {
            v
        } else {
            h_eff_pool.into_inner().pop().unwrap_or_else(|| vec![0i64; n])
        };
        metro_graph.init_local_fields_with_graph(graph, &progress.best_bits, &mut h_eff);
        let dq = metro_graph.quench_with_fields_and_graph(
            graph,
            coloring,
            &mut progress.best_bits,
            &mut h_eff,
        );
        progress.best_cut += dq;
        progress.timing.dynamics_s += tq.elapsed().as_secs_f64();
        debug_assert_eq!(progress.best_cut, graph.calculate_cut_bits(&progress.best_bits));
        if dq > 0 {
            progress.maybe_record_hit(sweep, progress.best_cut, HitSource::Dynamics);
        }
    }

    let cuts: Vec<i64> = replicas.iter().map(|rep| rep.cut()).collect();
    progress.finalize(prepared, sweep, &cuts)
}

#![cfg(feature = "torus-cert")]
use phaseloom::graph::{generate_torus_edges, Graph, TorusDim, VertexColoring};
use phaseloom::msc::{FastXoshiro256Pp, MscAcceptParams, MscBatchState, MscBipartiteGraph};
use phaseloom::profile::{GraphProfile, KernelKind, S3Dynamics, SolveConfig};
use phaseloom::rgcx::{best_cut_and_idx, PairSchedule, RgcxReplica};
use phaseloom::solver::{run_single_trial, PreparedSolver};
use phaseloom::torus_cert::{certify_torus_graph, project_mwpm_seam_spins, warm_start_seam_coords};
use sha2::{Digest, Sha256};

fn base_msc_cfg(replicas: usize) -> SolveConfig {
    SolveConfig {
        kernel: KernelKind::MetropolisMsc,
        s3_dynamics: S3Dynamics::Auto,
        replicas,
        sweeps: 60,
        warmup_sweeps: 20,
        interval: 20,
        alpha_deg: 1.5,
        temperature: 2.0,
        temp_final: None,
        quench: false,
        no_rgcx: true,
        s3_random_cuts: 4,
        pair_schedule: PairSchedule::Butterfly2,
        certify_torus: false,
        certify_attempts: 1,
        warm_start_mwpm: false,
        warm_start_jitter_deg: 5.0,
        warm_start_random_frac: 0.5,
        kw_windows: 0,
        enable_rcm_reorder: false,
    }
}

fn make_interleaved_disconnected_bipartite(
    l1: usize,
    l2: usize,
    seed1: u64,
    seed2: u64,
    csr: bool,
) -> Graph {
    let (n1, edges1) = generate_torus_edges(TorusDim::D2, l1, seed1).unwrap();
    let (n2, edges2) = generate_torus_edges(TorusDim::D2, l2, seed2).unwrap();
    assert_eq!(n1, n2);
    let mut edges = Vec::with_capacity(edges1.len() + edges2.len());
    for (u, v, w) in edges1 {
        edges.push((u * 2, v * 2, w));
    }
    for (u, v, w) in edges2 {
        edges.push((u * 2 + 1, v * 2 + 1, w));
    }
    if csr {
        Graph::from_edges_csr(n1 + n2, edges).unwrap()
    } else {
        Graph::from_edges(n1 + n2, edges).unwrap()
    }
}

fn random_bits(num_words: usize, last_mask: u64, seed: u64) -> Vec<u64> {
    let mut rng = FastXoshiro256Pp::seed_from_u64(seed);
    let mut bits = vec![0u64; num_words];
    for w in &mut bits {
        *w = rng.next_u64();
    }
    if let Some(last) = bits.last_mut() {
        *last &= last_mask;
    }
    bits
}

struct UnpackedRefResult {
    best_cut: i64,
    best_bits: Vec<u64>,
    state_fingerprint: String,
    sweeps_executed: usize,
    checkpoints: Vec<(usize, i64, i64)>,
}

fn compute_fingerprint(best_cut: i64, cuts: &[i64], best_bits: &[u64]) -> String {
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

fn run_unpacked_msc_reference(
    prepared: &PreparedSolver,
    cfg: &SolveConfig,
    seed: u64,
) -> UnpackedRefResult {
    let graph = prepared.graph();
    let msc_graph = prepared.msc_graph().expect("msc graph required");
    let r = cfg.replicas;
    let num_words = graph.num_words();
    let last_mask = graph.last_word_mask();
    let num_batches = r.div_ceil(64);
    let params = MscAcceptParams::new(cfg.temperature);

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
            RgcxReplica::new(bits, i64::MIN, ())
        })
        .collect();

    if cfg.warm_start_mwpm {
        if let Some(repair) = prepared.torus_repair() {
            let rand_frac = cfg.warm_start_random_frac.clamp(0.0, 1.0);
            let n_warm = (((1.0 - rand_frac) * (r as f64)).round() as usize).min(r);
            for (idx, rep) in replicas[..n_warm].iter_mut().enumerate() {
                let (sx, sy) = warm_start_seam_coords(
                    repair.width(),
                    repair.height(),
                    repair.winding(),
                    idx,
                    n_warm,
                );
                let raw_bits = project_mwpm_seam_spins(repair, sx, sy);
                rep.set_bits_and_cut(prepared.permute_old_bits_to_internal(&raw_bits), i64::MIN);
            }
        }
    }

    if let Some(kw_bits) = prepared.kw_seed_bits() {
        let mut bits = kw_bits.to_vec();
        if let Some(last) = bits.last_mut() {
            *last &= last_mask;
        }
        replicas[0].set_bits_and_cut(bits, i64::MIN);
    }

    let mut batches: Vec<MscBatchState> = (0..num_batches)
        .map(|b| {
            let mut st = MscBatchState::new(
                msc_graph,
                seed.wrapping_add(((b as u64) + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            );
            let lo = b * 64;
            let hi = (lo + 64).min(r);
            st.pack_from_replicas_par(msc_graph, num_words, &replicas[lo..hi], false);
            st
        })
        .collect();

    let (mut best_cut_overall, mut best_bits_overall) =
        if let Some(kw_bits) = prepared.kw_seed_bits() {
            let mut bits = kw_bits.to_vec();
            if let Some(last) = bits.last_mut() {
                *last &= last_mask;
            }
            (graph.calculate_cut_bits(&bits), bits)
        } else {
            (i64::MIN, vec![0u64; num_words])
        };

    let mut checkpoints = Vec::new();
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

        for batch in &mut batches {
            if sa_cooling {
                batch.run_sweeps_schedule(
                    msc_graph,
                    t_init,
                    t_final,
                    sweep_start,
                    total_sweeps,
                    step_len,
                    false,
                );
            } else {
                batch.run_sweeps(msc_graph, &params, step_len, false);
            }
            if do_quench {
                batch.quench(msc_graph, false);
            }
        }

        for (batch, rep_chunk) in batches.iter().zip(replicas.chunks_mut(64)) {
            let cuts = batch.evaluate_cuts(msc_graph, false);
            batch.unpack_to_replicas_par(msc_graph, num_words, rep_chunk, false);
            for (offset, rep) in rep_chunk.iter_mut().enumerate() {
                let c = cuts[offset];
                rep.update_cut_with(|bits| {
                    assert_eq!(graph.calculate_cut_bits(bits), c);
                    c
                });
            }
        }

        let (post_dyn_best, post_dyn_idx) = best_cut_and_idx(&replicas);
        if post_dyn_best > best_cut_overall {
            best_cut_overall = post_dyn_best;
            best_bits_overall.clear();
            best_bits_overall.extend_from_slice(replicas[post_dyn_idx].bits());
        }
        checkpoints.push((sweep, post_dyn_best, post_dyn_best));
    }

    if cfg.quench && best_cut_overall != i64::MIN {
        let dq = msc_graph.quench_single_bits(graph, &mut best_bits_overall);
        best_cut_overall += dq;
    }

    if best_cut_overall == i64::MIN {
        best_cut_overall = graph.calculate_cut_bits(&best_bits_overall);
    }
    let best_bits_orig = prepared.into_unpermuted_old_bits(best_bits_overall);
    let cuts: Vec<i64> = replicas.iter().map(|rep| rep.cut()).collect();
    let fingerprint = compute_fingerprint(best_cut_overall, &cuts, &best_bits_orig);

    UnpackedRefResult {
        best_cut: best_cut_overall,
        best_bits: best_bits_orig,
        state_fingerprint: fingerprint,
        sweeps_executed: sweep,
        checkpoints,
    }
}

fn assert_matches_unpacked_ref(
    prepared: &PreparedSolver,
    cfg: &SolveConfig,
    seed: u64,
    parallel: bool,
) {
    let expected = run_unpacked_msc_reference(prepared, cfg, seed);
    let actual = run_single_trial(prepared, cfg, 0, seed, None, false, parallel).unwrap();

    assert_eq!(actual.best_cut, expected.best_cut);
    assert_eq!(actual.best_bits, expected.best_bits);
    assert_eq!(actual.state_fingerprint, expected.state_fingerprint);
    assert_eq!(actual.sweeps_executed, expected.sweeps_executed);
    assert_eq!(actual.rgcx_calls, 0);
    assert_eq!(actual.checkpoints.len(), expected.checkpoints.len());
    for (a, &(sw, pd, pr)) in actual.checkpoints.iter().zip(expected.checkpoints.iter()) {
        assert_eq!(a.sweep, sw);
        assert_eq!(a.best_cut_post_dynamics, pd);
        assert_eq!(a.best_cut_post_rgcx, pr);
        assert_eq!(a.mean_clusters_per_pair, 0.0);
    }
}

#[test]
fn issue46_working_set_estimator_omits_replica_bits_under_no_rgcx() {
    let (n, edges) = generate_torus_edges(TorusDim::D2, 16, 41).unwrap();
    let g = Graph::from_edges(n, edges).unwrap();
    let vc = VertexColoring::compute(&g);
    let prof = GraphProfile::analyze(&g, &vc);
    let (_, repair) = certify_torus_graph(&g, 1, 41, true).unwrap().unwrap();
    let prep = PreparedSolver::build_with_rcm(
        g.clone(),
        vc.clone(),
        prof.clone(),
        KernelKind::MetropolisMsc,
        Some(repair.clone()),
        false,
    )
    .unwrap();
    assert!(prep.msc_graph().is_some());
    assert!(prep.coloring().is_none());
    assert!(prep.new_to_old().is_none());

    let mut cfg_rgcx = base_msc_cfg(64);
    cfg_rgcx.no_rgcx = false;
    let cfg_no_rgcx = base_msc_cfg(64);
    let words_bytes = g.num_words() * 8;

    let ws_rgcx = prep.estimate_trial_working_set_bytes(&cfg_rgcx, 4);
    let ws_no_rgcx = prep.estimate_trial_working_set_bytes(&cfg_no_rgcx, 4);
    assert!(ws_no_rgcx < ws_rgcx);
    assert!(ws_rgcx - ws_no_rgcx >= 64 * words_bytes);
    assert_eq!(
        prep.estimate_trial_working_set_bytes(&cfg_no_rgcx, 1),
        prep.estimate_trial_working_set_bytes(&cfg_no_rgcx, 8)
    );

    let mut cfg_warm = base_msc_cfg(128);
    cfg_warm.warm_start_mwpm = true;
    cfg_warm.warm_start_random_frac = 0.25;
    let ws_warm_1 = prep.estimate_trial_working_set_bytes(&cfg_warm, 1);
    let ws_warm_4 = prep.estimate_trial_working_set_bytes(&cfg_warm, 4);
    let ws_cold_128 = prep.estimate_trial_working_set_bytes(&base_msc_cfg(128), 4);
    assert_eq!(ws_warm_1 - ws_cold_128, words_bytes);
    assert_eq!(ws_warm_4 - ws_cold_128, 2 * words_bytes);

    let prep_rcm = PreparedSolver::build_with_rcm(
        g,
        vc,
        prof,
        KernelKind::MetropolisMsc,
        Some(repair),
        true,
    )
    .unwrap();
    assert!(prep_rcm.new_to_old().is_some());
    let ws_rcm_warm_1 = prep_rcm.estimate_trial_working_set_bytes(&cfg_warm, 1);
    let ws_rcm_warm_4 = prep_rcm.estimate_trial_working_set_bytes(&cfg_warm, 4);
    assert_eq!(ws_rcm_warm_1 - ws_cold_128, 2 * words_bytes);
    assert_eq!(ws_rcm_warm_4 - ws_cold_128, 4 * words_bytes);

    let mut cfg_r1_rgcx = base_msc_cfg(1);
    cfg_r1_rgcx.no_rgcx = false;
    let cfg_r1_no_rgcx = base_msc_cfg(1);
    assert_eq!(
        prep.estimate_trial_working_set_bytes(&cfg_r1_rgcx, 4),
        prep.estimate_trial_working_set_bytes(&cfg_r1_no_rgcx, 4)
    );
}

#[test]
fn issue46_no_rgcx_matches_unpacked_reference_r128_warm_kw_and_zero_sweeps() {
    let (n, edges) = generate_torus_edges(TorusDim::D2, 12, 7).unwrap();
    let g = Graph::from_edges(n, edges).unwrap();
    let vc = VertexColoring::compute(&g);
    let prof = GraphProfile::analyze(&g, &vc);
    let (_, repair) = certify_torus_graph(&g, 1, 7, true).unwrap().unwrap();
    let kw_seed = random_bits(g.num_words(), g.last_word_mask(), 0xABCD_1234);

    let prep_no_kw = PreparedSolver::build_with_rcm(
        g.clone(),
        vc.clone(),
        prof.clone(),
        KernelKind::MetropolisMsc,
        Some(repair.clone()),
        false,
    )
    .unwrap();
    let prep_kw = PreparedSolver::build_with_rcm(
        g.clone(),
        vc,
        prof,
        KernelKind::MetropolisMsc,
        Some(repair),
        false,
    )
    .unwrap()
    .with_kw_seed(Some(kw_seed));

    for prep in [&prep_no_kw, &prep_kw] {
        for &(r, no_rgcx, sweeps, quench, warm) in &[
            (128usize, true, 60usize, false, true),
            (128usize, true, 60usize, true, true),
        ] {
            let mut cfg = base_msc_cfg(r);
            cfg.no_rgcx = no_rgcx;
            cfg.sweeps = sweeps;
            cfg.warmup_sweeps = 20;
            cfg.interval = 20;
            cfg.temp_final = if sweeps > 0 && quench {
                Some(0.4)
            } else {
                None
            };
            cfg.quench = quench;
            cfg.warm_start_mwpm = warm;
            cfg.warm_start_random_frac = 0.25;

            assert_matches_unpacked_ref(prep, &cfg, 9001, false);
            assert_matches_unpacked_ref(prep, &cfg, 9001, true);
        }
        for &(r, no_rgcx, sweeps, quench, warm) in &[
            (128usize, true, 0usize, false, true),
            (128usize, true, 0usize, true, true),
            (1usize, false, 60usize, true, false),
            (1usize, true, 0usize, true, false),
        ] {
            let mut cfg = base_msc_cfg(r);
            cfg.no_rgcx = no_rgcx;
            cfg.sweeps = sweeps;
            cfg.warmup_sweeps = 20;
            cfg.interval = 20;
            cfg.temp_final = None;
            cfg.quench = quench;
            cfg.warm_start_mwpm = warm;
            cfg.warm_start_random_frac = 0.25;
            assert!(run_single_trial(prep, &cfg, 0, 9001, None, false, false).is_err());
        }
    }
}

#[test]
fn issue46_large_rcm_non_mult64_chunks_and_unpacked_reference_parity() {
    let (n_lg, edges_lg) = generate_torus_edges(TorusDim::D2, 94, 53).unwrap();
    assert_eq!(n_lg, 8836);
    assert_ne!(n_lg % 64, 0);
    let g_lg = Graph::from_edges(n_lg, edges_lg).unwrap();
    let vc_lg = VertexColoring::compute(&g_lg);
    let prof_lg = GraphProfile::analyze(&g_lg, &vc_lg);
    let kw_seed = random_bits(g_lg.num_words(), g_lg.last_word_mask(), 0x55AA_1234);

    let mg_bfs = MscBipartiteGraph::try_from_graph(&g_lg).unwrap();
    let mg_vc = MscBipartiteGraph::try_from_graph_with_coloring(&g_lg, &vc_lg).unwrap();
    assert!(mg_bfs.pack_chunk_count() > 0);
    assert_eq!(mg_bfs.pack_chunk_count(), mg_vc.pack_chunk_count());

    let prep_rcm = PreparedSolver::build_with_rcm(
        g_lg.clone(),
        vc_lg,
        prof_lg,
        KernelKind::MetropolisMsc,
        None,
        true,
    )
    .unwrap()
    .with_kw_seed(Some(kw_seed));
    assert!(prep_rcm.new_to_old().is_some());
    assert!(prep_rcm.msc_graph().unwrap().pack_chunk_count() > 0);

    let mut cfg = base_msc_cfg(64);
    cfg.sweeps = 60;
    cfg.warmup_sweeps = 20;
    cfg.interval = 20;
    cfg.temp_final = Some(0.5);
    cfg.quench = true;

    let expected = run_unpacked_msc_reference(&prep_rcm, &cfg, 12345);
    let mut prev_fp: Option<String> = None;
    for nt in [1usize, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(nt)
            .build()
            .unwrap();
        let res = pool
            .install(|| run_single_trial(&prep_rcm, &cfg, 0, 12345, None, false, nt > 1))
            .unwrap();
        assert_eq!(res.best_cut, expected.best_cut);
        assert_eq!(res.best_bits, expected.best_bits);
        assert_eq!(res.state_fingerprint, expected.state_fingerprint);
        assert_eq!(g_lg.calculate_cut_bits(&res.best_bits), res.best_cut);
        if let Some(ref p) = prev_fp {
            assert_eq!(p, &res.state_fingerprint);
        }
        prev_fp = Some(res.state_fingerprint);
    }
}

#[test]
fn issue46_interleaved_disconnected_bipartite_unit_and_csr_match_unpacked_ref() {
    for &csr in &[false, true] {
        let g_disc = make_interleaved_disconnected_bipartite(8, 8, 17, 31, csr);
        let vc_disc = VertexColoring::compute(&g_disc);
        let prof_disc = GraphProfile::analyze(&g_disc, &vc_disc);
        let mg_bfs = MscBipartiteGraph::try_from_graph(&g_disc).unwrap();
        let mg_vc = MscBipartiteGraph::try_from_graph_with_coloring(&g_disc, &vc_disc).unwrap();
        assert_eq!(mg_bfs.num_nodes(), mg_vc.num_nodes());
        assert_eq!(mg_bfs.pack_chunk_count(), mg_vc.pack_chunk_count());
        assert_eq!(mg_bfs.heap_bytes(), mg_vc.heap_bytes());

        let prep_disc = PreparedSolver::build_with_rcm(
            g_disc.clone(),
            vc_disc,
            prof_disc,
            KernelKind::MetropolisMsc,
            None,
            false,
        )
        .unwrap();
        assert!(prep_disc.msc_graph().is_some());

        let mut cfg = base_msc_cfg(64);
        cfg.sweeps = 60;
        cfg.warmup_sweeps = 20;
        cfg.interval = 20;
        cfg.temp_final = Some(0.5);
        cfg.quench = true;
        assert_matches_unpacked_ref(&prep_disc, &cfg, 4242, false);
        assert_matches_unpacked_ref(&prep_disc, &cfg, 4242, true);
    }
}

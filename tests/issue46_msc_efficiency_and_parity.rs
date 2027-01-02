use phaseloom::graph::{generate_torus_edges, Graph, TorusDim, VertexColoring};
use phaseloom::msc::{FastXoshiro256Pp, MscBatchState, MscBipartiteGraph};
use phaseloom::profile::{GraphProfile, KernelKind, SolveConfig};
use phaseloom::rgcx::{PairSchedule, RgcxReplica};
use phaseloom::solver::{run_single_trial, PreparedSolver};
use phaseloom::torus_cert::certify_torus_graph;

fn base_msc_cfg(replicas: usize) -> SolveConfig {
    SolveConfig {
        kernel: KernelKind::MetropolisMsc,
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

fn make_disconnected_bipartite(l1: usize, l2: usize, seed1: u64, seed2: u64, csr: bool) -> Graph {
    let (n1, edges1) = generate_torus_edges(TorusDim::D2, l1, seed1).unwrap();
    let (n2, edges2) = generate_torus_edges(TorusDim::D2, l2, seed2).unwrap();
    let mut edges = edges1;
    for (u, v, w) in edges2 {
        edges.push((u + n1 as u32, v + n1 as u32, w));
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

#[test]
fn issue46_working_set_estimator_omits_replica_bits_under_no_rgcx() {
    let (n, edges) = generate_torus_edges(TorusDim::D2, 16, 41).unwrap();
    let g = Graph::from_edges(n, edges).unwrap();
    let vc = VertexColoring::compute(&g);
    let prof = GraphProfile::analyze(&g, &vc);
    let prep =
        PreparedSolver::build_with_rcm(g.clone(), vc, prof, KernelKind::MetropolisMsc, None, false)
            .unwrap();
    assert!(prep.msc_graph.is_some());

    let mut cfg_rgcx = base_msc_cfg(64);
    cfg_rgcx.no_rgcx = false;
    let cfg_no_rgcx = base_msc_cfg(64);

    let ws_rgcx = prep.estimate_trial_working_set_bytes(&cfg_rgcx, 4);
    let ws_no_rgcx = prep.estimate_trial_working_set_bytes(&cfg_no_rgcx, 4);
    let saved_bits_bytes = 64usize * g.num_words() * 8;
    assert!(ws_no_rgcx < ws_rgcx);
    assert!(ws_rgcx - ws_no_rgcx >= saved_bits_bytes);

    let mut cfg_r1_rgcx = base_msc_cfg(1);
    cfg_r1_rgcx.no_rgcx = false;
    let cfg_r1_no_rgcx = base_msc_cfg(1);
    assert_eq!(
        prep.estimate_trial_working_set_bytes(&cfg_r1_rgcx, 4),
        prep.estimate_trial_working_set_bytes(&cfg_r1_no_rgcx, 4)
    );
}

#[test]
fn issue46_no_rgcx_and_r1_msc_are_deterministic_seq_vs_par_with_warm_and_kw_seed() {
    let (n, edges) = generate_torus_edges(TorusDim::D2, 12, 7).unwrap();
    let g = Graph::from_edges(n, edges).unwrap();
    let vc = VertexColoring::compute(&g);
    let prof = GraphProfile::analyze(&g, &vc);
    let (_, repair) = certify_torus_graph(&g, 1, 7, true).unwrap().unwrap();
    let kw_seed = random_bits(g.num_words(), g.last_word_mask(), 0xABCD_1234);

    let prep = PreparedSolver::build_with_rcm(
        g.clone(),
        vc,
        prof,
        KernelKind::MetropolisMsc,
        Some(repair),
        false,
    )
    .unwrap()
    .with_kw_seed(Some(kw_seed));
    assert!(prep.msc_graph.is_some());

    for &(r, no_rgcx, sa, quench, warm) in &[
        (64usize, true, false, false, false),
        (64usize, true, true, true, false),
        (64usize, true, false, false, true),
        (80usize, true, true, true, true),
        (1usize, false, false, true, false),
        (1usize, true, true, true, true),
    ] {
        let mut cfg = base_msc_cfg(r);
        cfg.no_rgcx = no_rgcx;
        cfg.temp_final = if sa { Some(0.4) } else { None };
        cfg.quench = quench;
        cfg.warm_start_mwpm = warm;

        let res_seq = run_single_trial(&prep, &cfg, 0, 9001, None, false, false);
        let res_par = run_single_trial(&prep, &cfg, 0, 9001, None, false, true);

        assert_eq!(res_seq.best_cut, res_par.best_cut);
        assert_eq!(res_seq.best_bits, res_par.best_bits);
        assert_eq!(res_seq.state_fingerprint, res_par.state_fingerprint);
        assert_eq!(g.calculate_cut_bits(&res_seq.best_bits), res_seq.best_cut);
        assert_eq!(res_seq.rgcx_calls, 0);
        assert_eq!(res_par.rgcx_calls, 0);
        assert_eq!(res_seq.checkpoints.len(), res_par.checkpoints.len());
        for (a, b) in res_seq.checkpoints.iter().zip(res_par.checkpoints.iter()) {
            assert_eq!(a.sweep, b.sweep);
            assert_eq!(a.best_cut_post_dynamics, b.best_cut_post_dynamics);
            assert_eq!(a.best_cut_post_rgcx, b.best_cut_post_rgcx);
        }
    }
}

#[test]
fn issue46_large_parallel_pack_chunks_and_disconnected_csr_match_bfs_build() {
    let (n_lg, edges_lg) = generate_torus_edges(TorusDim::D2, 96, 53).unwrap();
    let g_lg = Graph::from_edges(n_lg, edges_lg).unwrap();
    let vc_lg = VertexColoring::compute(&g_lg);
    let mg_bfs = MscBipartiteGraph::try_from_graph(&g_lg).unwrap();
    let mg_vc = MscBipartiteGraph::try_from_graph_with_coloring(&g_lg, &vc_lg).unwrap();
    assert!(mg_bfs.pack_chunk_count() > 0);
    assert_eq!(mg_bfs.pack_chunk_count(), mg_vc.pack_chunk_count());

    let num_words = g_lg.num_words();
    let last_mask = g_lg.last_word_mask();
    let replicas: Vec<RgcxReplica<()>> = (0..64usize)
        .map(|i| RgcxReplica::new(random_bits(num_words, last_mask, 500 + i as u64), i64::MIN, ()))
        .collect();

    let mut st_a = MscBatchState::new(&mg_bfs, 31337);
    let mut st_b = MscBatchState::new(&mg_vc, 31337);
    st_a.pack_from_replicas_par(&mg_bfs, num_words, &replicas, false);
    st_b.pack_from_replicas_par(&mg_vc, num_words, &replicas, true);
    assert_eq!(st_a.evaluate_cuts(&mg_bfs, false), st_b.evaluate_cuts(&mg_vc, true));

    let mut unpacked_a = vec![0u64; num_words];
    let mut unpacked_b = vec![0u64; num_words];
    for lane in [0usize, 15, 63] {
        st_a.unpack_lane_into(&mg_bfs, lane, &mut unpacked_a, false);
        st_b.unpack_lane_into(&mg_vc, lane, &mut unpacked_b, true);
        assert_eq!(unpacked_a, replicas[lane].bits);
        assert_eq!(unpacked_b, replicas[lane].bits);
    }

    for &csr in &[false, true] {
        let g_disc = make_disconnected_bipartite(8, 6, 17, 31, csr);
        let vc_disc = VertexColoring::compute(&g_disc);
        let prof_disc = GraphProfile::analyze(&g_disc, &vc_disc);
        let prep_disc = PreparedSolver::build_with_rcm(
            g_disc.clone(),
            vc_disc,
            prof_disc,
            KernelKind::MetropolisMsc,
            None,
            false,
        )
        .unwrap();
        assert!(prep_disc.msc_graph.is_some());

        let mut cfg = base_msc_cfg(64);
        cfg.temp_final = Some(0.5);
        cfg.quench = true;
        let r_seq = run_single_trial(&prep_disc, &cfg, 0, 4242, None, false, false);
        let r_par = run_single_trial(&prep_disc, &cfg, 0, 4242, None, false, true);
        assert_eq!(r_seq.best_cut, r_par.best_cut);
        assert_eq!(r_seq.best_bits, r_par.best_bits);
        assert_eq!(r_seq.state_fingerprint, r_par.state_fingerprint);
        assert_eq!(g_disc.calculate_cut_bits(&r_seq.best_bits), r_seq.best_cut);
    }
}

#[test]
fn issue46_no_rgcx_matches_unpacked_reference_fingerprint_with_rcm_reorder() {
    let (n, edges) = generate_torus_edges(TorusDim::D2, 16, 19).unwrap();
    let g = Graph::from_edges(n, edges).unwrap();
    let vc = VertexColoring::compute(&g);
    let prof = GraphProfile::analyze(&g, &vc);
    let (_, repair) = certify_torus_graph(&g, 1, 19, true).unwrap().unwrap();
    let kw_seed = random_bits(g.num_words(), g.last_word_mask(), 7777);

    let prep_rcm = PreparedSolver::build_with_rcm(
        g.clone(),
        vc,
        prof,
        KernelKind::MetropolisMsc,
        Some(repair),
        true,
    )
    .unwrap()
    .with_kw_seed(Some(kw_seed));

    let mut cfg = base_msc_cfg(64);
    cfg.warm_start_mwpm = true;
    cfg.sweeps = 40;
    cfg.warmup_sweeps = 20;
    cfg.interval = 20;

    let res_seq = run_single_trial(&prep_rcm, &cfg, 0, 12345, None, false, false);
    let res_par = run_single_trial(&prep_rcm, &cfg, 0, 12345, None, false, true);
    assert_eq!(res_seq.best_cut, res_par.best_cut);
    assert_eq!(res_seq.best_bits, res_par.best_bits);
    assert_eq!(res_seq.state_fingerprint, res_par.state_fingerprint);
    assert_eq!(g.calculate_cut_bits(&res_seq.best_bits), res_seq.best_cut);
}

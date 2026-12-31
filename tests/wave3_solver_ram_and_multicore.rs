use phaseloom::factorized::{
    solve_factorized, FactorizedIsing, FactorizedKernel, FactorizedSolveConfig,
};
use phaseloom::graph::{
    generate_torus_edges, write_torus_gset, Graph, TorusDim, VertexColoring,
};
use phaseloom::msc::{
    FastXoshiro256Pp, GeneralMetropolisGraph, MscBatchState, MscBipartiteGraph,
};
use phaseloom::profile::{GraphProfile, KernelKind, ParallelMode, SolveConfig};
use phaseloom::rgcx::{PairSchedule, RgcxReplica};
use phaseloom::s1::{S1ColorGraph, S1StateW16, S1StateW8};
use phaseloom::s3::{
    solve_s3_f32_w8, solve_s3_f32_w8_with_color_graph, solve_s3_f32_w8_with_ref_and_target,
    S3ColorGraph, S3FastConfig, S3RetractionMode, S3StateF32W8, S3StateF64, S3StateF64W4,
};
use phaseloom::solver::{
    estimate_trial_working_set_bytes, run_single_trial, run_solve_batch, BatchRunOptions,
    PreparedSolver,
};
use phaseloom::torus_cert::certify_torus_graph;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::Value;
use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn build_sparse_csr_graph(
    n: usize,
    edge_target: usize,
    w_bound: i32,
    h_bound: i32,
    seed: u64,
) -> Graph {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut seen = BTreeSet::new();
    let mut edges = Vec::with_capacity(edge_target);
    for _ in 0..(edge_target * 6) {
        if edges.len() >= edge_target {
            break;
        }
        let a = rng.random_range(0..n) as u32;
        let b = rng.random_range(0..n) as u32;
        if a == b {
            continue;
        }
        let (u, v) = if a < b { (a, b) } else { (b, a) };
        if seen.insert((u, v)) {
            let mut w = rng.random_range(-w_bound..=w_bound);
            if w == 0 {
                w = 1;
            }
            edges.push((u, v, w));
        }
    }
    if h_bound == 0 {
        Graph::from_edges_csr(n, edges).unwrap()
    } else {
        let fields: Vec<i32> = (0..n)
            .map(|i| {
                if i % 4 == 0 {
                    0
                } else {
                    rng.random_range(-h_bound..=h_bound)
                }
            })
            .collect();
        Graph::from_edges_and_fields_csr(n, edges, fields).unwrap()
    }
}

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "phaseloom_wave3_pr3_{}_{}",
        std::process::id(),
        tag
    ));
    if dir.exists() {
        let _ = fs::remove_dir_all(&dir);
    }
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn assert_local_min(g: &Graph, bits: &[u64]) {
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
}

#[test]
fn issue20_general_metropolis_ram_estimate_and_pooled_vs_persistent_h_eff_parity() {
    let (n_even, e_even) = generate_torus_edges(TorusDim::D2, 8, 11).unwrap();
    let g_msc = Graph::from_edges(n_even, e_even).unwrap();
    let vc_msc = VertexColoring::compute(&g_msc);
    let prof_msc = GraphProfile::analyze(&g_msc, &vc_msc);
    let prep_msc = PreparedSolver::build_with_rcm(
        g_msc.clone(),
        vc_msc,
        prof_msc,
        KernelKind::MetropolisMsc,
        None,
        false,
    )
    .unwrap();
    assert!(prep_msc.msc_graph.is_some());
    assert!(prep_msc.general_metro_graph.is_none());

    let (n_odd, e_odd) = generate_torus_edges(TorusDim::D2, 7, 13).unwrap();
    let g_odd_deg4 = Graph::from_edges(n_odd, e_odd).unwrap();
    let vc_odd = VertexColoring::compute(&g_odd_deg4);
    let prof_odd = GraphProfile::analyze(&g_odd_deg4, &vc_odd);
    let prep_odd = PreparedSolver::build_with_rcm(
        g_odd_deg4.clone(),
        vc_odd,
        prof_odd,
        KernelKind::MetropolisMsc,
        None,
        false,
    )
    .unwrap();
    assert!(prep_odd.msc_graph.is_none());
    assert!(prep_odd.general_metro_graph.is_some());

    let g_csr = build_sparse_csr_graph(128, 420, 30, 45, 29);
    let vc_csr = VertexColoring::compute(&g_csr);
    let prof_csr = GraphProfile::analyze(&g_csr, &vc_csr);
    let prep_csr = PreparedSolver::build_with_rcm(
        g_csr.clone(),
        vc_csr,
        prof_csr,
        KernelKind::MetropolisMsc,
        None,
        false,
    )
    .unwrap();
    assert!(prep_csr.msc_graph.is_none());
    assert!(prep_csr.general_metro_graph.is_some());

    let mut cfg = SolveConfig {
        kernel: KernelKind::MetropolisMsc,
        replicas: 64,
        sweeps: 96,
        warmup_sweeps: 32,
        interval: 32,
        alpha_deg: 1.5,
        temperature: 4.0,
        temp_final: Some(0.2),
        quench: true,
        no_rgcx: false,
        s3_random_cuts: 4,
        pair_schedule: PairSchedule::Butterfly2,
        certify_torus: false,
        certify_attempts: 1,
        warm_start_mwpm: false,
        warm_start_jitter_deg: 5.0,
        warm_start_random_frac: 0.5,
        kw_windows: 0,
        enable_rcm_reorder: false,
    };

    let ws_csr_1 = prep_csr.estimate_trial_working_set_bytes(&cfg, 1);
    let ws_csr_8 = prep_csr.estimate_trial_working_set_bytes(&cfg, 8);
    let ws_csr_64 = prep_csr.estimate_trial_working_set_bytes(&cfg, 64);
    assert!(ws_csr_8 > ws_csr_1);
    assert!(ws_csr_64 > ws_csr_8);

    let mut cfg_no_rgcx = cfg.clone();
    cfg_no_rgcx.no_rgcx = true;
    let ws_csr_1_norgcx = prep_csr.estimate_trial_working_set_bytes(&cfg_no_rgcx, 1);
    assert!(ws_csr_1_norgcx < ws_csr_1);
    let ws_csr_8_norgcx = prep_csr.estimate_trial_working_set_bytes(&cfg_no_rgcx, 8);
    assert_eq!(ws_csr_8_norgcx - ws_csr_1_norgcx, 7 * g_csr.num_nodes() * 8);

    let ws_msc_1 = prep_msc.estimate_trial_working_set_bytes(&cfg_no_rgcx, 1);
    let ws_msc_8 = prep_msc.estimate_trial_working_set_bytes(&cfg_no_rgcx, 8);
    assert_eq!(ws_msc_1, ws_msc_8);

    let est_s3_f32 = estimate_trial_working_set_bytes(KernelKind::S3, 1000, 16);
    let est_s3_f64 = estimate_trial_working_set_bytes(KernelKind::S3, 1000, 12);
    assert!(est_s3_f32 < est_s3_f64);

    for (prep, g) in [(&prep_csr, &g_csr), (&prep_odd, &g_odd_deg4)] {
        for &no_rgcx in &[false, true] {
            for &(sa_cooling, quench) in &[(false, false), (true, true)] {
                cfg.replicas = 8;
                cfg.no_rgcx = no_rgcx;
                cfg.temp_final = if sa_cooling { Some(0.2) } else { None };
                cfg.quench = quench;

                let res_seq = run_single_trial(prep, &cfg, 0, 77, None, false, false);

                let pool2 = rayon::ThreadPoolBuilder::new()
                    .num_threads(2)
                    .build()
                    .unwrap();
                let res_pooled =
                    pool2.install(|| run_single_trial(prep, &cfg, 0, 77, None, false, true));

                let pool8 = rayon::ThreadPoolBuilder::new()
                    .num_threads(8)
                    .build()
                    .unwrap();
                let res_persistent =
                    pool8.install(|| run_single_trial(prep, &cfg, 0, 77, None, false, true));

                assert_eq!(res_seq.best_cut, res_pooled.best_cut);
                assert_eq!(res_seq.best_bits, res_pooled.best_bits);
                assert_eq!(res_seq.state_fingerprint, res_pooled.state_fingerprint);
                assert_eq!(res_seq.pass_stats, res_pooled.pass_stats);
                assert_eq!(res_seq.best_cut, res_persistent.best_cut);
                assert_eq!(res_seq.best_bits, res_persistent.best_bits);
                assert_eq!(res_seq.state_fingerprint, res_persistent.state_fingerprint);
                assert_eq!(res_seq.pass_stats, res_persistent.pass_stats);
                assert_eq!(res_seq.best_cut, g.calculate_cut_bits(&res_seq.best_bits));
                if quench {
                    assert_local_min(g, &res_seq.best_bits);
                }
            }
        }
    }

    let ferro_edges: Vec<(u32, u32, i32)> = (0..16u32)
        .map(|i| (i, (i + 1) % 16, -2))
        .collect();
    let g_ferro_zero_field = Graph::from_edges_csr(16, ferro_edges).unwrap();
    let vc_ferro = VertexColoring::compute(&g_ferro_zero_field);
    let prof_ferro = GraphProfile::analyze(&g_ferro_zero_field, &vc_ferro);
    let prep_ferro = PreparedSolver::build_with_rcm(
        g_ferro_zero_field.clone(),
        vc_ferro,
        prof_ferro,
        KernelKind::MetropolisMsc,
        None,
        false,
    )
    .unwrap();
    let cfg_ferro = SolveConfig {
        kernel: KernelKind::MetropolisMsc,
        replicas: 4,
        sweeps: 64,
        warmup_sweeps: 16,
        interval: 16,
        alpha_deg: 1.5,
        temperature: 0.2,
        temp_final: None,
        quench: false,
        no_rgcx: false,
        s3_random_cuts: 4,
        pair_schedule: PairSchedule::All,
        certify_torus: false,
        certify_attempts: 1,
        warm_start_mwpm: false,
        warm_start_jitter_deg: 5.0,
        warm_start_random_frac: 0.5,
        kw_windows: 0,
        enable_rcm_reorder: false,
    };
    let f_seq = run_single_trial(&prep_ferro, &cfg_ferro, 0, 123, None, false, false);
    let pool4 = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let f_pers = pool4.install(|| run_single_trial(&prep_ferro, &cfg_ferro, 0, 123, None, false, true));
    assert_eq!(f_seq.best_cut, f_pers.best_cut);
    assert_eq!(f_seq.best_bits, f_pers.best_bits);
    assert_eq!(f_seq.state_fingerprint, f_pers.state_fingerprint);
    assert_eq!(f_seq.best_cut, g_ferro_zero_field.calculate_cut_bits(&f_seq.best_bits));
}

#[test]
fn issue23_zero_csr_clones_in_prepared_solver_and_exact_bit_parity() {
    let g_i8 = build_sparse_csr_graph(120, 500, 40, 0, 101);
    let vc_i8 = VertexColoring::compute(&g_i8);

    let g_field = build_sparse_csr_graph(120, 500, 2000, 1500, 202);
    let vc_field = VertexColoring::compute(&g_field);

    let (n_odd, e_odd) = generate_torus_edges(TorusDim::D2, 7, 303).unwrap();
    let g_odd = Graph::from_edges(n_odd, e_odd).unwrap();
    let vc_odd = VertexColoring::compute(&g_odd);

    let s1_i8_owned = S1ColorGraph::from_graph(&g_i8, &vc_i8);
    let s1_i8_ref = S1ColorGraph::from_graph_ref(&g_i8, &vc_i8);
    assert!(!s1_i8_owned.is_borrowed_csr());
    assert!(s1_i8_ref.is_borrowed_csr());
    assert_eq!(s1_i8_ref.heap_bytes(), g_i8.num_edges() * 2);
    assert!(s1_i8_ref.heap_bytes() < s1_i8_owned.heap_bytes());
    assert_eq!(s1_i8_ref.num_colors(), s1_i8_owned.num_colors());

    let s1_f_owned = S1ColorGraph::from_graph(&g_field, &vc_field);
    let s1_f_ref = S1ColorGraph::from_graph_ref(&g_field, &vc_field);
    assert!(!s1_f_owned.is_borrowed_csr());
    assert!(s1_f_ref.is_borrowed_csr());
    assert_eq!(s1_f_ref.heap_bytes(), 0);
    assert!(s1_f_owned.heap_bytes() > 0);
    assert_eq!(s1_f_ref.is_csr_field_i32_fast(), s1_f_owned.is_csr_field_i32_fast());

    let seeds8: [u64; 8] = std::array::from_fn(|k| 10 + k as u64);
    let seeds16: [u64; 16] = std::array::from_fn(|k| 10 + k as u64);
    for (g, vc, owned, borrowed, alpha) in [
        (&g_i8, &vc_i8, &s1_i8_owned, &s1_i8_ref, 2.0_f64.to_radians()),
        (&g_field, &vc_field, &s1_f_owned, &s1_f_ref, 0.002_f64.to_radians()),
    ] {
        let n = g.num_nodes();
        let mut a8 = S1StateW8::new(n, &seeds8);
        let mut b8 = S1StateW8::new(n, &seeds8);
        a8.step_sweeps(owned, 20, alpha);
        b8.step_sweeps_with_graph(borrowed, g, vc, 20, alpha);
        let mut pa = vec![vec![0u16; n]; 8];
        let mut pb = vec![vec![0u16; n]; 8];
        {
            let mut sa: Vec<&mut [u16]> = pa.iter_mut().map(|v| v.as_mut_slice()).collect();
            let mut sb: Vec<&mut [u16]> = pb.iter_mut().map(|v| v.as_mut_slice()).collect();
            a8.unpack_into(&mut sa);
            b8.unpack_into(&mut sb);
        }
        assert_eq!(pa, pb);

        let mut a16 = S1StateW16::new(n, &seeds16);
        let mut b16 = S1StateW16::new(n, &seeds16);
        a16.step_sweeps(owned, 20, alpha);
        b16.step_sweeps_with_graph(borrowed, g, vc, 20, alpha);
        let mut pa16 = vec![vec![0u16; n]; 16];
        let mut pb16 = vec![vec![0u16; n]; 16];
        {
            let mut sa: Vec<&mut [u16]> = pa16.iter_mut().map(|v| v.as_mut_slice()).collect();
            let mut sb: Vec<&mut [u16]> = pb16.iter_mut().map(|v| v.as_mut_slice()).collect();
            a16.unpack_into(&mut sa);
            b16.unpack_into(&mut sb);
        }
        assert_eq!(pa16, pb16);
    }

    let s3_owned = S3ColorGraph::from_graph(&g_field, &vc_field);
    let s3_ref = S3ColorGraph::from_graph_ref(&g_field, &vc_field);
    assert!(!s3_owned.is_borrowed_csr());
    assert!(s3_ref.is_borrowed_csr());
    assert_eq!(s3_ref.heap_bytes(), 0);
    assert!(s3_owned.heap_bytes() > 0);

    let alpha_s3 = 0.002_f64.to_radians();
    let n = g_field.num_nodes();
    for mode in [S3RetractionMode::Cayley, S3RetractionMode::Projective] {
        let mut a = S3StateF32W8::new(n, &seeds8);
        let mut b = S3StateF32W8::new(n, &seeds8);
        a.step_sweeps_with_mode(&s3_owned, 16, alpha_s3, mode);
        b.step_sweeps_with_mode_and_graph(&s3_ref, &g_field, &vc_field, 16, alpha_s3, mode);
        let mut pa = vec![vec![[0.0_f32; 4]; n]; 8];
        let mut pb = vec![vec![[0.0_f32; 4]; n]; 8];
        {
            let mut sa: Vec<&mut [[f32; 4]]> = pa.iter_mut().map(|v| v.as_mut_slice()).collect();
            let mut sb: Vec<&mut [[f32; 4]]> = pb.iter_mut().map(|v| v.as_mut_slice()).collect();
            a.unpack_into_f32(&mut sa);
            b.unpack_into_f32(&mut sb);
        }
        assert_eq!(pa, pb);
    }

    let mut w4_a = S3StateF64W4::new(n, &[1, 2, 3, 4]);
    let mut w4_b = S3StateF64W4::new(n, &[1, 2, 3, 4]);
    w4_a.step_sweeps(&s3_owned, 12, alpha_s3);
    w4_b.step_sweeps_with_graph(&s3_ref, &g_field, &vc_field, 12, alpha_s3);
    let mut pw4_a = vec![vec![[0.0_f64; 4]; n]; 4];
    let mut pw4_b = vec![vec![[0.0_f64; 4]; n]; 4];
    {
        let mut sa: Vec<&mut [[f64; 4]]> = pw4_a.iter_mut().map(|v| v.as_mut_slice()).collect();
        let mut sb: Vec<&mut [[f64; 4]]> = pw4_b.iter_mut().map(|v| v.as_mut_slice()).collect();
        w4_a.unpack_into(&mut sa);
        w4_b.unpack_into(&mut sb);
    }
    assert_eq!(pw4_a, pw4_b);

    let mut w2_a = S3StateF64::new(n, &[5, 6]);
    let mut w2_b = S3StateF64::new(n, &[5, 6]);
    w2_a.step_sweeps(&s3_owned, 12, alpha_s3);
    w2_b.step_sweeps_with_graph(&s3_ref, &g_field, &vc_field, 12, alpha_s3);
    let mut pw2_a = vec![vec![[0.0_f64; 4]; n]; 2];
    let mut pw2_b = vec![vec![[0.0_f64; 4]; n]; 2];
    {
        let mut sa: Vec<&mut [[f64; 4]]> = pw2_a.iter_mut().map(|v| v.as_mut_slice()).collect();
        let mut sb: Vec<&mut [[f64; 4]]> = pw2_b.iter_mut().map(|v| v.as_mut_slice()).collect();
        w2_a.unpack_into(&mut sa);
        w2_b.unpack_into(&mut sb);
    }
    assert_eq!(pw2_a, pw2_b);

    let fcfg = S3FastConfig {
        replicas: 16,
        sweeps: 32,
        warmup_sweeps: 16,
        interval: 16,
        alpha_deg: 0.002,
        retraction: S3RetractionMode::Projective,
        no_rgcx: false,
        pair_schedule: PairSchedule::Butterfly2,
        s3_random_cuts: 4,
        seed: 7,
        cores: 1,
    };
    assert!(solve_s3_f32_w8_with_color_graph(&g_field, &s3_ref, &fcfg).is_err());
    let fast_owned = solve_s3_f32_w8_with_color_graph(&g_field, &s3_owned, &fcfg).unwrap();
    let fast_ref = solve_s3_f32_w8(&g_field, &vc_field, &fcfg).unwrap();
    let fast_ref_tgt =
        solve_s3_f32_w8_with_ref_and_target(&g_field, &vc_field, &s3_ref, &fcfg, None, false)
            .unwrap();
    assert_eq!(fast_owned.best_cut, fast_ref.best_cut);
    assert_eq!(fast_owned.best_bits, fast_ref.best_bits);
    assert_eq!(fast_owned.best_cut, fast_ref_tgt.best_cut);
    assert_eq!(fast_owned.best_bits, fast_ref_tgt.best_bits);

    for (g, vc) in [(&g_field, &vc_field), (&g_odd, &vc_odd)] {
        let mg_owned = GeneralMetropolisGraph::from_graph(g, vc);
        let mg_ref = GeneralMetropolisGraph::from_graph_ref(g, vc);
        assert!(!mg_owned.is_borrowed());
        assert!(mg_ref.is_borrowed());
        assert_eq!(mg_ref.heap_bytes(), 0);
        assert!(mg_owned.heap_bytes() > 0);

        let mut init_rng = FastXoshiro256Pp::seed_from_u64(444);
        let mut bits_a: Vec<u64> = (0..g.num_words()).map(|_| init_rng.next_u64()).collect();
        if let Some(last) = bits_a.last_mut() {
            *last &= g.last_word_mask();
        }
        let mut bits_b = bits_a.clone();

        let mut ha = Vec::new();
        let mut hb = Vec::new();
        mg_owned.init_local_fields(&bits_a, &mut ha);
        mg_ref.init_local_fields_with_graph(g, &bits_b, &mut hb);
        assert_eq!(ha, hb);

        let mut ra = FastXoshiro256Pp::seed_from_u64(999);
        let mut rb = ra.clone();
        let da = mg_owned.run_sweeps_schedule_with_fields(
            &mut bits_a,
            &mut ha,
            &mut ra,
            100.0,
            1.0,
            0,
            30,
            30,
        );
        let db = mg_ref.run_sweeps_schedule_with_fields_and_graph(
            g,
            vc,
            &mut bits_b,
            &mut hb,
            &mut rb,
            100.0,
            1.0,
            0,
            30,
            30,
        );
        assert_eq!(da, db);
        assert_eq!(bits_a, bits_b);
        assert_eq!(ha, hb);

        let qa = mg_owned.quench_with_fields(&mut bits_a, &mut ha);
        let qb = mg_ref.quench_with_fields_and_graph(g, vc, &mut bits_b, &mut hb);
        assert_eq!(qa, qb);
        assert_eq!(bits_a, bits_b);
        assert_eq!(ha, hb);
    }

    let prof_field = GraphProfile::analyze(&g_field, &vc_field);
    let prep_s1 = PreparedSolver::build_with_rcm(
        g_field.clone(),
        vc_field.clone(),
        prof_field.clone(),
        KernelKind::S1,
        None,
        false,
    )
    .unwrap();
    assert!(prep_s1.borrows_graph_coloring());
    assert_eq!(prep_s1.s1_graph.as_ref().unwrap().heap_bytes(), 0);

    let prep_s3 = PreparedSolver::build_with_rcm(
        g_field.clone(),
        vc_field.clone(),
        prof_field.clone(),
        KernelKind::S3,
        None,
        false,
    )
    .unwrap();
    assert!(prep_s3.borrows_graph_coloring());
    assert_eq!(prep_s3.s3_graph.as_ref().unwrap().heap_bytes(), 0);

    let prep_metro = PreparedSolver::build_with_rcm(
        g_field,
        vc_field,
        prof_field,
        KernelKind::MetropolisMsc,
        None,
        false,
    )
    .unwrap();
    assert!(prep_metro.borrows_graph_coloring());
    assert_eq!(
        prep_metro.general_metro_graph.as_ref().unwrap().heap_bytes(),
        0
    );
}

#[test]
fn issue24_msc_multicore_sublattice_and_pack_unpack_par_determinism() {
    let (n, edges) = generate_torus_edges(TorusDim::D2, 96, 51).unwrap();
    assert_eq!(n, 9216);
    let g = Graph::from_edges(n, edges).unwrap();
    assert!(g.num_words() >= 128);
    let msc_g = MscBipartiteGraph::try_from_graph(&g).unwrap();
    let num_words = g.num_words();
    let last_mask = g.last_word_mask();

    for &count in &[19usize, 64] {
        let reps_init: Vec<RgcxReplica<()>> = (0..count)
            .map(|idx| {
                let mut rng = FastXoshiro256Pp::seed_from_u64(8000 + idx as u64);
                let mut bits = vec![0u64; num_words];
                for w in &mut bits {
                    *w = rng.next_u64();
                }
                if let Some(last) = bits.last_mut() {
                    *last &= last_mask;
                }
                RgcxReplica::new(bits, 0, ())
            })
            .collect();

        let mut st_seq = MscBatchState::new(&msc_g, 777);
        let mut st_par = MscBatchState::new(&msc_g, 777);
        st_seq.pack_from_replicas_par(&msc_g, num_words, &reps_init, false);
        st_par.pack_from_replicas_par(&msc_g, num_words, &reps_init, true);
        let cuts_seq = st_seq.evaluate_cuts(&msc_g, false);
        let cuts_par = st_par.evaluate_cuts(&msc_g, true);
        assert_eq!(cuts_seq, cuts_par);

        let mut out_seq: Vec<RgcxReplica<()>> = (0..count)
            .map(|_| RgcxReplica::new(vec![0u64; num_words], 0, ()))
            .collect();
        let mut out_par = out_seq.clone();
        st_seq.unpack_to_replicas_par(&msc_g, num_words, &mut out_seq, false);
        st_par.unpack_to_replicas_par(&msc_g, num_words, &mut out_par, true);
        for i in 0..count {
            assert_eq!(out_seq[i].bits, reps_init[i].bits);
            assert_eq!(out_par[i].bits, reps_init[i].bits);
            assert_eq!(cuts_seq[i], g.calculate_cut_bits(&reps_init[i].bits));
        }
    }

    let (n_med, e_med) = generate_torus_edges(TorusDim::D2, 40, 63).unwrap();
    let g_med = Graph::from_edges(n_med, e_med).unwrap();
    let vc_med = VertexColoring::compute(&g_med);
    let prof_med = GraphProfile::analyze(&g_med, &vc_med);
    let prep_med = PreparedSolver::build_with_rcm(
        g_med.clone(),
        vc_med,
        prof_med,
        KernelKind::MetropolisMsc,
        None,
        false,
    )
    .unwrap();
    assert!(prep_med.msc_graph.is_some());

    for &replicas in &[64usize, 128] {
        for &(sa_cooling, quench, no_rgcx) in &[
            (false, false, false),
            (true, true, false),
            (true, true, true),
        ] {
            let cfg = SolveConfig {
                kernel: KernelKind::MetropolisMsc,
                replicas,
                sweeps: 32,
                warmup_sweeps: 16,
                interval: 16,
                alpha_deg: 1.5,
                temperature: 3.0,
                temp_final: if sa_cooling { Some(0.25) } else { None },
                quench,
                no_rgcx,
                s3_random_cuts: 4,
                pair_schedule: PairSchedule::Butterfly2,
                certify_torus: false,
                certify_attempts: 1,
                warm_start_mwpm: false,
                warm_start_jitter_deg: 5.0,
                warm_start_random_frac: 0.5,
                kw_windows: 0,
                enable_rcm_reorder: false,
            };
            let seq = run_single_trial(&prep_med, &cfg, 0, 17, None, false, false);
            for &threads in &[4usize, 8] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let par =
                    pool.install(|| run_single_trial(&prep_med, &cfg, 0, 17, None, false, true));
                assert_eq!(seq.best_cut, par.best_cut);
                assert_eq!(seq.best_bits, par.best_bits);
                assert_eq!(seq.state_fingerprint, par.state_fingerprint);
                assert_eq!(seq.pass_stats, par.pass_stats);
                assert_eq!(seq.best_cut, g_med.calculate_cut_bits(&seq.best_bits));
            }
        }
    }

    let (n_s3, e_s3) = generate_torus_edges(TorusDim::D2, 8, 71).unwrap();
    let g_s3 = Graph::from_edges(n_s3, e_s3).unwrap();
    let vc_s3 = VertexColoring::compute(&g_s3);
    let prof_s3 = GraphProfile::analyze(&g_s3, &vc_s3);
    let prep_s3 = PreparedSolver::build_with_rcm(
        g_s3.clone(),
        vc_s3,
        prof_s3,
        KernelKind::S3,
        None,
        false,
    )
    .unwrap();
    for &replicas in &[10usize, 12, 16] {
        for &no_rgcx in &[false, true] {
            let cfg = SolveConfig {
                kernel: KernelKind::S3,
                replicas,
                sweeps: 48,
                warmup_sweeps: 16,
                interval: 16,
                alpha_deg: 2.0,
                temperature: 0.46,
                temp_final: None,
                quench: false,
                no_rgcx,
                s3_random_cuts: 4,
                pair_schedule: PairSchedule::Butterfly2,
                certify_torus: false,
                certify_attempts: 1,
                warm_start_mwpm: false,
                warm_start_jitter_deg: 5.0,
                warm_start_random_frac: 0.5,
                kw_windows: 0,
                enable_rcm_reorder: false,
            };
            let seq = run_single_trial(&prep_s3, &cfg, 0, 91, None, false, false);
            for &threads in &[3usize, 5, 7] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let par =
                    pool.install(|| run_single_trial(&prep_s3, &cfg, 0, 91, None, false, true));
                assert_eq!(seq.best_cut, par.best_cut);
                assert_eq!(seq.best_bits, par.best_bits);
                assert_eq!(seq.state_fingerprint, par.state_fingerprint);
                assert_eq!(seq.pass_stats, par.pass_stats);
                assert_eq!(seq.best_cut, g_s3.calculate_cut_bits(&seq.best_bits));
            }
        }
    }
}

#[test]
fn issue25_and_17_s3_f32_no_rgcx_kw_seed_and_early_stop_skips_rgcx() {
    let g_field = build_sparse_csr_graph(64, 220, 20, 15, 404);
    let vc_field = VertexColoring::compute(&g_field);
    let prof_field = GraphProfile::analyze(&g_field, &vc_field);

    let mut kw_bits = vec![0u64; g_field.num_words()];
    kw_bits[0] = 0x5A3C_96F0_1234_5678u64 & g_field.last_word_mask();
    let kw_cut = g_field.calculate_cut_bits(&kw_bits);

    let prep_kw = PreparedSolver::build_with_rcm(
        g_field.clone(),
        vc_field.clone(),
        prof_field.clone(),
        KernelKind::S3,
        None,
        false,
    )
    .unwrap()
    .with_kw_seed(Some(kw_bits));

    for &no_rgcx in &[false, true] {
        let cfg = SolveConfig {
            kernel: KernelKind::S3,
            replicas: 16,
            sweeps: 48,
            warmup_sweeps: 16,
            interval: 16,
            alpha_deg: 0.5,
            temperature: 0.46,
            temp_final: None,
            quench: false,
            no_rgcx,
            s3_random_cuts: 4,
            pair_schedule: PairSchedule::Butterfly2,
            certify_torus: false,
            certify_attempts: 1,
            warm_start_mwpm: false,
            warm_start_jitter_deg: 5.0,
            warm_start_random_frac: 0.5,
            kw_windows: 0,
            enable_rcm_reorder: false,
        };
        let seq = run_single_trial(&prep_kw, &cfg, 0, 55, None, false, false);
        let par = run_single_trial(&prep_kw, &cfg, 0, 55, None, false, true);
        assert_eq!(seq.best_cut, par.best_cut);
        assert_eq!(seq.best_bits, par.best_bits);
        assert_eq!(seq.state_fingerprint, par.state_fingerprint);
        assert!(seq.best_cut >= kw_cut);
        if no_rgcx {
            assert_eq!(seq.rgcx_calls, 0);
            assert_eq!(seq.timing.rgcx_s, 0.0);
        } else {
            assert_eq!(seq.rgcx_calls, 3);
        }
    }

    let prep_plain = PreparedSolver::build_with_rcm(
        g_field.clone(),
        vc_field.clone(),
        prof_field,
        KernelKind::S3,
        None,
        false,
    )
    .unwrap();
    let cfg_early = SolveConfig {
        kernel: KernelKind::S3,
        replicas: 16,
        sweeps: 128,
        warmup_sweeps: 16,
        interval: 16,
        alpha_deg: 0.5,
        temperature: 0.46,
        temp_final: None,
        quench: false,
        no_rgcx: false,
        s3_random_cuts: 4,
        pair_schedule: PairSchedule::Butterfly2,
        certify_torus: false,
        certify_attempts: 1,
        warm_start_mwpm: false,
        warm_start_jitter_deg: 5.0,
        warm_start_random_frac: 0.5,
        kw_windows: 0,
        enable_rcm_reorder: false,
    };
    let res_early = run_single_trial(&prep_plain, &cfg_early, 0, 55, Some(-1_000_000), true, false);
    assert_eq!(res_early.sweeps_executed, 16);
    assert_eq!(res_early.rgcx_calls, 0);

    let s3_ref = S3ColorGraph::from_graph_ref(&g_field, &vc_field);
    let fcfg = S3FastConfig {
        replicas: 16,
        sweeps: 128,
        warmup_sweeps: 16,
        interval: 16,
        alpha_deg: 0.5,
        retraction: S3RetractionMode::Projective,
        no_rgcx: false,
        pair_schedule: PairSchedule::Butterfly2,
        s3_random_cuts: 4,
        seed: 55,
        cores: 1,
    };
    let fast_early = solve_s3_f32_w8_with_ref_and_target(
        &g_field,
        &vc_field,
        &s3_ref,
        &fcfg,
        Some(-1_000_000),
        true,
    )
    .unwrap();
    assert_eq!(fast_early.sweeps_executed, 16);
    assert_eq!(fast_early.rgcx_calls, 0);
}

#[test]
fn issue28_s1_warm_start_clean_batch_skip_preserves_exact_determinism() {
    let mut found = None;
    for seed in 1u64..=32 {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 8, seed).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        if let Some((dec, repair)) = certify_torus_graph(&g, 1, seed, true).unwrap() {
            if !dec.has_direct_witness {
                found = Some((g, repair));
                break;
            }
        }
    }
    let (g, repair) = found.expect("found non-direct 8x8 torus");
    let vc = VertexColoring::compute(&g);
    let prof = GraphProfile::analyze(&g, &vc);
    let prep = PreparedSolver::build_with_rcm(
        g.clone(),
        vc,
        prof,
        KernelKind::S1,
        Some(repair),
        false,
    )
    .unwrap();

    for &(replicas, rand_frac) in &[
        (32usize, 0.5_f64),
        (32, 0.7),
        (48, 0.3),
        (24, 0.5),
        (24, 0.25),
        (16, 1.0),
        (16, 0.0),
    ] {
        let cfg = SolveConfig {
            kernel: KernelKind::S1,
            replicas,
            sweeps: 64,
            warmup_sweeps: 32,
            interval: 32,
            alpha_deg: 2.5,
            temperature: 0.46,
            temp_final: None,
            quench: false,
            no_rgcx: false,
            s3_random_cuts: 4,
            pair_schedule: PairSchedule::Butterfly2,
            certify_torus: false,
            certify_attempts: 1,
            warm_start_mwpm: true,
            warm_start_jitter_deg: 5.0,
            warm_start_random_frac: rand_frac,
            kw_windows: 0,
            enable_rcm_reorder: false,
        };
        let seq = run_single_trial(&prep, &cfg, 0, 88, None, false, false);
        let par = run_single_trial(&prep, &cfg, 0, 88, None, false, true);
        assert_eq!(seq.best_cut, par.best_cut);
        assert_eq!(seq.best_bits, par.best_bits);
        assert_eq!(seq.state_fingerprint, par.state_fingerprint);
        assert_eq!(seq.best_cut, g.calculate_cut_bits(&seq.best_bits));
    }
}

#[test]
fn issue30_cores_le_1_and_pool_capping_across_solver_and_factorized() {
    let (n, edges) = generate_torus_edges(TorusDim::D2, 8, 17).unwrap();
    let g = Graph::from_edges(n, edges).unwrap();
    let vc = VertexColoring::compute(&g);
    let prof = GraphProfile::analyze(&g, &vc);

    let cfg = SolveConfig {
        kernel: KernelKind::S1,
        replicas: 16,
        sweeps: 64,
        warmup_sweeps: 32,
        interval: 32,
        alpha_deg: 2.0,
        temperature: 0.46,
        temp_final: None,
        quench: false,
        no_rgcx: false,
        s3_random_cuts: 4,
        pair_schedule: PairSchedule::Butterfly2,
        certify_torus: false,
        certify_attempts: 1,
        warm_start_mwpm: false,
        warm_start_jitter_deg: 5.0,
        warm_start_random_frac: 0.5,
        kw_windows: 0,
        enable_rcm_reorder: false,
    };

    let rep_c0 = run_solve_batch(
        g.clone(),
        vc.clone(),
        prof.clone(),
        cfg.clone(),
        BatchRunOptions {
            trials: 1,
            seed: 42,
            cores: 0,
            parallel_mode: ParallelMode::Inside,
            target_cut: None,
            stop_on_target: false,
            emit_spins: false,
        },
    )
    .unwrap();
    assert_eq!(rep_c0.cores_effective, 1);

    let rep_trials_cap = run_solve_batch(
        g.clone(),
        vc.clone(),
        prof.clone(),
        cfg.clone(),
        BatchRunOptions {
            trials: 2,
            seed: 42,
            cores: 8,
            parallel_mode: ParallelMode::Trials,
            target_cut: None,
            stop_on_target: false,
            emit_spins: false,
        },
    )
    .unwrap();
    assert_eq!(rep_trials_cap.cores_effective, 2);

    let rep_inside_2 = run_solve_batch(
        g.clone(),
        vc.clone(),
        prof.clone(),
        cfg.clone(),
        BatchRunOptions {
            trials: 2,
            seed: 42,
            cores: 1,
            parallel_mode: ParallelMode::Inside,
            target_cut: None,
            stop_on_target: false,
            emit_spins: false,
        },
    )
    .unwrap();
    assert_eq!(rep_inside_2.cores_effective, 1);
    assert_eq!(rep_trials_cap.best_cut, rep_inside_2.best_cut);
    for (a, b) in rep_trials_cap
        .trial_records
        .iter()
        .zip(rep_inside_2.trial_records.iter())
    {
        assert_eq!(a.best_cut, b.best_cut);
        assert_eq!(a.state_fingerprint, b.state_fingerprint);
    }

    let rep_inside_cap = run_solve_batch(
        g,
        vc,
        prof,
        cfg,
        BatchRunOptions {
            trials: 1,
            seed: 42,
            cores: 64,
            parallel_mode: ParallelMode::Inside,
            target_cut: None,
            stop_on_target: false,
            emit_spins: false,
        },
    )
    .unwrap();
    assert_eq!(rep_inside_cap.cores_effective, 16);
    assert_eq!(rep_inside_cap.best_cut, rep_c0.best_cut);

    let num_vars = 16usize;
    let num_meas = 8usize;
    let mut col_offsets = Vec::with_capacity(num_vars + 1);
    let mut row_idx = Vec::new();
    let mut values = Vec::new();
    col_offsets.push(0u32);
    for col in 0..num_vars {
        let r0 = (col / 2) % num_meas;
        let r1 = (r0 + 1) % num_meas;
        if r0 < r1 {
            row_idx.push(r0 as u32);
            values.push(1.0);
            row_idx.push(r1 as u32);
            values.push(if col % 2 == 0 { -0.5 } else { 0.5 });
        } else {
            row_idx.push(r1 as u32);
            values.push(if col % 2 == 0 { -0.5 } else { 0.5 });
            row_idx.push(r0 as u32);
            values.push(1.0);
        }
        col_offsets.push(row_idx.len() as u32);
    }
    let model = FactorizedIsing::new(
        num_meas,
        num_vars,
        col_offsets,
        row_idx,
        values,
        vec![0.5, -0.5, 0.25, -0.25, 0.5, -0.5, 0.25, -0.25],
        1.0,
        vec![(0, 1, 0.2), (2, 3, -0.2), (4, 5, 0.2)],
        vec![0.0; num_vars],
    )
    .unwrap();

    let fcfg_r8 = FactorizedSolveConfig {
        kernel: FactorizedKernel::S1,
        replicas: 8,
        sweeps: 16,
        warmup: 8,
        interval: 8,
        alpha_deg: Some(15.0),
        temperature: None,
        temp_final: None,
        quench: false,
        no_rgcx: true,
        pair_schedule: PairSchedule::Butterfly2,
        time_limit_s: None,
        seed: 9,
        cores: 8,
        exact_f64: false,
    };
    let fr8 = solve_factorized(&model, &fcfg_r8).unwrap();
    assert_eq!(fr8.cores, 1);

    let mut fcfg_r16_c1 = fcfg_r8.clone();
    fcfg_r16_c1.replicas = 16;
    fcfg_r16_c1.cores = 1;
    let mut fcfg_r16_c8 = fcfg_r16_c1.clone();
    fcfg_r16_c8.cores = 8;
    let fr16_c1 = solve_factorized(&model, &fcfg_r16_c1).unwrap();
    let fr16_c8 = solve_factorized(&model, &fcfg_r16_c8).unwrap();
    assert_eq!(fr16_c1.cores, 1);
    assert_eq!(fr16_c8.cores, 2);
    assert_eq!(fr16_c1.best_x, fr16_c8.best_x);
    assert_eq!(fr16_c1.best_energy, fr16_c8.best_energy);
}

#[test]
fn issue18_cli_validation_and_s3_f32_stop_on_target_and_trials_mode() {
    let dir = temp_test_dir("cli_wave3");
    let gset_path = dir.join("torus8.gset");
    write_torus_gset(&gset_path, TorusDim::D2, 8, 7).unwrap();
    let bin = env!("CARGO_BIN_EXE_phaseloom");

    for (kernel, bad_args, expected_tok) in [
        ("s1", vec!["--quench"], "--quench"),
        ("s1", vec!["--temp-final", "0.1"], "--temp-final"),
        ("s3", vec!["--quench"], "--quench"),
        ("s3", vec!["--temp-final", "0.1"], "--temp-final"),
        ("s3-f32", vec!["--quench"], "--quench"),
        ("s3-f32", vec!["--temp-final", "0.1"], "--temp-final"),
        ("s3-f32", vec!["--parallel-mode", "bogus"], "invalid parallel mode"),
    ] {
        let mut cmd = Command::new(bin);
        cmd.args([
            "solve",
            gset_path.to_str().unwrap(),
            "--kernel",
            kernel,
            "--no-certify",
            "--sweeps",
            "8",
            "--cores",
            "1",
        ]);
        cmd.args(&bad_args);
        let out = cmd.output().expect("execute phaseloom reject test");
        assert!(
            !out.status.success(),
            "expected failure for kernel={} args={:?}",
            kernel,
            bad_args
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(expected_tok),
            "expected '{}' in stderr, got: {}",
            expected_tok,
            stderr
        );
    }

    let out_metro = Command::new(bin)
        .args([
            "solve",
            gset_path.to_str().unwrap(),
            "--kernel",
            "metropolis",
            "--no-certify",
            "--temperature",
            "4.0",
            "--temp-final",
            "0.2",
            "--quench",
            "--replicas",
            "64",
            "--sweeps",
            "32",
            "--warmup",
            "16",
            "--interval",
            "16",
            "--cores",
            "1",
        ])
        .output()
        .expect("execute phaseloom metropolis sa+quench");
    assert!(
        out_metro.status.success(),
        "metropolis sa+quench failed: {}",
        String::from_utf8_lossy(&out_metro.stderr)
    );

    let json_inside = dir.join("s3_inside.json");
    let json_trials = dir.join("s3_trials.json");
    let out_inside = Command::new(bin)
        .args([
            "solve",
            gset_path.to_str().unwrap(),
            "--kernel",
            "s3-f32",
            "--trials",
            "3",
            "--replicas",
            "16",
            "--sweeps",
            "32",
            "--warmup",
            "16",
            "--interval",
            "16",
            "--cores",
            "1",
            "--parallel-mode",
            "inside",
            "--emit-spins",
            "--json-out",
            json_inside.to_str().unwrap(),
        ])
        .output()
        .expect("execute s3-f32 inside");
    assert!(
        out_inside.status.success(),
        "s3-f32 inside failed: {}",
        String::from_utf8_lossy(&out_inside.stderr)
    );

    let out_trials = Command::new(bin)
        .args([
            "solve",
            gset_path.to_str().unwrap(),
            "--kernel",
            "s3-f32",
            "--trials",
            "3",
            "--replicas",
            "16",
            "--sweeps",
            "32",
            "--warmup",
            "16",
            "--interval",
            "16",
            "--cores",
            "2",
            "--parallel-mode",
            "trials",
            "--emit-spins",
            "--json-out",
            json_trials.to_str().unwrap(),
        ])
        .output()
        .expect("execute s3-f32 trials");
    assert!(
        out_trials.status.success(),
        "s3-f32 trials failed: {}",
        String::from_utf8_lossy(&out_trials.stderr)
    );

    let v_in: Value = serde_json::from_str(&fs::read_to_string(&json_inside).unwrap()).unwrap();
    let v_tr: Value = serde_json::from_str(&fs::read_to_string(&json_trials).unwrap()).unwrap();
    assert_eq!(v_in["best_cut"], v_tr["best_cut"]);
    assert_eq!(v_in["mean_cut"], v_tr["mean_cut"]);
    assert_eq!(v_in["best_spins"], v_tr["best_spins"]);

    let json_stop = dir.join("s3_stop.json");
    let out_stop = Command::new(bin)
        .args([
            "solve",
            gset_path.to_str().unwrap(),
            "--kernel",
            "s3-f32",
            "--trials",
            "1",
            "--replicas",
            "16",
            "--sweeps",
            "128",
            "--warmup",
            "16",
            "--interval",
            "16",
            "--target",
            "-1000000",
            "--stop-on-target",
            "--cores",
            "1",
            "--json-out",
            json_stop.to_str().unwrap(),
        ])
        .output()
        .expect("execute s3-f32 stop-on-target");
    assert!(
        out_stop.status.success(),
        "s3-f32 stop-on-target failed: {}",
        String::from_utf8_lossy(&out_stop.stderr)
    );
    let v_stop: Value = serde_json::from_str(&fs::read_to_string(&json_stop).unwrap()).unwrap();
    assert_eq!(
        v_stop["trial_results"][0]["sweeps_executed"].as_u64(),
        Some(16)
    );
    assert_eq!(v_stop["trial_results"][0]["rgcx_calls"].as_u64(), Some(0));

    let _ = fs::remove_dir_all(&dir);
}

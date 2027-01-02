#![cfg(all(feature = "cli", feature = "torus-cert"))]
use phaseloom::factorized::{
    solve_factorized, FactorizedIsing, FactorizedKernel, FactorizedSolveConfig,
};
use phaseloom::graph::{
    generate_torus_edges, write_torus_gset, Graph, TorusDim, VertexColoring,
};
use phaseloom::msc::{
    FastXoshiro256Pp, GeneralMetropolisGraph, MscBatchState, MscBipartiteGraph,
};
use phaseloom::profile::{GraphProfile, KernelKind, ParallelMode, S3Dynamics, SolveConfig};
use phaseloom::rgcx::{PairSchedule, RgcxReplica};
use phaseloom::s1::{S1ColorGraph, S1StateW16, S1StateW8};
use phaseloom::s3::{
    solve_s3_f32_w8, solve_s3_f32_w8_in_current_pool_with_ref_and_target,
    solve_s3_f32_w8_with_color_graph, solve_s3_f32_w8_with_ref_and_target, S3ColorGraph,
    S3FastConfig, S3RetractionMode, S3StateF32W8, S3StateF64, S3StateF64W4,
};
use phaseloom::solver::{
    estimate_s3_f32_working_set_bytes, run_single_trial, run_solve_batch, BatchRunOptions,
    PreparedSolver, ResourcePlan, TRIAL_RAM_BUDGET_BYTES,
};
use phaseloom::torus_cert::{
    certify_torus_graph, project_mwpm_seam_spins, warm_start_seam_coords,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::Value;
use std::collections::BTreeSet;
use std::fs;
use std::panic::{catch_unwind, AssertUnwindSafe};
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
    assert!(prep_msc.msc_graph().is_some());
    assert!(prep_msc.coloring().is_none());
    assert!(prep_msc.general_metro_graph().is_none());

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
    assert!(prep_odd.msc_graph().is_none());
    assert!(prep_odd.general_metro_graph().is_some());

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
    assert!(prep_csr.msc_graph().is_none());
    assert!(prep_csr.general_metro_graph().is_some());

    let mut cfg = SolveConfig {
        kernel: KernelKind::MetropolisMsc,
        s3_dynamics: S3Dynamics::Auto,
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

    let (ns3, es3) = generate_torus_edges(TorusDim::D2, 8, 99).unwrap();
    let gs3 = Graph::from_edges(ns3, es3).unwrap();
    let vcs3 = VertexColoring::compute(&gs3);
    let ps3 = GraphProfile::analyze(&gs3, &vcs3);
    let mut cfg_s3_f32 = cfg.clone();
    cfg_s3_f32.kernel = KernelKind::S3;
    cfg_s3_f32.replicas = 16;
    let mut cfg_s3_f64 = cfg.clone();
    cfg_s3_f64.kernel = KernelKind::S3;
    cfg_s3_f64.replicas = 12;
    let prep_s3_f32 =
        PreparedSolver::prepare(gs3.clone(), vcs3.clone(), ps3.clone(), &cfg_s3_f32, None).unwrap();
    let prep_s3_f64 = PreparedSolver::prepare(gs3, vcs3, ps3, &cfg_s3_f64, None).unwrap();
    let plan_s3_f32 = ResourcePlan::compile(
        &prep_s3_f32,
        &cfg_s3_f32,
        1,
        1,
        ParallelMode::Inside,
        false,
        TRIAL_RAM_BUDGET_BYTES,
        false,
    )
    .unwrap();
    let plan_s3_f64 = ResourcePlan::compile(
        &prep_s3_f64,
        &cfg_s3_f64,
        1,
        1,
        ParallelMode::Inside,
        false,
        TRIAL_RAM_BUDGET_BYTES,
        false,
    )
    .unwrap();
    assert!(plan_s3_f32.per_trial_bytes < plan_s3_f64.per_trial_bytes);

    for (prep, g) in [(&prep_csr, &g_csr), (&prep_odd, &g_odd_deg4)] {
        for &no_rgcx in &[false, true] {
            for &(sa_cooling, quench) in &[(false, false), (true, true)] {
                cfg.replicas = 8;
                cfg.no_rgcx = no_rgcx;
                cfg.temp_final = if sa_cooling { Some(0.2) } else { None };
                cfg.quench = quench;

                let res_seq = run_single_trial(prep, &cfg, 0, 77, None, false, false).unwrap();

                let pool2 = rayon::ThreadPoolBuilder::new()
                    .num_threads(2)
                    .build()
                    .unwrap();
                let res_pooled =
                    pool2.install(|| run_single_trial(prep, &cfg, 0, 77, None, false, true)).unwrap();

                let pool8 = rayon::ThreadPoolBuilder::new()
                    .num_threads(8)
                    .build()
                    .unwrap();
                let res_persistent =
                    pool8.install(|| run_single_trial(prep, &cfg, 0, 77, None, false, true)).unwrap();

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
        s3_dynamics: S3Dynamics::Auto,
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
    let f_seq = run_single_trial(&prep_ferro, &cfg_ferro, 0, 123, None, false, false).unwrap();
    let pool4 = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let f_pers = pool4.install(|| run_single_trial(&prep_ferro, &cfg_ferro, 0, 123, None, false, true)).unwrap();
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
    assert_eq!(prep_s1.s1_graph().unwrap().heap_bytes(), 0);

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
    assert_eq!(prep_s3.s3_graph().unwrap().heap_bytes(), 0);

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
        prep_metro.general_metro_graph().unwrap().heap_bytes(),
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
            assert_eq!(out_seq[i].bits(), reps_init[i].bits());
            assert_eq!(out_par[i].bits(), reps_init[i].bits());
            assert_eq!(cuts_seq[i], g.calculate_cut_bits(reps_init[i].bits()));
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
    assert!(prep_med.msc_graph().is_some());

    for &replicas in &[64usize, 128] {
        for &(sa_cooling, quench, no_rgcx) in &[
            (false, false, false),
            (true, true, false),
            (true, true, true),
        ] {
            let cfg = SolveConfig {
                kernel: KernelKind::MetropolisMsc,
                s3_dynamics: S3Dynamics::Auto,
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
            let seq = run_single_trial(&prep_med, &cfg, 0, 17, None, false, false).unwrap();
            for &threads in &[4usize, 8] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let par =
                    pool.install(|| run_single_trial(&prep_med, &cfg, 0, 17, None, false, true)).unwrap();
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
                s3_dynamics: S3Dynamics::Auto,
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
            let seq = run_single_trial(&prep_s3, &cfg, 0, 91, None, false, false).unwrap();
            for &threads in &[3usize, 5, 7] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let par =
                    pool.install(|| run_single_trial(&prep_s3, &cfg, 0, 91, None, false, true)).unwrap();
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
            s3_dynamics: S3Dynamics::Auto,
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
        let seq = run_single_trial(&prep_kw, &cfg, 0, 55, None, false, false).unwrap();
        let par = run_single_trial(&prep_kw, &cfg, 0, 55, None, false, true).unwrap();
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
        s3_dynamics: S3Dynamics::Auto,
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
    let res_early = run_single_trial(&prep_plain, &cfg_early, 0, 55, Some(-1_000_000), true, false).unwrap();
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
            s3_dynamics: S3Dynamics::Auto,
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
        let seq = run_single_trial(&prep, &cfg, 0, 88, None, false, false).unwrap();
        let par = run_single_trial(&prep, &cfg, 0, 88, None, false, true).unwrap();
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
        s3_dynamics: S3Dynamics::Auto,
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
    assert_eq!(
        v_in["trial_records"][0]["best_spins"],
        v_tr["trial_records"][0]["best_spins"]
    );
    assert_eq!(
        v_in["trial_records"][1]["best_spins"],
        v_tr["trial_records"][1]["best_spins"]
    );
    assert_eq!(
        v_in["trial_records"][2]["best_spins"],
        v_tr["trial_records"][2]["best_spins"]
    );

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
        v_stop["trial_records"][0]["sweeps_executed"].as_u64(),
        Some(16)
    );
    assert_eq!(v_stop["trial_records"][0]["rgcx_calls"].as_u64(), Some(0));

    let out_k0 = Command::new(bin)
        .args([
            "solve",
            gset_path.to_str().unwrap(),
            "--kernel",
            "s3-f32",
            "--trials",
            "1",
            "--replicas",
            "8",
            "--sweeps",
            "128",
            "--interval",
            "0",
            "--cores",
            "1",
        ])
        .output()
        .expect("execute s3-f32 interval=0");
    assert!(
        out_k0.status.success(),
        "s3-f32 interval=0 failed: {}",
        String::from_utf8_lossy(&out_k0.stderr)
    );
    let stdout_k0 = String::from_utf8_lossy(&out_k0.stdout);
    assert!(
        stdout_k0.contains("k=64") && stdout_k0.contains("sched=none"),
        "expected k=64 and sched=none on s3-f32 --interval 0, got: {}",
        stdout_k0
    );

    let json_in_par = dir.join("s3_inside_par.json");
    let out_in_par = Command::new(bin)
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
            "inside",
            "--emit-spins",
            "--json-out",
            json_in_par.to_str().unwrap(),
        ])
        .output()
        .expect("execute s3-f32 inside cores=2");
    assert!(
        out_in_par.status.success(),
        "s3-f32 inside cores=2 failed: {}",
        String::from_utf8_lossy(&out_in_par.stderr)
    );
    let v_in_par: Value =
        serde_json::from_str(&fs::read_to_string(&json_in_par).unwrap()).unwrap();
    assert_eq!(v_in["best_cut"], v_in_par["best_cut"]);
    assert_eq!(v_in["mean_cut"], v_in_par["mean_cut"]);
    assert_eq!(
        v_in["trial_records"][0]["best_spins"],
        v_in_par["trial_records"][0]["best_spins"]
    );
    assert_eq!(
        v_in["trial_records"][1]["best_spins"],
        v_in_par["trial_records"][1]["best_spins"]
    );
    assert_eq!(
        v_in["trial_records"][2]["best_spins"],
        v_in_par["trial_records"][2]["best_spins"]
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn review_item6_general_metropolis_zero_field_global_flip_and_odd_tori_parity() {
    let (n5, e5) = generate_torus_edges(TorusDim::D2, 5, 19).unwrap();
    let g5 = Graph::from_edges(n5, e5).unwrap();
    let (n7, e7) = generate_torus_edges(TorusDim::D2, 7, 23).unwrap();
    let g7 = Graph::from_edges(n7, e7).unwrap();
    let ferro_edges: Vec<(u32, u32, i32)> = (0..16u32).map(|i| (i, (i + 1) % 16, -2)).collect();
    let g_ferro = Graph::from_edges_csr(16, ferro_edges).unwrap();

    for (g, temp) in [(&g5, 0.8_f64), (&g7, 0.9_f64), (&g_ferro, 0.05_f64)] {
        let vc = VertexColoring::compute(g);
        let prof = GraphProfile::analyze(g, &vc);
        let prep = PreparedSolver::build_with_rcm(
            g.clone(),
            vc,
            prof,
            KernelKind::MetropolisMsc,
            None,
            false,
        )
        .unwrap();
        assert!(prep.general_metro_graph().is_some());

        for schedule in [PairSchedule::Butterfly2, PairSchedule::All] {
            for &quench in &[false, true] {
                let cfg = SolveConfig {
                    kernel: KernelKind::MetropolisMsc,
                    s3_dynamics: S3Dynamics::Auto,
                    replicas: 4,
                    sweeps: 64,
                    warmup_sweeps: 16,
                    interval: 16,
                    alpha_deg: 1.5,
                    temperature: temp,
                    temp_final: None,
                    quench,
                    no_rgcx: false,
                    s3_random_cuts: 4,
                    pair_schedule: schedule,
                    certify_torus: false,
                    certify_attempts: 1,
                    warm_start_mwpm: false,
                    warm_start_jitter_deg: 5.0,
                    warm_start_random_frac: 0.5,
                    kw_windows: 0,
                    enable_rcm_reorder: false,
                };
                let r_seq = run_single_trial(&prep, &cfg, 0, 313, None, false, false).unwrap();
                let pool2 = rayon::ThreadPoolBuilder::new()
                    .num_threads(2)
                    .build()
                    .unwrap();
                let r_pool2 =
                    pool2.install(|| run_single_trial(&prep, &cfg, 0, 313, None, false, true)).unwrap();
                let pool4 = rayon::ThreadPoolBuilder::new()
                    .num_threads(4)
                    .build()
                    .unwrap();
                let r_pers4 =
                    pool4.install(|| run_single_trial(&prep, &cfg, 0, 313, None, false, true)).unwrap();

                assert_eq!(r_seq.best_cut, r_pool2.best_cut);
                assert_eq!(r_seq.best_bits, r_pool2.best_bits);
                assert_eq!(r_seq.state_fingerprint, r_pool2.state_fingerprint);
                assert_eq!(r_seq.pass_stats, r_pool2.pass_stats);

                assert_eq!(r_seq.best_cut, r_pers4.best_cut);
                assert_eq!(r_seq.best_bits, r_pers4.best_bits);
                assert_eq!(r_seq.state_fingerprint, r_pers4.state_fingerprint);
                assert_eq!(r_seq.pass_stats, r_pers4.pass_stats);
                assert_eq!(r_seq.checkpoints.len(), r_pers4.checkpoints.len());
                for (ca, cb) in r_seq.checkpoints.iter().zip(r_pers4.checkpoints.iter()) {
                    assert_eq!(ca.sweep, cb.sweep);
                    assert_eq!(ca.best_cut_post_dynamics, cb.best_cut_post_dynamics);
                    assert_eq!(ca.best_cut_post_rgcx, cb.best_cut_post_rgcx);
                }
                assert_eq!(r_seq.best_cut, g.calculate_cut_bits(&r_seq.best_bits));
                if quench {
                    assert_local_min(g, &r_seq.best_bits);
                }
            }
        }
    }
}

#[test]
fn review_item1_and_6_graph_id_validation_and_s1_csri8_pm2_parity() {
    let n = 64usize;
    let mut edges_pm2 = Vec::new();
    for i in 0..n as u32 {
        edges_pm2.push((i, (i + 1) % (n as u32), if i % 2 == 0 { 2 } else { -2 }));
        edges_pm2.push((i, (i + 7) % (n as u32), if i % 3 == 0 { -2 } else { 2 }));
    }
    let g_pm2 = Graph::from_edges_csr(n, edges_pm2).unwrap();
    let vc_pm2 = VertexColoring::compute(&g_pm2);
    assert_eq!(vc_pm2.graph_id(), g_pm2.graph_id());
    assert_eq!(vc_pm2.num_nodes(), n);

    let s1_pm2_owned = S1ColorGraph::from_graph(&g_pm2, &vc_pm2);
    let s1_pm2_ref = S1ColorGraph::from_graph_ref(&g_pm2, &vc_pm2);
    assert!(s1_pm2_ref.is_borrowed_csr());
    assert_eq!(s1_pm2_ref.heap_bytes(), g_pm2.num_edges() * 2);
    assert_eq!(s1_pm2_ref.graph_id(), g_pm2.graph_id());
    assert_eq!(s1_pm2_owned.graph_id(), g_pm2.graph_id());

    let seeds8: [u64; 8] = std::array::from_fn(|k| 100 + k as u64);
    let seeds16: [u64; 16] = std::array::from_fn(|k| 100 + k as u64);
    let alpha = 1.75_f64.to_radians();

    let mut w8_o = S1StateW8::new(n, &seeds8);
    let mut w8_r = S1StateW8::new(n, &seeds8);
    w8_o.step_sweeps(&s1_pm2_owned, 24, alpha);
    w8_r.step_sweeps_with_graph(&s1_pm2_ref, &g_pm2, &vc_pm2, 24, alpha);
    let mut p8_o = vec![vec![0u16; n]; 8];
    let mut p8_r = vec![vec![0u16; n]; 8];
    {
        let mut so: Vec<&mut [u16]> = p8_o.iter_mut().map(|v| v.as_mut_slice()).collect();
        let mut sr: Vec<&mut [u16]> = p8_r.iter_mut().map(|v| v.as_mut_slice()).collect();
        w8_o.unpack_into(&mut so);
        w8_r.unpack_into(&mut sr);
    }
    assert_eq!(p8_o, p8_r);

    let mut w16_o = S1StateW16::new(n, &seeds16);
    let mut w16_r = S1StateW16::new(n, &seeds16);
    w16_o.step_sweeps(&s1_pm2_owned, 24, alpha);
    w16_r.step_sweeps_with_graph(&s1_pm2_ref, &g_pm2, &vc_pm2, 24, alpha);
    let mut p16_o = vec![vec![0u16; n]; 16];
    let mut p16_r = vec![vec![0u16; n]; 16];
    {
        let mut so: Vec<&mut [u16]> = p16_o.iter_mut().map(|v| v.as_mut_slice()).collect();
        let mut sr: Vec<&mut [u16]> = p16_r.iter_mut().map(|v| v.as_mut_slice()).collect();
        w16_o.unpack_into(&mut so);
        w16_r.unpack_into(&mut sr);
    }
    assert_eq!(p16_o, p16_r);

    let g1 = build_sparse_csr_graph(48, 140, 200, 150, 1001);
    let g2 = build_sparse_csr_graph(48, 140, 200, 150, 1002);
    assert_ne!(g1.graph_id(), g2.graph_id());
    assert_eq!(g1.num_nodes(), g2.num_nodes());
    assert_eq!(g1.num_edges(), g2.num_edges());
    let vc1 = VertexColoring::compute(&g1);
    let vc2 = VertexColoring::compute(&g2);
    let prof1 = GraphProfile::analyze(&g1, &vc1);

    assert!(PreparedSolver::build_with_rcm(
        g1.clone(),
        vc2.clone(),
        prof1,
        KernelKind::S1,
        None,
        false
    )
    .is_err());

    let s1_1_owned = S1ColorGraph::from_graph(&g1, &vc1);
    let s1_1_ref = S1ColorGraph::from_graph_ref(&g1, &vc1);
    let s3_1_owned = S3ColorGraph::from_graph(&g1, &vc1);
    let s3_1_ref = S3ColorGraph::from_graph_ref(&g1, &vc1);
    let s3_2_owned = S3ColorGraph::from_graph(&g2, &vc2);
    let s3_2_ref = S3ColorGraph::from_graph_ref(&g2, &vc2);
    let mg_1_owned = GeneralMetropolisGraph::from_graph(&g1, &vc1);
    let mg_1_ref = GeneralMetropolisGraph::from_graph_ref(&g1, &vc1);

    let fcfg = S3FastConfig {
        replicas: 8,
        sweeps: 16,
        warmup_sweeps: 8,
        interval: 8,
        alpha_deg: 0.01,
        retraction: S3RetractionMode::Projective,
        no_rgcx: false,
        pair_schedule: PairSchedule::Butterfly2,
        s3_random_cuts: 4,
        seed: 7,
        cores: 1,
    };
    assert!(solve_s3_f32_w8(&g1, &vc2, &fcfg).is_err());
    assert!(solve_s3_f32_w8_with_color_graph(&g1, &s3_2_owned, &fcfg).is_err());
    assert!(solve_s3_f32_w8_with_ref_and_target(&g1, &vc1, &s3_2_ref, &fcfg, None, false).is_err());
    assert!(solve_s3_f32_w8_with_ref_and_target(&g1, &vc2, &s3_1_ref, &fcfg, None, false).is_err());
    assert!(
        solve_s3_f32_w8_in_current_pool_with_ref_and_target(&g1, &vc2, &s3_1_ref, &fcfg, None, false)
            .is_err()
    );

    assert!(catch_unwind(AssertUnwindSafe(|| {
        let mut st = S1StateW8::new(48, &seeds8);
        st.step_sweeps_with_graph(&s1_1_owned, &g2, &vc2, 1, 0.01);
    }))
    .is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| {
        let mut st = S1StateW8::new(48, &seeds8);
        st.step_sweeps_with_graph(&s1_1_ref, &g1, &vc2, 1, 0.01);
    }))
    .is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| {
        let mut st = S1StateW16::new(48, &seeds16);
        st.step_sweeps_with_graph(&s1_1_ref, &g2, &vc1, 1, 0.01);
    }))
    .is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| {
        let mut st = S3StateF32W8::new(48, &seeds8);
        st.step_sweeps_with_mode_and_graph(
            &s3_1_owned,
            &g2,
            &vc2,
            1,
            0.01,
            S3RetractionMode::Projective,
        );
    }))
    .is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| {
        let mut st = S3StateF32W8::new(48, &seeds8);
        st.step_sweeps_with_mode_and_graph(
            &s3_1_ref,
            &g1,
            &vc2,
            1,
            0.01,
            S3RetractionMode::Projective,
        );
    }))
    .is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| {
        let mut st = S3StateF64W4::new(48, &[1, 2, 3, 4]);
        st.step_sweeps_with_graph(&s3_1_ref, &g2, &vc2, 1, 0.01);
    }))
    .is_err());

    let bits = vec![0u64; g1.num_words()];
    assert!(catch_unwind(AssertUnwindSafe(|| {
        let mut h = Vec::new();
        mg_1_owned.init_local_fields_with_graph(&g2, &bits, &mut h);
    }))
    .is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| {
        let mut h = vec![0i64; 48];
        let mut b = bits.clone();
        let mut rng = FastXoshiro256Pp::seed_from_u64(1);
        mg_1_ref.run_sweeps_with_fields_and_graph(&g1, &vc2, &mut b, &mut h, &mut rng, 1.0, 1);
    }))
    .is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| {
        let mut h = vec![0i64; 48];
        let mut b = bits.clone();
        let mut rng = FastXoshiro256Pp::seed_from_u64(1);
        mg_1_ref.run_sweeps_schedule_with_fields_and_graph(
            &g2, &vc2, &mut b, &mut h, &mut rng, 2.0, 0.5, 0, 10, 1,
        );
    }))
    .is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| {
        let mut h = vec![0i64; 48];
        let mut b = bits.clone();
        mg_1_ref.quench_with_fields_and_graph(&g1, &vc2, &mut b, &mut h);
    }))
    .is_err());
}

#[test]
fn review_item4_and_6_msc_pack_unpack_par_non_multiple_of_64_and_large_par_sub() {
    let build_rect_bipartite_torus = |w: usize, h: usize, seed: u64| -> Graph {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let n = w * h;
        let mut edges = Vec::with_capacity(2 * n);
        for y in 0..h {
            let ny = (y + 1) % h;
            for x in 0..w {
                let nx = (x + 1) % w;
                let u = y * w + x;
                let r = y * w + nx;
                let d = ny * w + x;
                for v in [r, d] {
                    let wt = if rng.random_bool(0.5) { 1i32 } else { -1i32 };
                    let (a, b) = if u < v {
                        (u as u32, v as u32)
                    } else {
                        (v as u32, u as u32)
                    };
                    edges.push((a, b, wt));
                }
            }
        }
        Graph::from_edges(n, edges).unwrap()
    };

    let (n_sq, e_sq) = generate_torus_edges(TorusDim::D2, 92, 401).unwrap();
    assert_eq!(n_sq, 8464);
    let g_sq = Graph::from_edges(n_sq, e_sq).unwrap();
    assert!(g_sq.num_words() >= 128);

    let g_rect = build_rect_bipartite_torus(92, 90, 402);
    assert_eq!(g_rect.num_nodes(), 8280);
    assert_ne!(g_rect.num_nodes() % 64, 0);
    assert!(g_rect.num_words() >= 128);

    for g in [&g_sq, &g_rect] {
        let msc_g = MscBipartiteGraph::try_from_graph(g).unwrap();
        let num_words = g.num_words();
        let last_mask = g.last_word_mask();
        for &count in &[32usize, 64] {
            let reps_init: Vec<RgcxReplica<()>> = (0..count)
                .map(|idx| {
                    let mut rng = FastXoshiro256Pp::seed_from_u64(5000 + idx as u64);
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

            let mut st_seq = MscBatchState::new(&msc_g, 909);
            let mut st_par = MscBatchState::new(&msc_g, 909);
            st_seq.pack_from_replicas_par(&msc_g, num_words, &reps_init, false);
            st_par.pack_from_replicas_par(&msc_g, num_words, &reps_init, true);
            let c_seq = st_seq.evaluate_cuts(&msc_g, false);
            let c_par = st_par.evaluate_cuts(&msc_g, true);
            assert_eq!(c_seq, c_par);

            let mut out_seq: Vec<RgcxReplica<()>> = (0..count)
                .map(|_| RgcxReplica::new(vec![0u64; num_words], 0, ()))
                .collect();
            let mut out_par = out_seq.clone();
            st_seq.unpack_to_replicas_par(&msc_g, num_words, &mut out_seq, false);
            st_par.unpack_to_replicas_par(&msc_g, num_words, &mut out_par, true);
            for i in 0..count {
                assert_eq!(out_seq[i].bits(), reps_init[i].bits());
                assert_eq!(out_par[i].bits(), reps_init[i].bits());
                assert_eq!(c_seq[i], g.calculate_cut_bits(reps_init[i].bits()));
            }
        }
    }

    let vc_sq = VertexColoring::compute(&g_sq);
    let prof_sq = GraphProfile::analyze(&g_sq, &vc_sq);
    let prep_sq = PreparedSolver::build_with_rcm(
        g_sq.clone(),
        vc_sq,
        prof_sq,
        KernelKind::MetropolisMsc,
        None,
        false,
    )
    .unwrap();
    let cfg_sq = SolveConfig {
        kernel: KernelKind::MetropolisMsc,
        s3_dynamics: S3Dynamics::Auto,
        replicas: 128,
        sweeps: 8,
        warmup_sweeps: 4,
        interval: 4,
        alpha_deg: 1.5,
        temperature: 1.2,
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
    let seq_sq = run_single_trial(&prep_sq, &cfg_sq, 0, 21, None, false, false).unwrap();
    let pool4 = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let par_sq = pool4.install(|| run_single_trial(&prep_sq, &cfg_sq, 0, 21, None, false, true)).unwrap();
    assert_eq!(seq_sq.best_cut, par_sq.best_cut);
    assert_eq!(seq_sq.best_bits, par_sq.best_bits);
    assert_eq!(seq_sq.state_fingerprint, par_sq.state_fingerprint);
    assert_eq!(seq_sq.best_cut, g_sq.calculate_cut_bits(&seq_sq.best_bits));
}

#[test]
fn review_item3_5_6_7_9_s3_batch_ro_over_4096_s1_partial_warm_start_and_ram_guards() {
    let n_big = 4200usize;
    let mut edges_big = Vec::with_capacity(n_big * 2);
    for i in 0..n_big as u32 {
        edges_big.push((i, (i + 1) % (n_big as u32), if i % 2 == 0 { 2 } else { -1 }));
        edges_big.push((i, (i + 13) % (n_big as u32), if i % 3 == 0 { -2 } else { 1 }));
    }
    let g_zero = Graph::from_edges_csr(n_big, edges_big.clone()).unwrap();
    let fields_big: Vec<i32> = (0..n_big).map(|i| ((i % 5) as i32) - 2).collect();
    let g_field = Graph::from_edges_and_fields_csr(n_big, edges_big, fields_big).unwrap();

    for g in [&g_zero, &g_field] {
        let vc = VertexColoring::compute(g);
        let prof = GraphProfile::analyze(g, &vc);
        let prep =
            PreparedSolver::build_with_rcm(g.clone(), vc.clone(), prof, KernelKind::S3, None, false)
                .unwrap();
        for &rc in &[4usize, 10] {
            let cfg = SolveConfig {
                kernel: KernelKind::S3,
                s3_dynamics: S3Dynamics::Auto,
                replicas: 16,
                sweeps: 8,
                warmup_sweeps: 8,
                interval: 8,
                alpha_deg: 0.5,
                temperature: 0.46,
                temp_final: None,
                quench: false,
                no_rgcx: true,
                s3_random_cuts: rc,
                pair_schedule: PairSchedule::Butterfly2,
                certify_torus: false,
                certify_attempts: 1,
                warm_start_mwpm: false,
                warm_start_jitter_deg: 5.0,
                warm_start_random_frac: 0.5,
                kw_windows: 0,
                enable_rcm_reorder: false,
            };
            let s1 = run_single_trial(&prep, &cfg, 0, 77, None, false, false).unwrap();
            let s4 = run_single_trial(&prep, &cfg, 0, 77, None, false, true).unwrap();
            assert_eq!(s1.best_cut, s4.best_cut);
            assert_eq!(s1.best_bits, s4.best_bits);
            assert_eq!(s1.state_fingerprint, s4.state_fingerprint);
            assert_eq!(s1.best_cut, g.calculate_cut_bits(&s1.best_bits));

            let fcfg_r1_c1 = S3FastConfig {
                replicas: 1,
                sweeps: 4,
                warmup_sweeps: 4,
                interval: 4,
                alpha_deg: 0.5,
                retraction: S3RetractionMode::Projective,
                no_rgcx: true,
                pair_schedule: PairSchedule::Butterfly2,
                s3_random_cuts: rc,
                seed: 77,
                cores: 1,
            };
            let mut fcfg_r1_c4 = fcfg_r1_c1.clone();
            fcfg_r1_c4.cores = 4;
            let r1_c1 = solve_s3_f32_w8(g, &vc, &fcfg_r1_c1).unwrap();
            let r1_c4 = solve_s3_f32_w8(g, &vc, &fcfg_r1_c4).unwrap();
            assert_eq!(r1_c1.cores, 1);
            assert_eq!(r1_c4.cores, 2);
            assert_eq!(r1_c1.best_cut, r1_c4.best_cut);
            assert_eq!(r1_c1.best_bits, r1_c4.best_bits);
        }
    }

    let ws_rc4 = estimate_s3_f32_working_set_bytes(100_000, false, 16, false, 4, 4);
    let ws_rc10 = estimate_s3_f32_working_set_bytes(100_000, false, 16, false, 10, 4);
    assert_eq!(ws_rc10 - ws_rc4, 4 * 100_000 * (9 - 2) + 4 * 32 * (10 - 4));

    let ws_huge_w1 = estimate_s3_f32_working_set_bytes(20_000_000, true, 16, false, 10, 1);
    let ws_huge_w8 = estimate_s3_f32_working_set_bytes(20_000_000, true, 16, false, 10, 8);
    assert!(ws_huge_w8 > TRIAL_RAM_BUDGET_BYTES);
    assert!(ws_huge_w8 > ws_huge_w1);

    let (n_s1, e_s1) = generate_torus_edges(TorusDim::D2, 8, 5).unwrap();
    let g_s1 = Graph::from_edges(n_s1, e_s1).unwrap();
    let vc_s1 = VertexColoring::compute(&g_s1);
    let prof_s1 = GraphProfile::analyze(&g_s1, &vc_s1);
    let prep_s1 = PreparedSolver::build_with_rcm(
        g_s1.clone(),
        vc_s1.clone(),
        prof_s1.clone(),
        KernelKind::S1,
        None,
        false,
    )
    .unwrap();
    let mut cfg_s1_norgcx = SolveConfig {
        kernel: KernelKind::S1,
        s3_dynamics: S3Dynamics::Auto,
        replicas: 16,
        sweeps: 16,
        warmup_sweeps: 16,
        interval: 16,
        alpha_deg: 2.0,
        temperature: 0.46,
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
    };
    assert_eq!(prep_s1.max_inside_parallelism(&cfg_s1_norgcx), 1);
    let rep_s1_cap = run_solve_batch(
        g_s1.clone(),
        vc_s1.clone(),
        prof_s1.clone(),
        cfg_s1_norgcx.clone(),
        BatchRunOptions {
            trials: 1,
            seed: 1,
            cores: 8,
            parallel_mode: ParallelMode::Inside,
            target_cut: None,
            stop_on_target: false,
            emit_spins: false,
        },
    )
    .unwrap();
    assert_eq!(rep_s1_cap.cores_effective, 1);

    cfg_s1_norgcx.replicas = 32;
    assert_eq!(prep_s1.max_inside_parallelism(&cfg_s1_norgcx), 2);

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
    let (g_ws, repair) = found.expect("non-direct 8x8 torus");
    let vc_ws = VertexColoring::compute(&g_ws);
    let prof_ws = GraphProfile::analyze(&g_ws, &vc_ws);
    let prep_ws = PreparedSolver::build_with_rcm(
        g_ws.clone(),
        vc_ws.clone(),
        prof_ws,
        KernelKind::S1,
        Some(repair.clone()),
        false,
    )
    .unwrap();
    let s1_ws_graph = S1ColorGraph::from_graph(&g_ws, &vc_ws);
    let n_ws = g_ws.num_nodes();

    for &(replicas, rand_frac, width) in &[(32usize, 0.7_f64, 16usize), (24usize, 0.55_f64, 8usize)] {
        let n_warm = (((1.0 - rand_frac) * (replicas as f64)).round() as usize).min(replicas);
        assert_ne!(n_warm % width, 0);
        let cfg_ws = SolveConfig {
            kernel: KernelKind::S1,
            s3_dynamics: S3Dynamics::Auto,
            replicas,
            sweeps: 4,
            warmup_sweeps: 4,
            interval: 4,
            alpha_deg: 2.0,
            temperature: 0.46,
            temp_final: None,
            quench: false,
            no_rgcx: true,
            s3_random_cuts: 4,
            pair_schedule: PairSchedule::Butterfly2,
            certify_torus: false,
            certify_attempts: 1,
            warm_start_mwpm: true,
            warm_start_jitter_deg: 0.0,
            warm_start_random_frac: rand_frac,
            kw_windows: 0,
            enable_rcm_reorder: false,
        };
        let trial_seed = 4242u64;
        let res_actual = run_single_trial(&prep_ws, &cfg_ws, 0, trial_seed, None, false, false).unwrap();

        let mut all_phases: Vec<Vec<u16>> = Vec::with_capacity(replicas);
        if width == 16 {
            for b in 0..(replicas / 16) {
                let seeds: [u64; 16] =
                    std::array::from_fn(|l| trial_seed.wrapping_add((b * 16 + l) as u64));
                let st = S1StateW16::new(n_ws, &seeds);
                let mut bufs = vec![vec![0u16; n_ws]; 16];
                {
                    let mut sl: Vec<&mut [u16]> =
                        bufs.iter_mut().map(|v| v.as_mut_slice()).collect();
                    st.unpack_into(&mut sl);
                }
                all_phases.extend(bufs);
            }
        } else {
            for b in 0..(replicas / 8) {
                let seeds: [u64; 8] =
                    std::array::from_fn(|l| trial_seed.wrapping_add((b * 8 + l) as u64));
                let st = S1StateW8::new(n_ws, &seeds);
                let mut bufs = vec![vec![0u16; n_ws]; 8];
                {
                    let mut sl: Vec<&mut [u16]> =
                        bufs.iter_mut().map(|v| v.as_mut_slice()).collect();
                    st.unpack_into(&mut sl);
                }
                all_phases.extend(bufs);
            }
        }
        for (idx, phase_vec) in all_phases.iter_mut().take(n_warm).enumerate() {
            let (sx, sy) = warm_start_seam_coords(
                repair.width(),
                repair.height(),
                repair.winding(),
                idx,
                n_warm,
            );
            let bits = project_mwpm_seam_spins(&repair, sx, sy);
            for (u, slot) in phase_vec.iter_mut().enumerate() {
                let bit = (bits[u >> 6] >> (u & 63)) & 1;
                *slot = if bit != 0 { 0x4000 } else { 0xC000 };
            }
        }
        let mut best_ref_cut = i64::MIN;
        let mut best_ref_bits = vec![0u64; g_ws.num_words()];
        let alpha_rad = cfg_ws.alpha_deg.to_radians();
        if width == 16 {
            for b in 0..(replicas / 16) {
                let seeds: [u64; 16] = [0u64; 16];
                let mut st = S1StateW16::new(n_ws, &seeds);
                let src: [&[u16]; 16] = std::array::from_fn(|l| all_phases[b * 16 + l].as_slice());
                st.pack_from(&src);
                st.step_sweeps(&s1_ws_graph, 4, alpha_rad);
                let mut p_out = vec![vec![0u16; n_ws]; 16];
                let mut b_out = vec![vec![0u64; g_ws.num_words()]; 16];
                let cuts = {
                    let mut p_sl: [&mut [u16]; 16] = p_out
                        .iter_mut()
                        .map(|v| v.as_mut_slice())
                        .collect::<Vec<_>>()
                        .try_into()
                        .unwrap();
                    let mut b_sl: [&mut [u64]; 16] = b_out
                        .iter_mut()
                        .map(|v| v.as_mut_slice())
                        .collect::<Vec<_>>()
                        .try_into()
                        .unwrap();
                    st.align_and_binarize_bisector64(&g_ws, &mut p_sl, &mut b_sl)
                };
                for (l, &c) in cuts.iter().enumerate() {
                    if c > best_ref_cut {
                        best_ref_cut = c;
                        best_ref_bits.clone_from(&b_out[l]);
                    }
                }
            }
        } else {
            for b in 0..(replicas / 8) {
                let seeds: [u64; 8] = [0u64; 8];
                let mut st = S1StateW8::new(n_ws, &seeds);
                let src: [&[u16]; 8] = std::array::from_fn(|l| all_phases[b * 8 + l].as_slice());
                st.pack_from(&src);
                st.step_sweeps(&s1_ws_graph, 4, alpha_rad);
                let mut p_out = vec![vec![0u16; n_ws]; 8];
                let mut b_out = vec![vec![0u64; g_ws.num_words()]; 8];
                let cuts = {
                    let mut p_sl: [&mut [u16]; 8] = p_out
                        .iter_mut()
                        .map(|v| v.as_mut_slice())
                        .collect::<Vec<_>>()
                        .try_into()
                        .unwrap();
                    let mut b_sl: [&mut [u64]; 8] = b_out
                        .iter_mut()
                        .map(|v| v.as_mut_slice())
                        .collect::<Vec<_>>()
                        .try_into()
                        .unwrap();
                    st.align_and_binarize_bisector64(&g_ws, &mut p_sl, &mut b_sl)
                };
                for (l, &c) in cuts.iter().enumerate() {
                    if c > best_ref_cut {
                        best_ref_cut = c;
                        best_ref_bits.clone_from(&b_out[l]);
                    }
                }
            }
        }
        assert_eq!(res_actual.best_cut, best_ref_cut);
        assert_eq!(res_actual.best_bits, best_ref_bits);
    }
}

#[test]
fn soundness_guards_c1_c3_s5_s7_s12() {
    use phaseloom::kw_window::solve_kw_from_repair_with_warm;
    use phaseloom::solver::check_trial_ram_budget;

    let (n4, e4_a) = generate_torus_edges(TorusDim::D2, 4, 11).unwrap();
    let g4_a = Graph::from_edges(n4, e4_a).unwrap();
    let e4_pos: Vec<(u32, u32, i32)> = generate_torus_edges(TorusDim::D2, 4, 11)
        .unwrap()
        .1
        .into_iter()
        .map(|(u, v, _)| (u, v, 1))
        .collect();
    let g4_pos = Graph::from_edges(n4, e4_pos).unwrap();
    let (_, repair_a) = certify_torus_graph(&g4_a, 1, 11, true).unwrap().unwrap();
    let (_, repair_pos) = certify_torus_graph(&g4_pos, 1, 11, true).unwrap().unwrap();
    assert!(repair_pos.is_certified());
    assert_eq!(repair_pos.upper_bound(), 32);
    let ok_pos = solve_kw_from_repair_with_warm(&g4_pos, &repair_pos, None, 0, 1).unwrap();
    assert!(ok_pos.certified_optimal);
    assert_eq!(ok_pos.best_cut, 32);
    assert!(solve_kw_from_repair_with_warm(&g4_pos, &repair_a, None, 0, 1).is_err());

    let vc_pos = VertexColoring::compute(&g4_pos);
    let prof_pos = GraphProfile::analyze(&g4_pos, &vc_pos);
    assert!(PreparedSolver::build_with_rcm(
        g4_pos.clone(),
        vc_pos.clone(),
        prof_pos.clone(),
        KernelKind::S1,
        Some(repair_a),
        false,
    )
    .is_err());

    let n_huge = 100_000_000usize;
    let r_huge = 128usize;
    let rc_huge = 16usize;
    let ws_norgcx_a =
        estimate_s3_f32_working_set_bytes(n_huge, false, r_huge, true, rc_huge, 1);
    let ws_norgcx_b =
        estimate_s3_f32_working_set_bytes(n_huge, false, r_huge, true, rc_huge + 4, 1);
    let expected_chunks = n_huge.div_ceil(4096);
    assert_eq!(ws_norgcx_b - ws_norgcx_a, 8 * 32 * 4);
    assert!(ws_norgcx_a > expected_chunks * (272 + 640));
    assert!(ws_norgcx_a > TRIAL_RAM_BUDGET_BYTES);
    assert!(check_trial_ram_budget(ws_norgcx_a, TRIAL_RAM_BUDGET_BYTES, false).is_err());
    assert_eq!(
        check_trial_ram_budget(ws_norgcx_a, TRIAL_RAM_BUDGET_BYTES, true).unwrap(),
        1
    );
    let mut small_ws_norgcx =
        estimate_s3_f32_working_set_bytes(4096, false, 8, true, 4, 1);
    let base_expected = 9 * 64 * 8 + 8 * 4096 * 16 + 8 * (4096 * 2 + 64 * 8) + 8 * 4 * 32 + (272 + 640);
    assert_eq!(small_ws_norgcx, base_expected);
    small_ws_norgcx = estimate_s3_f32_working_set_bytes(4097, false, 8, true, 4, 1);
    let base_4097 = 9 * 65 * 8 + 8 * 4097 * 16 + 8 * (4097 * 2 + 65 * 8) + 8 * 4 * 32 + 2 * (272 + 640);
    assert_eq!(small_ws_norgcx, base_4097);

    let cfg_zero = SolveConfig {
        kernel: KernelKind::S1,
        s3_dynamics: S3Dynamics::Auto,
        replicas: 16,
        sweeps: 0,
        warmup_sweeps: 0,
        interval: 4,
        alpha_deg: 2.0,
        temperature: 0.46,
        temp_final: None,
        quench: false,
        no_rgcx: true,
        s3_random_cuts: 4,
        pair_schedule: PairSchedule::Butterfly2,
        certify_torus: false,
        certify_attempts: 1,
        warm_start_mwpm: false,
        warm_start_jitter_deg: 0.0,
        warm_start_random_frac: 0.5,
        kw_windows: 0,
        enable_rcm_reorder: false,
    };
    assert!(cfg_zero.validate().is_err());
    for kernel in [KernelKind::S1, KernelKind::S3, KernelKind::MetropolisMsc] {
        let mut c = cfg_zero.clone();
        c.kernel = kernel;
        c.replicas = kernel.lane_width().max(16);
        assert!(PreparedSolver::prepare(
            g4_pos.clone(),
            vc_pos.clone(),
            prof_pos.clone(),
            &c,
            None,
        )
        .is_err());
        let prep = PreparedSolver::build_with_rcm(
            g4_pos.clone(),
            vc_pos.clone(),
            prof_pos.clone(),
            kernel,
            None,
            false,
        )
        .unwrap();
        assert!(run_single_trial(&prep, &c, 0, 1, None, false, false).is_err());
    }

    let vc_a = VertexColoring::compute(&g4_a);
    let mut cfg_ok = cfg_zero;
    cfg_ok.sweeps = 4;
    assert!(run_solve_batch(
        g4_pos.clone(),
        vc_a.clone(),
        prof_pos.clone(),
        cfg_ok,
        BatchRunOptions {
            trials: 1,
            seed: 1,
            cores: 1,
            parallel_mode: ParallelMode::Inside,
            target_cut: None,
            stop_on_target: false,
            emit_spins: false,
        },
    )
    .is_err());

    let g4_pos_for_prof = g4_pos.clone();
    let vc_a_for_prof = vc_a;
    let prof_panic = std::panic::catch_unwind(move || {
        GraphProfile::analyze(&g4_pos_for_prof, &vc_a_for_prof);
    });
    assert!(prof_panic.is_err());

    let msc_a = MscBipartiteGraph::try_from_graph(&g4_a).unwrap();
    let msc_panic = std::panic::catch_unwind(move || {
        let mut bits = vec![0u64; g4_pos.num_words()];
        let _ = msc_a.quench_single_bits(&g4_pos, &mut bits);
    });
    assert!(msc_panic.is_err());
}

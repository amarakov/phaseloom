use phaseloom::graph::{generate_torus_edges, Graph, TorusDim, VertexColoring};
use phaseloom::profile::{GraphProfile, KernelKind, SolveConfig};
use phaseloom::rgcx::PairSchedule;
use phaseloom::solver::{run_single_trial, PreparedSolver};
use phaseloom::torus_cert::certify_torus_graph_with_dims;

fn base_cfg(kernel: KernelKind, replicas: usize, no_rgcx: bool) -> SolveConfig {
    SolveConfig {
        kernel,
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
    }
}

fn build_field_graph(n: usize) -> Graph {
    let mut edges = Vec::with_capacity(n * 2);
    for i in 0..n {
        let j1 = (i + 1) % n;
        let j2 = (i + 5) % n;
        let (u1, v1) = if i < j1 { (i, j1) } else { (j1, i) };
        let (u2, v2) = if i < j2 { (i, j2) } else { (j2, i) };
        edges.push((u1 as u32, v1 as u32, if i % 2 == 0 { 3 } else { -2 }));
        edges.push((u2 as u32, v2 as u32, if i % 3 == 0 { -4 } else { 2 }));
    }
    let fields: Vec<i32> = (0..n).map(|i| ((i % 5) as i32) - 2).collect();
    Graph::from_edges_and_fields(n, edges, fields).unwrap()
}

#[test]
fn s1_no_rgcx_parity_w8_w16_field_and_unfielded_seq_and_par() {
    let (n, edges) = generate_torus_edges(TorusDim::D2, 9, 17).unwrap();
    let g_torus = Graph::from_edges(n, edges).unwrap();
    let vc_torus = VertexColoring::compute(&g_torus);
    let prof_torus = GraphProfile::analyze(&g_torus, &vc_torus);
    let prep_torus = PreparedSolver::build_with_rcm(
        g_torus.clone(),
        vc_torus,
        prof_torus,
        KernelKind::S1,
        None,
        false,
    )
    .unwrap();

    let g_field = build_field_graph(73);
    let vc_field = VertexColoring::compute(&g_field);
    let prof_field = GraphProfile::analyze(&g_field, &vc_field);
    let prep_field = PreparedSolver::build_with_rcm(
        g_field.clone(),
        vc_field,
        prof_field,
        KernelKind::S1,
        None,
        false,
    )
    .unwrap();

    let pool2 = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let pool4 = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();

    for (prep, g) in [(&prep_torus, &g_torus), (&prep_field, &g_field)] {
        for &r in &[8usize, 16, 24, 32] {
            let mut cfg_ro = base_cfg(KernelKind::S1, r, true);
            let mut cfg_ref = base_cfg(KernelKind::S1, r, false);
            cfg_ro.sweeps = 16;
            cfg_ref.sweeps = 16;

            let ro_seq = run_single_trial(prep, &cfg_ro, 0, 101, Some(i64::MIN), true, false);
            let ref_seq = run_single_trial(prep, &cfg_ref, 0, 101, Some(i64::MIN), true, false);
            assert_eq!(ro_seq.rgcx_calls, 0);
            assert_eq!(ref_seq.rgcx_calls, 0);
            assert_eq!(ro_seq.best_cut, ref_seq.best_cut);
            assert_eq!(ro_seq.best_bits, ref_seq.best_bits);
            assert_eq!(ro_seq.state_fingerprint, ref_seq.state_fingerprint);
            assert_eq!(ro_seq.best_cut, g.calculate_cut_bits(&ro_seq.best_bits));
            assert_eq!(
                ro_seq.checkpoints[0].best_cut_post_dynamics,
                ref_seq.checkpoints[0].best_cut_post_dynamics
            );

            let ro_par = pool4.install(|| {
                run_single_trial(prep, &cfg_ro, 0, 101, Some(i64::MIN), true, true)
            });
            assert_eq!(ro_par.best_cut, ro_seq.best_cut);
            assert_eq!(ro_par.best_bits, ro_seq.best_bits);
            assert_eq!(ro_par.state_fingerprint, ro_seq.state_fingerprint);

            let cfg_multi = base_cfg(KernelKind::S1, r, true);
            let m_seq = run_single_trial(prep, &cfg_multi, 0, 202, None, false, false);
            let m_p2 =
                pool2.install(|| run_single_trial(prep, &cfg_multi, 0, 202, None, false, true));
            let m_p4 =
                pool4.install(|| run_single_trial(prep, &cfg_multi, 0, 202, None, false, true));
            assert_eq!(m_seq.rgcx_calls, 0);
            assert_eq!(m_seq.timing.rgcx_s, 0.0);
            assert_eq!(m_seq.best_cut, m_p2.best_cut);
            assert_eq!(m_seq.best_bits, m_p2.best_bits);
            assert_eq!(m_seq.state_fingerprint, m_p2.state_fingerprint);
            assert_eq!(m_seq.best_cut, m_p4.best_cut);
            assert_eq!(m_seq.best_bits, m_p4.best_bits);
            assert_eq!(m_seq.state_fingerprint, m_p4.state_fingerprint);
            assert_eq!(m_seq.checkpoints.len(), m_p4.checkpoints.len());
            for (c0, c1) in m_seq.checkpoints.iter().zip(m_p4.checkpoints.iter()) {
                assert_eq!(c0.sweep, c1.sweep);
                assert_eq!(c0.best_cut_post_dynamics, c1.best_cut_post_dynamics);
                assert_eq!(c0.best_cut_post_rgcx, c1.best_cut_post_rgcx);
            }
        }
    }
}

#[test]
fn s1_no_rgcx_warm_start_torus_and_kw_seed_parity() {
    let l = 8usize;
    let (n, edges) = generate_torus_edges(TorusDim::D2, l, 31).unwrap();
    let g = Graph::from_edges(n, edges).unwrap();
    let vc = VertexColoring::compute(&g);
    let prof = GraphProfile::analyze(&g, &vc);
    let (_, repair, _) = certify_torus_graph_with_dims(&g, Some((l, l)), 1, 7, false, 1, false)
        .unwrap()
        .expect("torus repair");

    let mut kw_bits = vec![0u64; g.num_words()];
    kw_bits[0] = 0xA55A_1234_5678_9ABCu64 & g.last_word_mask();

    let prep_ws = PreparedSolver::build_with_rcm(
        g.clone(),
        vc.clone(),
        prof.clone(),
        KernelKind::S1,
        Some(repair.clone()),
        false,
    )
    .unwrap()
    .with_kw_seed(Some(kw_bits.clone()));

    let prep_ws_no_kw = PreparedSolver::build_with_rcm(
        g.clone(),
        vc.clone(),
        prof.clone(),
        KernelKind::S1,
        Some(repair),
        false,
    )
    .unwrap();

    let prep_kw_only =
        PreparedSolver::build_with_rcm(g.clone(), vc, prof, KernelKind::S1, None, false)
            .unwrap()
            .with_kw_seed(Some(kw_bits));

    let pool4 = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();

    for (prep, use_mwpm) in [
        (&prep_ws, true),
        (&prep_ws_no_kw, true),
        (&prep_kw_only, false),
    ] {
        for &r in &[8usize, 16, 24, 32] {
            for &frac in &[0.0_f64, 0.5, 0.75] {
                for &jitter in &[0.0_f64, 5.0] {
                    let mut cfg_ro = base_cfg(KernelKind::S1, r, true);
                    cfg_ro.sweeps = 16;
                    cfg_ro.warm_start_mwpm = use_mwpm;
                    cfg_ro.warm_start_random_frac = frac;
                    cfg_ro.warm_start_jitter_deg = jitter;
                    let mut cfg_ref = cfg_ro.clone();
                    cfg_ref.no_rgcx = false;

                    let ro_seq =
                        run_single_trial(prep, &cfg_ro, 0, 303, Some(i64::MIN), true, false);
                    let ref_seq =
                        run_single_trial(prep, &cfg_ref, 0, 303, Some(i64::MIN), true, false);
                    let ro_par = pool4.install(|| {
                        run_single_trial(prep, &cfg_ro, 0, 303, Some(i64::MIN), true, true)
                    });

                    assert_eq!(ro_seq.rgcx_calls, 0);
                    assert_eq!(ref_seq.rgcx_calls, 0);
                    assert_eq!(ro_seq.best_cut, ref_seq.best_cut);
                    assert_eq!(ro_seq.best_bits, ref_seq.best_bits);
                    assert_eq!(ro_seq.state_fingerprint, ref_seq.state_fingerprint);
                    assert_eq!(ro_par.best_cut, ro_seq.best_cut);
                    assert_eq!(ro_par.best_bits, ro_seq.best_bits);
                    assert_eq!(ro_par.state_fingerprint, ro_seq.state_fingerprint);
                }
            }
        }
    }
}

#[test]
fn s3_f64_no_rgcx_parity_w2_w4_tail_fields_and_kw_seed_seq_and_par() {
    let (n, edges) = generate_torus_edges(TorusDim::D2, 8, 29).unwrap();
    let g_torus = Graph::from_edges(n, edges).unwrap();
    let vc_torus = VertexColoring::compute(&g_torus);
    let prof_torus = GraphProfile::analyze(&g_torus, &vc_torus);

    let mut kw_bits = vec![0u64; g_torus.num_words()];
    kw_bits[0] = 0x5A3C_96F0_DEAD_BEEFu64 & g_torus.last_word_mask();

    let prep_torus = PreparedSolver::build_with_rcm(
        g_torus.clone(),
        vc_torus.clone(),
        prof_torus.clone(),
        KernelKind::S3,
        None,
        false,
    )
    .unwrap();
    let prep_torus_kw = PreparedSolver::build_with_rcm(
        g_torus.clone(),
        vc_torus,
        prof_torus,
        KernelKind::S3,
        None,
        false,
    )
    .unwrap()
    .with_kw_seed(Some(kw_bits));

    let g_field = build_field_graph(65);
    let vc_field = VertexColoring::compute(&g_field);
    let prof_field = GraphProfile::analyze(&g_field, &vc_field);
    let prep_field = PreparedSolver::build_with_rcm(
        g_field.clone(),
        vc_field,
        prof_field,
        KernelKind::S3,
        None,
        false,
    )
    .unwrap();

    let pool2 = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let pool4 = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();

    for (prep, g) in [
        (&prep_torus, &g_torus),
        (&prep_torus_kw, &g_torus),
        (&prep_field, &g_field),
    ] {
        for &r in &[4usize, 6, 10, 12] {
            for &rc in &[4usize, 8, 70] {
                let mut cfg_ro = base_cfg(KernelKind::S3, r, true);
                cfg_ro.sweeps = 12;
                cfg_ro.warmup_sweeps = 12;
                cfg_ro.interval = 12;
                cfg_ro.s3_random_cuts = rc;
                let mut cfg_ref = cfg_ro.clone();
                cfg_ref.no_rgcx = false;

                let ro_seq = run_single_trial(prep, &cfg_ro, 0, 404, Some(i64::MIN), true, false);
                let ref_seq =
                    run_single_trial(prep, &cfg_ref, 0, 404, Some(i64::MIN), true, false);
                let ro_par = pool4.install(|| {
                    run_single_trial(prep, &cfg_ro, 0, 404, Some(i64::MIN), true, true)
                });

                assert_eq!(ro_seq.rgcx_calls, 0);
                assert_eq!(ref_seq.rgcx_calls, 0);
                assert_eq!(ro_seq.best_cut, ref_seq.best_cut);
                assert_eq!(ro_seq.best_bits, ref_seq.best_bits);
                assert_eq!(ro_seq.state_fingerprint, ref_seq.state_fingerprint);
                assert_eq!(ro_seq.best_cut, g.calculate_cut_bits(&ro_seq.best_bits));
                assert_eq!(ro_par.best_cut, ro_seq.best_cut);
                assert_eq!(ro_par.best_bits, ro_seq.best_bits);
                assert_eq!(ro_par.state_fingerprint, ro_seq.state_fingerprint);

                if rc == 4 {
                    let mut cfg_multi = base_cfg(KernelKind::S3, r, true);
                    cfg_multi.sweeps = 24;
                    cfg_multi.warmup_sweeps = 8;
                    cfg_multi.interval = 8;
                    let m_seq = run_single_trial(prep, &cfg_multi, 0, 505, None, false, false);
                    let m_p2 = pool2
                        .install(|| run_single_trial(prep, &cfg_multi, 0, 505, None, false, true));
                    let m_p4 = pool4
                        .install(|| run_single_trial(prep, &cfg_multi, 0, 505, None, false, true));
                    assert_eq!(m_seq.rgcx_calls, 0);
                    assert_eq!(m_seq.timing.rgcx_s, 0.0);
                    assert_eq!(m_seq.best_cut, m_p2.best_cut);
                    assert_eq!(m_seq.best_bits, m_p2.best_bits);
                    assert_eq!(m_seq.state_fingerprint, m_p2.state_fingerprint);
                    assert_eq!(m_seq.best_cut, m_p4.best_cut);
                    assert_eq!(m_seq.best_bits, m_p4.best_bits);
                    assert_eq!(m_seq.state_fingerprint, m_p4.state_fingerprint);
                    assert_eq!(m_seq.checkpoints.len(), m_p4.checkpoints.len());
                    for (c0, c1) in m_seq.checkpoints.iter().zip(m_p4.checkpoints.iter()) {
                        assert_eq!(c0.sweep, c1.sweep);
                        assert_eq!(c0.best_cut_post_dynamics, c1.best_cut_post_dynamics);
                        assert_eq!(c0.best_cut_post_rgcx, c1.best_cut_post_rgcx);
                    }
                }
            }
        }
    }

    let (n_multi, e_multi) = generate_torus_edges(TorusDim::D2, 66, 37).unwrap();
    assert!(n_multi > 4096);
    let g_multi = Graph::from_edges(n_multi, e_multi).unwrap();
    let vc_multi = VertexColoring::compute(&g_multi);
    let prof_multi = GraphProfile::analyze(&g_multi, &vc_multi);
    let prep_multi =
        PreparedSolver::build_with_rcm(g_multi.clone(), vc_multi, prof_multi, KernelKind::S3, None, false)
            .unwrap();
    let mut cfg_m = base_cfg(KernelKind::S3, 4, true);
    cfg_m.sweeps = 4;
    cfg_m.warmup_sweeps = 4;
    cfg_m.interval = 4;
    cfg_m.s3_random_cuts = 10;
    let rm_seq = run_single_trial(&prep_multi, &cfg_m, 0, 606, None, false, false);
    let rm_par = pool4.install(|| run_single_trial(&prep_multi, &cfg_m, 0, 606, None, false, true));
    assert_eq!(rm_seq.best_cut, rm_par.best_cut);
    assert_eq!(rm_seq.best_bits, rm_par.best_bits);
    assert_eq!(rm_seq.state_fingerprint, rm_par.state_fingerprint);
    assert_eq!(rm_seq.best_cut, g_multi.calculate_cut_bits(&rm_seq.best_bits));
}

#[test]
fn ram_estimator_drops_duplicate_continuous_ensemble_for_s1_and_s3f64_no_rgcx() {
    let g = build_field_graph(10_000);
    let vc = VertexColoring::compute(&g);
    let prof = GraphProfile::analyze(&g, &vc);
    let prep_s1 = PreparedSolver::build_with_rcm(
        g.clone(),
        vc.clone(),
        prof.clone(),
        KernelKind::S1,
        None,
        false,
    )
    .unwrap();
    let prep_s3 =
        PreparedSolver::build_with_rcm(g.clone(), vc, prof, KernelKind::S3, None, false).unwrap();

    let n = g.num_nodes();
    let r_s1 = 16usize;
    let words = n.div_ceil(64);
    let s1_cfg_rgcx = base_cfg(KernelKind::S1, r_s1, false);
    let s1_cfg_ro = base_cfg(KernelKind::S1, r_s1, true);
    let ws_s1_rgcx = prep_s1.estimate_trial_working_set_bytes(&s1_cfg_rgcx, 4);
    let ws_s1_ro = prep_s1.estimate_trial_working_set_bytes(&s1_cfg_ro, 4);
    let expected_s1_ro = (r_s1 + 1) * words * 8 + r_s1 * n * 2;
    assert_eq!(ws_s1_ro, expected_s1_ro);
    assert!(ws_s1_rgcx >= ws_s1_ro + r_s1 * n * 2);

    let s1_cfg_r1 = base_cfg(KernelKind::S1, 1, false);
    assert_eq!(
        prep_s1.estimate_trial_working_set_bytes(&s1_cfg_r1, 4),
        2 * words * 8 + n * 2
    );

    let r_s3 = 12usize;
    let s3_cfg_rgcx = base_cfg(KernelKind::S3, r_s3, false);
    let s3_cfg_ro = base_cfg(KernelKind::S3, r_s3, true);
    let ws_s3_rgcx = prep_s3.estimate_trial_working_set_bytes(&s3_cfg_rgcx, 8);
    let ws_s3_ro = prep_s3.estimate_trial_working_set_bytes(&s3_cfg_ro, 8);
    let expected_s3_cont_saved = r_s3 * n * 32;
    assert!(ws_s3_rgcx >= ws_s3_ro + expected_s3_cont_saved);

    let ws_s3_ro_w1 = prep_s3.estimate_trial_working_set_bytes(&s3_cfg_ro, 1);
    assert_eq!(ws_s3_ro, ws_s3_ro_w1);

    let s3_cfg_r1_rgcx = base_cfg(KernelKind::S3, 1, false);
    let s3_cfg_r1_ro = base_cfg(KernelKind::S3, 1, true);
    assert_eq!(
        prep_s3.estimate_trial_working_set_bytes(&s3_cfg_r1_rgcx, 4),
        prep_s3.estimate_trial_working_set_bytes(&s3_cfg_r1_ro, 4)
    );
}

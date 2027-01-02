use phaseloom::graph::{generate_torus_edges, Graph, TorusDim, VertexColoring};
use phaseloom::profile::{GraphProfile, KernelKind, ParallelMode, SolveConfig};
use phaseloom::rgcx::PairSchedule;
use phaseloom::solver::{
    estimate_batch_retained_output_bytes, estimate_s3_f32_working_set_bytes, run_single_trial,
    PreparedSolver, ResourcePlan, TRIAL_RAM_BUDGET_BYTES,
};
use phaseloom::torus_cert::certify_torus_graph;

fn base_cfg(kernel: KernelKind, replicas: usize, no_rgcx: bool) -> SolveConfig {
    SolveConfig {
        kernel,
        replicas,
        sweeps: 16,
        warmup_sweeps: 4,
        interval: 4,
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

fn torus_graph(side: usize, seed: u64) -> (Graph, VertexColoring, GraphProfile) {
    let (n, e) = generate_torus_edges(TorusDim::D2, side, seed).unwrap();
    let g = Graph::from_edges(n, e).unwrap();
    let vc = VertexColoring::compute(&g);
    let prof = GraphProfile::analyze(&g, &vc);
    (g, vc, prof)
}

fn field_graph(n: usize) -> (Graph, VertexColoring, GraphProfile) {
    let mut edges = Vec::new();
    for i in 0..n {
        let j = (i + 1) % n;
        edges.push((i as u32, j as u32, if i % 2 == 0 { 1 } else { -1 }));
        if i + 2 < n {
            edges.push((i as u32, (i + 2) as u32, 1));
        }
    }
    let fields: Vec<i32> = (0..n).map(|i| if i % 3 == 0 { 1 } else { -1 }).collect();
    let g = Graph::from_edges_and_fields(n, edges, fields).unwrap();
    let vc = VertexColoring::compute(&g);
    let prof = GraphProfile::analyze(&g, &vc);
    (g, vc, prof)
}

#[test]
fn prepared_backend_variants_and_msc_drops_coloring() {
    let (g, vc, prof) = torus_graph(8, 17);

    let cfg_s1 = base_cfg(KernelKind::S1, 16, false);
    let prep_s1 =
        PreparedSolver::prepare(g.clone(), vc.clone(), prof.clone(), &cfg_s1, None).unwrap();
    assert_eq!(prep_s1.kernel(), KernelKind::S1);
    assert_eq!(prep_s1.backend_kind_name(), "s1");
    assert!(prep_s1.s1_graph().is_some());
    assert!(prep_s1.s3_graph().is_none());
    assert!(prep_s1.msc_graph().is_none());
    assert!(prep_s1.general_metro_graph().is_none());
    assert!(prep_s1.coloring().is_some());
    assert!(prep_s1.borrows_graph_coloring());
    assert!(!prep_s1.is_s3_f32());

    let cfg_s3_f32 = base_cfg(KernelKind::S3, 16, false);
    let prep_s3_f32 =
        PreparedSolver::prepare(g.clone(), vc.clone(), prof.clone(), &cfg_s3_f32, None).unwrap();
    assert_eq!(prep_s3_f32.kernel(), KernelKind::S3);
    assert_eq!(prep_s3_f32.backend_kind_name(), "s3-f32");
    assert!(prep_s3_f32.s3_graph().is_some());
    assert!(prep_s3_f32.s1_graph().is_none());
    assert!(prep_s3_f32.msc_graph().is_none());
    assert!(prep_s3_f32.general_metro_graph().is_none());
    assert!(prep_s3_f32.coloring().is_some());
    assert!(prep_s3_f32.borrows_graph_coloring());
    assert!(prep_s3_f32.is_s3_f32());

    let cfg_s3_f64 = base_cfg(KernelKind::S3, 12, false);
    let prep_s3_f64 =
        PreparedSolver::prepare(g.clone(), vc.clone(), prof.clone(), &cfg_s3_f64, None).unwrap();
    assert_eq!(prep_s3_f64.kernel(), KernelKind::S3);
    assert_eq!(prep_s3_f64.backend_kind_name(), "s3-f64");
    assert!(prep_s3_f64.s3_graph().is_some());
    assert!(prep_s3_f64.coloring().is_some());
    assert!(prep_s3_f64.borrows_graph_coloring());
    assert!(!prep_s3_f64.is_s3_f32());

    let cfg_msc = base_cfg(KernelKind::MetropolisMsc, 64, false);
    let prep_msc = PreparedSolver::prepare(g.clone(), vc.clone(), prof, &cfg_msc, None).unwrap();
    assert_eq!(prep_msc.kernel(), KernelKind::MetropolisMsc);
    assert_eq!(prep_msc.backend_kind_name(), "msc64");
    assert!(prep_msc.msc_graph().is_some());
    assert!(prep_msc.general_metro_graph().is_none());
    assert!(prep_msc.coloring().is_none());
    assert!(!prep_msc.borrows_graph_coloring());
    assert_eq!(
        prep_msc.shared_bytes(),
        prep_msc.graph().heap_bytes() + prep_msc.msc_graph().unwrap().heap_bytes()
    );

    let (gf, vcf, proff) = field_graph(32);
    let cfg_metro = base_cfg(KernelKind::MetropolisMsc, 64, false);
    let prep_metro = PreparedSolver::prepare(gf, vcf, proff, &cfg_metro, None).unwrap();
    assert_eq!(prep_metro.kernel(), KernelKind::MetropolisMsc);
    assert_eq!(prep_metro.backend_kind_name(), "metropolis");
    assert!(prep_metro.general_metro_graph().is_some());
    assert!(prep_metro.msc_graph().is_none());
    assert!(prep_metro.coloring().is_some());
    assert!(prep_metro.borrows_graph_coloring());

    let r_via_method = prep_s1.run_trial(0, 123, None, false, false).unwrap();
    let r_via_free = run_single_trial(&prep_s1, &cfg_s1, 0, 123, None, false, false).unwrap();
    assert_eq!(r_via_method.best_cut, r_via_free.best_cut);
    assert_eq!(r_via_method.best_bits, r_via_free.best_bits);
    assert_eq!(r_via_method.state_fingerprint, r_via_free.state_fingerprint);
    assert_eq!(
        r_via_method.best_cut,
        g.calculate_cut_bits(&r_via_method.best_bits)
    );

    let prep_unconfigured = PreparedSolver::build_with_rcm(
        g,
        vc,
        GraphProfile::analyze(prep_s1.graph(), prep_s1.coloring().unwrap()),
        KernelKind::S1,
        None,
        false,
    )
    .unwrap();
    assert!(prep_unconfigured.prepared_config().is_none());
    assert!(prep_unconfigured
        .run_trial(0, 123, None, false, false)
        .is_err());
}

#[test]
fn invalid_configs_and_kernel_mismatches_return_err() {
    let (g, vc, prof) = torus_graph(8, 29);

    let mut bad_interval = base_cfg(KernelKind::S1, 16, false);
    bad_interval.interval = 0;
    assert!(PreparedSolver::prepare(
        g.clone(),
        vc.clone(),
        prof.clone(),
        &bad_interval,
        None
    )
    .is_err());

    let mut bad_replicas = base_cfg(KernelKind::S1, 0, false);
    bad_replicas.replicas = 0;
    assert!(PreparedSolver::prepare(
        g.clone(),
        vc.clone(),
        prof.clone(),
        &bad_replicas,
        None
    )
    .is_err());

    let mut bad_alpha = base_cfg(KernelKind::S3, 16, false);
    bad_alpha.alpha_deg = f64::NAN;
    assert!(PreparedSolver::prepare(
        g.clone(),
        vc.clone(),
        prof.clone(),
        &bad_alpha,
        None
    )
    .is_err());

    let mut bad_sweeps = base_cfg(KernelKind::MetropolisMsc, 64, false);
    bad_sweeps.sweeps = 0;
    assert!(PreparedSolver::prepare(
        g.clone(),
        vc.clone(),
        prof.clone(),
        &bad_sweeps,
        None
    )
    .is_err());

    let cfg_s1 = base_cfg(KernelKind::S1, 16, false);
    let prep_s1 =
        PreparedSolver::prepare(g.clone(), vc.clone(), prof.clone(), &cfg_s1, None).unwrap();
    let cfg_s3_f32 = base_cfg(KernelKind::S3, 16, false);
    let cfg_s3_f64 = base_cfg(KernelKind::S3, 12, false);
    let cfg_msc = base_cfg(KernelKind::MetropolisMsc, 64, false);

    assert!(run_single_trial(&prep_s1, &bad_interval, 0, 1, None, false, false).is_err());
    assert!(run_single_trial(&prep_s1, &bad_replicas, 0, 1, None, false, false).is_err());
    assert!(run_single_trial(&prep_s1, &bad_alpha, 0, 1, None, false, false).is_err());
    assert!(run_single_trial(&prep_s1, &bad_sweeps, 0, 1, None, false, false).is_err());
    assert!(run_single_trial(&prep_s1, &cfg_s3_f32, 0, 1, None, false, false).is_err());
    assert!(run_single_trial(&prep_s1, &cfg_msc, 0, 1, None, false, false).is_err());

    let prep_s3_f32 =
        PreparedSolver::prepare(g.clone(), vc.clone(), prof.clone(), &cfg_s3_f32, None).unwrap();
    assert!(run_single_trial(&prep_s3_f32, &cfg_s1, 0, 1, None, false, false).is_err());
    assert!(run_single_trial(&prep_s3_f32, &cfg_s3_f64, 0, 1, None, false, false).is_err());

    let prep_s3_f64 = PreparedSolver::prepare(g.clone(), vc.clone(), prof.clone(), &cfg_s3_f64, None)
        .unwrap();
    assert!(run_single_trial(&prep_s3_f64, &cfg_s3_f32, 0, 1, None, false, false).is_err());

    let prep_msc = PreparedSolver::prepare(g, vc, prof, &cfg_msc, None).unwrap();
    assert!(run_single_trial(&prep_msc, &cfg_s1, 0, 1, None, false, false).is_err());
    assert!(ResourcePlan::compile(
        &prep_msc,
        &cfg_s3_f32,
        1,
        1,
        ParallelMode::Inside,
        false,
        TRIAL_RAM_BUDGET_BYTES,
        false,
    )
    .is_err());
}

#[test]
fn resource_plan_accounts_for_all_backends_modes_and_budgets() {
    let (g, vc, prof) = torus_graph(16, 41);
    let (_, repair) = certify_torus_graph(&g, 1, 41, true).unwrap().unwrap();
    let (gf, vcf, proff) = field_graph(256);

    let cfg_s1_rgcx = base_cfg(KernelKind::S1, 16, false);
    let cfg_s1_norgcx = base_cfg(KernelKind::S1, 16, true);
    let prep_s1 =
        PreparedSolver::prepare(g.clone(), vc.clone(), prof.clone(), &cfg_s1_rgcx, None).unwrap();

    let plan_s1_rgcx = ResourcePlan::compile(
        &prep_s1,
        &cfg_s1_rgcx,
        4,
        4,
        ParallelMode::Trials,
        true,
        TRIAL_RAM_BUDGET_BYTES,
        false,
    )
    .unwrap();
    let plan_s1_norgcx = ResourcePlan::compile(
        &prep_s1,
        &cfg_s1_norgcx,
        4,
        4,
        ParallelMode::Trials,
        false,
        TRIAL_RAM_BUDGET_BYTES,
        false,
    )
    .unwrap();
    assert_eq!(
        plan_s1_rgcx.peak_bytes(),
        plan_s1_rgcx.shared_bytes
            + plan_s1_rgcx.retained_output_bytes
            + plan_s1_rgcx.concurrent_trials * plan_s1_rgcx.per_trial_bytes
            + plan_s1_rgcx.transient_bytes
    );
    assert_eq!(plan_s1_rgcx.shared_bytes, prep_s1.shared_bytes());
    assert_eq!(
        plan_s1_rgcx.retained_output_bytes,
        estimate_batch_retained_output_bytes(g.num_nodes(), 4, true)
    );
    assert!(plan_s1_norgcx.per_trial_bytes < plan_s1_rgcx.per_trial_bytes);
    assert!(plan_s1_norgcx.retained_output_bytes < plan_s1_rgcx.retained_output_bytes);
    assert_eq!(plan_s1_rgcx.concurrent_trials, 4);
    assert_eq!(plan_s1_rgcx.workers_per_trial, 1);

    let mut cfg_s1_warm = base_cfg(KernelKind::S1, 16, true);
    cfg_s1_warm.warm_start_mwpm = true;
    let prep_s1_warm = PreparedSolver::prepare(
        g.clone(),
        vc.clone(),
        prof.clone(),
        &cfg_s1_warm,
        Some(repair.clone()),
    )
    .unwrap();
    assert_eq!(
        prep_s1_warm.shared_bytes(),
        prep_s1.shared_bytes() + repair.heap_bytes()
    );

    let cfg_s3_f32 = base_cfg(KernelKind::S3, 16, false);
    let prep_s3_f32 =
        PreparedSolver::prepare(g.clone(), vc.clone(), prof.clone(), &cfg_s3_f32, None).unwrap();
    let plan_s3_f32_inside = ResourcePlan::compile(
        &prep_s3_f32,
        &cfg_s3_f32,
        2,
        4,
        ParallelMode::Inside,
        false,
        TRIAL_RAM_BUDGET_BYTES,
        false,
    )
    .unwrap();
    assert_eq!(plan_s3_f32_inside.concurrent_trials, 1);
    assert_eq!(plan_s3_f32_inside.workers_per_trial, 4);
    assert_eq!(
        plan_s3_f32_inside.per_trial_bytes,
        estimate_s3_f32_working_set_bytes(g.num_nodes(), false, 16, false, 4, 4)
    );

    let plan_s3_standalone = ResourcePlan::compile_s3_f32(
        g.num_nodes(),
        false,
        prep_s3_f32.shared_bytes(),
        16,
        false,
        4,
        2,
        4,
        ParallelMode::Inside,
        false,
        TRIAL_RAM_BUDGET_BYTES,
        false,
    )
    .unwrap();
    assert_eq!(plan_s3_standalone.per_trial_bytes, plan_s3_f32_inside.per_trial_bytes);
    assert_eq!(plan_s3_standalone.workers_per_trial, plan_s3_f32_inside.workers_per_trial);

    let cfg_s3_f64 = base_cfg(KernelKind::S3, 12, false);
    let prep_s3_f64 =
        PreparedSolver::prepare(g.clone(), vc.clone(), prof.clone(), &cfg_s3_f64, None).unwrap();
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
    assert!(plan_s3_f64.per_trial_bytes > plan_s3_f32_inside.per_trial_bytes);

    let cfg_msc_rgcx = base_cfg(KernelKind::MetropolisMsc, 64, false);
    let cfg_msc_ro = base_cfg(KernelKind::MetropolisMsc, 64, true);
    let prep_msc = PreparedSolver::prepare(
        g.clone(),
        vc.clone(),
        prof.clone(),
        &cfg_msc_rgcx,
        Some(repair),
    )
    .unwrap();
    let plan_msc_rgcx = ResourcePlan::compile(
        &prep_msc,
        &cfg_msc_rgcx,
        2,
        2,
        ParallelMode::Trials,
        false,
        TRIAL_RAM_BUDGET_BYTES,
        false,
    )
    .unwrap();
    let plan_msc_ro = ResourcePlan::compile(
        &prep_msc,
        &cfg_msc_ro,
        2,
        2,
        ParallelMode::Trials,
        false,
        TRIAL_RAM_BUDGET_BYTES,
        false,
    )
    .unwrap();
    assert!(plan_msc_ro.per_trial_bytes < plan_msc_rgcx.per_trial_bytes);

    let cfg_metro = base_cfg(KernelKind::MetropolisMsc, 64, false);
    let prep_metro = PreparedSolver::prepare(gf, vcf, proff, &cfg_metro, None).unwrap();
    let plan_metro_w1 = ResourcePlan::compile(
        &prep_metro,
        &cfg_metro,
        1,
        1,
        ParallelMode::Inside,
        false,
        TRIAL_RAM_BUDGET_BYTES,
        false,
    )
    .unwrap();
    let plan_metro_w8 = ResourcePlan::compile(
        &prep_metro,
        &cfg_metro,
        1,
        8,
        ParallelMode::Inside,
        false,
        TRIAL_RAM_BUDGET_BYTES,
        false,
    )
    .unwrap();
    assert!(plan_metro_w8.per_trial_bytes > plan_metro_w1.per_trial_bytes);

    let tight_budget = plan_metro_w1.trial_footprint_bytes() + 1;
    let plan_capped = ResourcePlan::compile(
        &prep_metro,
        &cfg_metro,
        1,
        8,
        ParallelMode::Inside,
        false,
        tight_budget,
        false,
    )
    .unwrap();
    assert_eq!(plan_capped.workers_per_trial, 1);
    assert!(plan_capped.trial_footprint_bytes() <= tight_budget);

    assert!(ResourcePlan::compile(
        &prep_metro,
        &cfg_metro,
        1,
        8,
        ParallelMode::Inside,
        false,
        1,
        false,
    )
    .is_err());
    let plan_override = ResourcePlan::compile(
        &prep_metro,
        &cfg_metro,
        1,
        8,
        ParallelMode::Inside,
        false,
        1,
        true,
    )
    .unwrap();
    assert_eq!(plan_override.workers_per_trial, 1);

    let plan_zero = ResourcePlan::compile(
        &prep_s1,
        &cfg_s1_rgcx,
        0,
        4,
        ParallelMode::Trials,
        true,
        TRIAL_RAM_BUDGET_BYTES,
        false,
    )
    .unwrap();
    assert_eq!(plan_zero.concurrent_trials, 0);
    assert_eq!(plan_zero.peak_bytes(), prep_s1.shared_bytes());
    assert_eq!(plan_zero.trial_footprint_bytes(), 0);

    let cfg_metro_r4 = base_cfg(KernelKind::MetropolisMsc, 4, false);
    let (gf2, vcf2, proff2) = field_graph(32);
    let prep_metro_r4 =
        PreparedSolver::prepare(gf2, vcf2, proff2, &cfg_metro_r4, None).unwrap();
    assert_eq!(prep_metro_r4.backend_kind_name(), "metropolis");
    assert!(prep_metro_r4
        .run_trial(0, 7, None, false, false)
        .is_ok());

    let cfg_msc_r8 = base_cfg(KernelKind::MetropolisMsc, 8, false);
    assert!(run_single_trial(&prep_msc, &cfg_msc_r8, 0, 7, None, false, false).is_err());

    let n_large = 100_000_000usize;
    let shared_large = 6_400_000_000usize;
    let plan_large_norgcx = ResourcePlan::compile_s3_f32(
        n_large,
        false,
        shared_large,
        2,
        true,
        4,
        1,
        8,
        ParallelMode::Inside,
        false,
        TRIAL_RAM_BUDGET_BYTES,
        false,
    )
    .unwrap();
    assert_eq!(plan_large_norgcx.shared_bytes, shared_large);
    assert_eq!(plan_large_norgcx.workers_per_trial, 8);
    assert!(plan_large_norgcx.trial_footprint_bytes() <= TRIAL_RAM_BUDGET_BYTES);
    assert!(plan_large_norgcx.peak_bytes() > TRIAL_RAM_BUDGET_BYTES);

    let plan_large_oversized_norgcx = ResourcePlan::compile_s3_f32(
        n_large,
        false,
        shared_large,
        16,
        true,
        4,
        1,
        8,
        ParallelMode::Inside,
        false,
        TRIAL_RAM_BUDGET_BYTES,
        true,
    )
    .unwrap();
    assert_eq!(plan_large_oversized_norgcx.workers_per_trial, 8);
    assert!(plan_large_oversized_norgcx.trial_footprint_bytes() > TRIAL_RAM_BUDGET_BYTES);
}

#[test]
fn resource_plan_crosses_upper_plateaus_when_capping_inside_workers() {
    let (g, vc, prof) = torus_graph(16, 41);
    let (_, repair) = certify_torus_graph(&g, 1, 41, true).unwrap().unwrap();

    let cfg_s1 = base_cfg(KernelKind::S1, 16, false);
    let prep_s1 =
        PreparedSolver::prepare(g.clone(), vc.clone(), prof.clone(), &cfg_s1, None).unwrap();
    let ws16 = prep_s1.estimate_trial_working_set_bytes(&cfg_s1, 16);
    let ws8 = prep_s1.estimate_trial_working_set_bytes(&cfg_s1, 8);
    let ws4 = prep_s1.estimate_trial_working_set_bytes(&cfg_s1, 4);
    assert_eq!(ws16, ws8);
    assert!(ws8 > ws4);
    let batch_fixed =
        estimate_batch_retained_output_bytes(g.num_nodes(), 1, false) + std::mem::size_of::<u64>();
    let s1_budget = ws4 + batch_fixed;
    assert!(ws8 + batch_fixed > s1_budget);
    let plan_s1 = ResourcePlan::compile(
        &prep_s1,
        &cfg_s1,
        1,
        16,
        ParallelMode::Inside,
        false,
        s1_budget,
        false,
    )
    .unwrap();
    assert_eq!(plan_s1.workers_per_trial, 4);
    assert!(plan_s1.trial_footprint_bytes() <= s1_budget);

    let mut cfg_msc_warm = base_cfg(KernelKind::MetropolisMsc, 128, true);
    cfg_msc_warm.warm_start_mwpm = true;
    cfg_msc_warm.warm_start_random_frac = 0.0;
    let prep_msc_warm =
        PreparedSolver::prepare(g, vc, prof, &cfg_msc_warm, Some(repair)).unwrap();
    let msc_ws8 = prep_msc_warm.estimate_trial_working_set_bytes(&cfg_msc_warm, 8);
    let msc_ws2 = prep_msc_warm.estimate_trial_working_set_bytes(&cfg_msc_warm, 2);
    let msc_ws1 = prep_msc_warm.estimate_trial_working_set_bytes(&cfg_msc_warm, 1);
    assert_eq!(msc_ws8, msc_ws2);
    assert!(msc_ws2 > msc_ws1);
    let msc_budget = msc_ws1 + batch_fixed;
    assert!(msc_ws2 + batch_fixed > msc_budget);
    let plan_msc = ResourcePlan::compile(
        &prep_msc_warm,
        &cfg_msc_warm,
        1,
        8,
        ParallelMode::Inside,
        false,
        msc_budget,
        false,
    )
    .unwrap();
    assert_eq!(plan_msc.workers_per_trial, 1);
    assert!(plan_msc.trial_footprint_bytes() <= msc_budget);

    let plan_s1_oversized = ResourcePlan::compile(
        &prep_s1,
        &cfg_s1,
        1,
        16,
        ParallelMode::Inside,
        false,
        1,
        true,
    )
    .unwrap();
    assert_eq!(plan_s1_oversized.workers_per_trial, 1);
    assert_eq!(
        plan_s1_oversized.per_trial_bytes,
        prep_s1.estimate_trial_working_set_bytes(&cfg_s1, 1)
    );
}

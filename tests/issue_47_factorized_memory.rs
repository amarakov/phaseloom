use phaseloom::factorized::{
    check_factorized_ram_budget, estimate_factorized_working_set_bytes,
    factorized_residual_scratch_slot_bytes, solve_factorized, solve_factorized_with_ram_budget,
    FactorizedIsing, FactorizedKernel, FactorizedPrecision, FactorizedSolveConfig,
    FACTORIZED_RAM_BUDGET_BYTES, FACTORIZED_RESIDUAL_BLOCK_ROWS,
};
use phaseloom::rgcx::PairSchedule;

fn build_model(n: usize, m: usize, linear: Vec<f64>) -> FactorizedIsing {
    let mut col_offsets = Vec::with_capacity(n + 1);
    let mut row_idx = Vec::new();
    let mut values = Vec::new();
    col_offsets.push(0u32);
    for i in 0..n {
        let r0 = (i * 3) % m;
        let r1 = (i * 3 + 1) % m;
        let (a, b) = if r0 < r1 { (r0, r1) } else { (r1, r0) };
        row_idx.push(a as u32);
        values.push(0.5 + (i % 5) as f64 * 0.1);
        if b != a {
            row_idx.push(b as u32);
            values.push(-0.4 + (i % 3) as f64 * 0.2);
        }
        col_offsets.push(row_idx.len() as u32);
    }
    let b: Vec<f64> = (0..m).map(|k| 0.3 * ((k % 7) as f64) - 0.8).collect();
    let mut reg_edges = Vec::new();
    for i in 0..n.saturating_sub(1) {
        reg_edges.push((i as u32, (i + 1) as u32, 0.25));
    }
    FactorizedIsing::new(m, n, col_offsets, row_idx, values, b, 0.65, reg_edges, linear)
        .expect("valid test model")
}

#[test]
fn residual_scratch_slot_bytes_strictly_bounded_at_large_m() {
    let m_huge = 100_000_000usize;
    let s1_elem = std::mem::size_of::<[[f64; 8]; 2]>();
    let s3_elem = std::mem::size_of::<[[f64; 8]; 4]>();

    let s1_slot_huge_n =
        factorized_residual_scratch_slot_bytes(m_huge, m_huge, s1_elem, FACTORIZED_RESIDUAL_BLOCK_ROWS);
    let s3_slot_huge_n =
        factorized_residual_scratch_slot_bytes(m_huge, m_huge, s3_elem, FACTORIZED_RESIDUAL_BLOCK_ROWS);
    assert_eq!(s1_slot_huge_n, FACTORIZED_RESIDUAL_BLOCK_ROWS * s1_elem);
    assert_eq!(s3_slot_huge_n, FACTORIZED_RESIDUAL_BLOCK_ROWS * s3_elem);
    assert!(s1_slot_huge_n <= 8 * 1024 * 1024);
    assert!(s3_slot_huge_n <= 16 * 1024 * 1024);

    let s3_slot_mod_n =
        factorized_residual_scratch_slot_bytes(m_huge, 100_000, s3_elem, FACTORIZED_RESIDUAL_BLOCK_ROWS);
    assert!(s3_slot_mod_n < 20 * 1024 * 1024);

    let s3_slot_small_m =
        factorized_residual_scratch_slot_bytes(1024, 512, s3_elem, FACTORIZED_RESIDUAL_BLOCK_ROWS);
    assert_eq!(s3_slot_small_m, 1024 * s3_elem);
}

#[test]
fn working_set_estimator_and_ram_admission_guard() {
    let n = 100_000_000usize;
    let m = 100_000_000usize;
    let z = 1_000_000_000usize;
    let ws_s3_f32_1 = estimate_factorized_working_set_bytes(
        n,
        m,
        z,
        n,
        FactorizedKernel::S3,
        8,
        8,
        FactorizedPrecision::F32,
        false,
        1,
    );
    let ws_s3_f32_4 = estimate_factorized_working_set_bytes(
        n,
        m,
        z,
        n,
        FactorizedKernel::S3,
        8,
        8,
        FactorizedPrecision::F32,
        false,
        4,
    );
    assert!(ws_s3_f32_1 > FACTORIZED_RAM_BUDGET_BYTES);
    assert_eq!(
        ws_s3_f32_4 - ws_s3_f32_1,
        3 * FACTORIZED_RESIDUAL_BLOCK_ROWS * std::mem::size_of::<[[f64; 8]; 4]>()
    );
    let err = check_factorized_ram_budget(ws_s3_f32_1, FACTORIZED_RAM_BUDGET_BYTES, false)
        .expect_err("oversized must fail without override");
    assert!(err.contains("MiB"));
    assert_eq!(
        check_factorized_ram_budget(ws_s3_f32_1, FACTORIZED_RAM_BUDGET_BYTES, true).unwrap(),
        1
    );

    let ws_s3_f64 = estimate_factorized_working_set_bytes(
        n,
        m,
        z,
        n,
        FactorizedKernel::S3,
        8,
        1,
        FactorizedPrecision::F64,
        false,
        1,
    );
    assert!(ws_s3_f64 > ws_s3_f32_1);

    let ws_lanes_4 = estimate_factorized_working_set_bytes(
        10_000,
        10_000,
        50_000,
        10_000,
        FactorizedKernel::S1,
        8,
        4,
        FactorizedPrecision::F32,
        false,
        1,
    );
    let ws_lanes_8 = estimate_factorized_working_set_bytes(
        10_000,
        10_000,
        50_000,
        10_000,
        FactorizedKernel::S1,
        8,
        8,
        FactorizedPrecision::F32,
        false,
        1,
    );
    assert!(ws_lanes_4 > ws_lanes_8);

    let model = build_model(32, 24, Vec::new());
    assert!(!model.f32_shadows_initialized());
    let cfg = FactorizedSolveConfig {
        kernel: FactorizedKernel::S3,
        replicas: 8,
        sweeps: 16,
        warmup: 8,
        interval: 8,
        alpha_deg: Some(25.0),
        temperature: None,
        temp_final: None,
        quench: false,
        no_rgcx: true,
        pair_schedule: PairSchedule::Butterfly2,
        time_limit_s: None,
        seed: 7,
        cores: 1,
        exact_f64: false,
    };
    let rejected = solve_factorized_with_ram_budget(&model, &cfg, 16, false);
    assert!(rejected.is_err());
    assert!(!model.f32_shadows_initialized());

    let r_override = solve_factorized_with_ram_budget(&model, &cfg, 16, true)
        .expect("override allows oversized solve");
    let r_default = solve_factorized(&model, &cfg).expect("default budget fits");
    assert_eq!(r_override.best_x, r_default.best_x);
    assert_eq!(r_override.best_energy.to_bits(), r_default.best_energy.to_bits());
}

#[test]
fn sparse_linear_roundtrip_and_streamed_all_pairs_determinism() {
    let model_empty = build_model(24, 18, Vec::new());
    let model_zeros = build_model(24, 18, vec![0.0; 24]);
    assert!(!model_empty.has_linear());
    assert!(!model_zeros.has_linear());
    assert!(model_empty.linear().is_empty());
    assert!(model_zeros.linear().is_empty());

    let mut path = std::env::temp_dir();
    path.push(format!("pl_issue47_sparse_lin_{}.plf", std::process::id()));
    model_zeros.write_plf_file(&path).expect("write PLF");
    let loaded = FactorizedIsing::load_plf_file(&path).expect("load PLF");
    let _ = std::fs::remove_file(&path);
    assert!(!loaded.has_linear());
    assert!(loaded.linear().is_empty());

    for kernel in [FactorizedKernel::S1, FactorizedKernel::S3, FactorizedKernel::Sa] {
        let cfg1 = FactorizedSolveConfig {
            kernel,
            replicas: 12,
            sweeps: 24,
            warmup: 8,
            interval: 8,
            alpha_deg: Some(25.0),
            temperature: None,
            temp_final: None,
            quench: false,
            no_rgcx: false,
            pair_schedule: PairSchedule::All,
            time_limit_s: None,
            seed: 47,
            cores: 1,
            exact_f64: false,
        };
        let mut cfg4 = cfg1.clone();
        cfg4.cores = 4;
        let r1 = solve_factorized(&loaded, &cfg1).expect("all-pairs cores=1");
        let r4 = solve_factorized(&loaded, &cfg4).expect("all-pairs cores=4");
        assert_eq!(r1.best_x, r4.best_x);
        assert_eq!(r1.best_energy.to_bits(), r4.best_energy.to_bits());
        assert_eq!(r1.rgcx_stats, r4.rgcx_stats);
        assert_eq!(r1.best_linear_energy, 0.0);
    }
}

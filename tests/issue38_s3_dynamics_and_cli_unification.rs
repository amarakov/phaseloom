#![cfg(feature = "cli")]
use phaseloom::graph::{generate_torus_edges, write_torus_gset, Graph, TorusDim, VertexColoring, RCM_MIN_NODES};
use phaseloom::profile::{GraphProfile, KernelKind, ParallelMode, S3Dynamics, SolveConfig};
use phaseloom::rgcx::PairSchedule;
use phaseloom::solver::{run_solve_batch, BatchRunOptions, PreparedSolver, SolveBatchReport};
use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_test_dir(tag: &str) -> PathBuf {
    let n = DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "phaseloom_issue38_{}_{}_{}",
        tag,
        std::process::id(),
        n
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn eval_spin_string(graph: &Graph, spin_str: &str) -> (i64, i64) {
    assert_eq!(spin_str.len(), graph.num_nodes());
    let mut bits = vec![0u64; graph.num_words()];
    for (u, b) in spin_str.bytes().enumerate() {
        if b == b'1' {
            bits[u >> 6] |= 1u64 << (u & 63);
        } else {
            assert_eq!(b, b'0');
        }
    }
    let cut = graph.calculate_cut_bits(&bits);
    let ising = graph.ising_energy_from_objective(cut);
    (cut, ising)
}

fn base_s3_cfg(s3_dynamics: S3Dynamics, replicas: usize, no_rgcx: bool) -> SolveConfig {
    SolveConfig {
        kernel: KernelKind::S3,
        s3_dynamics,
        replicas,
        sweeps: 16,
        warmup_sweeps: 8,
        interval: 8,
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

#[test]
fn s3_dynamics_explicit_pinning_and_report_recording() {
    let (n, edges) = generate_torus_edges(TorusDim::D2, 8, 53).unwrap();
    let g = Graph::from_edges(n, edges).unwrap();
    let vc = VertexColoring::compute(&g);
    let prof = GraphProfile::analyze(&g, &vc);

    for no_rgcx in [false, true] {
        for replicas in [5usize, 8, 12, 16, 19] {
            for (dyn_mode, expected_kernel) in [
                (S3Dynamics::F32Cayley, "s3-f32-cayley"),
                (S3Dynamics::F32Projective, "s3-f32-projective"),
            ] {
                let cfg = base_s3_cfg(dyn_mode, replicas, no_rgcx);
                let prep = PreparedSolver::prepare(g.clone(), vc.clone(), prof.clone(), &cfg, None)
                    .expect("prepare explicit f32");
                assert_eq!(prep.resolved_s3_dynamics(), Some(dyn_mode));
                assert_eq!(prep.backend_kind_name(), "s3-f32");
                assert_eq!(prep.executed_kernel_name(&cfg), expected_kernel);

                let rep_seq = run_solve_batch(
                    g.clone(),
                    vc.clone(),
                    prof.clone(),
                    cfg.clone(),
                    BatchRunOptions {
                        trials: 1,
                        seed: 19,
                        cores: 1,
                        parallel_mode: ParallelMode::Inside,
                        target_cut: None,
                        stop_on_target: false,
                        emit_spins: true,
                    },
                )
                .expect("run seq batch");
                let rep_par = run_solve_batch(
                    g.clone(),
                    vc.clone(),
                    prof.clone(),
                    cfg.clone(),
                    BatchRunOptions {
                        trials: 1,
                        seed: 19,
                        cores: 2,
                        parallel_mode: ParallelMode::Inside,
                        target_cut: None,
                        stop_on_target: false,
                        emit_spins: true,
                    },
                )
                .expect("run par batch");
                assert_eq!(rep_seq.executed_kernel, expected_kernel);
                assert_eq!(rep_seq.resolved_s3_dynamics, Some(dyn_mode));
                assert_eq!(rep_seq.config.s3_dynamics, dyn_mode);
                assert_eq!(rep_seq.best_cut, rep_par.best_cut);
                assert_eq!(
                    rep_seq.trial_records[0].state_fingerprint,
                    rep_par.trial_records[0].state_fingerprint
                );
                let spins = rep_seq.trial_records[0].best_spins.as_deref().unwrap();
                let (eval_cut, eval_ising) = eval_spin_string(&g, spins);
                assert_eq!(rep_seq.best_cut, eval_cut);
                assert_eq!(rep_seq.best_ising_energy, eval_ising);
            }

            let cfg_f64 = base_s3_cfg(S3Dynamics::F64Exp, replicas, no_rgcx);
            if replicas % 2 == 0 {
                let prep_f64 =
                    PreparedSolver::prepare(g.clone(), vc.clone(), prof.clone(), &cfg_f64, None)
                        .expect("prepare explicit f64");
                assert_eq!(prep_f64.resolved_s3_dynamics(), Some(S3Dynamics::F64Exp));
                assert_eq!(prep_f64.backend_kind_name(), "s3-f64");
                assert_eq!(prep_f64.executed_kernel_name(&cfg_f64), "s3-f64-exp");

                let rep = run_solve_batch(
                    g.clone(),
                    vc.clone(),
                    prof.clone(),
                    cfg_f64,
                    BatchRunOptions {
                        trials: 1,
                        seed: 19,
                        cores: 1,
                        parallel_mode: ParallelMode::Inside,
                        target_cut: None,
                        stop_on_target: false,
                        emit_spins: true,
                    },
                )
                .expect("run f64 batch");
                assert_eq!(rep.executed_kernel, "s3-f64-exp");
                assert_eq!(rep.resolved_s3_dynamics, Some(S3Dynamics::F64Exp));
                let spins = rep.trial_records[0].best_spins.as_deref().unwrap();
                let (eval_cut, _) = eval_spin_string(&g, spins);
                assert_eq!(rep.best_cut, eval_cut);
            } else {
                assert!(
                    PreparedSolver::prepare(g.clone(), vc.clone(), prof.clone(), &cfg_f64, None)
                        .is_err()
                );
            }

            let cfg_auto = base_s3_cfg(S3Dynamics::Auto, replicas, no_rgcx);
            if replicas % 2 != 0 {
                assert!(
                    PreparedSolver::prepare(g.clone(), vc.clone(), prof.clone(), &cfg_auto, None)
                        .is_err()
                );
            } else {
                let expected_auto = if replicas % 8 == 0 {
                    S3Dynamics::F32Projective
                } else {
                    S3Dynamics::F64Exp
                };
                let rep = run_solve_batch(
                    g.clone(),
                    vc.clone(),
                    prof.clone(),
                    cfg_auto,
                    BatchRunOptions {
                        trials: 1,
                        seed: 19,
                        cores: 1,
                        parallel_mode: ParallelMode::Inside,
                        target_cut: None,
                        stop_on_target: false,
                        emit_spins: false,
                    },
                )
                .expect("run auto batch");
                assert_eq!(rep.resolved_s3_dynamics, Some(expected_auto));
                assert_eq!(rep.executed_kernel, expected_auto.executed_kernel_str());
                assert_eq!(rep.config.s3_dynamics, S3Dynamics::Auto);
            }
        }
    }

    assert_eq!(S3Dynamics::parse("auto").unwrap(), S3Dynamics::Auto);
    assert_eq!(S3Dynamics::parse("f64-exp").unwrap(), S3Dynamics::F64Exp);
    assert_eq!(
        S3Dynamics::parse("f32-cayley").unwrap(),
        S3Dynamics::F32Cayley
    );
    assert_eq!(
        S3Dynamics::parse("f32-projective").unwrap(),
        S3Dynamics::F32Projective
    );
    assert!(S3Dynamics::parse("bogus").is_err());
    assert_eq!(
        S3Dynamics::F32Cayley.resolve(12),
        S3Dynamics::F32Cayley
    );
    assert_eq!(S3Dynamics::F64Exp.resolve(16), S3Dynamics::F64Exp);
    assert_eq!(S3Dynamics::Auto.resolve(12), S3Dynamics::F64Exp);
    assert_eq!(S3Dynamics::Auto.resolve(16), S3Dynamics::F32Projective);
}

#[test]
fn cli_s3_f32_uses_unified_prepared_solver_pipeline_and_rcm() {
    let dir = temp_test_dir("cli_unified");
    let gset_small = dir.join("torus8.gset");
    write_torus_gset(&gset_small, TorusDim::D2, 8, 29).unwrap();
    let (n8, e8) = generate_torus_edges(TorusDim::D2, 8, 29).unwrap();
    let g8 = Graph::from_edges(n8, e8).unwrap();

    let bin = env!("CARGO_BIN_EXE_phaseloom");

    for (retraction, expected_kernel, expected_dyn) in [
        ("cayley", "s3-f32-cayley", S3Dynamics::F32Cayley),
        ("projective", "s3-f32-projective", S3Dynamics::F32Projective),
    ] {
        let j_inside = dir.join(format!("{}_r5_inside.json", retraction));
        let j_trials = dir.join(format!("{}_r5_trials.json", retraction));

        let out_in = Command::new(bin)
            .args([
                "solve",
                gset_small.to_str().unwrap(),
                "--kernel",
                "s3-f32",
                "--retraction",
                retraction,
                "--replicas",
                "5",
                "--sweeps",
                "16",
                "--warmup",
                "8",
                "--interval",
                "8",
                "--trials",
                "2",
                "--seed",
                "31",
                "--cores",
                "2",
                "--parallel-mode",
                "inside",
                "--emit-spins",
                "--json-out",
                j_inside.to_str().unwrap(),
            ])
            .output()
            .expect("run s3-f32 inside");
        assert!(
            out_in.status.success(),
            "s3-f32 {} inside failed: {}",
            retraction,
            String::from_utf8_lossy(&out_in.stderr)
        );

        let out_tr = Command::new(bin)
            .args([
                "solve",
                gset_small.to_str().unwrap(),
                "--kernel",
                "s3-f32",
                "--retraction",
                retraction,
                "--replicas",
                "5",
                "--sweeps",
                "16",
                "--warmup",
                "8",
                "--interval",
                "8",
                "--trials",
                "2",
                "--seed",
                "31",
                "--cores",
                "2",
                "--parallel-mode",
                "trials",
                "--emit-spins",
                "--json-out",
                j_trials.to_str().unwrap(),
            ])
            .output()
            .expect("run s3-f32 trials");
        assert!(
            out_tr.status.success(),
            "s3-f32 {} trials failed: {}",
            retraction,
            String::from_utf8_lossy(&out_tr.stderr)
        );

        let rep_in: SolveBatchReport =
            serde_json::from_str(&fs::read_to_string(&j_inside).unwrap()).unwrap();
        let rep_tr: SolveBatchReport =
            serde_json::from_str(&fs::read_to_string(&j_trials).unwrap()).unwrap();
        assert_eq!(rep_in.executed_kernel, expected_kernel);
        assert_eq!(rep_in.resolved_s3_dynamics, Some(expected_dyn));
        assert_eq!(rep_in.config.s3_dynamics, expected_dyn);
        assert_eq!(rep_in.config.replicas, 5);
        assert_eq!(rep_in.best_cut, rep_tr.best_cut);
        assert_eq!(rep_in.trial_records.len(), 2);
        for t in 0..2 {
            assert_eq!(
                rep_in.trial_records[t].state_fingerprint,
                rep_tr.trial_records[t].state_fingerprint
            );
            let s = rep_in.trial_records[t].best_spins.as_deref().unwrap();
            let (ecut, _) = eval_spin_string(&g8, s);
            assert_eq!(rep_in.trial_records[t].best_cut, ecut);
        }
    }

    let side_rcm = 36usize;
    let gset_rcm = dir.join("torus36.gset");
    let (n_rcm, _) = write_torus_gset(&gset_rcm, TorusDim::D2, side_rcm, 41).unwrap();
    assert!(n_rcm >= RCM_MIN_NODES);
    let (nr, er) = generate_torus_edges(TorusDim::D2, side_rcm, 41).unwrap();
    let gr = Graph::from_edges(nr, er).unwrap();
    let vcr = VertexColoring::compute(&gr);
    let profr = GraphProfile::analyze(&gr, &vcr);
    let mut cfg_rcm = SolveConfig::auto_for_s3(&profr);
    cfg_rcm.s3_dynamics = S3Dynamics::F32Cayley;
    cfg_rcm.replicas = 5;
    cfg_rcm.sweeps = 8;
    cfg_rcm.warmup_sweeps = 4;
    cfg_rcm.interval = 4;
    cfg_rcm.enable_rcm_reorder = true;
    let prep_rcm =
        PreparedSolver::prepare(gr.clone(), vcr.clone(), profr.clone(), &cfg_rcm, None).unwrap();
    assert!(prep_rcm.new_to_old().is_some());

    let j_rcm = dir.join("s3_f32_rcm.json");
    let out_rcm = Command::new(bin)
        .args([
            "solve",
            gset_rcm.to_str().unwrap(),
            "--kernel",
            "s3-f32",
            "--replicas",
            "5",
            "--sweeps",
            "8",
            "--warmup",
            "4",
            "--interval",
            "4",
            "--seed",
            "7",
            "--cores",
            "1",
            "--emit-spins",
            "--json-out",
            j_rcm.to_str().unwrap(),
        ])
        .output()
        .expect("run s3-f32 rcm");
    assert!(
        out_rcm.status.success(),
        "s3-f32 rcm failed: {}",
        String::from_utf8_lossy(&out_rcm.stderr)
    );
    let rep_rcm: SolveBatchReport =
        serde_json::from_str(&fs::read_to_string(&j_rcm).unwrap()).unwrap();
    assert!(rep_rcm.config.enable_rcm_reorder);
    assert_eq!(rep_rcm.executed_kernel, "s3-f32-cayley");
    assert_eq!(rep_rcm.resolved_s3_dynamics, Some(S3Dynamics::F32Cayley));
    let spins_rcm = rep_rcm.trial_records[0].best_spins.as_deref().unwrap();
    let (ecut_rcm, eising_rcm) = eval_spin_string(&gr, spins_rcm);
    assert_eq!(rep_rcm.best_cut, ecut_rcm);
    assert_eq!(rep_rcm.best_ising_energy, eising_rcm);

    for bad_args in [
        vec!["--kernel", "s1", "--retraction", "cayley"],
        vec!["--kernel", "metropolis", "--s3-dynamics", "f32-cayley"],
        vec![
            "--kernel",
            "s3",
            "--s3-dynamics",
            "f64-exp",
            "--retraction",
            "cayley",
        ],
        vec!["--kernel", "s3-f32", "--s3-dynamics", "f64-exp"],
        vec![
            "--kernel",
            "s3-f32",
            "--s3-dynamics",
            "f32-cayley",
            "--retraction",
            "projective",
        ],
    ] {
        let mut cmd = Command::new(bin);
        cmd.args([
            "solve",
            gset_small.to_str().unwrap(),
            "--no-certify",
            "--sweeps",
            "8",
            "--cores",
            "1",
        ]);
        cmd.args(&bad_args);
        let out = cmd.output().expect("run invalid s3 args");
        assert!(
            !out.status.success(),
            "expected failure for args {:?}",
            bad_args
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn s3_defaults_are_invariant_to_no_certify_on_2d_torus() {
    let dir = temp_test_dir("s3_defaults");
    let bin = env!("CARGO_BIN_EXE_phaseloom");

    for side in [4usize, 40] {
        let gset_path = dir.join(format!("torus{}.gset", side));
        write_torus_gset(&gset_path, TorusDim::D2, side, 17).unwrap();

        for kernel in ["s3", "s3-f32"] {
            let j_with_cert = dir.join(format!("t{}_{}_cert.json", side, kernel));
            let j_no_cert = dir.join(format!("t{}_{}_nocert.json", side, kernel));

            let out_with = Command::new(bin)
                .args([
                    "solve",
                    gset_path.to_str().unwrap(),
                    "--kernel",
                    kernel,
                    "--sweeps",
                    "8",
                    "--cores",
                    "1",
                    "--json-out",
                    j_with_cert.to_str().unwrap(),
                ])
                .output()
                .expect("run s3 with default certify");
            assert!(
                out_with.status.success(),
                "t{} {} default failed: {}",
                side,
                kernel,
                String::from_utf8_lossy(&out_with.stderr)
            );

            let out_without = Command::new(bin)
                .args([
                    "solve",
                    gset_path.to_str().unwrap(),
                    "--kernel",
                    kernel,
                    "--no-certify",
                    "--sweeps",
                    "8",
                    "--cores",
                    "1",
                    "--json-out",
                    j_no_cert.to_str().unwrap(),
                ])
                .output()
                .expect("run s3 with --no-certify");
            assert!(
                out_without.status.success(),
                "t{} {} --no-certify failed: {}",
                side,
                kernel,
                String::from_utf8_lossy(&out_without.stderr)
            );

            let v_with: Value =
                serde_json::from_str(&fs::read_to_string(&j_with_cert).unwrap()).unwrap();
            let v_without: Value =
                serde_json::from_str(&fs::read_to_string(&j_no_cert).unwrap()).unwrap();
            assert_eq!(v_with["config"]["alpha_deg"], v_without["config"]["alpha_deg"]);
            assert_eq!(v_with["config"]["alpha_deg"].as_f64(), Some(1.5));
            assert_eq!(
                v_with["config"]["warmup_sweeps"],
                v_without["config"]["warmup_sweeps"]
            );
            assert_eq!(v_with["config"]["replicas"], v_without["config"]["replicas"]);
            assert_eq!(v_with["config"]["interval"], v_without["config"]["interval"]);
            assert_eq!(v_with["config"]["warm_start_mwpm"].as_bool(), Some(false));
            assert_eq!(
                v_without["config"]["warm_start_mwpm"].as_bool(),
                Some(false)
            );
            if kernel == "s3-f32" {
                assert_eq!(v_with["config"]["replicas"].as_u64(), Some(48));
                assert_eq!(v_with["config"]["certify_torus"].as_bool(), Some(false));
                assert_eq!(v_with["executed_kernel"].as_str(), Some("s3-f32-cayley"));
            }
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

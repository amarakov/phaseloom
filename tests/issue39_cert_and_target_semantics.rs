#![cfg(all(feature = "cli", feature = "torus-cert"))]
use phaseloom::graph::{generate_torus_edges, write_torus_gset, Graph, TorusDim, VertexColoring};
use phaseloom::kw_window::solve_kw_from_repair;
use phaseloom::profile::{GraphProfile, KernelKind, ParallelMode, SolveConfig};
use phaseloom::solver::{
    run_solve_batch, BatchRunOptions, CertificationOutcome, PreparedSolver, SolveBatchReport,
};
use phaseloom::torus_cert::{certify_torus_graph, TorusMatchingRepair};
use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn make_temp_dir(tag: &str) -> PathBuf {
    let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "phaseloom_issue39_{}_{}_{}",
        tag,
        std::process::id(),
        id
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn find_direct_torus(length: usize) -> (Graph, u64, i64) {
    for seed in 1u64..=128 {
        let (n, edges) = generate_torus_edges(TorusDim::D2, length, seed).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        if let Some((dec, _)) = certify_torus_graph(&g, 1, seed, true).unwrap() {
            if dec.has_direct_witness {
                return (g, seed, dec.upper_bound);
            }
        }
    }
    panic!("failed to find direct-certified L={} torus", length);
}

fn find_seam_certified_nondirect_torus(length: usize) -> (Graph, u64, i64) {
    for seed in 1u64..=256 {
        let (n, edges) = generate_torus_edges(TorusDim::D2, length, seed).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        if let Some((dec, repair)) = certify_torus_graph(&g, 1, seed, true).unwrap() {
            if !dec.has_direct_witness {
                let kw0 = solve_kw_from_repair(&g, &repair, 0).unwrap();
                if kw0.certified_optimal {
                    return (g, seed, dec.upper_bound);
                }
            }
        }
    }
    panic!(
        "failed to find seam-certified non-direct L={} torus",
        length
    );
}

fn find_kw_certified_nondirect_torus(length: usize, max_windows: usize) -> (Graph, u64, i64) {
    for seed in 1u64..=256 {
        let (n, edges) = generate_torus_edges(TorusDim::D2, length, seed).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        if let Some((dec, repair)) = certify_torus_graph(&g, 1, seed, true).unwrap() {
            if !dec.has_direct_witness {
                let kw0 = solve_kw_from_repair(&g, &repair, 0).unwrap();
                if !kw0.certified_optimal {
                    let kw = solve_kw_from_repair(&g, &repair, max_windows).unwrap();
                    if kw.certified_optimal && kw.windows_run >= 1 {
                        return (g, seed, dec.upper_bound);
                    }
                }
            }
        }
    }
    panic!(
        "failed to find kw-certified non-direct L={} torus",
        length
    );
}

fn find_noncertified_nondirect_torus(length: usize) -> (Graph, u64, i64, TorusMatchingRepair) {
    for seed in 1u64..=256 {
        let (n, edges) = generate_torus_edges(TorusDim::D2, length, seed).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        if let Some((dec, repair)) = certify_torus_graph(&g, 1, seed, true).unwrap() {
            if !dec.has_direct_witness {
                let kw1 = solve_kw_from_repair(&g, &repair, 1).unwrap();
                if !kw1.certified_optimal {
                    return (g, seed, dec.upper_bound, repair);
                }
            }
        }
    }
    panic!("failed to find non-certified non-direct L={} torus", length);
}

struct RunSpec {
    seed: u64,
    kernel: KernelKind,
    replicas: usize,
    kw_windows: usize,
    warm_start_mwpm: bool,
    warm_start_random_frac: f64,
    target_cut: Option<i64>,
    stop_on_target: bool,
}

fn run_batch(g: &Graph, spec: RunSpec) -> SolveBatchReport {
    let vc = VertexColoring::compute(g);
    let prof = GraphProfile::analyze(g, &vc);
    let mut cfg = SolveConfig::auto_for(&prof, true);
    cfg.kernel = spec.kernel;
    cfg.replicas = spec.replicas;
    cfg.sweeps = 8;
    cfg.warmup_sweeps = 8;
    cfg.interval = 8;
    cfg.kw_windows = spec.kw_windows;
    cfg.warm_start_mwpm = spec.warm_start_mwpm;
    cfg.warm_start_random_frac = spec.warm_start_random_frac;
    cfg.no_rgcx = true;
    run_solve_batch(
        g.clone(),
        vc,
        prof,
        cfg,
        BatchRunOptions {
            trials: 1,
            seed: spec.seed,
            cores: 1,
            parallel_mode: ParallelMode::Inside,
            target_cut: spec.target_cut,
            stop_on_target: spec.stop_on_target,
            emit_spins: false,
        },
    )
    .unwrap()
}

#[test]
fn direct_seam_and_kw_exits_preserve_unreachable_target_and_report_no_hits() {
    let (g_dir, seed_dir, u_dir) = find_direct_torus(8);
    let rep_dir_default = run_batch(
        &g_dir,
        RunSpec {
            seed: seed_dir,
            kernel: KernelKind::S1,
            replicas: 16,
            kw_windows: 0,
            warm_start_mwpm: true,
            warm_start_random_frac: 0.5,
            target_cut: None,
            stop_on_target: false,
        },
    );
    assert_eq!(rep_dir_default.executed_kernel, "cert-direct");
    assert_eq!(rep_dir_default.trials, 0);
    assert_eq!(rep_dir_default.hits, 0);
    assert_eq!(rep_dir_default.hit_rate, 0.0);
    assert!(rep_dir_default.hit_statistics.is_none());
    assert_eq!(rep_dir_default.requested_target, None);
    assert_eq!(rep_dir_default.effective_stop_target, Some(u_dir));
    assert_eq!(rep_dir_default.target_cut, Some(u_dir));
    assert!(rep_dir_default.stop_on_target);
    let c_dir_def = rep_dir_default.certification.as_ref().unwrap();
    assert_eq!(c_dir_def.outcome, CertificationOutcome::CertifiedDirect);
    assert!(c_dir_def.certified_direct);
    assert!(c_dir_def.certified_optimal);
    assert_eq!(c_dir_def.optimality_gap, Some(0));
    assert!(!c_dir_def.kw_certified);
    assert!(!c_dir_def.warm_start_used);
    assert_eq!(c_dir_def.warm_start_replicas, 0);

    let unreach_dir = u_dir + 1;
    let rep_dir_unreach = run_batch(
        &g_dir,
        RunSpec {
            seed: seed_dir,
            kernel: KernelKind::S1,
            replicas: 16,
            kw_windows: 0,
            warm_start_mwpm: true,
            warm_start_random_frac: 0.5,
            target_cut: Some(unreach_dir),
            stop_on_target: false,
        },
    );
    assert_eq!(rep_dir_unreach.executed_kernel, "cert-direct");
    assert_eq!(rep_dir_unreach.trials, 0);
    assert_eq!(rep_dir_unreach.hits, 0);
    assert_eq!(rep_dir_unreach.hit_rate, 0.0);
    assert!(rep_dir_unreach.hit_statistics.is_none());
    assert_eq!(rep_dir_unreach.requested_target, Some(unreach_dir));
    assert_eq!(rep_dir_unreach.effective_stop_target, Some(unreach_dir));
    assert_eq!(rep_dir_unreach.target_cut, Some(unreach_dir));
    assert!(!rep_dir_unreach.stop_on_target);
    assert_eq!(rep_dir_unreach.best_cut, u_dir);
    assert_eq!(
        rep_dir_unreach.certification.as_ref().unwrap().outcome,
        CertificationOutcome::CertifiedDirect
    );

    let (g_seam, seed_seam, u_seam) = find_seam_certified_nondirect_torus(8);
    for kw_win in [0usize, 1usize] {
        let rep = run_batch(
            &g_seam,
            RunSpec {
                seed: seed_seam,
                kernel: KernelKind::S1,
                replicas: 16,
                kw_windows: kw_win,
                warm_start_mwpm: true,
                warm_start_random_frac: 0.5,
                target_cut: Some(u_seam + 1),
                stop_on_target: false,
            },
        );
        assert_eq!(rep.executed_kernel, "cert-seam");
        assert_eq!(rep.trials, 0);
        assert_eq!(rep.hits, 0);
        assert_eq!(rep.hit_rate, 0.0);
        assert!(rep.hit_statistics.is_none());
        assert_eq!(rep.requested_target, Some(u_seam + 1));
        assert_eq!(rep.effective_stop_target, Some(u_seam + 1));
        assert_eq!(rep.target_cut, Some(u_seam + 1));
        assert_eq!(rep.best_cut, u_seam);
        let c = rep.certification.as_ref().unwrap();
        assert!(!c.certified_direct);
        assert!(c.certified_optimal);
        assert_eq!(c.outcome, CertificationOutcome::CertifiedSeam);
        assert_eq!(c.optimality_gap, Some(0));
        assert_eq!(c.kw_windows_run, 0);
        assert_eq!(c.kw_init_cut, Some(u_seam));
        assert_eq!(c.kw_best_cut, Some(u_seam));
        assert!(!c.kw_certified);
        assert!(!c.warm_start_used);
        assert_eq!(c.warm_start_replicas, 0);
    }

    let (g_kw, seed_kw, u_kw) = find_kw_certified_nondirect_torus(12, 8);
    let rep_kw = run_batch(
        &g_kw,
        RunSpec {
            seed: seed_kw,
            kernel: KernelKind::S1,
            replicas: 16,
            kw_windows: 8,
            warm_start_mwpm: true,
            warm_start_random_frac: 0.5,
            target_cut: Some(u_kw + 1),
            stop_on_target: true,
        },
    );
    assert_eq!(rep_kw.executed_kernel, "cert-kw");
    assert_eq!(rep_kw.trials, 0);
    assert_eq!(rep_kw.hits, 0);
    assert_eq!(rep_kw.hit_rate, 0.0);
    assert!(rep_kw.hit_statistics.is_none());
    assert_eq!(rep_kw.requested_target, Some(u_kw + 1));
    assert_eq!(rep_kw.effective_stop_target, Some(u_kw + 1));
    assert_eq!(rep_kw.target_cut, Some(u_kw + 1));
    assert!(rep_kw.stop_on_target);
    assert_eq!(rep_kw.best_cut, u_kw);
    let c_kw = rep_kw.certification.as_ref().unwrap();
    assert!(!c_kw.certified_direct);
    assert!(c_kw.certified_optimal);
    assert_eq!(c_kw.outcome, CertificationOutcome::CertifiedKw);
    assert_eq!(c_kw.optimality_gap, Some(0));
    assert!(c_kw.kw_windows_run >= 1);
    assert!(c_kw.kw_certified);
    assert!(!c_kw.warm_start_used);
    assert_eq!(c_kw.warm_start_replicas, 0);
}

#[test]
fn s3_drops_unused_torus_repair_and_reports_warm_start_truthfully() {
    let (g, seed, u, repair) = find_noncertified_nondirect_torus(12);
    let vc = VertexColoring::compute(&g);
    let prof = GraphProfile::analyze(&g, &vc);

    let prep_s3 = PreparedSolver::build_with_rcm(
        g.clone(),
        vc.clone(),
        prof.clone(),
        KernelKind::S3,
        Some(repair),
        false,
    )
    .unwrap();
    assert!(prep_s3.torus_repair().is_none());

    let (g_other, _, _) = find_direct_torus(8);
    let vc_other = VertexColoring::compute(&g_other);
    let prof_other = GraphProfile::analyze(&g_other, &vc_other);
    let (_, _, _, repair_12) = find_noncertified_nondirect_torus(12);
    assert!(PreparedSolver::build_with_rcm(
        g_other,
        vc_other,
        prof_other,
        KernelKind::S3,
        Some(repair_12),
        false,
    )
    .is_err());

    let rep_s3_no_kw = run_batch(
        &g,
        RunSpec {
            seed,
            kernel: KernelKind::S3,
            replicas: 16,
            kw_windows: 0,
            warm_start_mwpm: true,
            warm_start_random_frac: 0.5,
            target_cut: None,
            stop_on_target: false,
        },
    );
    assert_eq!(rep_s3_no_kw.trials, 1);
    let hs = rep_s3_no_kw.hit_statistics.expect("hit stats present");
    assert_eq!(hs.trials, 1);
    assert_eq!(hs.hits, rep_s3_no_kw.hits);
    assert_eq!(hs.hit_rate, rep_s3_no_kw.hit_rate);
    let c_s3_no_kw = rep_s3_no_kw.certification.as_ref().unwrap();
    assert!(!c_s3_no_kw.warm_start_used);
    assert_eq!(c_s3_no_kw.warm_start_replicas, 0);
    assert!(rep_s3_no_kw.best_cut <= u);

    let rep_s3_kw = run_batch(
        &g,
        RunSpec {
            seed,
            kernel: KernelKind::S3,
            replicas: 16,
            kw_windows: 1,
            warm_start_mwpm: true,
            warm_start_random_frac: 0.5,
            target_cut: None,
            stop_on_target: false,
        },
    );
    assert_eq!(rep_s3_kw.trials, 1);
    let c_s3_kw = rep_s3_kw.certification.as_ref().unwrap();
    assert!(c_s3_kw.warm_start_used);
    assert_eq!(c_s3_kw.warm_start_replicas, 2);

    let rep_s1_zero = run_batch(
        &g,
        RunSpec {
            seed,
            kernel: KernelKind::S1,
            replicas: 16,
            kw_windows: 0,
            warm_start_mwpm: true,
            warm_start_random_frac: 1.0,
            target_cut: None,
            stop_on_target: false,
        },
    );
    let c_s1_zero = rep_s1_zero.certification.as_ref().unwrap();
    assert!(!c_s1_zero.warm_start_used);
    assert_eq!(c_s1_zero.warm_start_replicas, 0);

    let rep_s1_half = run_batch(
        &g,
        RunSpec {
            seed,
            kernel: KernelKind::S1,
            replicas: 16,
            kw_windows: 0,
            warm_start_mwpm: true,
            warm_start_random_frac: 0.5,
            target_cut: None,
            stop_on_target: false,
        },
    );
    let c_s1_half = rep_s1_half.certification.as_ref().unwrap();
    assert!(c_s1_half.warm_start_used);
    assert_eq!(c_s1_half.warm_start_replicas, 8);
}

#[test]
fn cli_certify_kw0_vs_kw1_parity_and_solve_unreachable_target() {
    let (_g_seam, seed_seam, u_seam) = find_seam_certified_nondirect_torus(8);
    let dir = make_temp_dir("cli");
    let gset_path = dir.join("seam_torus8.gset");
    write_torus_gset(&gset_path, TorusDim::D2, 8, seed_seam).unwrap();
    let bin = env!("CARGO_BIN_EXE_phaseloom");

    let mut certify_jsons = Vec::new();
    for kw_win in ["0", "1"] {
        let out = Command::new(bin)
            .args([
                "certify",
                gset_path.to_str().unwrap(),
                "--seed",
                &seed_seam.to_string(),
                "--kw-windows",
                kw_win,
                "--cores",
                "1",
                "--json",
            ])
            .output()
            .expect("run phaseloom certify");
        assert!(
            out.status.success(),
            "certify failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let parsed: Value = serde_json::from_slice(&out.stdout).expect("parse certify json");
        certify_jsons.push(parsed);
    }

    for j in &certify_jsons {
        assert_eq!(j["supported_torus"], Value::Bool(true));
        assert_eq!(j["certified_direct"], Value::Bool(false));
        assert_eq!(j["certified_optimal"], Value::Bool(true));
        assert_eq!(j["outcome"], Value::String("certified_seam".to_string()));
        assert_eq!(j["kw_certified"], Value::Bool(false));
        assert_eq!(j["kw_windows_run"], Value::Number(0.into()));
        assert_eq!(j["optimality_gap"], Value::Number(0.into()));
        assert_eq!(j["upper_bound"], Value::Number(u_seam.into()));
        assert_eq!(j["kw_init_cut"], Value::Number(u_seam.into()));
        assert_eq!(j["kw_best_cut"], Value::Number(u_seam.into()));
    }

    let unreach = u_seam + 1;
    let json_path = dir.join("solve_report.json");
    let solve_out = Command::new(bin)
        .args([
            "solve",
            gset_path.to_str().unwrap(),
            "--seed",
            &seed_seam.to_string(),
            "--kw-windows",
            "1",
            "--target",
            &unreach.to_string(),
            "--cores",
            "1",
            "--json-out",
            json_path.to_str().unwrap(),
        ])
        .output()
        .expect("run phaseloom solve");
    assert!(
        solve_out.status.success(),
        "solve failed: {}",
        String::from_utf8_lossy(&solve_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&solve_out.stdout);
    assert!(
        !stdout.contains("hits=1/0"),
        "fabricated 1/0 hit printed: {}",
        stdout
    );
    assert!(
        stdout.contains("hits=n/a"),
        "expected hits=n/a in stdout: {}",
        stdout
    );
    assert!(
        stdout.contains("kernel=cert-seam"),
        "expected kernel=cert-seam in stdout: {}",
        stdout
    );
    assert!(
        stdout.contains("outcome=certified_seam"),
        "expected outcome=certified_seam in stdout: {}",
        stdout
    );

    let report_text = fs::read_to_string(&json_path).expect("read solve json");
    let report: Value = serde_json::from_str(&report_text).expect("parse solve json");
    assert_eq!(report["executed_kernel"], Value::String("cert-seam".to_string()));
    assert_eq!(report["trials"], Value::Number(0.into()));
    assert_eq!(report["hits"], Value::Number(0.into()));
    assert_eq!(report["hit_rate"], serde_json::json!(0.0));
    assert!(report["hit_statistics"].is_null());
    assert_eq!(report["requested_target"], Value::Number(unreach.into()));
    assert_eq!(
        report["effective_stop_target"],
        Value::Number(unreach.into())
    );
    assert_eq!(report["target_cut"], Value::Number(unreach.into()));
    assert_eq!(report["best_cut"], Value::Number(u_seam.into()));
    assert_eq!(
        report["certification"]["outcome"],
        Value::String("certified_seam".to_string())
    );
    assert_eq!(report["certification"]["warm_start_used"], Value::Bool(false));
    assert_eq!(
        report["certification"]["warm_start_replicas"],
        Value::Number(0.into())
    );

    let _ = fs::remove_dir_all(&dir);
}

#![cfg(all(feature = "cli", feature = "torus-cert"))]
use phaseloom::graph::{generate_torus_edges, write_torus_gset, Graph, TorusDim, VertexColoring};
use phaseloom::kw_window::solve_kw_from_repair;
use phaseloom::profile::{GraphProfile, KernelKind, ParallelMode, S3Dynamics, SolveConfig};
use phaseloom::rgcx::PairSchedule;
use phaseloom::solver::{
    bits_to_spin_string, check_batch_ram_budget, estimate_batch_retained_output_bytes,
    run_solve_batch, BatchRunOptions, CertificationOutcome, PreparedSolver, SolveBatchReport,
    TRIAL_RAM_BUDGET_BYTES,
};
use phaseloom::torus_cert::certify_torus_graph;
use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

fn make_temp_dir(tag: &str) -> PathBuf {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let idx = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "phaseloom_issue41_{}_{}_{}",
        tag,
        std::process::id(),
        idx
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn eval_spin_string(g: &Graph, spins: &str) -> (i64, i64) {
    assert_eq!(spins.len(), g.num_nodes());
    let mut bits = vec![0u64; g.num_words()];
    for (u, ch) in spins.chars().enumerate() {
        match ch {
            '1' => bits[u >> 6] |= 1u64 << (u & 63),
            '0' => {}
            other => panic!("unexpected spin char {}", other),
        }
    }
    let cut = g.calculate_cut_bits(&bits);
    let ising = g.ising_energy_from_objective(cut);
    (cut, ising)
}

fn make_config(kernel: KernelKind, replicas: usize, sweeps: usize, enable_rcm: bool) -> SolveConfig {
    SolveConfig {
        kernel,
        s3_dynamics: S3Dynamics::Auto,
        replicas,
        sweeps,
        warmup_sweeps: sweeps / 2,
        interval: (sweeps / 2).max(1),
        alpha_deg: 3.5,
        temperature: 0.46,
        temp_final: None,
        quench: false,
        no_rgcx: false,
        s3_random_cuts: 4,
        pair_schedule: PairSchedule::Butterfly2,
        certify_torus: false,
        certify_attempts: 1,
        warm_start_mwpm: false,
        warm_start_jitter_deg: 0.0,
        warm_start_random_frac: 0.5,
        kw_windows: 0,
        enable_rcm_reorder: enable_rcm,
    }
}

#[test]
fn into_unpermuted_old_bits_zero_copy_when_rcm_inactive() {
    let mut edges = Vec::new();
    let n = 67usize;
    for i in 0..n {
        edges.push((i as u32, ((i + 1) % n) as u32, if i % 3 == 0 { -1 } else { 1 }));
    }
    let g = Graph::from_edges(n, edges).expect("graph");
    let vc = VertexColoring::compute(&g);
    let prof = GraphProfile::analyze(&g, &vc);

    let prep_no_rcm =
        PreparedSolver::build_with_rcm(g.clone(), vc.clone(), prof.clone(), KernelKind::S1, None, false)
            .expect("prep without rcm");
    assert!(prep_no_rcm.new_to_old().is_none());

    let bits = vec![0xA5A5_5A5A_1234_5678u64, 0xFFFF_FFFF_FFFF_FFFFu64];
    let expected = prep_no_rcm.unpermute_internal_bits_to_old(&bits);
    let orig_ptr = bits.as_ptr();
    let orig_cap = bits.capacity();
    let moved = prep_no_rcm.into_unpermuted_old_bits(bits);
    assert_eq!(moved.as_ptr(), orig_ptr);
    assert_eq!(moved.capacity(), orig_cap);
    assert_eq!(moved, expected);
    assert_eq!(moved.last().copied().unwrap() & !g.last_word_mask(), 0);

    let extra = vec![0xA5A5_5A5A_1234_5678u64, 0xFFFF_FFFF_FFFF_FFFFu64, 0xDEAD_BEEFu64];
    let extra_expected = prep_no_rcm.unpermute_internal_bits_to_old(&extra);
    assert_eq!(extra_expected.len(), g.num_words());
    let extra_ptr = extra.as_ptr();
    let extra_moved = prep_no_rcm.into_unpermuted_old_bits(extra);
    assert_eq!(extra_moved.as_ptr(), extra_ptr);
    assert_eq!(extra_moved.len(), g.num_words());
    assert_eq!(extra_moved, extra_expected);
    assert_eq!(extra_moved.last().copied().unwrap() & !g.last_word_mask(), 0);

    let empty_g = Graph::from_edges(0, Vec::new()).expect("empty graph");
    let empty_vc = VertexColoring::compute(&empty_g);
    let empty_prof = GraphProfile::analyze(&empty_g, &empty_vc);
    let prep_empty =
        PreparedSolver::build_with_rcm(empty_g, empty_vc, empty_prof, KernelKind::S1, None, false)
            .expect("empty prep");
    assert!(prep_empty.new_to_old().is_none());
    assert!(prep_empty.unpermute_internal_bits_to_old(&[]).is_empty());
    assert!(prep_empty.into_unpermuted_old_bits(Vec::new()).is_empty());

    let (tn, tedges) = generate_torus_edges(TorusDim::D2, 50, 7).expect("torus 50x50");
    assert_eq!(tn % 64, 4);
    let tg = Graph::from_edges(tn, tedges).expect("torus graph");
    let tvc = VertexColoring::compute(&tg);
    let tprof = GraphProfile::analyze(&tg, &tvc);
    let prep_rcm =
        PreparedSolver::build_with_rcm(tg.clone(), tvc, tprof, KernelKind::S1, None, true)
            .expect("prep with rcm");
    assert!(prep_rcm.new_to_old().is_some());

    let mut tbits = Vec::with_capacity(tg.num_words());
    for i in 0..tg.num_words() {
        tbits.push((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x55AA_55AA_1122_3344);
    }
    if let Some(last) = tbits.last_mut() {
        *last = u64::MAX;
    }
    let t_expected = prep_rcm.unpermute_internal_bits_to_old(&tbits);
    let t_moved = prep_rcm.into_unpermuted_old_bits(tbits);
    assert_eq!(t_moved, t_expected);
    assert_eq!(t_moved.len(), tg.num_words());
    assert_eq!(t_moved.last().copied().unwrap() & !tg.last_word_mask(), 0);
}

#[test]
fn certified_early_exits_populate_best_witness_bits() {
    let run_cert_batch = |g: &Graph, seed: u64, kw_windows: usize| -> SolveBatchReport {
        let vc = VertexColoring::compute(g);
        let prof = GraphProfile::analyze(g, &vc);
        let mut cfg = make_config(KernelKind::S1, 16, 16, false);
        cfg.certify_torus = true;
        cfg.certify_attempts = 1;
        cfg.kw_windows = kw_windows;
        run_solve_batch(
            g.clone(),
            vc,
            prof,
            cfg,
            BatchRunOptions {
                trials: 2,
                seed,
                cores: 1,
                parallel_mode: ParallelMode::Inside,
                target_cut: None,
                stop_on_target: false,
                emit_spins: false,
            },
        )
        .expect("cert batch")
    };

    let (g_dir, seed_dir, u_dir) = (1u64..=128)
        .find_map(|seed| {
            let (n, edges) = generate_torus_edges(TorusDim::D2, 8, seed).unwrap();
            let g = Graph::from_edges(n, edges).unwrap();
            if let Some((dec, _)) = certify_torus_graph(&g, 1, seed, true).unwrap() {
                if dec.has_direct_witness {
                    return Some((g, seed, dec.upper_bound));
                }
            }
            None
        })
        .expect("direct torus");
    let rep_dir = run_cert_batch(&g_dir, seed_dir, 0);
    assert_eq!(rep_dir.executed_kernel, "cert-direct");
    assert_eq!(
        rep_dir.certification.as_ref().unwrap().outcome,
        CertificationOutcome::CertifiedDirect
    );
    let w_dir = rep_dir.best_witness_bits.as_ref().expect("direct witness");
    assert_eq!(w_dir.len(), g_dir.num_words());
    assert_eq!(g_dir.calculate_cut_bits(w_dir), u_dir);
    assert_eq!(w_dir.last().copied().unwrap() & !g_dir.last_word_mask(), 0);
    assert!(!serde_json::to_string(&rep_dir).unwrap().contains("best_witness_bits"));

    let (g_seam, seed_seam, u_seam) = (1u64..=256)
        .find_map(|seed| {
            let (n, edges) = generate_torus_edges(TorusDim::D2, 8, seed).unwrap();
            let g = Graph::from_edges(n, edges).unwrap();
            if let Some((dec, repair)) = certify_torus_graph(&g, 1, seed, true).unwrap() {
                if !dec.has_direct_witness {
                    let kw0 = solve_kw_from_repair(&g, &repair, 0).unwrap();
                    if kw0.certified_optimal {
                        return Some((g, seed, dec.upper_bound));
                    }
                }
            }
            None
        })
        .expect("seam torus");
    let rep_seam = run_cert_batch(&g_seam, seed_seam, 0);
    assert_eq!(rep_seam.executed_kernel, "cert-seam");
    assert_eq!(
        rep_seam.certification.as_ref().unwrap().outcome,
        CertificationOutcome::CertifiedSeam
    );
    let w_seam = rep_seam.best_witness_bits.as_ref().expect("seam witness");
    assert_eq!(w_seam.len(), g_seam.num_words());
    assert_eq!(g_seam.calculate_cut_bits(w_seam), u_seam);
    assert_eq!(w_seam.last().copied().unwrap() & !g_seam.last_word_mask(), 0);

    let (g_kw, seed_kw, u_kw) = (1u64..=256)
        .find_map(|seed| {
            let (n, edges) = generate_torus_edges(TorusDim::D2, 12, seed).unwrap();
            let g = Graph::from_edges(n, edges).unwrap();
            if let Some((dec, repair)) = certify_torus_graph(&g, 1, seed, true).unwrap() {
                if !dec.has_direct_witness {
                    let kw0 = solve_kw_from_repair(&g, &repair, 0).unwrap();
                    if !kw0.certified_optimal {
                        let kw = solve_kw_from_repair(&g, &repair, 8).unwrap();
                        if kw.certified_optimal && kw.windows_run >= 1 {
                            return Some((g, seed, dec.upper_bound));
                        }
                    }
                }
            }
            None
        })
        .expect("kw torus");
    let rep_kw = run_cert_batch(&g_kw, seed_kw, 8);
    assert_eq!(rep_kw.executed_kernel, "cert-kw");
    assert_eq!(
        rep_kw.certification.as_ref().unwrap().outcome,
        CertificationOutcome::CertifiedKw
    );
    let w_kw = rep_kw.best_witness_bits.as_ref().expect("kw witness");
    assert_eq!(w_kw.len(), g_kw.num_words());
    assert_eq!(g_kw.calculate_cut_bits(w_kw), u_kw);
    assert_eq!(w_kw.last().copied().unwrap() & !g_kw.last_word_mask(), 0);
}

#[test]
fn batch_retained_output_estimate_and_ram_budget() {
    let n_large = 100_000_000usize;
    let witness_bytes = n_large.div_ceil(64) * 8;
    assert_eq!(witness_bytes, 12_500_000);

    assert_eq!(estimate_batch_retained_output_bytes(n_large, 0, false), 0);
    assert_eq!(estimate_batch_retained_output_bytes(n_large, 0, true), 0);
    assert_eq!(
        estimate_batch_retained_output_bytes(n_large, 1, false),
        witness_bytes
    );
    assert_eq!(
        estimate_batch_retained_output_bytes(n_large, 100, false),
        witness_bytes
    );
    assert_eq!(
        estimate_batch_retained_output_bytes(n_large, 1000, false),
        witness_bytes
    );
    assert_eq!(
        estimate_batch_retained_output_bytes(n_large, 100, true),
        100 * n_large + witness_bytes
    );

    let emit_100 = estimate_batch_retained_output_bytes(n_large, 100, true);
    assert!(emit_100 > TRIAL_RAM_BUDGET_BYTES);
    assert!(check_batch_ram_budget(1024, emit_100, TRIAL_RAM_BUDGET_BYTES, false).is_err());
    assert_eq!(
        check_batch_ram_budget(1024, emit_100, TRIAL_RAM_BUDGET_BYTES, true).unwrap(),
        1
    );

    let half_budget = TRIAL_RAM_BUDGET_BYTES / 2;
    assert_eq!(
        check_batch_ram_budget(half_budget, witness_bytes, TRIAL_RAM_BUDGET_BYTES, false).unwrap(),
        1
    );
    assert_eq!(
        check_batch_ram_budget(half_budget, 0, TRIAL_RAM_BUDGET_BYTES, false).unwrap(),
        2
    );
    assert!(check_batch_ram_budget(0, 0, TRIAL_RAM_BUDGET_BYTES, false).is_err());
    assert!(check_batch_ram_budget(0, 0, TRIAL_RAM_BUDGET_BYTES, true).is_err());
}

#[test]
fn batch_best_witness_bits_matches_winning_trial_and_not_serialized() {
    let (n, edges) = generate_torus_edges(TorusDim::D2, 8, 19).expect("torus");
    let g = Graph::from_edges(n, edges).expect("graph");
    let vc = VertexColoring::compute(&g);
    let prof = GraphProfile::analyze(&g, &vc);

    for (kernel, replicas) in [
        (KernelKind::S1, 16usize),
        (KernelKind::S3, 8usize),
        (KernelKind::MetropolisMsc, 64usize),
    ] {
        let cfg = make_config(kernel, replicas, 32, false);
        let rep_without = run_solve_batch(
            g.clone(),
            vc.clone(),
            prof.clone(),
            cfg.clone(),
            BatchRunOptions {
                trials: 4,
                seed: 23,
                cores: 1,
                parallel_mode: ParallelMode::Inside,
                target_cut: None,
                stop_on_target: false,
                emit_spins: false,
            },
        )
        .expect("batch without emit_spins");

        let rep_with = run_solve_batch(
            g.clone(),
            vc.clone(),
            prof.clone(),
            cfg.clone(),
            BatchRunOptions {
                trials: 4,
                seed: 23,
                cores: 1,
                parallel_mode: ParallelMode::Inside,
                target_cut: None,
                stop_on_target: false,
                emit_spins: true,
            },
        )
        .expect("batch with emit_spins");

        let rep_trials = run_solve_batch(
            g.clone(),
            vc.clone(),
            prof.clone(),
            cfg,
            BatchRunOptions {
                trials: 4,
                seed: 23,
                cores: 2,
                parallel_mode: ParallelMode::Trials,
                target_cut: None,
                stop_on_target: false,
                emit_spins: false,
            },
        )
        .expect("parallel batch without emit_spins");

        let w0 = rep_without.best_witness_bits.as_ref().expect("witness present");
        let w1 = rep_with.best_witness_bits.as_ref().expect("witness present");
        let wt = rep_trials.best_witness_bits.as_ref().expect("witness present");
        assert_eq!(w0, w1);
        assert_eq!(w0, wt);
        assert_eq!(w0.len(), g.num_words());
        assert_eq!(g.calculate_cut_bits(w0), rep_without.best_cut);
        assert_eq!(w0.last().copied().unwrap() & !g.last_word_mask(), 0);

        let winner = rep_with
            .trial_records
            .iter()
            .filter(|tr| tr.best_cut == rep_with.best_cut)
            .min_by_key(|tr| tr.trial_idx)
            .expect("winning trial");
        assert_eq!(
            winner.best_spins.as_deref(),
            Some(bits_to_spin_string(w0, n).as_str())
        );

        let json_str = serde_json::to_string(&rep_without).expect("serialize report");
        assert!(!json_str.contains("best_witness_bits"));
        assert!(!json_str.contains("best_spins"));
        let decoded: SolveBatchReport = serde_json::from_str(&json_str).expect("deserialize");
        assert!(decoded.best_witness_bits.is_none());
        assert_eq!(decoded.best_cut, rep_without.best_cut);
        assert_eq!(decoded.trial_records.len(), 4);
    }
}

#[test]
fn cli_streamed_json_outputs_parse_and_stream_chunked_spins() {
    let dir = make_temp_dir("cli_json");
    let gset_small = dir.join("t8.gset");
    let gset_chunked = dir.join("t66.gset");
    let (n_small, _) = write_torus_gset(&gset_small, TorusDim::D2, 8, 31).expect("write t8");
    let (n_chunked, _) = write_torus_gset(&gset_chunked, TorusDim::D2, 66, 37).expect("write t66");
    assert_eq!(n_small, 64);
    assert_eq!(n_chunked, 4356);
    assert!(n_chunked > 4096);

    let bin = env!("CARGO_BIN_EXE_phaseloom");

    let s1_json = dir.join("s1.json");
    let out_s1 = Command::new(bin)
        .args([
            "solve",
            gset_small.to_str().unwrap(),
            "--kernel",
            "s1",
            "--no-certify",
            "--trials",
            "2",
            "--replicas",
            "16",
            "--sweeps",
            "16",
            "--interval",
            "8",
            "--cores",
            "2",
            "--emit-spins",
            "--json-out",
            s1_json.to_str().unwrap(),
        ])
        .output()
        .expect("run solve s1");
    assert!(
        out_s1.status.success(),
        "solve s1 failed: {}",
        String::from_utf8_lossy(&out_s1.stderr)
    );
    let s1_raw = fs::read_to_string(&s1_json).expect("read s1 json");
    assert!(s1_raw.ends_with('\n'));
    assert!(!s1_raw.contains("best_witness_bits"));
    let s1_rep: SolveBatchReport = serde_json::from_str(&s1_raw).expect("parse s1 report");
    assert_eq!(s1_rep.trial_records.len(), 2);
    assert!(s1_rep.trial_records.iter().all(|tr| tr.best_spins.is_some()));

    let s3_json = dir.join("s3_chunked.json");
    let out_s3 = Command::new(bin)
        .args([
            "solve",
            gset_chunked.to_str().unwrap(),
            "--kernel",
            "s3-f32",
            "--no-certify",
            "--trials",
            "1",
            "--replicas",
            "8",
            "--sweeps",
            "4",
            "--warmup",
            "0",
            "--interval",
            "0",
            "--seed",
            "11",
            "--cores",
            "1",
            "--emit-spins",
            "--json-out",
            s3_json.to_str().unwrap(),
        ])
        .output()
        .expect("run solve s3-f32");
    assert!(
        out_s3.status.success(),
        "solve s3-f32 failed: {}",
        String::from_utf8_lossy(&out_s3.stderr)
    );
    let s3_raw = fs::read_to_string(&s3_json).expect("read s3 json");
    assert!(s3_raw.ends_with('\n'));
    let s3_val: Value = serde_json::from_str(&s3_raw).expect("parse s3 json");
    let s3_rep: SolveBatchReport = serde_json::from_str(&s3_raw).expect("parse s3 report");
    assert_eq!(s3_rep.executed_kernel, "s3-f32-cayley");
    assert_eq!(s3_rep.resolved_s3_dynamics, Some(S3Dynamics::F32Cayley));
    let spin_str = s3_val["trial_records"][0]["best_spins"]
        .as_str()
        .expect("s3 best_spins string");
    assert_eq!(spin_str.len(), n_chunked);
    let (tn, tedges) = generate_torus_edges(TorusDim::D2, 66, 37).expect("t66");
    let tg = Graph::from_edges(tn, tedges).expect("t66 graph");
    let (eval_cut, eval_ising) = eval_spin_string(&tg, spin_str);
    assert_eq!(s3_val["best_cut"].as_i64(), Some(eval_cut));
    assert_eq!(s3_val["best_ising_energy"].as_i64(), Some(eval_ising));
    assert_eq!(s3_val["trials"].as_u64(), Some(1));
    assert_eq!(s3_val["trial_records"].as_array().map(Vec::len), Some(1));

    let s3_exact_json = dir.join("s3_exact4096.json");
    let gset_exact = dir.join("t64.gset");
    let (n_exact, _) = write_torus_gset(&gset_exact, TorusDim::D2, 64, 41).expect("write t64");
    assert_eq!(n_exact, 4096);
    let out_s3_exact = Command::new(bin)
        .args([
            "solve",
            gset_exact.to_str().unwrap(),
            "--kernel",
            "s3-f32",
            "--no-certify",
            "--trials",
            "1",
            "--replicas",
            "8",
            "--sweeps",
            "4",
            "--warmup",
            "0",
            "--interval",
            "0",
            "--seed",
            "13",
            "--cores",
            "1",
            "--emit-spins",
            "--json-out",
            s3_exact_json.to_str().unwrap(),
        ])
        .output()
        .expect("run solve s3-f32 exact 4096");
    assert!(
        out_s3_exact.status.success(),
        "solve s3-f32 exact 4096 failed: {}",
        String::from_utf8_lossy(&out_s3_exact.stderr)
    );
    let s3_exact_raw = fs::read_to_string(&s3_exact_json).expect("read s3 exact json");
    assert!(s3_exact_raw.ends_with('\n'));
    let s3_exact_val: Value = serde_json::from_str(&s3_exact_raw).expect("parse s3 exact json");
    let exact_spins = s3_exact_val["trial_records"][0]["best_spins"]
        .as_str()
        .expect("exact spins");
    assert_eq!(exact_spins.len(), 4096);
    let (en, eedges) = generate_torus_edges(TorusDim::D2, 64, 41).expect("t64");
    let eg = Graph::from_edges(en, eedges).expect("t64 graph");
    let (ecut, eising) = eval_spin_string(&eg, exact_spins);
    assert_eq!(s3_exact_val["best_cut"].as_i64(), Some(ecut));
    assert_eq!(s3_exact_val["best_ising_energy"].as_i64(), Some(eising));

    let s3_par_json = dir.join("s3_trials_par.json");
    let out_s3_par = Command::new(bin)
        .args([
            "solve",
            gset_small.to_str().unwrap(),
            "--kernel",
            "s3-f32",
            "--no-certify",
            "--trials",
            "3",
            "--replicas",
            "8",
            "--sweeps",
            "8",
            "--interval",
            "4",
            "--seed",
            "17",
            "--cores",
            "2",
            "--parallel-mode",
            "trials",
            "--emit-spins",
            "--json-out",
            s3_par_json.to_str().unwrap(),
        ])
        .output()
        .expect("run solve s3-f32 parallel trials");
    assert!(
        out_s3_par.status.success(),
        "solve s3-f32 parallel trials failed: {}",
        String::from_utf8_lossy(&out_s3_par.stderr)
    );
    let s3_par_raw = fs::read_to_string(&s3_par_json).expect("read s3 par json");
    assert!(s3_par_raw.ends_with('\n'));
    let s3_par_val: Value = serde_json::from_str(&s3_par_raw).expect("parse s3 par json");
    let best_par_cut = s3_par_val["best_cut"].as_i64().expect("par best_cut");
    let par_records = s3_par_val["trial_records"]
        .as_array()
        .expect("par trial_records");
    assert_eq!(par_records.len(), 3);
    let winner = par_records
        .iter()
        .find(|r| r["best_cut"].as_i64() == Some(best_par_cut))
        .expect("winner record");
    let par_spins = winner["best_spins"].as_str().expect("par spins");
    assert_eq!(par_spins.len(), n_small);
    let (sn, sedges) = generate_torus_edges(TorusDim::D2, 8, 31).expect("t8");
    let sg = Graph::from_edges(sn, sedges).expect("t8 graph");
    let (scut, sising) = eval_spin_string(&sg, par_spins);
    assert_eq!(s3_par_val["best_cut"].as_i64(), Some(scut));
    assert_eq!(s3_par_val["best_ising_energy"].as_i64(), Some(sising));
    assert_eq!(s3_par_val["trials"].as_u64(), Some(3));

    let s3_nospins_json = dir.join("s3_nospins.json");
    let out_s3_ns = Command::new(bin)
        .args([
            "solve",
            gset_small.to_str().unwrap(),
            "--kernel",
            "s3-f32",
            "--no-certify",
            "--trials",
            "2",
            "--replicas",
            "8",
            "--sweeps",
            "8",
            "--interval",
            "4",
            "--cores",
            "1",
            "--json-out",
            s3_nospins_json.to_str().unwrap(),
        ])
        .output()
        .expect("run solve s3-f32 without spins");
    assert!(
        out_s3_ns.status.success(),
        "solve s3-f32 without spins failed: {}",
        String::from_utf8_lossy(&out_s3_ns.stderr)
    );
    let s3_ns_raw = fs::read_to_string(&s3_nospins_json).expect("read s3 no-spins json");
    assert!(s3_ns_raw.ends_with('\n'));
    let s3_ns_val: Value = serde_json::from_str(&s3_ns_raw).expect("parse s3 no-spins json");
    assert!(s3_ns_val["trial_records"]
        .as_array()
        .expect("records")
        .iter()
        .all(|r| r.get("best_spins").is_none()));
    assert_eq!(s3_ns_val["trials"].as_u64(), Some(2));

    let out_prof = Command::new(bin)
        .args(["profile", gset_small.to_str().unwrap(), "--no-certify", "--json"])
        .output()
        .expect("run profile --json");
    assert!(
        out_prof.status.success(),
        "profile failed: {}",
        String::from_utf8_lossy(&out_prof.stderr)
    );
    let prof_raw = String::from_utf8(out_prof.stdout).expect("utf8 profile");
    assert!(prof_raw.ends_with('\n'));
    let prof_val: Value = serde_json::from_str(&prof_raw).expect("parse profile json");
    assert_eq!(prof_val["profile"]["num_nodes"].as_u64(), Some(n_small as u64));

    let out_cert = Command::new(bin)
        .args(["certify", gset_small.to_str().unwrap(), "--json"])
        .output()
        .expect("run certify --json");
    assert!(
        out_cert.status.success(),
        "certify failed: {}",
        String::from_utf8_lossy(&out_cert.stderr)
    );
    let cert_raw = String::from_utf8(out_cert.stdout).expect("utf8 certify");
    assert!(cert_raw.ends_with('\n'));
    let cert_val: Value = serde_json::from_str(&cert_raw).expect("parse certify json");
    assert_eq!(cert_val["supported_torus"].as_bool(), Some(true));

    let _ = fs::remove_dir_all(&dir);
}

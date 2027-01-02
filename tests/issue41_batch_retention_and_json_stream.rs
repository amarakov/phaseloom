use phaseloom::graph::{generate_torus_edges, write_torus_gset, Graph, TorusDim, VertexColoring};
use phaseloom::profile::{GraphProfile, KernelKind, ParallelMode, SolveConfig};
use phaseloom::rgcx::PairSchedule;
use phaseloom::solver::{
    bits_to_spin_string, check_batch_ram_budget, estimate_batch_retained_output_bytes,
    run_solve_batch, BatchRunOptions, PreparedSolver, SolveBatchReport, TRIAL_RAM_BUDGET_BYTES,
};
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
    assert!(prep_no_rcm.new_to_old.is_none());

    let bits = vec![0xA5A5_5A5A_1234_5678u64, 0xFFFF_FFFF_FFFF_FFFFu64];
    let expected = prep_no_rcm.unpermute_internal_bits_to_old(&bits);
    let orig_ptr = bits.as_ptr();
    let orig_cap = bits.capacity();
    let moved = prep_no_rcm.into_unpermuted_old_bits(bits);
    assert_eq!(moved.as_ptr(), orig_ptr);
    assert_eq!(moved.capacity(), orig_cap);
    assert_eq!(moved, expected);
    assert_eq!(moved.last().copied().unwrap() & !g.last_word_mask(), 0);

    let (tn, tedges) = generate_torus_edges(TorusDim::D2, 48, 7).expect("torus");
    let tg = Graph::from_edges(tn, tedges).expect("torus graph");
    let tvc = VertexColoring::compute(&tg);
    let tprof = GraphProfile::analyze(&tg, &tvc);
    let prep_rcm =
        PreparedSolver::build_with_rcm(tg.clone(), tvc, tprof, KernelKind::S1, None, true)
            .expect("prep with rcm");
    assert!(prep_rcm.new_to_old.is_some());

    let mut tbits = Vec::with_capacity(tg.num_words());
    for i in 0..tg.num_words() {
        tbits.push((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x55AA_55AA_1122_3344);
    }
    let t_expected = prep_rcm.unpermute_internal_bits_to_old(&tbits);
    let t_moved = prep_rcm.into_unpermuted_old_bits(tbits);
    assert_eq!(t_moved, t_expected);
    assert_eq!(t_moved.last().copied().unwrap() & !tg.last_word_mask(), 0);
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
    let spin_str = s3_val["best_spins"].as_str().expect("s3 best_spins string");
    assert_eq!(spin_str.len(), n_chunked);
    let (tn, tedges) = generate_torus_edges(TorusDim::D2, 66, 37).expect("t66");
    let tg = Graph::from_edges(tn, tedges).expect("t66 graph");
    let (eval_cut, eval_ising) = eval_spin_string(&tg, spin_str);
    assert_eq!(s3_val["best_cut"].as_i64(), Some(eval_cut));
    assert_eq!(s3_val["best_ising_energy"].as_i64(), Some(eval_ising));
    assert_eq!(s3_val["trials"].as_u64(), Some(1));
    assert_eq!(s3_val["trial_results"].as_array().map(Vec::len), Some(1));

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
    assert!(s3_ns_val["best_spins"].is_null());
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

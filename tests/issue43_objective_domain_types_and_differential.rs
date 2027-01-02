#![cfg(feature = "cli")]
use phaseloom::factorized::{
    BinaryCandidate, ExplicitIsingQubo, FactorizedEnergy, FactorizedIsing,
};
use phaseloom::graph::{
    generate_torus_edges, load_gset_reader, CutValue, Graph, GraphObjective, IsingEnergy,
    ObjectiveConvention, TorusDim, VertexColoring,
};
use phaseloom::msc::{FastXoshiro256Pp, GeneralMetropolisGraph, MscBatchState, MscBipartiteGraph};
use phaseloom::profile::{GraphProfile, KernelKind, ParallelMode, S3Dynamics, SolveConfig};
use phaseloom::rgcx::{pair_exchange, PairSchedule, RgcxReplica, RgcxWorkspace};
use phaseloom::s1::S1StateW8;
use phaseloom::solver::{run_single_trial, run_solve_batch, BatchRunOptions, PreparedSolver};
use phaseloom::{
    CutValue as RootCutValue, FactorizedEnergy as RootFactorizedEnergy,
    GraphObjective as RootGraphObjective, IsingEnergy as RootIsingEnergy,
    ObjectiveConvention as RootObjectiveConvention,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::io::Cursor;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn unique_tmp_path(tag: &str, ext: &str) -> std::path::PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    std::env::temp_dir().join(format!("phaseloom_issue43_{}_{}_{}.{}", tag, pid, seq, ext))
}

fn direct_edge_cut(edges: &[(u32, u32, i32)], bits: &[u64]) -> i64 {
    let mut c = 0i64;
    for &(u, v, w) in edges {
        let su = (bits[(u as usize) >> 6] >> (u & 63)) & 1;
        let sv = (bits[(v as usize) >> 6] >> (v & 63)) & 1;
        if su != sv {
            c += i64::from(w);
        }
    }
    c
}

fn direct_ising_energy(edges: &[(u32, u32, i32)], fields: &[i32], bits: &[u64]) -> i64 {
    let mut e = 0i64;
    for &(u, v, w) in edges {
        let su = if ((bits[(u as usize) >> 6] >> (u & 63)) & 1) != 0 {
            1i64
        } else {
            -1i64
        };
        let sv = if ((bits[(v as usize) >> 6] >> (v & 63)) & 1) != 0 {
            1i64
        } else {
            -1i64
        };
        e += i64::from(w) * su * sv;
    }
    for (i, &h) in fields.iter().enumerate() {
        let si = if ((bits[i >> 6] >> (i & 63)) & 1) != 0 {
            1i64
        } else {
            -1i64
        };
        e += i64::from(h) * si;
    }
    e
}

fn base_config(kernel: KernelKind, s3_dynamics: S3Dynamics, replicas: usize) -> SolveConfig {
    SolveConfig {
        kernel,
        s3_dynamics,
        replicas,
        sweeps: 32,
        warmup_sweeps: 8,
        interval: 8,
        alpha_deg: 2.0,
        temperature: 1.5,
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
    }
}

fn make_random_signed_graph(
    n: usize,
    edge_prob: f64,
    with_fields: bool,
    seed: u64,
) -> (Graph, Vec<(u32, u32, i32)>, Vec<i32>) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut edges = Vec::new();
    for u in 0..n {
        for v in (u + 1)..n {
            if rng.random::<f64>() < edge_prob {
                let mut w = rng.random_range(-7i32..=7i32);
                if w == 0 {
                    w = 1;
                }
                edges.push((u as u32, v as u32, w));
            }
        }
    }
    if edges.is_empty() {
        edges.push((0, 1, 1));
    }
    let fields = if with_fields {
        let mut fs: Vec<i32> = (0..n).map(|_| rng.random_range(-5i32..=5i32)).collect();
        if fs.iter().all(|&h| h == 0) {
            fs[0] = 3;
        }
        fs
    } else {
        Vec::new()
    };
    let g = Graph::from_edges_and_fields(n, edges.clone(), fields.clone()).expect("valid graph");
    (g, edges, fields)
}

#[test]
fn domain_types_layout_serde_and_display() {
    assert_eq!(std::mem::size_of::<CutValue>(), std::mem::size_of::<i64>());
    assert_eq!(std::mem::align_of::<CutValue>(), std::mem::align_of::<i64>());
    assert_eq!(std::mem::size_of::<GraphObjective>(), std::mem::size_of::<i64>());
    assert_eq!(std::mem::align_of::<GraphObjective>(), std::mem::align_of::<i64>());
    assert_eq!(std::mem::size_of::<IsingEnergy>(), std::mem::size_of::<i64>());
    assert_eq!(std::mem::align_of::<IsingEnergy>(), std::mem::align_of::<i64>());
    assert_eq!(std::mem::size_of::<FactorizedEnergy>(), std::mem::size_of::<f64>());
    assert_eq!(std::mem::align_of::<FactorizedEnergy>(), std::mem::align_of::<f64>());

    let c: RootCutValue = CutValue(42);
    let o: RootGraphObjective = GraphObjective(99);
    let e: RootIsingEnergy = IsingEnergy(-17);
    let fe: RootFactorizedEnergy = FactorizedEnergy(-3.5);
    assert_eq!(c.raw(), 42);
    assert_eq!(o.raw(), 99);
    assert_eq!(e.raw(), -17);
    assert_eq!(fe.raw(), -3.5);
    assert_eq!(format!("{}", c), "42");
    assert_eq!(format!("{}", o), "99");
    assert_eq!(format!("{}", e), "-17");
    assert_eq!(format!("{}", fe), "-3.5");

    assert_eq!(serde_json::to_string(&c).unwrap(), "42");
    assert_eq!(serde_json::to_string(&o).unwrap(), "99");
    assert_eq!(serde_json::to_string(&e).unwrap(), "-17");
    assert_eq!(serde_json::to_string(&fe).unwrap(), "-3.5");
    assert_eq!(serde_json::from_str::<CutValue>("42").unwrap(), c);
    assert_eq!(serde_json::from_str::<GraphObjective>("99").unwrap(), o);
    assert_eq!(serde_json::from_str::<IsingEnergy>("-17").unwrap(), e);
    assert_eq!(serde_json::from_str::<FactorizedEnergy>("-3.5").unwrap(), fe);

    let ec: RootObjectiveConvention = ObjectiveConvention::EdgeCut;
    let fi: RootObjectiveConvention = ObjectiveConvention::FieldIsing2x;
    assert_eq!(ec.as_str(), "edge-cut");
    assert_eq!(fi.as_str(), "field-ising2x");
    assert_eq!(serde_json::to_string(&ec).unwrap(), "\"edge-cut\"");
    assert_eq!(serde_json::to_string(&fi).unwrap(), "\"field-ising2x\"");
    assert_eq!(ec.scale_pair_delta(5), 5);
    assert_eq!(fi.scale_pair_delta(5), 10);
    assert_eq!(ec.cut_value_from_objective(GraphObjective(7)), Some(CutValue(7)));
    assert_eq!(fi.cut_value_from_objective(GraphObjective(7)), None);
}

#[test]
fn astra_two_node_one_edge_one_field_reproducer_api_and_cli() {
    let gset_field = "2 2\n1 2 1\n1 1 1\n";
    let g = load_gset_reader(Cursor::new(gset_field), "astra2").expect("valid graph");
    assert_eq!(g.objective_convention(), ObjectiveConvention::FieldIsing2x);
    assert_eq!(g.total_edge_weight(), 1);

    let expected = [
        (0b00u64, 0i64, 1i64, 0i64),
        (0b01u64, 1i64, 1i64, 0i64),
        (0b10u64, 1i64, 3i64, -2i64),
        (0b11u64, 0i64, -1i64, 2i64),
    ];
    for (state, exp_cut, exp_obj, exp_e) in expected {
        let bits = [state];
        assert_eq!(g.evaluate_edge_cut_bits(&bits), CutValue(exp_cut));
        assert_eq!(g.evaluate_objective_bits(&bits), GraphObjective(exp_obj));
        assert_eq!(g.evaluate_ising_energy_bits(&bits), IsingEnergy(exp_e));
        assert_eq!(
            g.ising_energy_from_typed_objective(GraphObjective(exp_obj)),
            IsingEnergy(exp_e)
        );
        assert_eq!(g.cut_value_from_objective(GraphObjective(exp_obj)), None);
        assert_eq!(g.calculate_cut_bits(&bits), exp_obj);
        assert_eq!(g.ising_energy_from_objective(exp_obj), exp_e);
    }

    let vc = VertexColoring::compute(&g);
    let prof = GraphProfile::analyze(&g, &vc);
    let report = run_solve_batch(
        g.clone(),
        vc,
        prof,
        base_config(KernelKind::S1, S3Dynamics::Auto, 16),
        BatchRunOptions {
            trials: 2,
            seed: 7,
            cores: 1,
            parallel_mode: ParallelMode::Inside,
            target_cut: None,
            stop_on_target: false,
            emit_spins: true,
        },
    )
    .expect("solve ok");
    assert_eq!(report.objective_convention, ObjectiveConvention::FieldIsing2x);
    assert_eq!(report.best_objective, GraphObjective(3));
    assert_eq!(report.best_edge_cut, Some(CutValue(1)));
    assert_eq!(report.best_ising_energy_typed(), IsingEnergy(-2));
    assert_eq!(report.best_cut, 3);
    assert_eq!(report.best_ising_energy, -2);
    for tr in &report.trial_records {
        assert_eq!(tr.objective_convention, ObjectiveConvention::FieldIsing2x);
        assert_eq!(tr.best_objective, GraphObjective(tr.best_cut));
        if tr.best_cut == 3 {
            assert_eq!(tr.best_edge_cut, Some(CutValue(1)));
        }
    }

    let exe = env!("CARGO_BIN_EXE_phaseloom");
    let field_path = unique_tmp_path("astra_field", "txt");
    let field_json = unique_tmp_path("astra_field", "json");
    std::fs::write(&field_path, gset_field).expect("write field graph");
    let out_field = Command::new(exe)
        .args([
            "solve",
            field_path.to_str().unwrap(),
            "--kernel",
            "s1",
            "-R",
            "16",
            "-s",
            "32",
            "--warmup",
            "8",
            "-k",
            "8",
            "--seed",
            "7",
            "--no-certify",
            "--json-out",
            field_json.to_str().unwrap(),
        ])
        .output()
        .expect("run phaseloom on field graph");
    assert!(
        out_field.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_field.stderr)
    );
    let stdout_field = String::from_utf8(out_field.stdout).expect("utf8 stdout");
    assert!(
        stdout_field.contains("best_obj=3 cut=1 ising_E=-2"),
        "unexpected field stdout: {}",
        stdout_field
    );
    assert!(
        !stdout_field.contains(" best=3 "),
        "ambiguous best=3 leaked into field stdout: {}",
        stdout_field
    );
    let field_val: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&field_json).expect("read json"))
            .expect("valid json");
    assert_eq!(field_val["objective_convention"].as_str(), Some("field-ising2x"));
    assert_eq!(field_val["best_objective"].as_i64(), Some(3));
    assert_eq!(field_val["best_edge_cut"].as_i64(), Some(1));
    assert_eq!(field_val["best_cut"].as_i64(), Some(3));
    assert_eq!(field_val["best_ising_energy"].as_i64(), Some(-2));

    let pure_path = unique_tmp_path("astra_pure", "txt");
    let pure_json = unique_tmp_path("astra_pure", "json");
    std::fs::write(&pure_path, "2 1\n1 2 1\n").expect("write pure graph");
    let out_pure = Command::new(exe)
        .args([
            "solve",
            pure_path.to_str().unwrap(),
            "--kernel",
            "s1",
            "-R",
            "16",
            "-s",
            "32",
            "--warmup",
            "8",
            "-k",
            "8",
            "--seed",
            "7",
            "--no-certify",
            "--json-out",
            pure_json.to_str().unwrap(),
        ])
        .output()
        .expect("run phaseloom on pure graph");
    assert!(
        out_pure.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_pure.stderr)
    );
    let stdout_pure = String::from_utf8(out_pure.stdout).expect("utf8 stdout");
    assert!(
        stdout_pure.contains("best=1 ising_E=-1"),
        "unexpected pure stdout: {}",
        stdout_pure
    );
    let pure_val: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&pure_json).expect("read pure json"))
            .expect("valid pure json");
    assert_eq!(pure_val["objective_convention"].as_str(), Some("edge-cut"));
    assert_eq!(pure_val["best_objective"].as_i64(), Some(1));
    assert_eq!(pure_val["best_edge_cut"].as_i64(), Some(1));
    assert_eq!(pure_val["best_cut"].as_i64(), Some(1));
    assert_eq!(pure_val["best_ising_energy"].as_i64(), Some(-1));

    let _ = std::fs::remove_file(&field_path);
    let _ = std::fs::remove_file(&field_json);
    let _ = std::fs::remove_file(&pure_path);
    let _ = std::fs::remove_file(&pure_json);
}

#[test]
fn differential_all_kernels_edge_cut_and_field_ising() {
    for (with_fields, seed) in [(false, 101u64), (true, 202u64)] {
        let (g, edges, fields) = make_random_signed_graph(20, 0.35, with_fields, seed);
        let conv = g.objective_convention();
        assert_eq!(
            conv,
            if with_fields {
                ObjectiveConvention::FieldIsing2x
            } else {
                ObjectiveConvention::EdgeCut
            }
        );

        let mut rng = ChaCha8Rng::seed_from_u64(seed + 11);
        for _ in 0..16 {
            let bits = [rng.random::<u64>() & g.last_word_mask()];
            let c = g.evaluate_edge_cut_bits(&bits);
            let obj = g.evaluate_objective_bits(&bits);
            let e = g.evaluate_ising_energy_bits(&bits);
            assert_eq!(c.raw(), direct_edge_cut(&edges, &bits));
            assert_eq!(e.raw(), direct_ising_energy(&edges, &fields, &bits));
            assert_eq!(g.ising_energy_from_typed_objective(obj), e);
            if with_fields {
                assert_eq!(g.cut_value_from_objective(obj), None);
            } else {
                assert_eq!(g.cut_value_from_objective(obj), Some(c));
                assert_eq!(obj.raw(), c.raw());
            }

            for v in 0..g.num_nodes() {
                let mut flipped = bits;
                flipped[v >> 6] ^= 1u64 << (v & 63);
                let d_obj = g.evaluate_objective_bits(&flipped).raw() - obj.raw();
                let d_e = g.evaluate_ising_energy_bits(&flipped).raw() - e.raw();
                let d_cut = g.evaluate_edge_cut_bits(&flipped).raw() - c.raw();
                let expected_d_obj_from_e = if with_fields { -d_e } else { -d_e / 2 };
                assert_eq!(d_obj, expected_d_obj_from_e);
                if !with_fields {
                    assert_eq!(d_obj, d_cut);
                    assert_eq!(g.scale_pair_delta(d_cut), d_obj);
                } else {
                    let s_before = if ((bits[v >> 6] >> (v & 63)) & 1) != 0 {
                        1i64
                    } else {
                        -1i64
                    };
                    let d_field = -i64::from(fields[v]) * (-2 * s_before);
                    assert_eq!(d_obj, g.scale_pair_delta(d_cut) + d_field);
                }
            }
        }

        let vc = VertexColoring::compute(&g);
        let prof = GraphProfile::analyze(&g, &vc);

        let kernel_matrix = [
            (KernelKind::S1, S3Dynamics::Auto, 16usize),
            (KernelKind::S3, S3Dynamics::F64Exp, 8usize),
            (KernelKind::S3, S3Dynamics::F32Cayley, 8usize),
            (KernelKind::S3, S3Dynamics::F32Projective, 8usize),
            (KernelKind::MetropolisMsc, S3Dynamics::Auto, if with_fields { 8usize } else { 64usize }),
        ];
        for (kernel, dyn_mode, reps) in kernel_matrix {
            let mut cfg = base_config(kernel, dyn_mode, reps);
            if kernel == KernelKind::MetropolisMsc {
                cfg.quench = true;
            }
            let report = run_solve_batch(
                g.clone(),
                vc.clone(),
                prof.clone(),
                cfg,
                BatchRunOptions {
                    trials: 2,
                    seed: seed + 17,
                    cores: 1,
                    parallel_mode: ParallelMode::Inside,
                    target_cut: None,
                    stop_on_target: false,
                    emit_spins: false,
                },
            )
            .expect("batch ok");
            let witness = report.best_witness_bits.as_deref().expect("witness retained");
            let eval_cut = g.evaluate_edge_cut_bits(witness);
            let eval_obj = g.evaluate_objective_bits(witness);
            let eval_e = g.evaluate_ising_energy_bits(witness);
            assert_eq!(report.objective_convention, conv);
            assert_eq!(report.best_objective, eval_obj);
            assert_eq!(report.best_edge_cut, Some(eval_cut));
            assert_eq!(report.best_ising_energy_typed(), eval_e);
            assert_eq!(report.best_cut, eval_obj.raw());
            assert_eq!(report.best_ising_energy, eval_e.raw());
        }

        let s1_seeds = [1u64, 2, 3, 4, 5, 6, 7, 8];
        let s1_state = S1StateW8::new(g.num_nodes(), &s1_seeds);
        let mut s1_bits: Vec<Vec<u64>> = (0..8).map(|_| vec![0u64; g.num_words()]).collect();
        let mut s1_refs: [&mut [u64]; 8] = {
            let mut it = s1_bits.iter_mut();
            std::array::from_fn(|_| it.next().unwrap().as_mut_slice())
        };
        let pinned_objs = s1_state.binarize_pinned_axis_bits_only(&g, &mut s1_refs);
        for lane in 0..8 {
            assert_eq!(
                GraphObjective(pinned_objs[lane]),
                g.evaluate_objective_bits(&s1_bits[lane])
            );
            assert_eq!(
                g.ising_energy_from_typed_objective(GraphObjective(pinned_objs[lane])),
                g.evaluate_ising_energy_bits(&s1_bits[lane])
            );
        }

        let mg = GeneralMetropolisGraph::from_graph(&g, &vc);
        let mut m_bits = vec![rng.random::<u64>() & g.last_word_mask()];
        let mut m_rng = FastXoshiro256Pp::seed_from_u64(seed + 29);
        let obj_before = g.evaluate_objective_bits(&m_bits);
        let e_before = g.evaluate_ising_energy_bits(&m_bits);
        let d_sweep = mg.run_sweeps_single(&mut m_bits, &mut m_rng, 2.5, 10);
        let obj_after_sweep = g.evaluate_objective_bits(&m_bits);
        assert_eq!(d_sweep, obj_after_sweep.raw() - obj_before.raw());
        let d_quench = mg.quench_single(&mut m_bits);
        let obj_after_quench = g.evaluate_objective_bits(&m_bits);
        let e_after_quench = g.evaluate_ising_energy_bits(&m_bits);
        assert_eq!(d_quench, obj_after_quench.raw() - obj_after_sweep.raw());
        let expected_d_e = if with_fields {
            -(d_sweep + d_quench)
        } else {
            -2 * (d_sweep + d_quench)
        };
        assert_eq!(e_after_quench.raw() - e_before.raw(), expected_d_e);

        let mut m_bits_full = vec![rng.random::<u64>() & g.last_word_mask()];
        let mut m_rng_full = FastXoshiro256Pp::seed_from_u64(seed + 31);
        let obj_f0 = g.evaluate_objective_bits(&m_bits_full);
        let d_full = mg.run_sweeps_single_full_recompute(&mut m_bits_full, &mut m_rng_full, 2.5, 8);
        assert_eq!(d_full, g.evaluate_objective_bits(&m_bits_full).raw() - obj_f0.raw());

        let mut ws = RgcxWorkspace::new(&g);
        let bits_a = vec![rng.random::<u64>() & g.last_word_mask()];
        let bits_b = if !with_fields {
            vec![(!bits_a[0] ^ 0b1011u64) & g.last_word_mask()]
        } else {
            vec![rng.random::<u64>() & g.last_word_mask()]
        };
        let obj_a0 = g.evaluate_objective_bits(&bits_a);
        let obj_b0 = g.evaluate_objective_bits(&bits_b);
        let e_a0 = g.evaluate_ising_energy_bits(&bits_a);
        let e_b0 = g.evaluate_ising_energy_bits(&bits_b);
        let mut rep_a = RgcxReplica::new_for_graph(&g, bits_a, obj_a0.raw(), ());
        let mut rep_b = RgcxReplica::new_for_graph(&g, bits_b, obj_b0.raw(), ());
        let ps = pair_exchange(&g, &mut ws, &mut rep_a, &mut rep_b);
        if with_fields {
            assert!(!ps.global_flipped);
        }
        let obj_a1 = g.evaluate_objective_bits(rep_a.bits());
        let obj_b1 = g.evaluate_objective_bits(rep_b.bits());
        let e_a1 = g.evaluate_ising_energy_bits(rep_a.bits());
        let e_b1 = g.evaluate_ising_energy_bits(rep_b.bits());
        let (t_before, u_before, et_before, eu_before, t_after, u_after, et_after, eu_after) =
            if obj_a0 >= obj_b0 {
                (obj_a0, obj_b0, e_a0, e_b0, obj_a1, obj_b1, e_a1, e_b1)
            } else {
                (obj_b0, obj_a0, e_b0, e_a0, obj_b1, obj_a1, e_b1, e_a1)
            };
        assert_eq!(rep_a.cut(), obj_a1.raw());
        assert_eq!(rep_b.cut(), obj_b1.raw());
        assert_eq!(t_after.raw() - t_before.raw(), ps.cut_gain);
        assert_eq!(u_after.raw() - u_before.raw(), -ps.cut_gain);
        assert_eq!(t_after.raw() + u_after.raw(), t_before.raw() + u_before.raw());
        let expected_t_de = if with_fields {
            -ps.cut_gain
        } else {
            -2 * ps.cut_gain
        };
        assert_eq!(et_after.raw() - et_before.raw(), expected_t_de);
        assert_eq!(eu_after.raw() - eu_before.raw(), -expected_t_de);
        assert_eq!(et_after.raw() + eu_after.raw(), et_before.raw() + eu_before.raw());

        let qubo = ExplicitIsingQubo::from_graph(&g);
        for _ in 0..8 {
            let bits = [rng.random::<u64>() & g.last_word_mask()];
            let x: Vec<u8> = (0..g.num_nodes())
                .map(|i| ((bits[i >> 6] >> (i & 63)) & 1) as u8)
                .collect();
            let qe: FactorizedEnergy = qubo.eval_binary_energy(&x);
            let ge: IsingEnergy = g.evaluate_ising_energy_bits(&bits);
            assert_eq!(qe.raw(), ge.raw() as f64);
        }
    }

    let (tn, tedges) = generate_torus_edges(TorusDim::D2, 4, 43).expect("torus edges");
    let tg = Graph::from_edges(tn, tedges).expect("torus graph");
    assert_eq!(tg.objective_convention(), ObjectiveConvention::EdgeCut);
    let msc = MscBipartiteGraph::try_from_graph(&tg).expect("msc bipartite");
    let mut batch = MscBatchState::new(&msc, 77);
    batch.quench(&msc, false);
    let cuts = batch.evaluate_cuts(&msc, false);
    let mut lane_bits = vec![0u64; tg.num_words()];
    for (lane, &c) in cuts.iter().enumerate() {
        batch.unpack_lane_into(&msc, lane, &mut lane_bits, false);
        assert_eq!(CutValue(c), tg.evaluate_edge_cut_bits(&lane_bits));
        assert_eq!(GraphObjective(c), tg.evaluate_objective_bits(&lane_bits));
        assert_eq!(
            tg.ising_energy_from_typed_objective(GraphObjective(c)),
            tg.evaluate_ising_energy_bits(&lane_bits)
        );
    }

    let model = FactorizedIsing::new(
        2,
        2,
        vec![0, 1, 2],
        vec![0, 1],
        vec![1.0, 2.0],
        vec![0.5, -1.0],
        0.25,
        vec![(0, 1, 0.75)],
        vec![0.4, -0.6],
    )
    .expect("factorized model");
    let x = vec![1u8, 0u8];
    let cand = BinaryCandidate::new(&model, x.clone()).expect("candidate");
    assert_eq!(cand.typed_energy(), model.eval_binary_energy(&x));
    assert_eq!(
        cand.typed_energy(),
        model.eval_binary_breakdown(&x).total_energy()
    );
    assert_eq!(cand.typed_energy().raw(), model.eval_binary(&x));
}

fn scrambled_torus_graph(l: usize, with_fields: bool, seed: u64) -> Graph {
    let (n, base_edges) = generate_torus_edges(TorusDim::D2, l, seed).expect("torus edges");
    let mut rng = ChaCha8Rng::seed_from_u64(seed + 1000);
    let mut perm: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = rng.random_range(0..=i);
        perm.swap(i, j);
    }
    let edges: Vec<(u32, u32, i32)> = base_edges
        .into_iter()
        .map(|(u, v, w)| {
            let pu = perm[u as usize] as u32;
            let pv = perm[v as usize] as u32;
            if pu < pv {
                (pu, pv, w)
            } else {
                (pv, pu, w)
            }
        })
        .collect();
    let fields = if with_fields {
        let mut fs: Vec<i32> = (0..n).map(|_| rng.random_range(-3i32..=3i32)).collect();
        if fs.iter().all(|&h| h == 0) {
            fs[0] = 2;
        }
        fs
    } else {
        Vec::new()
    };
    Graph::from_edges_and_fields(n, edges, fields).expect("scrambled torus graph")
}

fn write_gset_file(path: &std::path::Path, g: &Graph) {
    let mut text = String::new();
    let nonzero_fields = g.fields().iter().filter(|&&h| h != 0).count();
    text.push_str(&format!("{} {}\n", g.num_nodes(), g.edges().len() + nonzero_fields));
    for &(u, v, w) in g.edges() {
        text.push_str(&format!("{} {} {}\n", u + 1, v + 1, w));
    }
    for (i, &h) in g.fields().iter().enumerate() {
        if h != 0 {
            text.push_str(&format!("{} {} {}\n", i + 1, i + 1, h));
        }
    }
    std::fs::write(path, text).expect("write gset file");
}

#[test]
fn rcm_reordered_best_edge_cut_matches_original_graph_across_kernels_and_cli() {
    let exe = env!("CARGO_BIN_EXE_phaseloom");
    for (tag, with_fields, seed) in [
        ("rcm_pure", false, 303u64),
        ("rcm_field", true, 404u64),
    ] {
        let g = scrambled_torus_graph(20, with_fields, seed);
        assert_eq!(g.num_nodes(), 400);
        let vc = VertexColoring::compute(&g);
        let prof = GraphProfile::analyze(&g, &vc);
        let expected_conv = if with_fields {
            ObjectiveConvention::FieldIsing2x
        } else {
            ObjectiveConvention::EdgeCut
        };
        assert_eq!(g.objective_convention(), expected_conv);

        for (kernel, dyn_mode, reps) in [
            (KernelKind::S1, S3Dynamics::Auto, 16usize),
            (KernelKind::S3, S3Dynamics::F64Exp, 8usize),
            (KernelKind::S3, S3Dynamics::F32Cayley, 8usize),
            (KernelKind::S3, S3Dynamics::F32Projective, 8usize),
            (KernelKind::MetropolisMsc, S3Dynamics::Auto, if with_fields { 8usize } else { 64usize }),
        ] {
            let mut cfg = base_config(kernel, dyn_mode, reps);
            cfg.enable_rcm_reorder = true;
            cfg.sweeps = 16;
            cfg.warmup_sweeps = 8;
            cfg.interval = 8;
            if kernel == KernelKind::MetropolisMsc {
                cfg.quench = true;
            }

            let prep = PreparedSolver::build(g.clone(), vc.clone(), prof.clone(), kernel, None)
                .expect("prepared solver");
            assert!(
                prep.new_to_old().is_some(),
                "{} kernel={:?} expected RCM reordering to trigger on scrambled 20x20 torus",
                tag,
                kernel
            );

            let tr = run_single_trial(&prep, &cfg, 0, seed + 5, None, false, false)
                .expect("single trial ok");
            let orig_tr_cut = g.evaluate_edge_cut_bits(&tr.best_bits);
            let orig_tr_obj = g.evaluate_objective_bits(&tr.best_bits);
            assert_eq!(tr.best_objective(), orig_tr_obj);
            assert_eq!(tr.pure_cut(), orig_tr_cut);
            assert_eq!(tr.best_edge_cut, orig_tr_cut);
            assert_eq!(prep.evaluate_old_bits_edge_cut(&tr.best_bits), orig_tr_cut);

            let report = run_solve_batch(
                g.clone(),
                vc.clone(),
                prof.clone(),
                cfg,
                BatchRunOptions {
                    trials: 2,
                    seed: seed + 9,
                    cores: 1,
                    parallel_mode: ParallelMode::Inside,
                    target_cut: None,
                    stop_on_target: false,
                    emit_spins: false,
                },
            )
            .expect("batch solve ok");
            let witness = report.best_witness_bits.as_deref().expect("witness retained");
            let orig_cut = g.evaluate_edge_cut_bits(witness);
            let orig_obj = g.evaluate_objective_bits(witness);
            let orig_e = g.evaluate_ising_energy_bits(witness);
            assert_eq!(report.objective_convention, expected_conv);
            assert_eq!(report.best_objective, orig_obj);
            assert_eq!(report.best_edge_cut, Some(orig_cut));
            assert_eq!(report.best_ising_energy_typed(), orig_e);
            assert_eq!(prep.evaluate_old_bits_edge_cut(witness), orig_cut);
            let winning_trial_idx = report
                .trial_records
                .iter()
                .filter(|t| t.best_cut == report.best_cut)
                .map(|t| t.trial_idx)
                .min()
                .expect("winning trial");
            for t in &report.trial_records {
                assert_eq!(t.objective_convention, expected_conv);
                assert_eq!(t.best_objective, GraphObjective(t.best_cut));
                assert!(t.best_edge_cut.is_some());
                if t.trial_idx == winning_trial_idx {
                    assert_eq!(t.best_edge_cut, Some(orig_cut));
                }
            }
        }

        let gset_path = unique_tmp_path(tag, "txt");
        let json_path = unique_tmp_path(tag, "json");
        write_gset_file(&gset_path, &g);
        let output = Command::new(exe)
            .args([
                "solve",
                gset_path.to_str().unwrap(),
                "--kernel",
                "s1",
                "-R",
                "16",
                "-s",
                "16",
                "--warmup",
                "8",
                "-k",
                "8",
                "--seed",
                &format!("{}", seed + 9),
                "--no-certify",
                "--emit-spins",
                "--json-out",
                json_path.to_str().unwrap(),
            ])
            .output()
            .expect("run phaseloom cli");
        assert!(
            output.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8(output.stdout).expect("utf8 stdout");
        let val: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&json_path).expect("read json"))
                .expect("valid json");
        let best_cut_val = val["best_cut"].as_i64().expect("best_cut");
        let best_edge_cut_val = val["best_edge_cut"].as_i64().expect("best_edge_cut");
        let winning_spins = val["trial_records"]
            .as_array()
            .expect("trial_records")
            .iter()
            .filter(|r| r["best_cut"].as_i64() == Some(best_cut_val))
            .min_by_key(|r| r["trial_idx"].as_u64().unwrap_or(u64::MAX))
            .and_then(|r| r["best_spins"].as_str())
            .expect("winning best_spins");
        let mut bits = vec![0u64; g.num_words()];
        for (i, ch) in winning_spins.bytes().enumerate() {
            if ch == b'1' {
                bits[i >> 6] |= 1u64 << (i & 63);
            }
        }
        let orig_cut = g.evaluate_edge_cut_bits(&bits).raw();
        let orig_obj = g.evaluate_objective_bits(&bits).raw();
        assert_eq!(best_cut_val, orig_obj);
        assert_eq!(best_edge_cut_val, orig_cut);
        if with_fields {
            let expected_tok = format!("best_obj={} cut={}", orig_obj, orig_cut);
            assert!(
                stdout.contains(&expected_tok),
                "expected '{}' in stdout: {}",
                expected_tok,
                stdout
            );
        } else {
            let expected_tok = format!("best={}", orig_cut);
            assert!(
                stdout.contains(&expected_tok),
                "expected '{}' in stdout: {}",
                expected_tok,
                stdout
            );
        }
        let _ = std::fs::remove_file(&gset_path);
        let _ = std::fs::remove_file(&json_path);
    }
}

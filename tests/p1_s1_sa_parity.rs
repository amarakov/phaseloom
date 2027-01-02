use phaseloom::graph::{generate_torus_edges, Graph, TorusDim, VertexColoring};
use phaseloom::msc::{FastXoshiro256Pp, GeneralMetropolisGraph};
use phaseloom::profile::{GraphProfile, KernelKind, S3Dynamics, SolveConfig};
use phaseloom::rgcx::{PairSchedule, RgcxEngine, RgcxReplica};
use phaseloom::s1::{s1_pinned_bit_is_pos, S1ColorGraph, S1StateW16, S1StateW8};
use phaseloom::solver::{run_single_trial, PreparedSolver};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::BTreeSet;

fn build_random_sparse_graph(
    n: usize,
    edge_target: usize,
    w_bound: i32,
    h_bound: i32,
    seed: u64,
) -> Graph {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut seen = BTreeSet::new();
    let mut edges = Vec::with_capacity(edge_target);
    for _ in 0..(edge_target * 4) {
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
                if i % 5 == 0 {
                    0
                } else {
                    rng.random_range(-h_bound..=h_bound)
                }
            })
            .collect();
        Graph::from_edges_and_fields_csr(n, edges, fields).unwrap()
    }
}

fn unpack_w8(st: &S1StateW8) -> Vec<Vec<u16>> {
    let n = st.num_nodes();
    let mut bufs: Vec<Vec<u16>> = (0..8).map(|_| vec![0u16; n]).collect();
    let mut slices: Vec<&mut [u16]> = bufs.iter_mut().map(|v| v.as_mut_slice()).collect();
    st.unpack_into(&mut slices);
    bufs
}

fn unpack_w16(st: &S1StateW16) -> Vec<Vec<u16>> {
    let n = st.num_nodes();
    let mut bufs: Vec<Vec<u16>> = (0..16).map(|_| vec![0u16; n]).collect();
    let mut slices: Vec<&mut [u16]> = bufs.iter_mut().map(|v| v.as_mut_slice()).collect();
    st.unpack_into(&mut slices);
    bufs
}

#[test]
fn s1_csr_field_i32_neon_w8_and_w16_match_i64_fallback_exact() {
    let cases = [
        (build_random_sparse_graph(131, 420, 50, 80, 101), 2.5_f64.to_radians(), true),
        (build_random_sparse_graph(131, 450, 32_767, 50_000, 151), 0.001_f64.to_radians(), true),
        (build_random_sparse_graph(131, 520, 40_000, 90_000, 202), 0.0005_f64.to_radians(), true),
        (build_random_sparse_graph(67, 240, 200_000, 0, 303), 0.0002_f64.to_radians(), true),
        (
            build_random_sparse_graph(32, 120, 1_000_000_000, 1_000_000_000, 404),
            1e-9_f64.to_radians(),
            false,
        ),
    ];

    for (g, alpha, expect_fast) in cases {
        let n = g.num_nodes();
        let vc = VertexColoring::compute(&g);
        let s1_fast = S1ColorGraph::from_graph(&g, &vc);
        let s1_i64 = S1ColorGraph::from_graph_force_i64_fallback(&g, &vc);
        assert_eq!(s1_fast.is_csr_field_i32_fast(), expect_fast);
        assert!(!s1_i64.is_csr_field_i32_fast());

        let seeds_lo: [u64; 8] = std::array::from_fn(|k| 1000 + k as u64);
        let seeds_hi: [u64; 8] = std::array::from_fn(|k| 1008 + k as u64);
        let seeds_all: [u64; 16] = std::array::from_fn(|k| 1000 + k as u64);

        let mut w8_lo_fast = S1StateW8::new(n, &seeds_lo);
        let mut w8_hi_fast = S1StateW8::new(n, &seeds_hi);
        let mut w8_lo_ref = S1StateW8::new(n, &seeds_lo);
        let mut w8_hi_ref = S1StateW8::new(n, &seeds_hi);
        let mut w16_fast = S1StateW16::new(n, &seeds_all);
        let mut w16_ref = S1StateW16::new(n, &seeds_all);

        w8_lo_fast.step_sweeps(&s1_fast, 24, alpha);
        w8_hi_fast.step_sweeps(&s1_fast, 24, alpha);
        w8_lo_ref.step_sweeps(&s1_i64, 24, alpha);
        w8_hi_ref.step_sweeps(&s1_i64, 24, alpha);
        w16_fast.step_sweeps(&s1_fast, 24, alpha);
        w16_ref.step_sweeps(&s1_i64, 24, alpha);

        let p_lo_fast = unpack_w8(&w8_lo_fast);
        let p_hi_fast = unpack_w8(&w8_hi_fast);
        let p_lo_ref = unpack_w8(&w8_lo_ref);
        let p_hi_ref = unpack_w8(&w8_hi_ref);
        let p_16_fast = unpack_w16(&w16_fast);
        let p_16_ref = unpack_w16(&w16_ref);

        assert_eq!(p_lo_fast, p_lo_ref);
        assert_eq!(p_hi_fast, p_hi_ref);
        assert_eq!(p_16_fast, p_16_ref);
        for lane in 0..8 {
            assert_eq!(p_16_fast[lane], p_lo_ref[lane]);
            assert_eq!(p_16_fast[lane + 8], p_hi_ref[lane]);
        }
    }
}

#[test]
fn s1_fused_pinned_axis_w8_and_w16_zero_error_vs_calculate_cut_bits() {
    let graphs = [
        build_random_sparse_graph(1, 0, 1, 7, 1),
        build_random_sparse_graph(63, 180, 120, 120, 2),
        build_random_sparse_graph(64, 220, 30_000, 25_000, 3),
        build_random_sparse_graph(65, 250, 2_000_000, 1_500_000, 4),
        build_random_sparse_graph(137, 600, 100_000_000, 100_000_000, 5),
        build_random_sparse_graph(137, 500, 50_000, 0, 6),
        build_random_sparse_graph(256, 900, 10, 0, 7),
    ];

    for g in graphs {
        let n = g.num_nodes();
        let nw = g.num_words();
        let seeds8: [u64; 8] = std::array::from_fn(|k| 500 + k as u64);
        let seeds16: [u64; 16] = std::array::from_fn(|k| 500 + k as u64);
        let st8 = S1StateW8::new(n, &seeds8);
        let st16 = S1StateW16::new(n, &seeds16);

        let mut p8: Vec<Vec<u16>> = (0..8).map(|_| vec![0u16; n]).collect();
        let mut b8: Vec<Vec<u64>> = (0..8).map(|_| vec![u64::MAX; nw]).collect();
        let mut p8_arr: [&mut [u16]; 8] = p8
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut b8_arr: [&mut [u64]; 8] = b8
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let objs8 = st8.unpack_and_binarize_pinned_axis(&g, &mut p8_arr, &mut b8_arr);

        let mut p16: Vec<Vec<u16>> = (0..16).map(|_| vec![0u16; n]).collect();
        let mut b16: Vec<Vec<u64>> = (0..16).map(|_| vec![u64::MAX; nw]).collect();
        let mut p16_arr: [&mut [u16]; 16] = p16
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut b16_arr: [&mut [u64]; 16] = b16
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let objs16 = st16.unpack_and_binarize_pinned_axis(&g, &mut p16_arr, &mut b16_arr);

        let expected_p8 = unpack_w8(&st8);
        let expected_p16 = unpack_w16(&st16);
        assert_eq!(p8, expected_p8);
        assert_eq!(p16, expected_p16);

        for lane in 0..8 {
            assert_eq!(objs8[lane], g.calculate_cut_bits(&b8[lane]));
            assert_eq!(objs8[lane], objs16[lane]);
            assert_eq!(b8[lane], b16[lane]);
            for i in 0..n {
                let bit = ((b8[lane][i >> 6] >> (i & 63)) & 1) != 0;
                assert_eq!(bit, s1_pinned_bit_is_pos(p8[lane][i]));
            }
        }
        for lane in 0..16 {
            assert_eq!(objs16[lane], g.calculate_cut_bits(&b16[lane]));
            for i in 0..n {
                let bit = ((b16[lane][i >> 6] >> (i & 63)) & 1) != 0;
                assert_eq!(bit, s1_pinned_bit_is_pos(p16[lane][i]));
            }
        }
    }
}

#[test]
fn s1_deg6_u16_u32_w8_w16_bit_identical_to_csr_i8_on_3d_ising_and_variable_deg() {
    let (n3d, edges3d) = generate_torus_edges(TorusDim::D3, 6, 42).unwrap();
    let g3d = Graph::from_edges(n3d, edges3d).unwrap();

    let n_var = 97usize;
    let mut deg = vec![0usize; n_var];
    let mut seen = BTreeSet::new();
    let mut var_edges = Vec::new();
    let mut rng = ChaCha8Rng::seed_from_u64(777);
    for _ in 0..600 {
        let a = rng.random_range(1..n_var) as u32;
        let b = rng.random_range(1..n_var) as u32;
        if a == b || deg[a as usize] >= 6 || deg[b as usize] >= 6 {
            continue;
        }
        let (u, v) = if a < b { (a, b) } else { (b, a) };
        if seen.insert((u, v)) {
            let w = if rng.random_bool(0.5) { 1 } else { -1 };
            var_edges.push((u, v, w));
            deg[u as usize] += 1;
            deg[v as usize] += 1;
        }
    }
    let g_var = Graph::from_edges(n_var, var_edges).unwrap();
    assert_eq!(g_var.min_degree(), 0);
    assert!(g_var.max_degree() <= 6);

    for g in [g3d, g_var] {
        let n = g.num_nodes();
        let vc = VertexColoring::compute(&g);
        let s1_u16 = S1ColorGraph::from_graph(&g, &vc);
        let s1_u32 = S1ColorGraph::from_graph_force_u32(&g, &vc);
        let s1_csr = S1ColorGraph::from_graph_force_csr(&g, &vc);
        assert!(s1_u16.is_deg6_storage());
        assert!(s1_u32.is_deg6_storage());
        assert!(!s1_csr.is_deg6_storage());

        let seeds8: [u64; 8] = std::array::from_fn(|k| 10 + k as u64);
        let seeds16: [u64; 16] = std::array::from_fn(|k| 10 + k as u64);
        let alpha = 3.25_f64.to_radians();

        let mut w8_u16 = S1StateW8::new(n, &seeds8);
        let mut w8_u32 = S1StateW8::new(n, &seeds8);
        let mut w8_csr = S1StateW8::new(n, &seeds8);
        w8_u16.step_sweeps(&s1_u16, 40, alpha);
        w8_u32.step_sweeps(&s1_u32, 40, alpha);
        w8_csr.step_sweeps(&s1_csr, 40, alpha);

        let p8_u16 = unpack_w8(&w8_u16);
        let p8_u32 = unpack_w8(&w8_u32);
        let p8_csr = unpack_w8(&w8_csr);
        assert_eq!(p8_u16, p8_u32);
        assert_eq!(p8_u16, p8_csr);

        let mut w16_u16 = S1StateW16::new(n, &seeds16);
        let mut w16_u32 = S1StateW16::new(n, &seeds16);
        let mut w16_csr = S1StateW16::new(n, &seeds16);
        w16_u16.step_sweeps(&s1_u16, 40, alpha);
        w16_u32.step_sweeps(&s1_u32, 40, alpha);
        w16_csr.step_sweeps(&s1_csr, 40, alpha);

        let p16_u16 = unpack_w16(&w16_u16);
        let p16_u32 = unpack_w16(&w16_u32);
        let p16_csr = unpack_w16(&w16_csr);
        assert_eq!(p16_u16, p16_u32);
        assert_eq!(p16_u16, p16_csr);
        for lane in 0..8 {
            assert_eq!(p16_u16[lane], p8_csr[lane]);
        }
    }
}

#[test]
fn s1_solver_w16_seq_par_bit_identical_on_3d_and_field_ising() {
    let (n3d, edges3d) = generate_torus_edges(TorusDim::D3, 5, 91).unwrap();
    let g3d = Graph::from_edges(n3d, edges3d).unwrap();
    let g_field = build_random_sparse_graph(96, 360, 2000, 1500, 92);

    for (g, alpha_deg) in [(g3d, 2.0_f64), (g_field, 0.002_f64)] {
        let vc = VertexColoring::compute(&g);
        let prof = GraphProfile::analyze(&g, &vc);
        let prep =
            PreparedSolver::build(g.clone(), vc, prof, KernelKind::S1, None).unwrap();
        let cfg = SolveConfig {
            kernel: KernelKind::S1,
            s3_dynamics: S3Dynamics::Auto,
            replicas: 32,
            sweeps: 96,
            warmup_sweeps: 32,
            interval: 32,
            alpha_deg,
            temperature: 1.0,
            temp_final: None,
            quench: false,
            no_rgcx: false,
            s3_random_cuts: 4,
            pair_schedule: PairSchedule::Butterfly2,
            certify_torus: false,
            certify_attempts: 1,
            warm_start_mwpm: false,
            warm_start_jitter_deg: 15.0,
            warm_start_random_frac: 0.5,
            kw_windows: 0,
            enable_rcm_reorder: false,
        };
        let seq = run_single_trial(&prep, &cfg, 0, 44, None, false, false).unwrap();
        let par = run_single_trial(&prep, &cfg, 0, 44, None, false, true).unwrap();
        assert_eq!(seq.best_cut, par.best_cut);
        assert_eq!(seq.best_bits, par.best_bits);
        assert_eq!(seq.state_fingerprint, par.state_fingerprint);
        assert_eq!(seq.best_cut, g.calculate_cut_bits(&seq.best_bits));
    }
}

#[test]
fn general_metropolis_incremental_h_eff_exact_equivalence_500_sweeps_butterfly2_quench() {
    let g_field = build_random_sparse_graph(129, 520, 50, 75, 555);
    let g_sparse = build_random_sparse_graph(129, 520, 25, 0, 666);

    for g in [g_field, g_sparse] {
        let vc = VertexColoring::compute(&g);
        let mg = GeneralMetropolisGraph::from_graph(&g, &vc);
        let r = 16usize;
        let num_words = g.num_words();
        let last_mask = g.last_word_mask();

        let make_replicas = || -> Vec<RgcxReplica<()>> {
            (0..r)
                .map(|idx| {
                    let mut rng = FastXoshiro256Pp::seed_from_u64(9000 + idx as u64);
                    let mut bits = vec![0u64; num_words];
                    for w in &mut bits {
                        *w = rng.next_u64();
                    }
                    if let Some(last) = bits.last_mut() {
                        *last &= last_mask;
                    }
                    let cut = g.calculate_cut_bits(&bits);
                    RgcxReplica::new(bits, cut, ())
                })
                .collect()
        };

        let mut reps_inc = make_replicas();
        let mut reps_ref = make_replicas();
        let mut rngs_inc: Vec<FastXoshiro256Pp> = (0..r)
            .map(|idx| FastXoshiro256Pp::seed_from_u64(12_345 + idx as u64))
            .collect();
        let mut rngs_ref = rngs_inc.clone();

        let mut h_effs: Vec<Vec<i64>> = (0..r).map(|_| vec![0i64; g.num_nodes()]).collect();
        for (rep, h_eff) in reps_inc.iter().zip(h_effs.iter_mut()) {
            mg.init_local_fields(rep.bits(), h_eff);
        }

        let mut engine_inc = RgcxEngine::new(&g, r, false);
        let mut engine_ref = RgcxEngine::new(&g, r, false);

        let total_sweeps = 500usize;
        let interval = 50usize;
        let t_init = 80.0_f64;
        let t_final = 0.05_f64;

        for chunk_idx in 0..(total_sweeps / interval) {
            let sweep_start = chunk_idx * interval;
            for rep_idx in 0..r {
                let mut bits_inc = reps_inc[rep_idx].bits().to_vec();
                let d_inc = mg.run_sweeps_schedule_with_fields(
                    &mut bits_inc,
                    &mut h_effs[rep_idx],
                    &mut rngs_inc[rep_idx],
                    t_init,
                    t_final,
                    sweep_start,
                    total_sweeps,
                    interval,
                );
                let mut bits_ref = reps_ref[rep_idx].bits().to_vec();
                let mut d_ref = 0i64;
                for k in 0..interval {
                    let frac = ((sweep_start + k) as f64) / ((total_sweeps - 1) as f64);
                    let temp = t_init * (t_final / t_init).powf(frac);
                    d_ref += mg.run_sweeps_single_full_recompute(
                        &mut bits_ref,
                        &mut rngs_ref[rep_idx],
                        temp,
                        1,
                    );
                }
                assert_eq!(d_inc, d_ref);
                let new_cut_inc = reps_inc[rep_idx].cut() + d_inc;
                let new_cut_ref = reps_ref[rep_idx].cut() + d_ref;
                reps_inc[rep_idx].set_bits_and_cut(bits_inc, new_cut_inc);
                reps_ref[rep_idx].set_bits_and_cut(bits_ref, new_cut_ref);
                assert_eq!(reps_inc[rep_idx].bits(), reps_ref[rep_idx].bits());
                assert_eq!(reps_inc[rep_idx].cut(), reps_ref[rep_idx].cut());
                assert_eq!(reps_inc[rep_idx].cut(), g.calculate_cut_bits(reps_inc[rep_idx].bits()));
            }

            engine_inc.run_pass(&g, &mut reps_inc, false, PairSchedule::Butterfly2);
            engine_ref.run_pass(&g, &mut reps_ref, false, PairSchedule::Butterfly2);
            for rep_idx in 0..r {
                assert_eq!(reps_inc[rep_idx].bits(), reps_ref[rep_idx].bits());
                assert_eq!(reps_inc[rep_idx].cut(), reps_ref[rep_idx].cut());
                assert_eq!(reps_inc[rep_idx].cut(), g.calculate_cut_bits(reps_inc[rep_idx].bits()));
                mg.init_local_fields(reps_inc[rep_idx].bits(), &mut h_effs[rep_idx]);
            }
        }

        for rep_idx in 0..r {
            let mut bits_inc = reps_inc[rep_idx].bits().to_vec();
            let mut bits_ref = reps_ref[rep_idx].bits().to_vec();
            let dq_inc = mg.quench_with_fields(&mut bits_inc, &mut h_effs[rep_idx]);
            let dq_ref = mg.quench_single_full_recompute(&mut bits_ref);
            assert_eq!(dq_inc, dq_ref);
            let new_cut_inc = reps_inc[rep_idx].cut() + dq_inc;
            let new_cut_ref = reps_ref[rep_idx].cut() + dq_ref;
            reps_inc[rep_idx].set_bits_and_cut(bits_inc, new_cut_inc);
            reps_ref[rep_idx].set_bits_and_cut(bits_ref, new_cut_ref);
            assert_eq!(reps_inc[rep_idx].bits(), reps_ref[rep_idx].bits());
            assert_eq!(reps_inc[rep_idx].cut(), g.calculate_cut_bits(reps_inc[rep_idx].bits()));

            let base_e = g.ising_energy_from_objective(reps_inc[rep_idx].cut());
            let mut trial = reps_inc[rep_idx].bits().to_vec();
            for u in 0..g.num_nodes() {
                trial[u >> 6] ^= 1u64 << (u & 63);
                let flipped_e = g.ising_energy_from_objective(g.calculate_cut_bits(&trial));
                assert!(flipped_e >= base_e);
                trial[u >> 6] ^= 1u64 << (u & 63);
            }
        }
    }
}

use phaseloom::graph::{
    generate_torus_edges, permute_bits_new_to_old, permute_bits_old_to_new, Adjacency, Graph,
    TorusDim, VertexColoring, RCM_MAX_SPAN_INFLATION_RATIO, RCM_MIN_NODES,
};
use phaseloom::profile::{GraphProfile, KernelKind, ParallelMode, SolveConfig};
use phaseloom::rgcx::{
    build_butterfly_rounds, pair_exchange, PairSchedule, RgcxEngine, RgcxPassStats, RgcxReplica,
    RgcxWorkspace, S1Replica, S3ReplicaF64,
};
use phaseloom::s1::U16_HALF_TURN;
use phaseloom::solver::{run_single_trial, run_solve_batch, BatchRunOptions, PreparedSolver};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn eval_spin_string_exact(graph: &Graph, spin_str: &str) -> (i64, i64) {
    assert_eq!(spin_str.len(), graph.num_nodes());
    let spins: Vec<i64> = spin_str
        .bytes()
        .map(|b| match b {
            b'1' => 1i64,
            b'0' => -1i64,
            other => panic!("unexpected spin byte {}", other),
        })
        .collect();
    let mut pair_cut = 0i64;
    let mut ising_e = 0i64;
    for &(u, v, w) in graph.edges() {
        let su = spins[u as usize];
        let sv = spins[v as usize];
        let wi = i64::from(w);
        if su != sv {
            pair_cut += wi;
        }
        ising_e += wi * su * sv;
    }
    if !graph.has_fields() {
        (pair_cut, ising_e)
    } else {
        let mut field_sum = 0i64;
        for (i, &h) in graph.fields().iter().enumerate() {
            field_sum += i64::from(h) * spins[i];
        }
        (2 * pair_cut - field_sum, ising_e + field_sum)
    }
}

fn verify_contiguous_color_ranges(graph: &Graph, vc: &VertexColoring) {
    assert!(vc.is_contiguous(graph.num_nodes()));
    let mut offset = 0usize;
    let mut color_of = vec![usize::MAX; graph.num_nodes()];
    for (c, group) in vc.colors().iter().enumerate() {
        let expected: Vec<u32> = (offset..(offset + group.len())).map(|x| x as u32).collect();
        assert_eq!(group.as_slice(), expected.as_slice());
        for &u in group {
            color_of[u as usize] = c;
        }
        offset += group.len();
    }
    assert_eq!(offset, graph.num_nodes());
    for &(u, v, _) in graph.edges() {
        assert_ne!(color_of[u as usize], color_of[v as usize]);
    }
}

fn verify_bijection(new_to_old: &[u32], n: usize) {
    assert_eq!(new_to_old.len(), n);
    let mut seen = vec![false; n];
    for &old_u in new_to_old {
        let idx = old_u as usize;
        assert!(idx < n);
        assert!(!seen[idx]);
        seen[idx] = true;
    }
}

fn build_general_sparse_graph(n: usize, seed: u64, with_fields: bool) -> Graph {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut edge_set = std::collections::BTreeSet::new();
    let mut edges = Vec::new();
    let mut add_edge = |u: usize, v: usize, w: i32| {
        if u == v {
            return;
        }
        let (a, b) = if u < v { (u as u32, v as u32) } else { (v as u32, u as u32) };
        if edge_set.insert((a, b)) {
            edges.push((a, b, w));
        }
    };

    for u in 0..n {
        for step in [1usize, 3usize, 11usize, 29usize] {
            let v = (u + step) % n;
            let w: i32 = rng.random_range(-400..=400);
            let w = if w == 0 { 1 } else { w };
            add_edge(u, v, w);
        }
        let rand_v = rng.random_range(0..n);
        let w: i32 = rng.random_range(-200..=200);
        let w = if w == 0 { -1 } else { w };
        add_edge(u, rand_v, w);
    }

    if with_fields {
        let fields: Vec<i32> = (0..n).map(|_| rng.random_range(-300..=300)).collect();
        Graph::from_edges_and_fields(n, edges, fields).unwrap()
    } else {
        Graph::from_edges(n, edges).unwrap()
    }
}

#[test]
fn rcm_reorder_produces_contiguous_colors_and_exact_cut_equivalence_across_graph_classes() {
    let (n_2d, e_2d) = generate_torus_edges(TorusDim::D2, 16, 101).unwrap();
    let g_signed_2d = Graph::from_edges(n_2d, e_2d).unwrap();
    assert!(matches!(g_signed_2d.adj(), Adjacency::UnitDeg4(_)));

    let (n_odd, e_odd) = generate_torus_edges(TorusDim::D2, 17, 102).unwrap();
    let g_odd_2d = Graph::from_edges(n_odd, e_odd).unwrap();

    let (n_3d, e_3d) = generate_torus_edges(TorusDim::D3, 6, 103).unwrap();
    let g_3d = Graph::from_edges(n_3d, e_3d).unwrap();

    let g_field = build_general_sparse_graph(300, 104, true);
    let g_sparse = build_general_sparse_graph(300, 105, false);

    let mut disconnected_edges = Vec::new();
    for i in 0..12u32 {
        disconnected_edges.push((i, (i + 1) % 12, 5));
    }
    disconnected_edges.push((0, 2, -3));
    for i in 20..35u32 {
        disconnected_edges.push((i, 20 + ((i - 20 + 1) % 15), -7));
    }
    let disconnected_fields: Vec<i32> = (0..40i32).map(|i| (i % 7) - 3).collect();
    let g_disconnected =
        Graph::from_edges_and_fields(40, disconnected_edges, disconnected_fields).unwrap();

    let cases = [
        ("signed_2d", g_signed_2d),
        ("odd_2d", g_odd_2d),
        ("signed_3d", g_3d),
        ("field_ising", g_field),
        ("general_sparse", g_sparse),
        ("disconnected_with_isolated", g_disconnected),
    ];

    let mut rng = ChaCha8Rng::seed_from_u64(9001);
    for (name, orig) in cases {
        let orig_vc = VertexColoring::compute(&orig);
        let (reordered, new_to_old) = orig.reorder_color_contiguous_rcm();
        let (reordered_again, new_to_old_again) = orig.reorder_color_contiguous_rcm();
        assert_eq!(new_to_old, new_to_old_again, "{} determinism", name);
        assert_eq!(reordered.edges(), reordered_again.edges(), "{} edges determinism", name);

        verify_bijection(&new_to_old, orig.num_nodes());
        assert_eq!(reordered.num_nodes(), orig.num_nodes());
        assert_eq!(reordered.num_edges(), orig.num_edges());
        assert_eq!(reordered.min_degree(), orig.min_degree());
        assert_eq!(reordered.max_degree(), orig.max_degree());
        assert_eq!(reordered.weight_min(), orig.weight_min());
        assert_eq!(reordered.weight_max(), orig.weight_max());
        assert_eq!(reordered.field_min(), orig.field_min());
        assert_eq!(reordered.field_max(), orig.field_max());
        assert_eq!(reordered.nonzero_fields(), orig.nonzero_fields());
        assert_eq!(reordered.total_edge_weight(), orig.total_edge_weight());
        assert_eq!(
            matches!(reordered.adj(), Adjacency::UnitDeg4(_)),
            matches!(orig.adj(), Adjacency::UnitDeg4(_))
        );

        let reordered_vc = VertexColoring::compute(&reordered);
        assert_eq!(reordered_vc.is_bipartite(), orig_vc.is_bipartite());
        assert_eq!(reordered_vc.num_colors(), orig_vc.num_colors());
        verify_contiguous_color_ranges(&reordered, &reordered_vc);

        for _ in 0..8 {
            let mut old_bits = vec![0u64; orig.num_words()];
            for w in &mut old_bits {
                *w = rng.random();
            }
            if let Some(last) = old_bits.last_mut() {
                *last &= orig.last_word_mask();
            }
            let new_bits = permute_bits_old_to_new(&old_bits, &new_to_old, orig.last_word_mask());
            let roundtrip = permute_bits_new_to_old(&new_bits, &new_to_old, orig.last_word_mask());
            assert_eq!(old_bits, roundtrip, "{} bit roundtrip", name);

            let orig_cut = orig.calculate_cut_bits(&old_bits);
            let reord_cut = reordered.calculate_cut_bits(&new_bits);
            assert_eq!(orig_cut, reord_cut, "{} cut mismatch", name);
            assert_eq!(
                orig.ising_energy_from_objective(orig_cut),
                reordered.ising_energy_from_objective(reord_cut),
                "{} energy mismatch",
                name
            );
        }
    }
}

#[test]
fn rcm_guards_skip_tiny_and_already_contiguous_tight_graphs() {
    let (n_tiny, e_tiny) = generate_torus_edges(TorusDim::D2, 10, 7).unwrap();
    assert!(n_tiny < RCM_MIN_NODES);
    let g_tiny = Graph::from_edges(n_tiny, e_tiny).unwrap();
    let vc_tiny = VertexColoring::compute(&g_tiny);
    let prof_tiny = GraphProfile::analyze(&g_tiny, &vc_tiny);
    assert!(!g_tiny.should_rcm_reorder(&vc_tiny));
    let auto_tiny = SolveConfig::auto_for(&prof_tiny, false);
    assert!(!auto_tiny.enable_rcm_reorder);
    let prep_tiny =
        PreparedSolver::build_with_rcm(g_tiny, vc_tiny, prof_tiny, KernelKind::S1, None, true)
            .unwrap();
    assert!(prep_tiny.new_to_old().is_none());

    let (n_big, e_big) = generate_torus_edges(TorusDim::D2, 24, 9).unwrap();
    assert!(n_big >= RCM_MIN_NODES);
    let g_big = Graph::from_edges(n_big, e_big).unwrap();
    let vc_big = VertexColoring::compute(&g_big);
    let prof_big = GraphProfile::analyze(&g_big, &vc_big);
    assert!(g_big.should_rcm_reorder(&vc_big));
    let auto_big = SolveConfig::auto_for(&prof_big, false);
    assert!(auto_big.enable_rcm_reorder);

    let prep_off = PreparedSolver::build_with_rcm(
        g_big.clone(),
        vc_big.clone(),
        prof_big.clone(),
        KernelKind::S1,
        None,
        false,
    )
    .unwrap();
    assert!(prep_off.new_to_old().is_none());

    let prep_on =
        PreparedSolver::build_with_rcm(g_big.clone(), vc_big.clone(), prof_big.clone(), KernelKind::S1, None, true)
            .unwrap();
    assert!(prep_on.new_to_old().is_some());
    assert!(prep_on.coloring().unwrap().is_stored_contiguous());
    assert!(prep_on.borrows_graph_coloring());
    assert_eq!(prep_on.s1_graph().unwrap().heap_bytes(), 0);
    assert!(prep_on.coloring().unwrap().is_contiguous(n_big));
    assert!(prep_on.graph().is_color_contiguous_and_tight(prep_on.coloring().unwrap()));
    assert!(!prep_on.graph().should_rcm_reorder(prep_on.coloring().unwrap()));

    let prep_s3 =
        PreparedSolver::build_with_rcm(g_big, vc_big, prof_big, KernelKind::S3, None, true)
            .unwrap();
    assert!(prep_s3.new_to_old().is_some());
    assert!(prep_s3.coloring().unwrap().is_stored_contiguous());
    assert!(prep_s3.borrows_graph_coloring());
    assert_eq!(prep_s3.s3_graph().unwrap().heap_bytes(), 0);

    let g_odd_metro = build_general_sparse_graph(260, 77, true);
    let vc_odd_metro = VertexColoring::compute(&g_odd_metro);
    let prof_odd_metro = GraphProfile::analyze(&g_odd_metro, &vc_odd_metro);
    let prep_metro = PreparedSolver::build_with_rcm(
        g_odd_metro,
        vc_odd_metro,
        prof_odd_metro,
        KernelKind::MetropolisMsc,
        None,
        true,
    )
    .unwrap();
    assert!(prep_metro.general_metro_graph().is_some());
    assert!(prep_metro.coloring().unwrap().is_stored_contiguous());
    assert!(prep_metro.borrows_graph_coloring());
    assert!(prep_metro.coloring().unwrap().is_contiguous(260));
    assert!(prep_metro.coloring().unwrap().heap_bytes() <= 64);
}

#[test]
fn rcm_solver_emits_exact_original_order_spins_and_seq_par_determinism() {
    let (n_2d, e_2d) = generate_torus_edges(TorusDim::D2, 16, 41).unwrap();
    let g_signed = Graph::from_edges(n_2d, e_2d).unwrap();
    let g_field = build_general_sparse_graph(260, 42, true);
    let g_sparse = build_general_sparse_graph(260, 43, false);

    let cases = [
        ("signed_unit_s1", g_signed.clone(), KernelKind::S1, 16usize, false),
        ("signed_unit_s3", g_signed.clone(), KernelKind::S3, 8usize, false),
        ("signed_unit_msc", g_signed.clone(), KernelKind::MetropolisMsc, 64usize, false),
        ("signed_unit_cert_ws", g_signed, KernelKind::S1, 16usize, true),
        ("field_ising_s1", g_field.clone(), KernelKind::S1, 16usize, false),
        ("field_ising_s3", g_field.clone(), KernelKind::S3, 8usize, false),
        ("field_ising_sa", g_field, KernelKind::MetropolisMsc, 64usize, false),
        ("general_sparse_s1", g_sparse.clone(), KernelKind::S1, 16usize, false),
        ("general_sparse_sa", g_sparse, KernelKind::MetropolisMsc, 64usize, false),
    ];

    for (label, g, kernel, replicas, with_cert) in cases {
        let vc = VertexColoring::compute(&g);
        let prof = GraphProfile::analyze(&g, &vc);
        let mut cfg = SolveConfig::auto_for(&prof, with_cert);
        cfg.kernel = kernel;
        cfg.replicas = replicas;
        cfg.sweeps = 64;
        cfg.warmup_sweeps = 32;
        cfg.interval = 32;
        cfg.quench = kernel == KernelKind::MetropolisMsc;
        cfg.temp_final = if kernel == KernelKind::MetropolisMsc {
            Some((cfg.temperature * 0.1).max(0.05))
        } else {
            None
        };

        for enable_rcm in [true, false] {
            cfg.enable_rcm_reorder = enable_rcm;
            let report = run_solve_batch(
                g.clone(),
                vc.clone(),
                prof.clone(),
                cfg.clone(),
                BatchRunOptions {
                    trials: 1,
                    seed: 17,
                    cores: 2,
                    parallel_mode: ParallelMode::Inside,
                    target_cut: None,
                    stop_on_target: false,
                    emit_spins: true,
                },
            )
            .unwrap();

            for tr in &report.trial_records {
                let spin_str = tr.best_spins.as_ref().expect("best_spins emitted");
                let (eval_cut, eval_ising) = eval_spin_string_exact(&g, spin_str);
                assert_eq!(
                    eval_cut, tr.best_cut,
                    "{} (rcm={}) spin cut mismatch",
                    label, enable_rcm
                );
                assert_eq!(
                    eval_ising,
                    g.ising_energy_from_objective(tr.best_cut),
                    "{} (rcm={}) spin energy mismatch",
                    label,
                    enable_rcm
                );
            }
            if !report.trial_records.is_empty() {
                assert_eq!(
                    report.best_ising_energy,
                    g.ising_energy_from_objective(report.best_cut),
                    "{} (rcm={}) report energy mismatch",
                    label,
                    enable_rcm
                );
            }
        }

        if !with_cert {
            cfg.enable_rcm_reorder = true;
            let prep = PreparedSolver::build_with_rcm(
                g.clone(),
                vc,
                prof,
                kernel,
                None,
                true,
            )
            .unwrap();
            assert!(prep.new_to_old().is_some(), "{} should enable RCM", label);
            let seq = run_single_trial(&prep, &cfg, 0, 55, None, false, false).unwrap();
            let par = run_single_trial(&prep, &cfg, 0, 55, None, false, true).unwrap();
            assert_eq!(seq.best_cut, par.best_cut, "{} seq vs par cut", label);
            assert_eq!(seq.best_bits, par.best_bits, "{} seq vs par bits", label);
            assert_eq!(
                seq.state_fingerprint, par.state_fingerprint,
                "{} seq vs par fingerprint",
                label
            );
            assert_eq!(
                seq.best_cut,
                g.calculate_cut_bits(&seq.best_bits),
                "{} original-graph cut",
                label
            );
        }
    }
}

fn reference_butterfly2_seq(
    graph: &Graph,
    replicas: &mut [RgcxReplica<S1Replica>],
) -> (RgcxPassStats, Vec<bool>) {
    let r = replicas.len();
    let mut dirty = vec![false; r];
    let mut stats = RgcxPassStats::default();
    let mut ws = RgcxWorkspace::new(graph);
    let mut order: Vec<usize> = (0..r).collect();

    for coarse_to_fine in [true, false] {
        order.clear();
        order.extend(0..r);
        order.sort_unstable_by(|&a, &b| {
            replicas[b].cut().cmp(&replicas[a].cut()).then_with(|| a.cmp(&b))
        });
        let rounds = build_butterfly_rounds(r, coarse_to_fine);
        for round in rounds {
            for (p, q) in round {
                let idx_a = order[p];
                let idx_b = order[q];
                let ps = if idx_a < idx_b {
                    let (left, right) = replicas.split_at_mut(idx_b);
                    pair_exchange(graph, &mut ws, &mut left[idx_a], &mut right[0])
                } else {
                    let (left, right) = replicas.split_at_mut(idx_a);
                    pair_exchange(graph, &mut ws, &mut right[0], &mut left[idx_b])
                };
                stats.merge(ps);
                if ps.exchanged_clusters > 0 {
                    dirty[idx_a] = true;
                    dirty[idx_b] = true;
                }
            }
        }
    }
    for rep in replicas.iter_mut() {
        rep.flush_lazy_flip();
    }
    (stats, dirty)
}

fn make_random_s1_replicas(graph: &Graph, r: usize, seed: u64) -> Vec<RgcxReplica<S1Replica>> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let n = graph.num_nodes();
    (0..r)
        .map(|_| {
            let mut phases = Vec::with_capacity(n);
            let mut bits = vec![0u64; graph.num_words()];
            for i in 0..n {
                let p: u16 = rng.random();
                phases.push(p);
                let is_pos = if graph.has_fields() {
                    p.wrapping_add(16384) < U16_HALF_TURN
                } else {
                    p < U16_HALF_TURN
                };
                if is_pos {
                    bits[i >> 6] |= 1u64 << (i & 63);
                }
            }
            let cut = graph.calculate_cut_bits(&bits);
            RgcxReplica::new_for_graph(graph, bits, cut, S1Replica(phases))
        })
        .collect()
}

fn make_random_s3_replicas(graph: &Graph, r: usize, seed: u64) -> Vec<RgcxReplica<S3ReplicaF64>> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let n = graph.num_nodes();
    (0..r)
        .map(|_| {
            let mut vecs = Vec::with_capacity(n);
            let mut bits = vec![0u64; graph.num_words()];
            for i in 0..n {
                let v0 = rng.random_range(-1.0_f64..1.0_f64);
                let v1 = rng.random_range(-1.0_f64..1.0_f64);
                let v2 = rng.random_range(-1.0_f64..1.0_f64);
                let v3 = rng.random_range(-1.0_f64..1.0_f64);
                let norm = (v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3).sqrt().max(1e-12);
                let q = [v0 / norm, v1 / norm, v2 / norm, v3 / norm];
                if q[0] >= 0.0 {
                    bits[i >> 6] |= 1u64 << (i & 63);
                }
                vecs.push(q);
            }
            let cut = graph.calculate_cut_bits(&bits);
            RgcxReplica::new_for_graph(graph, bits, cut, S3ReplicaF64(vecs))
        })
        .collect()
}

#[test]
fn zero_move_rgcx_matches_reference_bit_for_bit_and_tracks_exact_dirty_mask() {
    let (n, edges) = generate_torus_edges(TorusDim::D2, 12, 303).unwrap();
    let g_unit = Graph::from_edges(n, edges.clone()).unwrap();
    let g_csr = Graph::from_edges_csr(n, edges).unwrap();
    let g_field = build_general_sparse_graph(128, 304, true);

    for (g, r) in [(&g_unit, 32usize), (&g_csr, 24usize), (&g_field, 32usize)] {
        let base_s1 = make_random_s1_replicas(g, r, 777);
        let mut ref_reps = base_s1.clone();
        let (ref_stats, ref_dirty) = reference_butterfly2_seq(g, &mut ref_reps);
        assert!(ref_stats.exchanged_clusters > 0);
        assert!(ref_dirty.iter().any(|&d| d));

        let mut seq_reps = base_s1.clone();
        let mut par_reps = base_s1.clone();
        let mut eng_seq = RgcxEngine::new(g, r, false);
        let mut eng_par = RgcxEngine::new(g, r, true);

        let (st_seq, dirty_seq) = eng_seq.run_pass(g, &mut seq_reps, false, PairSchedule::Butterfly2);
        let (st_par, dirty_par) = eng_par.run_pass(g, &mut par_reps, true, PairSchedule::Butterfly2);
        let dirty_seq: Vec<bool> = dirty_seq.into_iter().map(|e| e.needs_repack()).collect();
        let dirty_par: Vec<bool> = dirty_par.into_iter().map(|e| e.needs_repack()).collect();

        assert_eq!(st_seq, ref_stats);
        assert_eq!(st_par, ref_stats);
        assert_eq!(dirty_seq, ref_dirty);
        assert_eq!(dirty_par, ref_dirty);
        for i in 0..r {
            assert_eq!(seq_reps[i].cut(), ref_reps[i].cut());
            assert_eq!(seq_reps[i].bits(), ref_reps[i].bits());
            assert_eq!(seq_reps[i].state(), ref_reps[i].state());
            assert_eq!(par_reps[i].cut(), ref_reps[i].cut());
            assert_eq!(par_reps[i].bits(), ref_reps[i].bits());
            assert_eq!(par_reps[i].state(), ref_reps[i].state());
        }

        let mut all_seq_reps = base_s1.clone();
        let mut all_par_reps = base_s1;
        let (all_st_seq, all_dirty_seq) =
            eng_seq.run_pass(g, &mut all_seq_reps, false, PairSchedule::All);
        let (all_st_par, all_dirty_par) =
            eng_par.run_pass(g, &mut all_par_reps, true, PairSchedule::All);
        assert_eq!(all_st_seq, all_st_par);
        assert_eq!(all_dirty_seq, all_dirty_par);
        for i in 0..r {
            assert_eq!(all_seq_reps[i].cut(), all_par_reps[i].cut());
            assert_eq!(all_seq_reps[i].bits(), all_par_reps[i].bits());
            assert_eq!(all_seq_reps[i].state(), all_par_reps[i].state());
        }
    }

    let base_s3 = make_random_s3_replicas(&g_field, 16, 888);
    let mut s3_seq = base_s3.clone();
    let mut s3_par = base_s3;
    let mut eng_s3_seq = RgcxEngine::new(&g_field, 16, false);
    let mut eng_s3_par = RgcxEngine::new(&g_field, 16, true);
    let (s3_st_seq, s3_dirty_seq) =
        eng_s3_seq.run_pass(&g_field, &mut s3_seq, false, PairSchedule::Butterfly2);
    let (s3_st_par, s3_dirty_par) =
        eng_s3_par.run_pass(&g_field, &mut s3_par, true, PairSchedule::Butterfly2);
    assert_eq!(s3_st_seq, s3_st_par);
    assert_eq!(s3_dirty_seq, s3_dirty_par);
    for i in 0..16 {
        assert_eq!(s3_seq[i].cut(), s3_par[i].cut());
        assert_eq!(s3_seq[i].bits(), s3_par[i].bits());
        assert_eq!(s3_seq[i].state(), s3_par[i].state());
    }

    let single = make_random_s1_replicas(&g_unit, 1, 555).pop().unwrap();
    let mut identical_seq = vec![single.clone(); 16];
    let mut identical_par = vec![single; 16];
    let mut eng_id_seq = RgcxEngine::new(&g_unit, 16, false);
    let mut eng_id_par = RgcxEngine::new(&g_unit, 16, true);
    for schedule in [PairSchedule::Butterfly2, PairSchedule::All] {
        let (st_s, d_s) = eng_id_seq.run_pass(&g_unit, &mut identical_seq, false, schedule);
        let (st_p, d_p) = eng_id_par.run_pass(&g_unit, &mut identical_par, true, schedule);
        assert_eq!(st_s, st_p);
        assert_eq!(st_s.exchanged_clusters, 0);
        assert!(d_s.iter().all(|e| !e.is_modified()));
        assert_eq!(d_s, d_p);
    }
}

#[test]
fn rcm_span_inflation_guard_skips_tight_multicolor_and_reorders_scrambled_copy() {
    let n = 2048usize;
    let bandwidth = 10usize;
    let mut edges = Vec::with_capacity(n * bandwidth);
    for u in 0..n {
        for d in 1..=bandwidth {
            let v = u + d;
            if v < n {
                let w = if ((u + v) & 1) == 0 { 3 } else { -5 };
                edges.push((u as u32, v as u32, w));
            }
        }
    }
    let g_tight = Graph::from_edges(n, edges.clone()).unwrap();
    let vc_tight = VertexColoring::compute(&g_tight);
    let prof_tight = GraphProfile::analyze(&g_tight, &vc_tight);
    assert!(vc_tight.num_colors() >= 11);
    assert!(g_tight.should_rcm_reorder(&vc_tight));

    let (reord_tight, _) = g_tight.reorder_color_contiguous_rcm();
    let orig_span = g_tight.mean_neighbor_span();
    let rcm_span = reord_tight.mean_neighbor_span();
    assert!(rcm_span > orig_span * RCM_MAX_SPAN_INFLATION_RATIO);
    assert!(!Graph::should_apply_rcm_for_span(orig_span, rcm_span));

    let prep_tight = PreparedSolver::build_with_rcm(
        g_tight,
        vc_tight,
        prof_tight,
        KernelKind::S1,
        None,
        true,
    )
    .unwrap();
    assert!(prep_tight.new_to_old().is_none());

    let mut perm: Vec<u32> = (0..n as u32).collect();
    let mut rng = ChaCha8Rng::seed_from_u64(4242);
    for i in (1..n).rev() {
        let j = rng.random_range(0..=i);
        perm.swap(i, j);
    }
    let mut scram_edges = Vec::with_capacity(edges.len());
    for (u, v, w) in edges {
        let nu = perm[u as usize];
        let nv = perm[v as usize];
        if nu < nv {
            scram_edges.push((nu, nv, w));
        } else {
            scram_edges.push((nv, nu, w));
        }
    }
    let g_scram = Graph::from_edges(n, scram_edges).unwrap();
    let vc_scram = VertexColoring::compute(&g_scram);
    let prof_scram = GraphProfile::analyze(&g_scram, &vc_scram);
    assert!(g_scram.should_rcm_reorder(&vc_scram));

    let prep_scram = PreparedSolver::build_with_rcm(
        g_scram,
        vc_scram,
        prof_scram,
        KernelKind::S1,
        None,
        true,
    )
    .unwrap();
    assert!(prep_scram.new_to_old().is_some());
    assert!(prep_scram.coloring().unwrap().is_contiguous(n));
}

#[test]
fn issue48_packed_rgcx_estimate_and_general_metropolis_global_flip_parity() {
    use phaseloom::rgcx::{estimate_rgcx_workspace_bytes, ReplicaEffect};
    use phaseloom::solver::{estimate_s3_f32_working_set_bytes, run_single_trial};

    let n_big = 100_000_000usize;
    let old_ws_nf = n_big.div_ceil(64) * 8 + n_big * 2 + (n_big / 2) * 4;
    let new_ws_nf = estimate_rgcx_workspace_bytes(n_big, false);
    assert_eq!(old_ws_nf - new_ws_nf, 187_500_000);

    let ws_s3_rgcx = estimate_s3_f32_working_set_bytes(n_big, false, 16, false, 4, 8);
    let ws_s3_no_rgcx = estimate_s3_f32_working_set_bytes(n_big, false, 16, true, 4, 8);
    let chunk_desc_ro = n_big.div_ceil(4096) * (272 + 640);
    assert!(ws_s3_rgcx > ws_s3_no_rgcx);
    assert_eq!(
        ws_s3_rgcx - ws_s3_no_rgcx + chunk_desc_ro,
        16 * n_big * 16 + 8 * new_ws_nf
    );

    let n_disc = 131usize;
    let mut edges = Vec::new();
    for i in 0..64usize {
        edges.push((i as u32, ((i + 1) % 64) as u32, 1));
    }
    for i in 64..n_disc {
        let j = 64 + ((i - 64 + 1) % (n_disc - 64));
        edges.push((i as u32, j as u32, -1));
    }
    let g_disc = Graph::from_edges_csr(n_disc, edges).unwrap();
    let vc_disc = VertexColoring::compute(&g_disc);
    let prof_disc = GraphProfile::analyze(&g_disc, &vc_disc);

    let mut cfg = SolveConfig::auto_for(&prof_disc, false);
    cfg.kernel = KernelKind::MetropolisMsc;
    cfg.replicas = 16;
    cfg.sweeps = 64;
    cfg.warmup_sweeps = 8;
    cfg.interval = 8;
    cfg.no_rgcx = false;
    cfg.pair_schedule = PairSchedule::Butterfly2;

    let prep = PreparedSolver::build_with_rcm(
        g_disc.clone(),
        vc_disc,
        prof_disc,
        KernelKind::MetropolisMsc,
        None,
        false,
    )
    .unwrap();
    let r_seq = run_single_trial(&prep, &cfg, 0, 777, None, false, false).unwrap();
    let r_par = run_single_trial(&prep, &cfg, 0, 777, None, false, true).unwrap();
    assert_eq!(r_seq.best_cut, r_par.best_cut);
    assert_eq!(r_seq.best_bits, r_par.best_bits);
    assert_eq!(r_seq.best_cut, g_disc.calculate_cut_bits(&r_seq.best_bits));
    assert_eq!(r_seq.state_fingerprint, r_par.state_fingerprint);
    assert_eq!(r_seq.checkpoints.len(), r_par.checkpoints.len());
    assert!(r_seq.rgcx_calls > 0);

    let mut reps = make_random_s1_replicas(&g_disc, 4, 909);
    let mut comp_bits = reps[0].bits().to_vec();
    for w in &mut comp_bits {
        *w = !*w;
    }
    if let Some(last) = comp_bits.last_mut() {
        *last &= g_disc.last_word_mask();
    }
    let comp_phases: Vec<u16> = reps[0].state().0.iter().map(|&p| p ^ U16_HALF_TURN).collect();
    let comp_cut = g_disc.calculate_cut_bits(&comp_bits);
    reps[1] = RgcxReplica::new_for_graph(&g_disc, comp_bits, comp_cut, S1Replica(comp_phases));
    let mut eng = RgcxEngine::new(&g_disc, 4, false);
    let (_, effects) = eng.run_pass_with_continuous(&g_disc, &mut reps, false, PairSchedule::Butterfly2, false);
    assert!(effects.iter().any(|e| matches!(e, ReplicaEffect::GlobalFlip | ReplicaEffect::ClusterExchange)));
    for rep in &reps {
        assert_eq!(rep.cut(), g_disc.calculate_cut_bits(rep.bits()));
    }
}

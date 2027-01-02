use super::*;
    use crate::graph::Graph;
    use crate::kernels::phase::U16_HALF_TURN;
    use crate::graph::{generate_torus_edges, TorusDim};
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn random_s1_replicas(graph: &Graph, r: usize, seed: u64) -> Vec<RgcxReplica<S1Replica>> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let n = graph.num_nodes();
        (0..r)
            .map(|_| {
                let mut phases = Vec::with_capacity(n);
                let mut bits = vec![0u64; graph.num_words()];
                for i in 0..n {
                    let p: u16 = rng.random();
                    phases.push(p);
                    if p < U16_HALF_TURN {
                        bits[i >> 6] |= 1u64 << (i & 63);
                    }
                }
                let cut = graph.calculate_cut_bits(&bits);
                RgcxReplica::new_for_graph(graph, bits, cut, S1Replica(phases))
            })
            .collect()
    }

    #[test]
    fn lemma1_conservation_and_non_decrease() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 10, 55).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        let mut reps = random_s1_replicas(&g, 16, 777);
        let mut ws = RgcxWorkspace::new(&g);

        for i in 0..8 {
            let before_sum = reps[2 * i].cut + reps[2 * i + 1].cut;
            let before_max = reps[2 * i].cut.max(reps[2 * i + 1].cut);
            let (left, right) = reps.split_at_mut(2 * i + 1);
            let ps = pair_exchange(&g, &mut ws, &mut left[2 * i], &mut right[0]);
            left[2 * i].flush_lazy_flip();
            right[0].flush_lazy_flip();

            let cut_a = g.calculate_cut_bits(&left[2 * i].bits);
            let cut_b = g.calculate_cut_bits(&right[0].bits);
            assert_eq!(left[2 * i].cut, cut_a);
            assert_eq!(right[0].cut, cut_b);
            assert_eq!(cut_a + cut_b, before_sum);
            assert!(cut_a.max(cut_b) >= before_max);
            assert_eq!(cut_a.max(cut_b) - before_max, ps.cut_gain);

            for rep in [&left[2 * i], &right[0]] {
                for u in 0..n {
                    let bit = ((rep.bits[u >> 6] >> (u & 63)) & 1) != 0;
                    let phase_bit = rep.cont.0[u] < U16_HALF_TURN;
                    assert_eq!(bit, phase_bit);
                }
            }
        }
    }

    #[test]
    fn butterfly2_and_all_are_seq_par_and_csr_bit_identical() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 10, 123).unwrap();
        let g_deg4 = Graph::from_edges(n, edges.clone()).unwrap();
        let g_csr = Graph::from_edges_csr(n, edges).unwrap();

        for schedule in [PairSchedule::Butterfly2, PairSchedule::All] {
            let mut reps_seq = random_s1_replicas(&g_deg4, 16, 999);
            let mut reps_par = reps_seq.clone();
            let mut reps_csr = reps_seq.clone();

            let mut eng_seq = RgcxEngine::new(&g_deg4, 16, false);
            let mut eng_par = RgcxEngine::new(&g_deg4, 16, true);
            let mut eng_csr = RgcxEngine::new(&g_csr, 16, false);

            let (st_seq, dirty_seq) = eng_seq.run_pass(&g_deg4, &mut reps_seq, false, schedule);
            let (st_par, dirty_par) = eng_par.run_pass(&g_deg4, &mut reps_par, true, schedule);
            let (st_csr, dirty_csr) = eng_csr.run_pass(&g_csr, &mut reps_csr, false, schedule);

            assert_eq!(st_seq, st_par);
            assert_eq!(st_seq, st_csr);
            assert_eq!(dirty_seq, dirty_par);
            assert_eq!(dirty_seq, dirty_csr);
            for i in 0..16 {
                assert_eq!(reps_seq[i].cut, reps_par[i].cut);
                assert_eq!(reps_seq[i].bits, reps_par[i].bits);
                assert_eq!(reps_seq[i].cont, reps_par[i].cont);
                assert_eq!(reps_seq[i].cut, reps_csr[i].cut);
                assert_eq!(reps_seq[i].bits, reps_csr[i].bits);
                assert_eq!(reps_seq[i].cont, reps_csr[i].cont);
            }
        }
    }

    #[test]
    fn lemma1_exact_conservation_with_i32_weights_and_linear_fields() {
        let mut rng = ChaCha8Rng::seed_from_u64(2026);
        let n = 64usize;
        let mut edges = Vec::new();
        for u in 0..n {
            for offset in [1usize, 8usize, 13usize] {
                let v = (u + offset) % n;
                if u < v {
                    let w: i32 = rng.random_range(-5000..=5000);
                    edges.push((u as u32, v as u32, w));
                }
            }
        }
        let fields: Vec<i32> = (0..n).map(|_| rng.random_range(-3000..=3000)).collect();
        let g = Graph::from_edges_and_fields(n, edges, fields).unwrap();
        assert!(g.has_fields());

        let mut reps: Vec<RgcxReplica<S1Replica>> = (0..16)
            .map(|_| {
                let mut phases = Vec::with_capacity(n);
                let mut bits = vec![0u64; g.num_words()];
                for i in 0..n {
                    let p: u16 = rng.random();
                    phases.push(p);
                    if p.wrapping_add(16384) < U16_HALF_TURN {
                        bits[i >> 6] |= 1u64 << (i & 63);
                    }
                }
                let cut = g.calculate_cut_bits(&bits);
                RgcxReplica::new_for_graph(&g, bits, cut, S1Replica(phases))
            })
            .collect();

        let mut ws = RgcxWorkspace::new(&g);
        let mut saw_exchange = false;
        let mut saw_large_disagreement = false;
        for i in 0..8 {
            let before_sum = reps[2 * i].cut + reps[2 * i + 1].cut;
            let before_e_sum = g.ising_energy_from_objective(reps[2 * i].cut)
                + g.ising_energy_from_objective(reps[2 * i + 1].cut);
            let before_max = reps[2 * i].cut.max(reps[2 * i + 1].cut);
            let (left, right) = reps.split_at_mut(2 * i + 1);
            let ps = pair_exchange(&g, &mut ws, &mut left[2 * i], &mut right[0]);
            assert!(!ps.global_flipped);
            assert!(!left[2 * i].cont_flipped);
            assert!(!right[0].cont_flipped);
            if ps.disagreement_nodes > n / 2 {
                saw_large_disagreement = true;
            }
            if ps.exchanged_clusters > 0 {
                saw_exchange = true;
            }

            let obj_a = g.calculate_cut_bits(&left[2 * i].bits);
            let obj_b = g.calculate_cut_bits(&right[0].bits);
            assert_eq!(left[2 * i].cut, obj_a);
            assert_eq!(right[0].cut, obj_b);
            assert_eq!(obj_a + obj_b, before_sum);
            assert_eq!(
                g.ising_energy_from_objective(obj_a) + g.ising_energy_from_objective(obj_b),
                before_e_sum
            );
            assert!(obj_a.max(obj_b) >= before_max);
            assert_eq!(obj_a.max(obj_b) - before_max, ps.cut_gain);

            for rep in [&left[2 * i], &right[0]] {
                for u in 0..n {
                    let bit = ((rep.bits[u >> 6] >> (u & 63)) & 1) != 0;
                    let phase_bit = rep.cont.0[u].wrapping_add(16384) < U16_HALF_TURN;
                    assert_eq!(bit, phase_bit);
                }
            }
        }
        assert!(saw_exchange);

        let mut comp_a = reps[0].clone();
        let mut comp_b = reps[0].clone();
        for word in comp_b.bits_mut().iter_mut().take(g.num_words()) {
            *word = (!*word) & g.last_word_mask();
        }
        for p in &mut comp_b.state_mut().0 {
            *p ^= U16_HALF_TURN;
        }
        let comp_b_cut = g.calculate_cut_bits(comp_b.bits());
        let comp_b_bits = comp_b.bits().to_vec();
        comp_b.set_bits_and_cut(comp_b_bits, comp_b_cut);
        let sum_before = comp_a.cut + comp_b.cut;
        let ps_comp = pair_exchange(&g, &mut ws, &mut comp_a, &mut comp_b);
        assert!(!ps_comp.global_flipped);
        assert_eq!(ps_comp.disagreement_nodes, n);
        assert_eq!(comp_a.cut, g.calculate_cut_bits(&comp_a.bits));
        assert_eq!(comp_b.cut, g.calculate_cut_bits(&comp_b.bits));
        assert_eq!(comp_a.cut + comp_b.cut, sum_before);
        let _ = saw_large_disagreement;

        let mut reps_seq = reps.clone();
        let mut reps_par = reps;
        let mut eng_seq = RgcxEngine::new(&g, 16, false);
        let mut eng_par = RgcxEngine::new(&g, 16, true);
        let (st_seq, dirty_seq) =
            eng_seq.run_pass(&g, &mut reps_seq, false, PairSchedule::Butterfly2);
        let (st_par, dirty_par) =
            eng_par.run_pass(&g, &mut reps_par, true, PairSchedule::Butterfly2);
        assert_eq!(st_seq, st_par);
        assert_eq!(dirty_seq, dirty_par);
        for i in 0..16 {
            assert_eq!(reps_seq[i].cut, g.calculate_cut_bits(&reps_seq[i].bits));
            assert_eq!(reps_seq[i].cut, reps_par[i].cut);
            assert_eq!(reps_seq[i].bits, reps_par[i].bits);
            assert_eq!(reps_seq[i].cont, reps_par[i].cont);
        }
    }

    #[test]
    fn s3_replica_f32_matches_s3_replica_f64_across_rgcx_passes() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 10, 313).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        let mut rng = ChaCha8Rng::seed_from_u64(4242);

        let mut reps_f32: Vec<RgcxReplica<S3ReplicaF32>> = Vec::with_capacity(16);
        let mut reps_f64: Vec<RgcxReplica<S3ReplicaF64>> = Vec::with_capacity(16);
        for _ in 0..16 {
            let mut v32 = Vec::with_capacity(n);
            let mut v64 = Vec::with_capacity(n);
            let mut bits = vec![0u64; g.num_words()];
            for i in 0..n {
                let x0 = (rng.random::<f32>() - 0.5) * 2.0;
                let x1 = (rng.random::<f32>() - 0.5) * 2.0;
                let x2 = (rng.random::<f32>() - 0.5) * 2.0;
                let x3 = (rng.random::<f32>() - 0.5) * 2.0;
                let inv = 1.0_f32 / (x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3).max(1e-6).sqrt();
                let q = [x0 * inv, x1 * inv, x2 * inv, x3 * inv];
                if q[0] >= 0.0 {
                    bits[i >> 6] |= 1u64 << (i & 63);
                }
                v32.push(q);
                v64.push([
                    f64::from(q[0]),
                    f64::from(q[1]),
                    f64::from(q[2]),
                    f64::from(q[3]),
                ]);
            }
            let cut = g.calculate_cut_bits(&bits);
            reps_f32.push(RgcxReplica::new_for_graph(&g, bits.clone(), cut, S3ReplicaF32(v32)));
            reps_f64.push(RgcxReplica::new_for_graph(&g, bits, cut, S3ReplicaF64(v64)));
        }

        let mut reps_f32_par = reps_f32.clone();
        let mut eng32_seq = RgcxEngine::new(&g, 16, false);
        let mut eng32_par = RgcxEngine::new(&g, 16, true);
        let mut eng64_seq = RgcxEngine::new(&g, 16, false);

        let (st32_seq, d32_seq) =
            eng32_seq.run_pass(&g, &mut reps_f32, false, PairSchedule::Butterfly2);
        let (st32_par, d32_par) =
            eng32_par.run_pass(&g, &mut reps_f32_par, true, PairSchedule::Butterfly2);
        let (st64_seq, d64_seq) =
            eng64_seq.run_pass(&g, &mut reps_f64, false, PairSchedule::Butterfly2);

        assert_eq!(st32_seq, st32_par);
        assert_eq!(st32_seq, st64_seq);
        assert_eq!(d32_seq, d32_par);
        assert_eq!(d32_seq, d64_seq);
        for i in 0..16 {
            assert_eq!(reps_f32[i].cut, g.calculate_cut_bits(&reps_f32[i].bits));
            assert_eq!(reps_f32[i].cut, reps_f64[i].cut);
            assert_eq!(reps_f32[i].bits, reps_f64[i].bits);
            assert_eq!(reps_f32[i].bits, reps_f32_par[i].bits);
            assert_eq!(reps_f32[i].cont, reps_f32_par[i].cont);
            for u in 0..n {
                let bit = ((reps_f32[i].bits[u >> 6] >> (u & 63)) & 1) != 0;
                assert_eq!(bit, reps_f32[i].cont.0[u][0] >= 0.0);
                for c in 0..4 {
                    assert_eq!(f64::from(reps_f32[i].cont.0[u][c]), reps_f64[i].cont.0[u][c]);
                }
            }
        }
    }

    #[test]
    fn estimate_rgcx_workspace_bytes_matches_packed_bitset_size() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 16, 17).unwrap();
        let g_no_fields = Graph::from_edges(n, edges.clone()).unwrap();
        let fields = vec![1i32; n];
        let g_fields = Graph::from_edges_and_fields(n, edges, fields).unwrap();

        let ws_nf = RgcxWorkspace::new(&g_no_fields);
        assert_eq!(ws_nf.heap_bytes(), estimate_rgcx_workspace_bytes(n, false));

        let ws_f = RgcxWorkspace::new(&g_fields);
        assert_eq!(ws_f.heap_bytes(), estimate_rgcx_workspace_bytes(n, true));

        let n_big = 100_000_000usize;
        let expected_nf = n_big.div_ceil(64) * 8 * 2 + (n_big / 2) * 4;
        assert_eq!(estimate_rgcx_workspace_bytes(n_big, false), expected_nf);
        assert_eq!(expected_nf, 225_000_000);
    }

    #[test]
    fn rgcx_engine_resizes_existing_workspaces_across_graph_dimensions() {
        let g0 = Graph::from_edges(0, Vec::new()).unwrap();
        let (n_small, e_small) = generate_torus_edges(TorusDim::D2, 6, 1).unwrap();
        let g_small = Graph::from_edges(n_small, e_small).unwrap();
        let (n_big, e_big) = generate_torus_edges(TorusDim::D2, 14, 2).unwrap();
        let g_big = Graph::from_edges(n_big, e_big.clone()).unwrap();
        let g_big_fields = Graph::from_edges_and_fields(n_big, e_big, vec![2i32; n_big]).unwrap();

        let mut eng = RgcxEngine::<S1Replica>::new(&g_small, 8, true);
        assert_eq!(eng.num_nodes(), n_small);
        let init_ws_count = eng.num_workspaces();
        assert!(init_ws_count >= 1);

        let mut reps_big = random_s1_replicas(&g_big, 8, 101);
        let (st_big, eff_big) = eng.run_pass(&g_big, &mut reps_big, true, PairSchedule::Butterfly2);
        assert_eq!(eng.num_nodes(), n_big);
        assert_eq!(eng.workspace_bytes(), eng.num_workspaces() * estimate_rgcx_workspace_bytes(n_big, false));
        assert_eq!(eff_big.len(), 8);
        assert!(st_big.total_pairs > 0);
        for rep in &reps_big {
            assert_eq!(rep.cut(), g_big.calculate_cut_bits(rep.bits()));
        }

        let mut reps_f = random_s1_replicas(&g_big_fields, 4, 202);
        let (st_f, eff_f) = eng.run_pass(&g_big_fields, &mut reps_f, false, PairSchedule::All);
        assert_eq!(eng.num_nodes(), n_big);
        assert_eq!(eng.num_workspaces(), 1);
        assert_eq!(eng.workspace_bytes(), estimate_rgcx_workspace_bytes(n_big, true));
        assert_eq!(eff_f.len(), 4);
        assert!(st_f.total_pairs > 0);
        for rep in &reps_f {
            assert_eq!(rep.cut(), g_big_fields.calculate_cut_bits(rep.bits()));
        }

        let mut reps_small = random_s1_replicas(&g_small, 4, 303);
        let (_, _) = eng.run_pass(&g_small, &mut reps_small, false, PairSchedule::Butterfly2);
        assert_eq!(eng.num_nodes(), n_small);
        assert_eq!(eng.workspace_bytes(), estimate_rgcx_workspace_bytes(n_small, false));

        let mut reps_zero = vec![
            RgcxReplica::new_for_graph(&g0, Vec::new(), 0, S1Replica(Vec::new())),
            RgcxReplica::new_for_graph(&g0, Vec::new(), 0, S1Replica(Vec::new())),
        ];
        let (st_zero, eff_zero) = eng.run_pass(&g0, &mut reps_zero, false, PairSchedule::Butterfly2);
        assert_eq!(eng.num_nodes(), 0);
        assert_eq!(eff_zero, vec![ReplicaEffect::Unchanged, ReplicaEffect::Unchanged]);
        assert_eq!(st_zero.skipped_identical_pairs, st_zero.total_pairs);
    }

    #[test]
    fn rgcx_packed_bitset_edge_sizes_and_complement_global_flip_effect() {
        for &n in &[0usize, 1, 63, 64, 65, 129] {
            let mut edges = Vec::new();
            for i in 0..n.saturating_sub(1) {
                edges.push((i as u32, (i + 1) as u32, if (i & 1) == 0 { 1 } else { -1 }));
            }
            let g = Graph::from_edges_csr(n, edges).unwrap();
            let mut reps = random_s1_replicas(&g, 6, 400 + n as u64);
            let mut eng = RgcxEngine::new(&g, 6, false);
            let (st, eff) = eng.run_pass(&g, &mut reps, false, PairSchedule::All);
            assert!(st.total_pairs > 0);
            assert_eq!(eff.len(), 6);
            for rep in &reps {
                assert_eq!(rep.cut(), g.calculate_cut_bits(rep.bits()));
                if let Some(&last) = rep.bits().last() {
                    assert_eq!(last & !g.last_word_mask(), 0);
                }
                for u in 0..n {
                    let bit = ((rep.bits()[u >> 6] >> (u & 63)) & 1) != 0;
                    assert_eq!(bit, rep.state().0[u] < U16_HALF_TURN);
                }
            }
        }

        let n = 100usize;
        let mut edges = Vec::new();
        for i in 0..(n - 1) {
            edges.push((i as u32, (i + 1) as u32, 1));
        }
        let g = Graph::from_edges_csr(n, edges).unwrap();
        let rep_a = random_s1_replicas(&g, 1, 77).pop().unwrap();
        let mut comp_bits = rep_a.bits().to_vec();
        for w in &mut comp_bits {
            *w = !*w;
        }
        if let Some(last) = comp_bits.last_mut() {
            *last &= g.last_word_mask();
        }
        let comp_phases: Vec<u16> = rep_a.state().0.iter().map(|&p| p ^ U16_HALF_TURN).collect();
        let comp_cut = g.calculate_cut_bits(&comp_bits);
        let rep_b = RgcxReplica::new_for_graph(&g, comp_bits, comp_cut, S1Replica(comp_phases));

        let mut pair = vec![rep_a.clone(), rep_b];
        let mut eng = RgcxEngine::new(&g, 2, false);
        let (st, eff) = eng.run_pass(&g, &mut pair, false, PairSchedule::Butterfly2);
        assert_eq!(st.exchanged_clusters, 0);
        assert_eq!(eff[0], ReplicaEffect::Unchanged);
        assert_eq!(eff[1], ReplicaEffect::GlobalFlip);
        assert_eq!(pair[0].bits(), pair[1].bits());
        assert_eq!(pair[0].state().0, pair[1].state().0);

        let mut cancel_eff = ReplicaEffect::Unchanged;
        cancel_eff.record_global_flip();
        assert_eq!(cancel_eff, ReplicaEffect::GlobalFlip);
        assert!(cancel_eff.is_modified());
        assert!(!cancel_eff.needs_repack());
        cancel_eff.record_global_flip();
        assert_eq!(cancel_eff, ReplicaEffect::Unchanged);
        assert!(!cancel_eff.is_modified());
        cancel_eff.record_global_flip();
        cancel_eff.record_cluster_exchange();
        assert_eq!(cancel_eff, ReplicaEffect::ClusterExchange);
        assert!(cancel_eff.is_modified());
        assert!(cancel_eff.needs_repack());
        cancel_eff.record_global_flip();
        assert_eq!(cancel_eff, ReplicaEffect::ClusterExchange);
    }

    #[test]
    fn run_pass_with_continuous_false_matches_binary_and_skips_continuous_updates() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 10, 515).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        let base = random_s1_replicas(&g, 16, 616);
        let mut reps_full = base.clone();
        let mut reps_bin = base.clone();

        let mut eng_full = RgcxEngine::new(&g, 16, true);
        let mut eng_bin = RgcxEngine::new(&g, 16, true);

        let (st_full, eff_full) =
            eng_full.run_pass_with_continuous(&g, &mut reps_full, true, PairSchedule::Butterfly2, true);
        let (st_bin, eff_bin) =
            eng_bin.run_pass_with_continuous(&g, &mut reps_bin, true, PairSchedule::Butterfly2, false);

        assert_eq!(st_full, st_bin);
        assert_eq!(eff_full, eff_bin);
        assert!(st_full.exchanged_clusters > 0);
        let mut any_cont_changed = false;
        for i in 0..16 {
            assert_eq!(reps_full[i].bits(), reps_bin[i].bits());
            assert_eq!(reps_full[i].cut(), reps_bin[i].cut());
            assert_eq!(reps_bin[i].state(), base[i].state());
            assert!(!reps_bin[i].cont_flipped());
            if reps_full[i].state() != base[i].state() {
                any_cont_changed = true;
            }
        }
        assert!(any_cont_changed);
    }

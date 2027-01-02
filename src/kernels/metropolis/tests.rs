use super::*;
use super::packed64::*;
use super::scalar::*;
use super::schedule::*;
use crate::exchange::RgcxReplica;
use crate::graph::{Graph, VertexColoring};
    use crate::graph::{generate_torus_edges, TorusDim};

    #[test]
    fn accept_masks_and_transpose64x64_are_exact() {
        for state in 0u64..16 {
            let d0 = if (state & 1) != 0 { u64::MAX } else { 0 };
            let d1 = if (state & 2) != 0 { u64::MAX } else { 0 };
            let d2 = if (state & 4) != 0 { u64::MAX } else { 0 };
            let d3 = if (state & 8) != 0 { u64::MAX } else { 0 };
            let cnt = state.count_ones();
            let (always, neg2, neg4) = msc_deg4_accept_masks(d0, d1, d2, d3);
            assert_eq!(always, if cnt <= 2 { u64::MAX } else { 0 });
            assert_eq!(neg2, if cnt == 3 { u64::MAX } else { 0 });
            assert_eq!(neg4, if cnt == 4 { u64::MAX } else { 0 });
            let strict_imp = msc_deg4_strict_improve_mask(d0, d1, d2, d3);
            assert_eq!(strict_imp, if cnt <= 1 { u64::MAX } else { 0 });
        }

        let mut rng = FastXoshiro256Pp::seed_from_u64(42);
        let mut orig = [0u64; 64];
        for slot in &mut orig {
            *slot = rng.next_u64();
        }
        let mut mat = orig;
        transpose64x64(&mut mat);
        for (r, &orig_row) in orig.iter().enumerate() {
            for (c, &mat_col) in mat.iter().enumerate() {
                assert_eq!((orig_row >> c) & 1, (mat_col >> r) & 1);
            }
        }
        transpose64x64(&mut mat);
        assert_eq!(mat, orig);
    }

    #[test]
    fn bernoulli64_matches_exact_mean_for_rare_and_dense_probs() {
        let mut ra = FastXoshiro256Pp::seed_from_u64(101);
        let mut rb = FastXoshiro256Pp::seed_from_u64(202);
        for p in [0.0005, 0.005, 0.1353352832366127, 0.5] {
            let param = MscBernoulliParam::from_prob(p);
            let samples = 20_000usize;
            let mut ones = 0u64;
            for _ in 0..samples {
                ones += sample_bernoulli64(&mut ra, &mut rb, u64::MAX, &param).count_ones() as u64;
            }
            let total_bits = (samples * 64) as f64;
            let emp = (ones as f64) / total_bits;
            let se = (p * (1.0 - p) / total_bits).sqrt();
            assert!((emp - p).abs() < 5.0 * se + 1e-4);
        }
    }

    #[test]
    fn msc_detailed_balance_matches_exact_boltzmann_on_4x4_torus() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 4, 7).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        let msc_g = MscBipartiteGraph::try_from_graph(&g).unwrap();

        let temp = 2.0_f64;
        let mut z = 0.0_f64;
        let mut num = 0.0_f64;
        for bits_u32 in 0u32..(1u32 << 16) {
            let bits = [bits_u32 as u64];
            let cut = g.calculate_cut_bits(&bits);
            let e = g.ising_energy_from_objective(cut) as f64;
            let w = (-e / temp).exp();
            z += w;
            num += (cut as f64) * w;
        }
        let exact_mean_cut = num / z;

        let mut replicas: Vec<RgcxReplica<()>> = (0..64)
            .map(|i| {
                let mut rng = FastXoshiro256Pp::seed_from_u64(1000 + i as u64);
                let w = rng.next_u64() & g.last_word_mask();
                let cut = g.calculate_cut_bits(&[w]);
                RgcxReplica::new_for_graph(&g, vec![w], cut, ())
            })
            .collect();
        let mut batch = MscBatchState::new(&msc_g, 555);
        batch.pack_from_replicas(&msc_g, g.num_words(), &replicas);
        let params = MscAcceptParams::new(temp);
        batch.run_sweeps(&msc_g, &params, 200, false);

        let mut sum_cut = 0.0_f64;
        let mut count = 0usize;
        for _ in 0..400 {
            batch.run_sweeps(&msc_g, &params, 5, false);
            let cuts = batch.evaluate_cuts(&msc_g, false);
            for &c in &cuts {
                sum_cut += c as f64;
                count += 1;
            }
        }
        let emp_mean = sum_cut / (count as f64);
        assert!((emp_mean - exact_mean_cut).abs() < 0.15);

        batch.unpack_to_replicas(&msc_g, g.num_words(), &mut replicas);
        let cuts_after = batch.evaluate_cuts(&msc_g, false);
        for (i, rep) in replicas.iter().enumerate() {
            assert_eq!(cuts_after[i], g.calculate_cut_bits(rep.bits()));
        }
    }

    #[test]
    fn msc_rejects_non_bipartite_graph() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 5, 11).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        assert!(MscBipartiteGraph::try_from_graph(&g).is_err());
    }

    #[test]
    fn general_metropolis_detailed_balance_matches_exact_boltzmann_with_fields() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 4, 19).unwrap();
        let fields: Vec<i32> = (0..n)
            .map(|i| match i % 4 {
                0 => 1,
                1 => -1,
                2 => 2,
                _ => 0,
            })
            .collect();
        let g = Graph::from_edges_and_fields(n, edges, fields).unwrap();
        assert!(MscBipartiteGraph::try_from_graph(&g).is_err());
        let vc = VertexColoring::compute(&g);
        let mg = GeneralMetropolisGraph::from_graph(&g, &vc);

        let temp = 1.5_f64;
        let mut z = 0.0_f64;
        let mut num = 0.0_f64;
        for bits_u32 in 0u32..(1u32 << 16) {
            let bits = [bits_u32 as u64];
            let obj = g.calculate_cut_bits(&bits) as f64;
            let w = (obj / temp).exp();
            z += w;
            num += obj * w;
        }
        let exact_mean = num / z;

        let mut sum_obj = 0.0_f64;
        let mut count = 0usize;
        for r in 0..32usize {
            let mut rng = FastXoshiro256Pp::seed_from_u64(5000 + r as u64);
            let mut bits = [rng.next_u64() & g.last_word_mask()];
            mg.run_sweeps_single(&mut bits, &mut rng, temp, 200);
            for _ in 0..400 {
                mg.run_sweeps_single(&mut bits, &mut rng, temp, 5);
                sum_obj += g.calculate_cut_bits(&bits) as f64;
                count += 1;
            }
        }
        let emp_mean = sum_obj / (count as f64);
        assert!((emp_mean - exact_mean).abs() < 0.20);
    }

    #[test]
    fn ising_temperature_continuity_between_zero_and_tiny_field_and_incremental_cut() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 4, 29).unwrap();
        let g0 = Graph::from_edges(n, edges.clone()).unwrap();
        let vc0 = VertexColoring::compute(&g0);
        let mg0 = GeneralMetropolisGraph::from_graph(&g0, &vc0);
        let msc0 = MscBipartiteGraph::try_from_graph(&g0).unwrap();

        let scale = 1000i32;
        let scaled_edges: Vec<(u32, u32, i32)> = edges
            .iter()
            .map(|&(u, v, w)| (u, v, w * scale))
            .collect();
        let mut tiny_fields = vec![0i32; n];
        tiny_fields[0] = 1;
        let g_tiny = Graph::from_edges_and_fields(n, scaled_edges, tiny_fields).unwrap();
        assert!(g_tiny.has_fields());
        let vc_tiny = VertexColoring::compute(&g_tiny);
        let mg_tiny = GeneralMetropolisGraph::from_graph(&g_tiny, &vc_tiny);

        let temp_phys = 2.0_f64;
        let temp_scaled = temp_phys * (scale as f64);

        let mut z = 0.0_f64;
        let mut e_num = 0.0_f64;
        for bits_u32 in 0u32..(1u32 << 16) {
            let bits = [bits_u32 as u64];
            let e = g0.ising_energy_from_objective(g0.calculate_cut_bits(&bits)) as f64;
            let w = (-e / temp_phys).exp();
            z += w;
            e_num += e * w;
        }
        let exact_mean_e = e_num / z;

        let mut sum_e0 = 0.0_f64;
        let mut sum_e_tiny = 0.0_f64;
        let mut count = 0usize;
        for r in 0..32usize {
            let mut rng0 = FastXoshiro256Pp::seed_from_u64(8000 + r as u64);
            let mut bits0 = [rng0.next_u64() & g0.last_word_mask()];
            let mut cut0 = g0.calculate_cut_bits(&bits0);
            cut0 += mg0.run_sweeps_single(&mut bits0, &mut rng0, temp_phys, 200);
            assert_eq!(cut0, g0.calculate_cut_bits(&bits0));

            let mut rng1 = FastXoshiro256Pp::seed_from_u64(8000 + r as u64);
            let mut bits1 = [rng1.next_u64() & g_tiny.last_word_mask()];
            let mut cut1 = g_tiny.calculate_cut_bits(&bits1);
            cut1 += mg_tiny.run_sweeps_single(&mut bits1, &mut rng1, temp_scaled, 200);
            assert_eq!(cut1, g_tiny.calculate_cut_bits(&bits1));

            for _ in 0..300 {
                cut0 += mg0.run_sweeps_single(&mut bits0, &mut rng0, temp_phys, 5);
                cut1 += mg_tiny.run_sweeps_single(&mut bits1, &mut rng1, temp_scaled, 5);
                sum_e0 += g0.ising_energy_from_objective(cut0) as f64;
                sum_e_tiny += (g_tiny.ising_energy_from_objective(cut1) as f64) / (scale as f64);
                count += 1;
            }
            assert_eq!(cut0, g0.calculate_cut_bits(&bits0));
            assert_eq!(cut1, g_tiny.calculate_cut_bits(&bits1));
        }

        let mean_e0 = sum_e0 / (count as f64);
        let mean_e_tiny = sum_e_tiny / (count as f64);
        assert!((mean_e0 - exact_mean_e).abs() < 0.25);
        assert!((mean_e_tiny - exact_mean_e).abs() < 0.25);
        assert!((mean_e0 - mean_e_tiny).abs() < 0.30);

        let replicas: Vec<RgcxReplica<()>> = (0..64)
            .map(|i| {
                let mut rng = FastXoshiro256Pp::seed_from_u64(9000 + i as u64);
                let w = rng.next_u64() & g0.last_word_mask();
                let cut = g0.calculate_cut_bits(&[w]);
                RgcxReplica::new_for_graph(&g0, vec![w], cut, ())
            })
            .collect();
        let mut batch = MscBatchState::new(&msc0, 777);
        batch.pack_from_replicas(&msc0, g0.num_words(), &replicas);
        let params = MscAcceptParams::new(temp_phys);
        batch.run_sweeps(&msc0, &params, 200, false);
        let mut sum_e_msc = 0.0_f64;
        let mut cnt_msc = 0usize;
        for _ in 0..300 {
            batch.run_sweeps(&msc0, &params, 5, false);
            for c in batch.evaluate_cuts(&msc0, false) {
                sum_e_msc += g0.ising_energy_from_objective(c) as f64;
                cnt_msc += 1;
            }
        }
        let mean_e_msc = sum_e_msc / (cnt_msc as f64);
        assert!((mean_e_msc - exact_mean_e).abs() < 0.25);
        assert!((mean_e_msc - mean_e_tiny).abs() < 0.30);
    }

    #[test]
    fn quench_reaches_strict_local_minimum_for_msc_and_general() {
        let assert_local_min = |g: &Graph, bits: &[u64]| {
            let base_e = g.ising_energy_from_objective(g.calculate_cut_bits(bits));
            let mut trial = bits.to_vec();
            for u in 0..g.num_nodes() {
                trial[u >> 6] ^= 1u64 << (u & 63);
                let flipped_e = g.ising_energy_from_objective(g.calculate_cut_bits(&trial));
                assert!(
                    flipped_e >= base_e,
                    "vertex {} flip lowered Ising energy from {} to {}",
                    u,
                    base_e,
                    flipped_e
                );
                trial[u >> 6] ^= 1u64 << (u & 63);
            }
        };

        let (n, edges) = generate_torus_edges(TorusDim::D2, 6, 41).unwrap();
        let g0 = Graph::from_edges(n, edges.clone()).unwrap();
        let msc0 = MscBipartiteGraph::try_from_graph(&g0).unwrap();
        let mut replicas: Vec<RgcxReplica<()>> = (0..64)
            .map(|i| {
                let mut rng = FastXoshiro256Pp::seed_from_u64(3000 + i as u64);
                let w = rng.next_u64() & g0.last_word_mask();
                let cut = g0.calculate_cut_bits(&[w]);
                RgcxReplica::new_for_graph(&g0, vec![w], cut, ())
            })
            .collect();
        let mut batch = MscBatchState::new(&msc0, 123);
        batch.pack_from_replicas(&msc0, g0.num_words(), &replicas);
        batch.quench(&msc0, false);
        batch.unpack_to_replicas(&msc0, g0.num_words(), &mut replicas);
        let cuts = batch.evaluate_cuts(&msc0, false);
        for (idx, rep) in replicas.iter().enumerate() {
            assert_eq!(cuts[idx], g0.calculate_cut_bits(rep.bits()));
            assert_local_min(&g0, rep.bits());
        }

        let mut single_bits = [0x0123_4567_89AB_CDEFu64 & g0.last_word_mask()];
        let c_init = g0.calculate_cut_bits(&single_bits);
        let dc = msc0.quench_single_bits(&g0, &mut single_bits);
        assert_eq!(c_init + dc, g0.calculate_cut_bits(&single_bits));
        assert_local_min(&g0, &single_bits);

        let fields: Vec<i32> = (0..n).map(|i| ((i as i32 % 5) - 2) * 3).collect();
        let gf = Graph::from_edges_and_fields(n, edges, fields).unwrap();
        let vcf = VertexColoring::compute(&gf);
        let mgf = GeneralMetropolisGraph::from_graph(&gf, &vcf);
        let mut rng = FastXoshiro256Pp::seed_from_u64(777);
        let mut bits = [rng.next_u64() & gf.last_word_mask()];
        let c0 = gf.calculate_cut_bits(&bits);
        let dc1 = mgf.run_sweeps_schedule_single(&mut bits, &mut rng, 10.0, 0.5, 0, 50, 50);
        assert_eq!(c0 + dc1, gf.calculate_cut_bits(&bits));
        let dc2 = mgf.quench_single(&mut bits);
        assert_eq!(c0 + dc1 + dc2, gf.calculate_cut_bits(&bits));
        assert_local_min(&gf, &bits);
    }

    #[test]
    fn msc_node_layouts_are_compact_and_u32_matches_u16() {
        assert_eq!(std::mem::size_of::<MscNode4U16>(), 12);
        assert_eq!(std::mem::size_of::<MscNode4U32>(), 20);
        assert_eq!(std::mem::align_of::<MscNode4U16>(), 2);
        assert_eq!(std::mem::align_of::<MscNode4U32>(), 4);

        let (n, edges) = generate_torus_edges(TorusDim::D2, 8, 73).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        let msc_g = MscBipartiteGraph::try_from_graph(&g).unwrap();
        let MscStorage::Deg4U16 { even_nbrs, .. } = &msc_g.storage else {
            panic!("expected Deg4U16 for 8x8 torus");
        };
        let even_u32: Vec<MscNode4U32> = even_nbrs
            .iter()
            .map(|nd| MscNode4U32 {
                nbr: [
                    u32::from(nd.nbr[0]),
                    u32::from(nd.nbr[1]),
                    u32::from(nd.nbr[2]),
                    u32::from(nd.nbr[3]),
                ],
                sign: nd.sign,
            })
            .collect();

        let mut init_rng = FastXoshiro256Pp::seed_from_u64(999);
        let mut even_a: Vec<u64> = (0..even_nbrs.len()).map(|_| init_rng.next_u64()).collect();
        let mut even_b = even_a.clone();
        let odd: Vec<u64> = (0..msc_g.odd_len).map(|_| init_rng.next_u64()).collect();

        let params = MscAcceptParams::new(1.7);
        let mut ra_a = FastXoshiro256Pp::seed_from_u64(11);
        let mut rb_a = FastXoshiro256Pp::seed_from_u64(22);
        let mut ra_b = ra_a.clone();
        let mut rb_b = rb_a.clone();

        msc_update_chunk(&mut even_a, even_nbrs, &odd, &params, &mut ra_a, &mut rb_a);
        msc_update_chunk(&mut even_b, &even_u32, &odd, &params, &mut ra_b, &mut rb_b);
        assert_eq!(even_a, even_b);

        let ch_a = msc_quench_chunk(&mut even_a, even_nbrs, &odd);
        let ch_b = msc_quench_chunk(&mut even_b, &even_u32, &odd);
        assert_eq!(ch_a, ch_b);
        assert_eq!(even_a, even_b);
    }

    fn assert_msc_graphs_identical(a: &MscBipartiteGraph, b: &MscBipartiteGraph) {
        assert_eq!(a.graph_id, b.graph_id);
        assert_eq!(a.num_nodes, b.num_nodes);
        assert_eq!(a.even_len, b.even_len);
        assert_eq!(a.odd_len, b.odd_len);
        assert_eq!(a.orig_to_sub, b.orig_to_sub);
        assert_eq!(a.pack_chunks, b.pack_chunks);
        match (&a.storage, &b.storage) {
            (
                MscStorage::Deg4U16 {
                    even_nbrs: ea,
                    odd_nbrs: oa,
                },
                MscStorage::Deg4U16 {
                    even_nbrs: eb,
                    odd_nbrs: ob,
                },
            ) => {
                assert_eq!(ea.len(), eb.len());
                assert_eq!(oa.len(), ob.len());
                for (x, y) in ea.iter().zip(eb.iter()) {
                    assert_eq!(x.nbr, y.nbr);
                    assert_eq!(x.sign, y.sign);
                }
                for (x, y) in oa.iter().zip(ob.iter()) {
                    assert_eq!(x.nbr, y.nbr);
                    assert_eq!(x.sign, y.sign);
                }
            }
            (
                MscStorage::Deg4U32 {
                    even_nbrs: ea,
                    odd_nbrs: oa,
                },
                MscStorage::Deg4U32 {
                    even_nbrs: eb,
                    odd_nbrs: ob,
                },
            ) => {
                assert_eq!(ea.len(), eb.len());
                assert_eq!(oa.len(), ob.len());
                for (x, y) in ea.iter().zip(eb.iter()) {
                    assert_eq!(x.nbr, y.nbr);
                    assert_eq!(x.sign, y.sign);
                }
                for (x, y) in oa.iter().zip(ob.iter()) {
                    assert_eq!(x.nbr, y.nbr);
                    assert_eq!(x.sign, y.sign);
                }
            }
            _ => panic!("MscStorage variant mismatch"),
        }
    }

    #[test]
    fn try_from_graph_with_coloring_matches_bfs_connected_and_disconnected() {
        let (n1, edges1) = generate_torus_edges(TorusDim::D2, 8, 17).unwrap();
        let g_deg4 = Graph::from_edges(n1, edges1.clone()).unwrap();
        let g_csr = Graph::from_edges_csr(n1, edges1.clone()).unwrap();
        let vc_deg4 = VertexColoring::compute(&g_deg4);
        let vc_csr = VertexColoring::compute(&g_csr);
        assert_msc_graphs_identical(
            &MscBipartiteGraph::try_from_graph(&g_deg4).unwrap(),
            &MscBipartiteGraph::try_from_graph_with_coloring(&g_deg4, &vc_deg4).unwrap(),
        );
        assert_msc_graphs_identical(
            &MscBipartiteGraph::try_from_graph(&g_csr).unwrap(),
            &MscBipartiteGraph::try_from_graph_with_coloring(&g_csr, &vc_csr).unwrap(),
        );

        let (n2, edges2) = generate_torus_edges(TorusDim::D2, 6, 31).unwrap();
        let mut disc_edges = edges1;
        for (u, v, w) in edges2 {
            disc_edges.push((u + n1 as u32, v + n1 as u32, w));
        }
        let g_disc_deg4 = Graph::from_edges(n1 + n2, disc_edges.clone()).unwrap();
        let g_disc_csr = Graph::from_edges_csr(n1 + n2, disc_edges).unwrap();
        let vc_disc_deg4 = VertexColoring::compute(&g_disc_deg4);
        let vc_disc_csr = VertexColoring::compute(&g_disc_csr);
        assert_msc_graphs_identical(
            &MscBipartiteGraph::try_from_graph(&g_disc_deg4).unwrap(),
            &MscBipartiteGraph::try_from_graph_with_coloring(&g_disc_deg4, &vc_disc_deg4).unwrap(),
        );
        assert_msc_graphs_identical(
            &MscBipartiteGraph::try_from_graph(&g_disc_csr).unwrap(),
            &MscBipartiteGraph::try_from_graph_with_coloring(&g_disc_csr, &vc_disc_csr).unwrap(),
        );

        assert!(MscBipartiteGraph::try_from_graph_with_coloring(&g_deg4, &vc_csr).is_err());

        let (n_odd, edges_odd) = generate_torus_edges(TorusDim::D2, 5, 13).unwrap();
        let g_odd = Graph::from_edges(n_odd, edges_odd).unwrap();
        let vc_odd = VertexColoring::compute(&g_odd);
        assert!(!vc_odd.is_bipartite());
        assert!(MscBipartiteGraph::try_from_graph_with_coloring(&g_odd, &vc_odd).is_err());
    }

    #[test]
    fn pack_random_single_lane_and_unpack_lane_match_full_batch_par_and_seq() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 96, 53).unwrap();
        assert_eq!(n, 9216);
        let g = Graph::from_edges(n, edges).unwrap();
        let vc = VertexColoring::compute(&g);
        let msc_g = MscBipartiteGraph::try_from_graph_with_coloring(&g, &vc).unwrap();
        assert!(!msc_g.pack_chunks.is_empty());

        let num_words = g.num_words();
        let last_mask = g.last_word_mask();
        let seed = 0x1234_5678_9ABC_DEF0_u64;
        let r = 64usize;

        let mut replicas: Vec<RgcxReplica<()>> = (0..r)
            .map(|idx| {
                let mut rng = FastXoshiro256Pp::seed_from_u64(seed.wrapping_add(idx as u64));
                let mut bits = vec![0u64; num_words];
                for w in &mut bits {
                    *w = rng.next_u64();
                }
                if let Some(last) = bits.last_mut() {
                    *last &= last_mask;
                }
                RgcxReplica::new(bits, i64::MIN, ())
            })
            .collect();

        let mut rng_ov = FastXoshiro256Pp::seed_from_u64(0xCAFE_BABE);
        let ov0: Vec<u64> = (0..num_words).map(|_| rng_ov.next_u64()).collect();
        let ov7: Vec<u64> = (0..num_words).map(|_| rng_ov.next_u64()).collect();
        let mut ov0_m = ov0.clone();
        let mut ov7_m = ov7.clone();
        *ov0_m.last_mut().unwrap() &= last_mask;
        *ov7_m.last_mut().unwrap() &= last_mask;
        replicas[0].set_bits_and_cut(ov0_m.clone(), i64::MIN);
        replicas[7].set_bits_and_cut(ov7_m.clone(), i64::MIN);

        for &par in &[false, true] {
            let mut st_full = MscBatchState::new(&msc_g, 77);
            st_full.pack_from_replicas_par(&msc_g, num_words, &replicas, par);

            let mut st_dir = MscBatchState::new(&msc_g, 77);
            let rng_mask = !((1u64 << 0) | (1u64 << 7));
            st_dir.pack_random_lanes(&msc_g, seed, 0, r, rng_mask, last_mask);
            st_dir.pack_single_lane_par(&msc_g, 0, &ov0_m, par);
            st_dir.pack_single_lane_par(&msc_g, 7, &ov7_m, par);

            assert_eq!(st_full.even_spins, st_dir.even_spins);
            assert_eq!(st_full.odd_spins, st_dir.odd_spins);

            let mut st_pre = MscBatchState::new(&msc_g, 77);
            st_pre.pack_single_lane_par(&msc_g, 0, &ov0_m, par);
            st_pre.pack_single_lane_par(&msc_g, 7, &ov7_m, par);
            st_pre.pack_random_lanes(&msc_g, seed, 0, r, rng_mask, last_mask);
            assert_eq!(st_full.even_spins, st_pre.even_spins);
            assert_eq!(st_full.odd_spins, st_pre.odd_spins);

            let cuts_seq = st_dir.evaluate_cuts(&msc_g, false);
            let cuts_par = st_dir.evaluate_cuts(&msc_g, true);
            assert_eq!(cuts_seq, cuts_par);

            for lane in [0usize, 1, 7, 31, 63] {
                let mut unpacked = vec![0u64; num_words];
                st_dir.unpack_lane_into(&msc_g, lane, &mut unpacked, par);
                assert_eq!(&unpacked[..], replicas[lane].bits());
                assert_eq!(g.calculate_cut_bits(&unpacked), cuts_par[lane]);
            }
        }
    }

    #[test]
    fn msc_and_general_metropolis_support_contiguous_ranges_without_materializing_colors() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 16, 616).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        let vc = VertexColoring::compute(&g);
        let (g_rcm, _) = g.clone().into_reordered_color_contiguous_rcm_guarded(&vc);
        let vc_idx = VertexColoring::compute(&g_rcm);
        let vc_rng = vc.to_rcm_contiguous_ranges(g_rcm.graph_id());
        assert!(vc_rng.is_stored_contiguous());
        assert!(vc_rng.heap_bytes() <= 64);

        let msc_idx = MscBipartiteGraph::try_from_graph_with_coloring(&g_rcm, &vc_idx).unwrap();
        let msc_rng = MscBipartiteGraph::try_from_graph_with_coloring(&g_rcm, &vc_rng).unwrap();
        assert_msc_graphs_identical(&msc_idx, &msc_rng);
        assert!(vc_rng.heap_bytes() <= 64);

        let mg_ref = GeneralMetropolisGraph::from_graph_ref(&g_rcm, &vc_rng);
        let mg_owned = GeneralMetropolisGraph::from_graph(&g_rcm, &vc_idx);
        let mut bits_a = vec![0xAAAA_5555_AAAA_5555u64; g_rcm.num_words()];
        *bits_a.last_mut().unwrap() &= g_rcm.last_word_mask();
        let mut bits_b = bits_a.clone();
        let mut h_a = Vec::new();
        let mut h_b = Vec::new();
        mg_owned.init_local_fields(&bits_a, &mut h_a);
        mg_ref.init_local_fields_with_graph(&g_rcm, &bits_b, &mut h_b);
        let mut rng_a = FastXoshiro256Pp::seed_from_u64(42);
        let mut rng_b = FastXoshiro256Pp::seed_from_u64(42);
        let da = mg_owned.run_sweeps_with_fields(&mut bits_a, &mut h_a, &mut rng_a, 1.2, 8);
        let db = mg_ref.run_sweeps_with_fields_and_graph(
            &g_rcm,
            &vc_rng,
            &mut bits_b,
            &mut h_b,
            &mut rng_b,
            1.2,
            8,
        );
        assert_eq!(da, db);
        assert_eq!(bits_a, bits_b);
        assert_eq!(h_a, h_b);
        let da2 =
            mg_owned.run_sweeps_schedule_with_fields(&mut bits_a, &mut h_a, &mut rng_a, 2.0, 0.5, 0, 10, 4);
        let db2 = mg_ref.run_sweeps_schedule_with_fields_and_graph(
            &g_rcm,
            &vc_rng,
            &mut bits_b,
            &mut h_b,
            &mut rng_b,
            2.0,
            0.5,
            0,
            10,
            4,
        );
        assert_eq!(da2, db2);
        assert_eq!(bits_a, bits_b);
        assert_eq!(h_a, h_b);
        let qa = mg_owned.quench_with_fields(&mut bits_a, &mut h_a);
        let qb = mg_ref.quench_with_fields_and_graph(&g_rcm, &vc_rng, &mut bits_b, &mut h_b);
        assert_eq!(qa, qb);
        assert_eq!(bits_a, bits_b);
        assert_eq!(h_a, h_b);
        assert!(vc_rng.heap_bytes() <= 64);

        let (n_odd, e_odd) = generate_torus_edges(TorusDim::D2, 15, 717).unwrap();
        let g_odd = Graph::from_edges(n_odd, e_odd).unwrap();
        let vc_odd = VertexColoring::compute(&g_odd);
        let (g_odd_rcm, _) = g_odd.into_reordered_color_contiguous_rcm_guarded(&vc_odd);
        let vc_odd_rng = vc_odd.to_rcm_contiguous_ranges(g_odd_rcm.graph_id());
        let mg_odd_ref = GeneralMetropolisGraph::from_graph_ref(&g_odd_rcm, &vc_odd_rng);
        let mg_odd_owned = GeneralMetropolisGraph::from_graph(&g_odd_rcm, &vc_odd_rng);
        let mut bo_a = vec![0x1234_5678_9ABC_DEF0u64; g_odd_rcm.num_words()];
        *bo_a.last_mut().unwrap() &= g_odd_rcm.last_word_mask();
        let mut bo_b = bo_a.clone();
        let mut ho_a = Vec::new();
        let mut ho_b = Vec::new();
        mg_odd_owned.init_local_fields(&bo_a, &mut ho_a);
        mg_odd_ref.init_local_fields_with_graph(&g_odd_rcm, &bo_b, &mut ho_b);
        let mut ro_a = FastXoshiro256Pp::seed_from_u64(99);
        let mut ro_b = FastXoshiro256Pp::seed_from_u64(99);
        let d_oa = mg_odd_owned.run_sweeps_with_fields(&mut bo_a, &mut ho_a, &mut ro_a, 1.5, 6);
        let d_ob = mg_odd_ref.run_sweeps_with_fields_and_graph(
            &g_odd_rcm,
            &vc_odd_rng,
            &mut bo_b,
            &mut ho_b,
            &mut ro_b,
            1.5,
            6,
        );
        assert_eq!(d_oa, d_ob);
        assert_eq!(bo_a, bo_b);
        assert_eq!(ho_a, ho_b);
        assert!(vc_odd_rng.heap_bytes() <= 64);
    }

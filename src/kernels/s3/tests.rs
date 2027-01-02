use super::*;
use super::align::*;
use super::batch_ro::align_and_binarize_s3_f32_batch_ro;
use crate::exchange::{PairSchedule, RgcxEngine, RgcxPassStats, RgcxReplica, S3ReplicaF32, S3ReplicaF64};
use crate::graph::{Adjacency, Graph, VertexColoring};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
    use crate::graph::{generate_torus_edges, TorusDim};

    fn dot_arr(a: &[f64; 4], b: &[f64; 4]) -> f64 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
    }

    #[test]
    fn two_node_edge_repels_positive_and_attracts_negative() {
        let g_pos = Graph::from_edges(2, vec![(0, 1, 1)]).unwrap();
        let g_neg = Graph::from_edges(2, vec![(0, 1, -1)]).unwrap();
        let vc_pos = VertexColoring::compute(&g_pos);
        let vc_neg = VertexColoring::compute(&g_neg);
        let s3_pos = S3ColorGraph::from_graph(&g_pos, &vc_pos);
        let s3_neg = S3ColorGraph::from_graph(&g_neg, &vc_neg);

        let p0 = [1.0, 0.0, 0.0, 0.0];
        let p1 = [0.6, 0.8, 0.0, 0.0];
        let init_dot = dot_arr(&p0, &p1);

        let mut st_pos = S3StateF64::new(2, &[1, 2]);
        let mut st_neg = S3StateF64::new(2, &[1, 2]);
        let init_slice = [p0, p1];
        st_pos.pack_from(&[&init_slice, &init_slice]);
        st_neg.pack_from(&[&init_slice, &init_slice]);

        st_pos.step_sweeps(&s3_pos, 1, 10.0_f64.to_radians());
        st_neg.step_sweeps(&s3_neg, 1, 10.0_f64.to_radians());

        let mut out_pos0 = vec![[0.0; 4]; 2];
        let mut out_pos1 = vec![[0.0; 4]; 2];
        st_pos.unpack_into(&mut [&mut out_pos0, &mut out_pos1]);
        let mut out_neg0 = vec![[0.0; 4]; 2];
        let mut out_neg1 = vec![[0.0; 4]; 2];
        st_neg.unpack_into(&mut [&mut out_neg0, &mut out_neg1]);

        assert!(dot_arr(&out_pos0[0], &out_pos0[1]) < init_dot);
        assert!(dot_arr(&out_neg0[0], &out_neg0[1]) > init_dot);
        assert_eq!(out_pos0, out_pos1);
        assert_eq!(out_neg0, out_neg1);
    }

    #[test]
    fn s3_w2_and_w4_are_deterministic_and_match() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 6, 31).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        let vc = VertexColoring::compute(&g);
        let s3g = S3ColorGraph::from_graph(&g, &vc);

        let mut w2_a = S3StateF64::new(n, &[11, 22]);
        let mut w2_b = S3StateF64::new(n, &[33, 44]);
        let mut w4 = S3StateF64W4::new(n, &[11, 22, 33, 44]);

        let alpha = 14.0_f64.to_radians();
        w2_a.step_sweeps(&s3g, 25, alpha);
        w2_b.step_sweeps(&s3g, 25, alpha);
        w4.step_sweeps(&s3g, 25, alpha);

        let mut b2 = vec![vec![[0.0; 4]; n]; 4];
        let mut b4 = vec![vec![[0.0; 4]; n]; 4];
        {
            let (s0, s1) = b2.split_at_mut(2);
            let (a0, a1) = s0.split_at_mut(1);
            let (a2, a3) = s1.split_at_mut(1);
            w2_a.unpack_into(&mut [&mut a0[0], &mut a1[0]]);
            w2_b.unpack_into(&mut [&mut a2[0], &mut a3[0]]);
        }
        {
            let mut refs: Vec<&mut [[f64; 4]]> = b4.iter_mut().map(|v| v.as_mut_slice()).collect();
            w4.unpack_into(&mut refs);
        }

        for l in 0..4 {
            for i in 0..n {
                for c in 0..4 {
                    assert!((b2[l][i][c] - b4[l][i][c]).abs() < 1e-12);
                }
                let n2 = dot_arr(&b4[l][i], &b4[l][i]);
                assert!((n2 - 1.0).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn emergent_plane_alignment_preserves_inner_products_and_cut() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 6, 44).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        let vc = VertexColoring::compute(&g);
        let s3g = S3ColorGraph::from_graph(&g, &vc);
        let mut st = S3StateF64::new(n, &[7, 8]);
        st.step_sweeps(&s3g, 40, 14.0_f64.to_radians());

        let mut vecs = vec![[0.0; 4]; n];
        st.unpack_into(&mut [&mut vecs]);
        let before_dot = dot_arr(&vecs[0], &vecs[5]);

        let mut rep = RgcxReplica::new(vec![0u64; g.num_words()], 0, S3ReplicaF64(vecs));
        let mut rng = ChaCha8Rng::seed_from_u64(99);
        let mut scratch = S3AlignScratch::default();
        align_and_binarize_s3_emergent_plane(&g, &mut rep, 4, &mut rng, &mut scratch);

        let after_dot = dot_arr(&rep.state().0[0], &rep.state().0[5]);
        assert!((before_dot - after_dot).abs() < 1e-12);
        assert_eq!(rep.cut(), g.calculate_cut_bits(rep.bits()));
    }

    #[test]
    fn s3_linear_field_pulls_toward_pinned_e0_and_balances_exact_tie() {
        let g_pos = Graph::from_edges_and_fields(1, vec![], vec![1]).unwrap();
        let g_neg = Graph::from_edges_and_fields(1, vec![], vec![-1]).unwrap();
        let s3_pos = S3ColorGraph::from_graph(&g_pos, &VertexColoring::compute(&g_pos));
        let s3_neg = S3ColorGraph::from_graph(&g_neg, &VertexColoring::compute(&g_neg));

        let init = [[0.0_f64, 1.0, 0.0, 0.0]];
        let mut st_pos = S3StateF64::new(1, &[1, 2]);
        let mut st_neg = S3StateF64::new(1, &[1, 2]);
        st_pos.pack_from(&[&init, &init]);
        st_neg.pack_from(&[&init, &init]);

        st_pos.step_sweeps(&s3_pos, 10, 5.0_f64.to_radians());
        st_neg.step_sweeps(&s3_neg, 10, 5.0_f64.to_radians());

        let mut out_pos = vec![[0.0; 4]; 1];
        let mut out_neg = vec![[0.0; 4]; 1];
        st_pos.unpack_into(&mut [&mut out_pos]);
        st_neg.unpack_into(&mut [&mut out_neg]);
        assert!(out_pos[0][0] < -0.5);
        assert!(out_neg[0][0] > 0.5);

        let mut rep_pos = RgcxReplica::new(vec![0u64; 1], 0, S3ReplicaF64(out_pos.clone()));
        let mut rng = ChaCha8Rng::seed_from_u64(17);
        let mut scratch = S3AlignScratch::default();
        align_and_binarize_s3_emergent_plane(&g_pos, &mut rep_pos, 4, &mut rng, &mut scratch);
        assert_eq!(rep_pos.state().0, out_pos);
        assert_eq!(rep_pos.cut(), 1);
        assert_eq!(g_pos.ising_energy_from_objective(rep_pos.cut()), -1);
        assert_eq!(rep_pos.bits()[0] & 1, 0);

        let mut rep_neg = RgcxReplica::new(vec![0u64; 1], 0, S3ReplicaF64(out_neg.clone()));
        align_and_binarize_s3_emergent_plane(&g_neg, &mut rep_neg, 4, &mut rng, &mut scratch);
        assert_eq!(rep_neg.state().0, out_neg);
        assert_eq!(rep_neg.cut(), 1);
        assert_eq!(g_neg.ising_energy_from_objective(rep_neg.cut()), -1);
        assert_eq!(rep_neg.bits()[0] & 1, 1);

        let g_tie = Graph::from_edges_and_fields(2, vec![(0, 1, 1)], vec![-1, 0]).unwrap();
        let s3_tie = S3ColorGraph::from_graph(&g_tie, &VertexColoring::compute(&g_tie));
        let p0 = [0.6_f64, 0.8, 0.0, 0.0];
        let e0 = [1.0_f64, 0.0, 0.0, 0.0];
        let mut st_tie = S3StateF64::new(2, &[3, 4]);
        let init_tie = [p0, e0];
        st_tie.pack_from(&[&init_tie, &init_tie]);
        st_tie.step_sweeps(&s3_tie, 1, 10.0_f64.to_radians());
        let mut out_tie = vec![[0.0; 4]; 2];
        st_tie.unpack_into(&mut [&mut out_tie]);
        for (&a, &b) in out_tie[0].iter().zip(p0.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    fn s3_continuous_energy(graph: &Graph, q: &[[f64; 4]]) -> f64 {
        let mut e = 0.0_f64;
        for &(u, v, w) in graph.edges() {
            e += f64::from(w) * dot_arr(&q[u as usize], &q[v as usize]);
        }
        if graph.has_fields() {
            for (i, &h) in graph.fields().iter().enumerate() {
                if h != 0 {
                    e += f64::from(h) * q[i][0];
                }
            }
        }
        e
    }

    #[test]
    fn s3_f32_w8_stays_on_unit_sphere_and_matches_f64_descent_direction() {
        let (n_torus, edges_torus) = generate_torus_edges(TorusDim::D2, 6, 73).unwrap();
        let g_torus = Graph::from_edges(n_torus, edges_torus).unwrap();
        let vc_torus = VertexColoring::compute(&g_torus);
        let s3_torus = S3ColorGraph::from_graph(&g_torus, &vc_torus);

        let g_csr = Graph::from_edges_and_fields(
            8,
            vec![
                (0, 1, 3),
                (1, 2, -2),
                (2, 3, 4),
                (3, 4, -3),
                (4, 5, 2),
                (5, 6, -4),
                (6, 7, 1),
                (7, 0, -2),
                (0, 4, 2),
                (1, 5, -1),
            ],
            vec![2, -1, 0, 3, -2, 1, 0, -3],
        )
        .unwrap();
        let vc_csr = VertexColoring::compute(&g_csr);
        let s3_csr = S3ColorGraph::from_graph(&g_csr, &vc_csr);

        let seeds8 = [101u64, 102, 103, 104, 105, 106, 107, 108];
        let alpha_small = 2.0_f64.to_radians();

        for (graph, s3g) in [(&g_torus, &s3_torus), (&g_csr, &s3_csr)] {
            let n = graph.num_nodes();
            let mut f64_a = S3StateF64W4::new(n, &seeds8[0..4]);
            let mut f64_b = S3StateF64W4::new(n, &seeds8[4..8]);
            let mut init_vecs = vec![vec![[0.0_f64; 4]; n]; 8];
            {
                let (lo, hi) = init_vecs.split_at_mut(4);
                let mut r0: Vec<&mut [[f64; 4]]> = lo.iter_mut().map(|v| v.as_mut_slice()).collect();
                let mut r1: Vec<&mut [[f64; 4]]> = hi.iter_mut().map(|v| v.as_mut_slice()).collect();
                f64_a.unpack_into(&mut r0);
                f64_b.unpack_into(&mut r1);
            }

            f64_a.step_sweeps(s3g, 1, alpha_small);
            f64_b.step_sweeps(s3g, 1, alpha_small);
            let mut out_f64 = vec![vec![[0.0_f64; 4]; n]; 8];
            {
                let (lo, hi) = out_f64.split_at_mut(4);
                let mut r0: Vec<&mut [[f64; 4]]> = lo.iter_mut().map(|v| v.as_mut_slice()).collect();
                let mut r1: Vec<&mut [[f64; 4]]> = hi.iter_mut().map(|v| v.as_mut_slice()).collect();
                f64_a.unpack_into(&mut r0);
                f64_b.unpack_into(&mut r1);
            }

            for mode in [S3RetractionMode::Cayley, S3RetractionMode::Projective] {
                let mut st32 = S3StateF32W8::new(n, &seeds8);
                st32.step_sweeps_with_mode(s3g, 1, alpha_small, mode);
                let mut out_f32 = vec![vec![[0.0_f64; 4]; n]; 8];
                {
                    let mut refs: Vec<&mut [[f64; 4]]> =
                        out_f32.iter_mut().map(|v| v.as_mut_slice()).collect();
                    st32.unpack_into(&mut refs);
                }

                for l in 0..8 {
                    let e_init = s3_continuous_energy(graph, &init_vecs[l]);
                    let e_f64 = s3_continuous_energy(graph, &out_f64[l]);
                    let e_f32 = s3_continuous_energy(graph, &out_f32[l]);
                    assert!(
                        e_f32 < e_init && e_f64 < e_init,
                        "mode {:?} lane {} did not descend: init={} f64={} f32={}",
                        mode,
                        l,
                        e_init,
                        e_f64,
                        e_f32
                    );

                    let mut dot_dir = 0.0_f64;
                    let mut n64_sq = 0.0_f64;
                    let mut n32_sq = 0.0_f64;
                    for i in 0..n {
                        let norm = dot_arr(&out_f32[l][i], &out_f32[l][i]).sqrt();
                        assert!(
                            (norm - 1.0).abs() < 1e-5,
                            "unit sphere violation after 1 sweep: |norm-1|={}",
                            (norm - 1.0).abs()
                        );
                        for c in 0..4 {
                            let d64 = out_f64[l][i][c] - init_vecs[l][i][c];
                            let d32 = out_f32[l][i][c] - init_vecs[l][i][c];
                            dot_dir += d64 * d32;
                            n64_sq += d64 * d64;
                            n32_sq += d32 * d32;
                        }
                    }
                    let cos_sim = dot_dir / (n64_sq.sqrt() * n32_sq.sqrt());
                    assert!(
                        cos_sim > 0.999,
                        "mode {:?} lane {} descent direction mismatch: cos_sim={}",
                        mode,
                        l,
                        cos_sim
                    );
                }

                st32.step_sweeps_with_mode(s3g, 37, 10.0_f64.to_radians(), mode);
                let mut out_long = vec![vec![[0.0_f64; 4]; n]; 8];
                {
                    let mut refs: Vec<&mut [[f64; 4]]> =
                        out_long.iter_mut().map(|v| v.as_mut_slice()).collect();
                    st32.unpack_into(&mut refs);
                }
                for lane in &out_long {
                    for q in lane {
                        let norm = dot_arr(q, q).sqrt();
                        assert!(
                            (norm - 1.0).abs() < 1e-5,
                            "unit sphere violation after 38 sweeps: |norm-1|={}",
                            (norm - 1.0).abs()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn s3_f32_w4_and_w8_match_bitwise() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 6, 51).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        let vc = VertexColoring::compute(&g);
        let s3g = S3ColorGraph::from_graph(&g, &vc);
        let seeds = [11u64, 22, 33, 44, 55, 66, 77, 88];
        let alpha = 12.0_f64.to_radians();

        for mode in [S3RetractionMode::Cayley, S3RetractionMode::Projective] {
            let mut w4_a = S3StateF32W4::new(n, &seeds[0..4]);
            let mut w4_b = S3StateF32W4::new(n, &seeds[4..8]);
            let mut w8 = S3StateF32W8::new(n, &seeds);

            w4_a.step_sweeps_with_mode(&s3g, 23, alpha, mode);
            w4_b.step_sweeps_with_mode(&s3g, 23, alpha, mode);
            w8.step_sweeps_with_mode(&s3g, 23, alpha, mode);

            let mut out4 = vec![vec![[0.0_f64; 4]; n]; 8];
            let mut out8 = vec![vec![[0.0_f64; 4]; n]; 8];
            {
                let (lo, hi) = out4.split_at_mut(4);
                let mut r0: Vec<&mut [[f64; 4]]> = lo.iter_mut().map(|v| v.as_mut_slice()).collect();
                let mut r1: Vec<&mut [[f64; 4]]> = hi.iter_mut().map(|v| v.as_mut_slice()).collect();
                w4_a.unpack_into(&mut r0);
                w4_b.unpack_into(&mut r1);
            }
            {
                let mut refs: Vec<&mut [[f64; 4]]> =
                    out8.iter_mut().map(|v| v.as_mut_slice()).collect();
                w8.unpack_into(&mut refs);
            }
            assert_eq!(out4, out8);
        }
    }

    #[test]
    fn s3_f32_w8_solve_is_bit_deterministic_across_cores_1_vs_4() {
        let (n_t, e_t) = generate_torus_edges(TorusDim::D2, 8, 29).unwrap();
        let g_torus = Graph::from_edges(n_t, e_t).unwrap();
        let vc_torus = VertexColoring::compute(&g_torus);

        let mut e_w = Vec::new();
        for i in 0..16u32 {
            e_w.push((i, (i + 1) % 16, if i % 2 == 0 { 3 } else { -2 }));
            e_w.push((i, (i + 4) % 16, if i % 3 == 0 { -4 } else { 2 }));
        }
        let f_w: Vec<i32> = (0..16).map(|i| if i % 2 == 0 { 1 } else { -1 }).collect();
        let g_csr = Graph::from_edges_and_fields(16, e_w, f_w).unwrap();
        let vc_csr = VertexColoring::compute(&g_csr);

        for (graph, vc) in [(&g_torus, &vc_torus), (&g_csr, &vc_csr)] {
            for (replicas, mode) in [
                (16usize, S3RetractionMode::Cayley),
                (12usize, S3RetractionMode::Projective),
            ] {
                let cfg1 = S3FastConfig {
                    replicas,
                    sweeps: 64,
                    warmup_sweeps: 16,
                    interval: 16,
                    alpha_deg: 2.0,
                    retraction: mode,
                    no_rgcx: false,
                    pair_schedule: PairSchedule::Butterfly2,
                    s3_random_cuts: 4,
                    seed: 42,
                    cores: 1,
                };
                let mut cfg4 = cfg1.clone();
                cfg4.cores = 4;

                let r1 = solve_s3_f32_w8(graph, vc, &cfg1).expect("cores=1 solve");
                let r4 = solve_s3_f32_w8(graph, vc, &cfg4).expect("cores=4 solve");
                assert_eq!(r1.best_cut, r4.best_cut);
                assert_eq!(r1.best_ising_energy, r4.best_ising_energy);
                assert_eq!(r1.best_bits, r4.best_bits);
                assert_eq!(r1.cuts, r4.cuts);
                assert_eq!(r1.rgcx_calls, r4.rgcx_calls);
                assert_eq!(r1.best_cut, graph.calculate_cut_bits(&r1.best_bits));
            }
        }
    }

    #[test]
    fn s3_f64_batch_ro_and_fill_lane_match_full_unpack_w2_and_w4() {
        let (n, raw_edges) = generate_torus_edges(TorusDim::D2, 9, 53).unwrap();
        let g = Graph::from_edges(n, raw_edges.clone()).unwrap();
        let vc = VertexColoring::compute(&g);
        let s3g = S3ColorGraph::from_graph(&g, &vc);
        let fields: Vec<i32> = (0..n).map(|i| ((i % 5) as i32) - 2).collect();
        let gf = Graph::from_edges_and_fields(n, raw_edges, fields).unwrap();

        let seeds4 = [91u64, 92, 93, 94];
        let mut st4 = S3StateF64W4::new(n, &seeds4);
        let mut st4_ref = S3StateF64W4::new(n, &seeds4);
        st4.fill_lane(2, |i| {
            if i % 2 == 0 {
                [1.0, 0.0, 0.0, 0.0]
            } else {
                [-1.0, 0.0, 0.0, 0.0]
            }
        });
        let mut bufs4: Vec<Vec<[f64; 4]>> = (0..4).map(|_| vec![[0.0; 4]; n]).collect();
        {
            let mut dst: Vec<&mut [[f64; 4]]> =
                bufs4.iter_mut().map(|v| v.as_mut_slice()).collect();
            st4_ref.unpack_into(&mut dst);
        }
        for (i, slot) in bufs4[2].iter_mut().enumerate() {
            *slot = if i % 2 == 0 {
                [1.0, 0.0, 0.0, 0.0]
            } else {
                [-1.0, 0.0, 0.0, 0.0]
            };
        }
        let refs4: Vec<&[[f64; 4]]> = bufs4.iter().map(|v| v.as_slice()).collect();
        st4_ref.pack_from(&refs4);
        for i in 0..n {
            let mut a = [0.0; 4];
            let mut b = [0.0; 4];
            for c in 0..4 {
                st4.phases[i][c].store_array(&mut a);
                st4_ref.phases[i][c].store_array(&mut b);
                assert_eq!(a, b);
            }
        }

        st4.step_sweeps(&s3g, 8, 2.0_f64.to_radians());

        let mut shared_scratches: Vec<S3AlignScratch> =
            (0..4).map(|_| S3AlignScratch::default()).collect();
        for graph in [&g, &gf] {
            for &count in &[3usize, 4] {
                for &rc in &[0usize, 4, 8, 70] {
                    let mut ref_reps: Vec<RgcxReplica<S3ReplicaF64>> = (0..count)
                        .map(|_| {
                            RgcxReplica::new(
                                vec![0u64; graph.num_words()],
                                i64::MIN,
                                S3ReplicaF64(vec![[0.0; 4]; n]),
                            )
                        })
                        .collect();
                    {
                        let mut dst: Vec<&mut [[f64; 4]]> = ref_reps
                            .iter_mut()
                            .map(|r| r.state_mut().0.as_mut_slice())
                            .collect();
                        st4.unpack_into(&mut dst);
                    }
                    let mut sc_ref = S3AlignScratch::default();
                    let seeds = [501u64, 502, 503, 504];
                    for (rep, &sd) in ref_reps.iter_mut().zip(seeds[..count].iter()) {
                        let mut rng = ChaCha8Rng::seed_from_u64(sd);
                        align_and_binarize_s3_emergent_plane(graph, rep, rc, &mut rng, &mut sc_ref);
                    }

                    for &par in &[false, true] {
                        let mut ro_reps: Vec<RgcxReplica<()>> = (0..count)
                            .map(|_| {
                                RgcxReplica::new(vec![u64::MAX; graph.num_words()], i64::MIN, ())
                            })
                            .collect();
                        align_and_binarize_s3_f64_batch_ro(
                            graph,
                            &st4,
                            &mut ro_reps,
                            &seeds[..count],
                            rc,
                            &mut shared_scratches[..count],
                            par,
                        );
                        for (rr, rf) in ro_reps.iter().zip(ref_reps.iter()) {
                            assert_eq!(rr.cut(), rf.cut());
                            assert_eq!(rr.bits(), rf.bits());
                            assert_eq!(rr.cut(), graph.calculate_cut_bits(rr.bits()));
                        }
                    }
                }
            }
        }

        let seeds2 = [71u64, 72];
        let mut st2 = S3StateF64::new(n, &seeds2);
        st2.step_sweeps(&s3g, 8, 2.0_f64.to_radians());
        let mut shared_scratches2: Vec<S3AlignScratch> =
            (0..2).map(|_| S3AlignScratch::default()).collect();
        for &count in &[1usize, 2] {
            for &rc in &[0usize, 8] {
                let mut ref_reps2: Vec<RgcxReplica<S3ReplicaF64>> = (0..count)
                    .map(|_| {
                        RgcxReplica::new(
                            vec![0u64; g.num_words()],
                            i64::MIN,
                            S3ReplicaF64(vec![[0.0; 4]; n]),
                        )
                    })
                    .collect();
                {
                    let mut dst: Vec<&mut [[f64; 4]]> = ref_reps2
                        .iter_mut()
                        .map(|r| r.state_mut().0.as_mut_slice())
                        .collect();
                    st2.unpack_into(&mut dst);
                }
                let mut sc_ref2 = S3AlignScratch::default();
                let align_seeds2 = [801u64, 802];
                for (rep, &sd) in ref_reps2.iter_mut().zip(align_seeds2[..count].iter()) {
                    let mut rng = ChaCha8Rng::seed_from_u64(sd);
                    align_and_binarize_s3_emergent_plane(&g, rep, rc, &mut rng, &mut sc_ref2);
                }
                for &par in &[false, true] {
                    let mut ro_reps2: Vec<RgcxReplica<()>> = (0..count)
                        .map(|_| RgcxReplica::new(vec![u64::MAX; g.num_words()], i64::MIN, ()))
                        .collect();
                    align_and_binarize_s3_f64_batch_ro(
                        &g,
                        &st2,
                        &mut ro_reps2,
                        &align_seeds2[..count],
                        rc,
                        &mut shared_scratches2[..count],
                        par,
                    );
                    for (rr, rf) in ro_reps2.iter().zip(ref_reps2.iter()) {
                        assert_eq!(rr.cut(), rf.cut());
                        assert_eq!(rr.bits(), rf.bits());
                    }
                }
            }
        }

        let g_empty = Graph::from_edges_csr(0, vec![]).unwrap();
        let st4_empty = S3StateF64W4::new(0, &[1, 2, 3, 4]);
        let mut empty_reps: Vec<RgcxReplica<()>> = (0..3)
            .map(|_| RgcxReplica::new(vec![u64::MAX; 1], i64::MIN, ()))
            .collect();
        align_and_binarize_s3_f64_batch_ro(
            &g_empty,
            &st4_empty,
            &mut empty_reps,
            &[11, 12, 13],
            4,
            &mut shared_scratches[..3],
            false,
        );
        for rep in &empty_reps {
            assert_eq!(rep.cut(), 0);
            assert_eq!(rep.bits(), &[0u64]);
        }

        let n_small = 17usize;
        let e_small: Vec<(u32, u32, i32)> = (0..n_small)
            .map(|i| (i as u32, ((i + 1) % n_small) as u32, if i % 2 == 0 { 1 } else { -1 }))
            .collect();
        let g_small = Graph::from_edges_csr(n_small, e_small).unwrap();
        let st4_small = S3StateF64W4::new(n_small, &[21, 22, 23, 24]);
        let mut ref_sm: Vec<RgcxReplica<S3ReplicaF64>> = (0..4)
            .map(|_| {
                RgcxReplica::new(
                    vec![0u64; g_small.num_words()],
                    i64::MIN,
                    S3ReplicaF64(vec![[0.0; 4]; n_small]),
                )
            })
            .collect();
        {
            let mut dst: Vec<&mut [[f64; 4]]> = ref_sm
                .iter_mut()
                .map(|r| r.state_mut().0.as_mut_slice())
                .collect();
            st4_small.unpack_into(&mut dst);
        }
        let sd_sm = [31u64, 32, 33, 34];
        let mut sc_sm = S3AlignScratch::default();
        for (rep, &sd) in ref_sm.iter_mut().zip(sd_sm.iter()) {
            let mut rng = ChaCha8Rng::seed_from_u64(sd);
            align_and_binarize_s3_emergent_plane(&g_small, rep, 0, &mut rng, &mut sc_sm);
        }
        let mut ro_sm: Vec<RgcxReplica<()>> = (0..4)
            .map(|_| RgcxReplica::new(vec![u64::MAX; g_small.num_words()], i64::MIN, ()))
            .collect();
        align_and_binarize_s3_f64_batch_ro(
            &g_small,
            &st4_small,
            &mut ro_sm,
            &sd_sm,
            0,
            &mut shared_scratches,
            true,
        );
        for (rr, rf) in ro_sm.iter().zip(ref_sm.iter()) {
            assert_eq!(rr.cut(), rf.cut());
            assert_eq!(rr.bits(), rf.bits());
        }

        let (n_multi, e_multi) = generate_torus_edges(TorusDim::D2, 66, 23).unwrap();
        assert!(n_multi > 4096);
        let g_multi = Graph::from_edges(n_multi, e_multi).unwrap();
        let st4_multi = S3StateF64W4::new(n_multi, &[1, 2, 3, 4]);
        let mut ro_seq: Vec<RgcxReplica<()>> = (0..4)
            .map(|_| RgcxReplica::new(vec![u64::MAX; g_multi.num_words()], i64::MIN, ()))
            .collect();
        let mut ro_par: Vec<RgcxReplica<()>> = (0..4)
            .map(|_| RgcxReplica::new(vec![u64::MAX; g_multi.num_words()], i64::MIN, ()))
            .collect();
        let mut sc_s: Vec<S3AlignScratch> = (0..4).map(|_| S3AlignScratch::default()).collect();
        let mut sc_p: Vec<S3AlignScratch> = (0..4).map(|_| S3AlignScratch::default()).collect();
        let sd4 = [901u64, 902, 903, 904];
        align_and_binarize_s3_f64_batch_ro(
            &g_multi,
            &st4_multi,
            &mut ro_seq,
            &sd4,
            10,
            &mut sc_s,
            false,
        );
        align_and_binarize_s3_f64_batch_ro(
            &g_multi,
            &st4_multi,
            &mut ro_par,
            &sd4,
            10,
            &mut sc_p,
            true,
        );
        for (a, b) in ro_seq.iter().zip(ro_par.iter()) {
            assert_eq!(a.cut(), b.cut());
            assert_eq!(a.bits(), b.bits());
            assert_eq!(a.cut(), g_multi.calculate_cut_bits(a.bits()));
        }
    }

    #[test]
    fn adaptive_s3_f32_matches_w8_reference_end_to_end_r1_to_15() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 8, 44_901).unwrap();
        let graph = Graph::from_edges(n, edges).unwrap();
        let vc = VertexColoring::compute(&graph);
        let s3_graph = S3ColorGraph::from_graph_ref(&graph, &vc);
        let num_words = graph.num_words();

        for no_rgcx in [true, false] {
            for r in 1usize..=15usize {
                let cfg = S3FastConfig {
                    replicas: r,
                    sweeps: 32,
                    warmup_sweeps: 8,
                    interval: 8,
                    alpha_deg: 2.5,
                    retraction: S3RetractionMode::Projective,
                    no_rgcx,
                    pair_schedule: PairSchedule::Butterfly2,
                    s3_random_cuts: 4,
                    seed: 44_950,
                    cores: 1,
                };
                let adaptive =
                    solve_s3_f32_w8_with_ref_and_target(&graph, &vc, &s3_graph, &cfg, None, false)
                        .expect("adaptive s3 solve");

                let alpha_rad = cfg.alpha_deg.to_radians();
                let ref_specs: Vec<(usize, usize)> = if no_rgcx || r < 2 {
                    let nb_w8 = r.div_ceil(8);
                    (0..nb_w8)
                        .map(|b| (b * 8, (r - b * 8).min(8)))
                        .collect()
                } else {
                    decompose_s3_f32_batches(r)
                };
                let mut ref_batches: Vec<S3StateF32W8> = ref_specs
                    .iter()
                    .map(|&(start, width)| {
                        let mut s = [0u64; 8];
                        for (l, slot) in s.iter_mut().enumerate() {
                            let rep_idx = start + l.min(width - 1);
                            *slot = cfg.seed.wrapping_add(rep_idx as u64);
                        }
                        S3StateF32W8::new(n, &s)
                    })
                    .collect();

                let mut best_cut = i64::MIN;
                let mut best_bits = vec![0u64; num_words];
                let mut ref_stats = RgcxPassStats::default();
                let mut sweep = 0usize;
                let mut first = true;
                let mut pass_idx = 0usize;

                let ref_cuts: Vec<i64> = if no_rgcx || r < 2 {
                    let mut reps: Vec<RgcxReplica<()>> = (0..r)
                        .map(|_| RgcxReplica::new(vec![0u64; num_words], i64::MIN, ()))
                        .collect();
                    let mut scratches: Vec<S3AlignScratch> =
                        (0..r.min(8)).map(|_| S3AlignScratch::default()).collect();
                    while sweep < cfg.sweeps {
                        let step_len = if first {
                            first = false;
                            cfg.warmup_sweeps.max(cfg.interval).min(cfg.sweeps - sweep)
                        } else {
                            cfg.interval.min(cfg.sweeps - sweep)
                        };
                        sweep += step_len;
                        for b in &mut ref_batches {
                            b.step_sweeps_with_mode_and_graph(
                                &s3_graph,
                                &graph,
                                &vc,
                                step_len,
                                alpha_rad,
                                cfg.retraction,
                            );
                        }
                        for (b_idx, (batch, chunk)) in
                            ref_batches.iter().zip(reps.chunks_mut(8)).enumerate()
                        {
                            let count = chunk.len();
                            let mut seeds = [0u64; 8];
                            for (l, slot) in seeds.iter_mut().take(count).enumerate() {
                                *slot = derive_s3_fast_align_seed(cfg.seed, pass_idx, b_idx * 8 + l);
                            }
                            align_and_binarize_s3_f32_batch_ro(
                                &graph,
                                batch,
                                chunk,
                                &seeds[..count],
                                cfg.s3_random_cuts,
                                &mut scratches[..count],
                                false,
                            );
                        }
                        for rep in &reps {
                            if rep.cut() > best_cut {
                                best_cut = rep.cut();
                                best_bits.clear();
                                best_bits.extend_from_slice(rep.bits());
                            }
                        }
                        pass_idx += 1;
                    }
                    reps.iter().map(|rep| rep.cut()).collect()
                } else {
                    let mut reps: Vec<RgcxReplica<S3ReplicaF32>> = (0..r)
                        .map(|_| {
                            RgcxReplica::new(
                                vec![0u64; num_words],
                                i64::MIN,
                                S3ReplicaF32(vec![[0.0_f32; 4]; n]),
                            )
                        })
                        .collect();
                    let mut engine = RgcxEngine::<S3ReplicaF32>::new(&graph, r, false);
                    let mut scratch = S3AlignScratch::default();
                    while sweep < cfg.sweeps {
                        let step_len = if first {
                            first = false;
                            cfg.warmup_sweeps.max(cfg.interval).min(cfg.sweeps - sweep)
                        } else {
                            cfg.interval.min(cfg.sweeps - sweep)
                        };
                        sweep += step_len;
                        for b in &mut ref_batches {
                            b.step_sweeps_with_mode_and_graph(
                                &s3_graph,
                                &graph,
                                &vc,
                                step_len,
                                alpha_rad,
                                cfg.retraction,
                            );
                        }
                        for (batch, &(start, count)) in ref_batches.iter().zip(ref_specs.iter()) {
                            let chunk = &mut reps[start..start + count];
                            let mut dst: [&mut [[f32; 4]]; 8] = Default::default();
                            for (slot, rep) in dst.iter_mut().zip(chunk.iter_mut()) {
                                *slot = rep.state_mut().0.as_mut_slice();
                            }
                            batch.unpack_into_f32(&mut dst[..count]);
                        }
                        for (rep_idx, rep) in reps.iter_mut().enumerate() {
                            let mut rng = ChaCha8Rng::seed_from_u64(derive_s3_fast_align_seed(
                                cfg.seed, pass_idx, rep_idx,
                            ));
                            align_and_binarize_s3_emergent_plane_f32(
                                &graph,
                                rep,
                                cfg.s3_random_cuts,
                                &mut rng,
                                &mut scratch,
                            );
                        }
                        for rep in &reps {
                            if rep.cut() > best_cut {
                                best_cut = rep.cut();
                                best_bits.clear();
                                best_bits.extend_from_slice(rep.bits());
                            }
                        }
                        let (cur_pass, dirty) =
                            engine.run_pass_with_continuous(
                                &graph,
                                &mut reps,
                                false,
                                cfg.pair_schedule,
                                sweep < cfg.sweeps,
                            );
                        ref_stats.accumulate(cur_pass);
                        for rep in &reps {
                            if rep.cut() > best_cut {
                                best_cut = rep.cut();
                                best_bits.clear();
                                best_bits.extend_from_slice(rep.bits());
                            }
                        }
                        if sweep < cfg.sweeps && cur_pass.exchanged_clusters > 0 {
                            for (batch, &(lo, count)) in ref_batches.iter_mut().zip(ref_specs.iter())
                            {
                                let chunk = &reps[lo..lo + count];
                                if !dirty[lo..lo + count].iter().any(|e| e.needs_repack()) {
                                    continue;
                                }
                                let mut src: [&[[f32; 4]]; 8] = [&[]; 8];
                                for (slot, rep) in src.iter_mut().zip(chunk.iter()) {
                                    *slot = rep.state().0.as_slice();
                                }
                                batch.pack_from_f32(&src[..count]);
                            }
                        }
                        pass_idx += 1;
                    }
                    reps.iter().map(|rep| rep.cut()).collect()
                };

                assert_eq!(
                    adaptive.best_cut, best_cut,
                    "S3 W8 parity best_cut no_rgcx={} r={}",
                    no_rgcx, r
                );
                assert_eq!(adaptive.cuts, ref_cuts);
                assert_eq!(adaptive.best_bits, best_bits);
                assert_eq!(adaptive.pass_stats, ref_stats);
            }
        }
    }

    #[test]
    fn unit_deg4_ref_matches_owned_for_indexed_and_contiguous_colorings() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 16, 505).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        assert!(matches!(g.adj(), Adjacency::UnitDeg4(_)));
        let vc = VertexColoring::compute(&g);
        let (g_rcm, _map) = g.clone().into_reordered_color_contiguous_rcm_guarded(&vc);
        let vc_rcm_indexed = VertexColoring::compute(&g_rcm);
        let vc_rcm_ranges = vc.to_rcm_contiguous_ranges(g_rcm.graph_id());
        assert!(vc_rcm_ranges.is_stored_contiguous());

        let seeds2: [u64; 2] = [11, 22];
        let seeds8: [u64; 8] = std::array::from_fn(|k| 30 + k as u64);
        let alpha = 3.0_f64.to_radians();

        for (graph, vc_idx, vc_rng) in [(&g_rcm, &vc_rcm_indexed, &vc_rcm_ranges), (&g, &vc, &vc)] {
            let owned = S3ColorGraph::from_graph(graph, vc_idx);
            let borrowed = S3ColorGraph::from_graph_ref(graph, vc_rng);
            assert!(borrowed.is_borrowed());
            assert!(!borrowed.is_borrowed_csr());
            assert_eq!(borrowed.heap_bytes(), 0);
            assert!(owned.heap_bytes() > 0);

            let nn = graph.num_nodes();
            let mut a64 = S3StateF64::new(nn, &seeds2);
            let mut b64 = S3StateF64::new(nn, &seeds2);
            let mut c64 = S3StateF64::new(nn, &seeds2);
            a64.step_sweeps(&owned, 16, alpha);
            b64.step_sweeps_with_graph(&borrowed, graph, vc_idx, 16, alpha);
            c64.step_sweeps_with_graph(&borrowed, graph, vc_rng, 16, alpha);
            let mut pa = vec![vec![[0.0_f64; 4]; nn]; 2];
            let mut pb = vec![vec![[0.0_f64; 4]; nn]; 2];
            let mut pc = vec![vec![[0.0_f64; 4]; nn]; 2];
            {
                let mut sa: Vec<&mut [[f64; 4]]> = pa.iter_mut().map(|v| v.as_mut_slice()).collect();
                let mut sb: Vec<&mut [[f64; 4]]> = pb.iter_mut().map(|v| v.as_mut_slice()).collect();
                let mut sc: Vec<&mut [[f64; 4]]> = pc.iter_mut().map(|v| v.as_mut_slice()).collect();
                a64.unpack_into(&mut sa);
                b64.unpack_into(&mut sb);
                c64.unpack_into(&mut sc);
            }
            assert_eq!(pa, pb);
            assert_eq!(pa, pc);

            for mode in [S3RetractionMode::Cayley, S3RetractionMode::Projective] {
                let mut a32 = S3StateF32W8::new(nn, &seeds8);
                let mut b32 = S3StateF32W8::new(nn, &seeds8);
                let mut c32 = S3StateF32W8::new(nn, &seeds8);
                a32.step_sweeps_with_mode(&owned, 16, alpha, mode);
                b32.step_sweeps_with_mode_and_graph(&borrowed, graph, vc_idx, 16, alpha, mode);
                c32.step_sweeps_with_mode_and_graph(&borrowed, graph, vc_rng, 16, alpha, mode);
                let mut qa = vec![vec![[0.0_f32; 4]; nn]; 8];
                let mut qb = vec![vec![[0.0_f32; 4]; nn]; 8];
                let mut qc = vec![vec![[0.0_f32; 4]; nn]; 8];
                {
                    let mut sa: Vec<&mut [[f32; 4]]> =
                        qa.iter_mut().map(|v| v.as_mut_slice()).collect();
                    let mut sb: Vec<&mut [[f32; 4]]> =
                        qb.iter_mut().map(|v| v.as_mut_slice()).collect();
                    let mut sc: Vec<&mut [[f32; 4]]> =
                        qc.iter_mut().map(|v| v.as_mut_slice()).collect();
                    a32.unpack_into_f32(&mut sa);
                    b32.unpack_into_f32(&mut sb);
                    c32.unpack_into_f32(&mut sc);
                }
                assert_eq!(qa, qb);
                assert_eq!(qa, qc);
            }
        }
    }

    #[test]
    fn unit_deg4_ref_edge_cases_and_api_guards() {
        let g_empty = Graph::from_edges(0, Vec::new()).unwrap();
        let vc_empty = VertexColoring::from_contiguous_ranges(g_empty.graph_id(), 0, true, vec![]);
        let s3_empty = S3ColorGraph::from_graph_ref(&g_empty, &vc_empty);
        assert!(s3_empty.is_borrowed());
        assert_eq!(s3_empty.heap_bytes(), 0);
        let mut st64_e = S3StateF64::new(0, &[1, 2]);
        st64_e.step_sweeps_with_graph(&s3_empty, &g_empty, &vc_empty, 2, 0.1);

        let (n6, e6) = generate_torus_edges(TorusDim::D2, 6, 909).unwrap();
        let g6 = Graph::from_edges(n6, e6).unwrap();
        let (g6_rcm, _) = g6.reorder_color_contiguous_rcm();
        let vc6_idx = VertexColoring::compute(&g6_rcm);
        let vc6_empty_mid = VertexColoring::from_contiguous_ranges(
            g6_rcm.graph_id(),
            n6,
            true,
            vec![(0, 18), (18, 0), (18, 18)],
        );
        let owned = S3ColorGraph::from_graph(&g6_rcm, &vc6_idx);
        let borrowed = S3ColorGraph::from_graph_ref(&g6_rcm, &vc6_empty_mid);
        let mut a64 = S3StateF64::new(n6, &[3, 4]);
        let mut b64 = S3StateF64::new(n6, &[3, 4]);
        a64.step_sweeps(&owned, 6, 0.05);
        b64.step_sweeps_with_graph(&borrowed, &g6_rcm, &vc6_empty_mid, 6, 0.05);
        let mut pa = vec![vec![[0.0_f64; 4]; n6]; 2];
        let mut pb = vec![vec![[0.0_f64; 4]; n6]; 2];
        {
            let mut sa: Vec<&mut [[f64; 4]]> = pa.iter_mut().map(|v| v.as_mut_slice()).collect();
            let mut sb: Vec<&mut [[f64; 4]]> = pb.iter_mut().map(|v| v.as_mut_slice()).collect();
            a64.unpack_into(&mut sa);
            b64.unpack_into(&mut sb);
        }
        assert_eq!(pa, pb);

        let cfg = S3FastConfig::default();
        assert!(solve_s3_f32_w8_with_color_graph(&g6_rcm, &borrowed, &cfg).is_err());
    }

    #[test]
    #[should_panic(expected = "step_sweeps_with_graph")]
    fn unit_deg4_ref_step_sweeps_without_graph_panics() {
        let (n, e) = generate_torus_edges(TorusDim::D2, 6, 910).unwrap();
        let g = Graph::from_edges(n, e).unwrap();
        let vc = VertexColoring::compute(&g);
        let s3_ref = S3ColorGraph::from_graph_ref(&g, &vc);
        let mut st64 = S3StateF64::new(n, &[1, 2]);
        st64.step_sweeps(&s3_ref, 1, 0.1);
    }

use super::*;
use super::layout::*;
use super::bisector::*;
use super::pinned::*;
use super::w8::*;
use super::w16::*;
use crate::graph::{Adjacency, ColorClassRef, Graph, VertexColoring};
use crate::kernels::phase::RAD_TO_U16;
use rand::distr::{Distribution, Uniform};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
    use crate::graph::{generate_torus_edges, TorusDim};

    #[test]
    fn deg4_u16_u32_and_csr_are_bit_identical() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 8, 77).unwrap();
        let g_deg4 = Graph::from_edges(n, edges.clone()).unwrap();
        let g_csr = Graph::from_edges_csr(n, edges).unwrap();
        let vc_deg4 = VertexColoring::compute(&g_deg4);
        let vc_csr = VertexColoring::compute(&g_csr);

        let s1_u16 = S1ColorGraph::from_graph(&g_deg4, &vc_deg4);
        let s1_u32 = S1ColorGraph::from_graph_force_u32(&g_deg4, &vc_deg4);
        let s1_csr = S1ColorGraph::from_graph(&g_csr, &vc_csr);

        let seeds = [1, 2, 3, 4, 5, 6, 7, 8];
        let mut st_u16 = S1StateW8::new(n, &seeds);
        let mut st_u32 = S1StateW8::new(n, &seeds);
        let mut st_csr = S1StateW8::new(n, &seeds);

        let alpha = 3.5_f64.to_radians();
        st_u16.step_sweeps(&s1_u16, 32, alpha);
        st_u32.step_sweeps(&s1_u32, 32, alpha);
        st_csr.step_sweeps(&s1_csr, 32, alpha);

        for i in 0..n {
            assert_eq!(st_u16.phases[i].0, st_u32.phases[i].0);
            assert_eq!(st_u16.phases[i].0, st_csr.phases[i].0);
        }
    }

    #[test]
    fn u32_index_path_handles_n_65537() {
        let n = 65_537usize;
        let mut edges = Vec::with_capacity(2 * n);
        for i in 0..n {
            let j1 = (i + 1) % n;
            let j2 = (i + 257) % n;
            let u = i as u32;
            let v1 = j1 as u32;
            let v2 = j2 as u32;
            edges.push(if u < v1 { (u, v1, 1) } else { (v1, u, 1) });
            edges.push(if u < v2 { (u, v2, -1) } else { (v2, u, -1) });
        }
        let g = Graph::from_edges(n, edges).unwrap();
        let vc = VertexColoring::compute(&g);
        let s1g = S1ColorGraph::from_graph(&g, &vc);
        assert!(matches!(s1g.storage, S1ColorStorage::Deg4U32 { .. }));

        let seeds = [10, 11, 12, 13, 14, 15, 16, 17];
        let mut state = S1StateW8::new(n, &seeds);
        state.step_sweeps(&s1g, 2, 1.5_f64.to_radians());

        let mut p_bufs: Vec<Vec<u16>> = (0..8).map(|_| vec![0u16; n]).collect();
        let mut b_bufs: Vec<Vec<u64>> = (0..8).map(|_| vec![0u64; g.num_words()]).collect();
        let mut p_arr: [&mut [u16]; 8] = p_bufs
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut b_arr: [&mut [u64]; 8] = b_bufs
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let cuts = state.align_and_binarize_bisector64(&g, &mut p_arr, &mut b_arr);
        for lane in 0..8 {
            assert_eq!(cuts[lane], g.calculate_cut_bits(&b_bufs[lane]));
        }
    }

    #[test]
    fn bisector64_fused_matches_portable_and_brute_force() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 9, 99).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        let vc = VertexColoring::compute(&g);
        let s1g = S1ColorGraph::from_graph(&g, &vc);
        let seeds = [101, 102, 103, 104, 105, 106, 107, 108];
        let mut state = S1StateW8::new(n, &seeds);
        state.step_sweeps(&s1g, 16, 2.5_f64.to_radians());

        let mut p_fused: Vec<Vec<u16>> = (0..8).map(|_| vec![0u16; n]).collect();
        let mut b_fused: Vec<Vec<u64>> = (0..8).map(|_| vec![0u64; g.num_words()]).collect();
        let mut pf_arr: [&mut [u16]; 8] = p_fused
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut bf_arr: [&mut [u64]; 8] = b_fused
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let cuts_fused = state.align_and_binarize_bisector64(&g, &mut pf_arr, &mut bf_arr);

        let (cuts_port, thetas_port) = bisector64_best_w8_portable(&state.phases, g.edges());
        let mut p_port: Vec<Vec<u16>> = (0..8).map(|_| vec![0u16; n]).collect();
        let mut b_port: Vec<Vec<u64>> = (0..8).map(|_| vec![0u64; g.num_words()]).collect();
        let mut pp_arr: [&mut [u16]; 8] = p_port
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut bp_arr: [&mut [u64]; 8] = b_port
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        rotate_unpack_binarize_w8_portable(&state.phases, thetas_port, &mut pp_arr, &mut bp_arr);

        assert_eq!(cuts_fused, cuts_port);
        assert_eq!(p_fused, p_port);
        assert_eq!(b_fused, b_port);

        for lane in 0..8 {
            let mut brute_best = i64::MIN;
            for k in 0..64u16 {
                let theta = k << 9;
                let mut cut = 0i64;
                for &(u, v, w) in g.edges() {
                    let su = state.phases[u as usize].0[lane].wrapping_sub(theta) < U16_HALF_TURN;
                    let sv = state.phases[v as usize].0[lane].wrapping_sub(theta) < U16_HALF_TURN;
                    if su != sv {
                        cut += i64::from(w);
                    }
                }
                if cut > brute_best {
                    brute_best = cut;
                }
            }
            assert_eq!(cuts_fused[lane], brute_best);
            assert_eq!(cuts_fused[lane], g.calculate_cut_bits(&b_fused[lane]));
        }
    }

    #[test]
    fn pack_unpack_roundtrip_preserves_all_lanes() {
        let n = 131usize;
        let seeds = [20, 21, 22, 23, 24, 25, 26, 27];
        let state = S1StateW8::new(n, &seeds);
        let mut bufs: Vec<Vec<u16>> = (0..8).map(|_| vec![0u16; n]).collect();
        {
            let mut slices: Vec<&mut [u16]> = bufs.iter_mut().map(|v| v.as_mut_slice()).collect();
            state.unpack_into(&mut slices);
        }
        let mut reloaded = S1StateW8::new(n, &[0; 8]);
        let refs: Vec<&[u16]> = bufs.iter().map(|v| v.as_slice()).collect();
        reloaded.pack_from(&refs);
        for i in 0..n {
            assert_eq!(state.phases[i].0, reloaded.phases[i].0);
        }
    }

    #[test]
    fn s1_linear_field_attracts_pinned_poles_and_balances_exact_tie() {
        let g_pos = Graph::from_edges_and_fields(1, vec![], vec![1]).unwrap();
        let g_neg = Graph::from_edges_and_fields(1, vec![], vec![-1]).unwrap();
        let s1_pos = S1ColorGraph::from_graph(&g_pos, &VertexColoring::compute(&g_pos));
        let s1_neg = S1ColorGraph::from_graph(&g_neg, &VertexColoring::compute(&g_neg));

        let init = [10_000u16];
        let mut st_pos = S1StateW8::new(1, &[1; 8]);
        let mut st_neg = S1StateW8::new(1, &[1; 8]);
        st_pos.pack_from(&[&init[..]; 8]);
        st_neg.pack_from(&[&init[..]; 8]);

        let alpha = 2.0_f64.to_radians();
        st_pos.step_sweeps(&s1_pos, 20, alpha);
        st_neg.step_sweeps(&s1_neg, 20, alpha);

        let mut p_pos = vec![vec![0u16; 1]; 8];
        let mut b_pos = vec![vec![0u64; 1]; 8];
        let mut pp_arr: [&mut [u16]; 8] = p_pos
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut bp_arr: [&mut [u64]; 8] = b_pos
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let obj_pos = st_pos.unpack_and_binarize_pinned_axis(&g_pos, &mut pp_arr, &mut bp_arr);
        assert_eq!(obj_pos, [1; 8]);
        assert_eq!(g_pos.ising_energy_from_objective(obj_pos[0]), -1);
        assert!(!s1_pinned_bit_is_pos(p_pos[0][0]));

        let mut p_neg = vec![vec![0u16; 1]; 8];
        let mut b_neg = vec![vec![0u64; 1]; 8];
        let mut pn_arr: [&mut [u16]; 8] = p_neg
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut bn_arr: [&mut [u64]; 8] = b_neg
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let obj_neg = st_neg.unpack_and_binarize_pinned_axis(&g_neg, &mut pn_arr, &mut bn_arr);
        assert_eq!(obj_neg, [1; 8]);
        assert_eq!(g_neg.ising_energy_from_objective(obj_neg[0]), -1);
        assert!(s1_pinned_bit_is_pos(p_neg[0][0]));

        let g_tie = Graph::from_edges_and_fields(2, vec![(0, 1, 1)], vec![-1, 0]).unwrap();
        assert_eq!(g_tie.ising_energy_from_objective(g_tie.calculate_cut_bits(&[0b11])), 0);
        assert_eq!(g_tie.ising_energy_from_objective(g_tie.calculate_cut_bits(&[0b10])), 0);
        let s1_tie = S1ColorGraph::from_graph(&g_tie, &VertexColoring::compute(&g_tie));
        for p0_init in [5_000u16, 60_000u16] {
            let init_tie = [p0_init, 0u16];
            let mut st_tie = S1StateW8::new(2, &[1; 8]);
            st_tie.pack_from(&[&init_tie[..]; 8]);
            let before = st_tie.phases[0].0;
            let step_u16 = rad_to_u16(alpha);
            if let S1ColorStorage::CsrFieldI32 {
                offsets,
                nbr_idx,
                nbr_w,
                fields,
                weights_fit_i16,
                force_fits_i32,
                max_abs_force,
                ..
            } = &s1_tie.storage
            {
                color_step_csr_field_i32_w8(
                    &mut st_tie.phases,
                    ColorClassRef::Slice(&[0]),
                    offsets,
                    nbr_idx,
                    nbr_w,
                    fields,
                    step_u16,
                    alpha * RAD_TO_U16,
                    true,
                    *weights_fit_i16,
                    *force_fits_i32,
                    *max_abs_force,
                );
            } else {
                panic!("expected CsrFieldI32 storage for field graph");
            }
            assert_eq!(st_tie.phases[0].0, before);
        }
    }

    #[test]
    fn bisector64_handles_large_i32_zero_field_weights_exactly() {
        let (n, raw_edges) = generate_torus_edges(TorusDim::D2, 6, 88).unwrap();
        let edges: Vec<(u32, u32, i32)> = raw_edges
            .into_iter()
            .enumerate()
            .map(|(k, (u, v, w))| (u, v, w * (1000 + (k as i32) * 17)))
            .collect();
        let g = Graph::from_edges(n, edges).unwrap();
        assert!(!g.weights_fit_i8());
        assert!(!g.has_fields());
        let vc = VertexColoring::compute(&g);
        let s1g = S1ColorGraph::from_graph(&g, &vc);
        let mut state = S1StateW8::new(n, &[1, 2, 3, 4, 5, 6, 7, 8]);
        state.step_sweeps(&s1g, 8, 0.001_f64.to_radians());

        let mut p_bufs: Vec<Vec<u16>> = (0..8).map(|_| vec![0u16; n]).collect();
        let mut b_bufs: Vec<Vec<u64>> = (0..8).map(|_| vec![0u64; g.num_words()]).collect();
        let mut p_arr: [&mut [u16]; 8] = p_bufs
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut b_arr: [&mut [u64]; 8] = b_bufs
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let cuts = state.align_and_binarize_bisector64(&g, &mut p_arr, &mut b_arr);
        for (lane, &cut) in cuts.iter().enumerate() {
            assert_eq!(cut, g.calculate_cut_bits(&b_bufs[lane]));
            let mut brute = i64::MIN;
            for k in 0..64u16 {
                let theta = k << 9;
                let mut c = 0i64;
                for &(u, v, w) in g.edges() {
                    let su = state.phases[u as usize].0[lane].wrapping_sub(theta) < U16_HALF_TURN;
                    let sv = state.phases[v as usize].0[lane].wrapping_sub(theta) < U16_HALF_TURN;
                    if su != sv {
                        c += i64::from(w);
                    }
                }
                brute = brute.max(c);
            }
            assert_eq!(cut, brute);
        }
    }

    #[test]
    fn w16_bisector64_and_pinned_axis_match_portable_and_scalar_cut() {
        let (n, raw_edges) = generate_torus_edges(TorusDim::D2, 9, 123).unwrap();
        let g0 = Graph::from_edges(n, raw_edges.clone()).unwrap();
        let vc0 = VertexColoring::compute(&g0);
        let s1g0 = S1ColorGraph::from_graph(&g0, &vc0);
        let seeds16: [u64; 16] = std::array::from_fn(|k| 300 + k as u64);
        let mut st16 = S1StateW16::new(n, &seeds16);
        st16.step_sweeps(&s1g0, 12, 2.25_f64.to_radians());

        let mut p_fused: Vec<Vec<u16>> = (0..16).map(|_| vec![0u16; n]).collect();
        let mut b_fused: Vec<Vec<u64>> = (0..16).map(|_| vec![0u64; g0.num_words()]).collect();
        let mut pf_arr: [&mut [u16]; 16] = p_fused
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut bf_arr: [&mut [u64]; 16] = b_fused
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let cuts_fused = st16.align_and_binarize_bisector64(&g0, &mut pf_arr, &mut bf_arr);

        let (cuts_port, thetas_port) = bisector64_best_w16_portable(&st16.phases, g0.edges());
        let mut p_port: Vec<Vec<u16>> = (0..16).map(|_| vec![0u16; n]).collect();
        let mut b_port: Vec<Vec<u64>> = (0..16).map(|_| vec![0u64; g0.num_words()]).collect();
        let mut pp_arr: [&mut [u16]; 16] = p_port
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut bp_arr: [&mut [u64]; 16] = b_port
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        rotate_unpack_binarize_w16_portable(&st16.phases, thetas_port, &mut pp_arr, &mut bp_arr);

        assert_eq!(cuts_fused, cuts_port);
        assert_eq!(p_fused, p_port);
        assert_eq!(b_fused, b_port);
        for lane in 0..16 {
            assert_eq!(cuts_fused[lane], g0.calculate_cut_bits(&b_fused[lane]));
        }

        let scales = [1i32, 500i32, 100_000i32, 50_000_000i32];
        for &scale in &scales {
            let edges_s: Vec<(u32, u32, i32)> = raw_edges
                .iter()
                .enumerate()
                .map(|(k, &(u, v, w))| (u, v, w.saturating_mul(scale.saturating_add((k as i32) % 7))))
                .collect();
            let fields_s: Vec<i32> = (0..n)
                .map(|i| match i % 4 {
                    0 => scale,
                    1 => -scale,
                    2 => scale / 2,
                    _ => 0,
                })
                .collect();
            let gf = Graph::from_edges_and_fields(n, edges_s, fields_s).unwrap();

            let st8 = S1StateW8::new(n, &[11, 12, 13, 14, 15, 16, 17, 18]);
            let mut p8_a: Vec<Vec<u16>> = (0..8).map(|_| vec![0u16; n]).collect();
            let mut b8_a: Vec<Vec<u64>> = (0..8).map(|_| vec![0u64; gf.num_words()]).collect();
            let mut p8_a_arr: [&mut [u16]; 8] = p8_a
                .iter_mut()
                .map(|v| v.as_mut_slice())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            let mut b8_a_arr: [&mut [u64]; 8] = b8_a
                .iter_mut()
                .map(|v| v.as_mut_slice())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            let obj8_neon = st8.unpack_and_binarize_pinned_axis(&gf, &mut p8_a_arr, &mut b8_a_arr);

            let mut p8_b: Vec<Vec<u16>> = (0..8).map(|_| vec![0u16; n]).collect();
            let mut b8_b: Vec<Vec<u64>> = (0..8).map(|_| vec![0u64; gf.num_words()]).collect();
            let mut p8_b_arr: [&mut [u16]; 8] = p8_b
                .iter_mut()
                .map(|v| v.as_mut_slice())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            let mut b8_b_arr: [&mut [u64]; 8] = b8_b
                .iter_mut()
                .map(|v| v.as_mut_slice())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            unpack_binarize_pinned_w8_portable(&st8.phases, &mut p8_b_arr, &mut b8_b_arr);
            let obj8_port = pinned_axis_obj_w8_portable(&st8.phases, &gf);
            assert_eq!(obj8_neon, obj8_port);
            assert_eq!(p8_a, p8_b);
            assert_eq!(b8_a, b8_b);
            for lane in 0..8 {
                assert_eq!(obj8_neon[lane], gf.calculate_cut_bits(&b8_a[lane]));
            }

            let mut p16_a: Vec<Vec<u16>> = (0..16).map(|_| vec![0u16; n]).collect();
            let mut b16_a: Vec<Vec<u64>> = (0..16).map(|_| vec![0u64; gf.num_words()]).collect();
            let mut p16_a_arr: [&mut [u16]; 16] = p16_a
                .iter_mut()
                .map(|v| v.as_mut_slice())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            let mut b16_a_arr: [&mut [u64]; 16] = b16_a
                .iter_mut()
                .map(|v| v.as_mut_slice())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            let obj16_neon =
                st16.unpack_and_binarize_pinned_axis(&gf, &mut p16_a_arr, &mut b16_a_arr);

            let mut p16_b: Vec<Vec<u16>> = (0..16).map(|_| vec![0u16; n]).collect();
            let mut b16_b: Vec<Vec<u64>> = (0..16).map(|_| vec![0u64; gf.num_words()]).collect();
            let mut p16_b_arr: [&mut [u16]; 16] = p16_b
                .iter_mut()
                .map(|v| v.as_mut_slice())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            let mut b16_b_arr: [&mut [u64]; 16] = b16_b
                .iter_mut()
                .map(|v| v.as_mut_slice())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            unpack_binarize_pinned_w16_portable(&st16.phases, &mut p16_b_arr, &mut b16_b_arr);
            let obj16_port = pinned_axis_obj_w16_portable(&st16.phases, &gf);
            assert_eq!(obj16_neon, obj16_port);
            assert_eq!(p16_a, p16_b);
            assert_eq!(b16_a, b16_b);
            for lane in 0..16 {
                assert_eq!(obj16_neon[lane], gf.calculate_cut_bits(&b16_a[lane]));
            }
        }
    }

    #[test]
    fn node_layouts_and_deg6_u32_match_u16_and_csr() {
        assert_eq!(std::mem::size_of::<Node4U32>(), 24);
        assert_eq!(std::mem::size_of::<Node6U32>(), 40);
        assert_eq!(std::mem::align_of::<Node4U32>(), 4);
        assert_eq!(std::mem::align_of::<Node6U32>(), 4);

        let (n3d, e3d) = generate_torus_edges(TorusDim::D3, 4, 61).unwrap();
        let g_uniform = Graph::from_edges_csr(n3d, e3d.clone()).unwrap();
        let g_irreg = Graph::from_edges_csr(n3d, e3d[..(e3d.len() - 10)].to_vec()).unwrap();

        for g in [g_uniform, g_irreg] {
            let vc = VertexColoring::compute(&g);
            let s1_u16 = S1ColorGraph::from_graph(&g, &vc);
            let s1_u32 = S1ColorGraph::from_graph_force_u32(&g, &vc);
            let s1_csr = S1ColorGraph::from_graph_force_csr(&g, &vc);
            assert!(matches!(s1_u16.storage, S1ColorStorage::Deg6U16 { .. }));
            assert!(matches!(s1_u32.storage, S1ColorStorage::Deg6U32 { .. }));

            let seeds8: [u64; 8] = std::array::from_fn(|k| 500 + k as u64);
            let mut w8_u16 = S1StateW8::new(g.num_nodes(), &seeds8);
            let mut w8_u32 = S1StateW8::new(g.num_nodes(), &seeds8);
            let mut w8_csr = S1StateW8::new(g.num_nodes(), &seeds8);
            w8_u16.step_sweeps(&s1_u16, 15, 2.75_f64.to_radians());
            w8_u32.step_sweeps(&s1_u32, 15, 2.75_f64.to_radians());
            w8_csr.step_sweeps(&s1_csr, 15, 2.75_f64.to_radians());
            for i in 0..g.num_nodes() {
                assert_eq!(w8_u16.phases[i].0, w8_u32.phases[i].0);
                assert_eq!(w8_u16.phases[i].0, w8_csr.phases[i].0);
            }

            let seeds16: [u64; 16] = std::array::from_fn(|k| 600 + k as u64);
            let mut w16_u16 = S1StateW16::new(g.num_nodes(), &seeds16);
            let mut w16_u32 = S1StateW16::new(g.num_nodes(), &seeds16);
            let mut w16_csr = S1StateW16::new(g.num_nodes(), &seeds16);
            w16_u16.step_sweeps(&s1_u16, 15, 2.75_f64.to_radians());
            w16_u32.step_sweeps(&s1_u32, 15, 2.75_f64.to_radians());
            w16_csr.step_sweeps(&s1_csr, 15, 2.75_f64.to_radians());
            for i in 0..g.num_nodes() {
                assert_eq!(w16_u16.phases[i].0, w16_u32.phases[i].0);
                assert_eq!(w16_u16.phases[i].0, w16_csr.phases[i].0);
            }
        }
    }

    #[test]
    fn node_outer_s1_state_init_matches_per_lane_rng_streams() {
        let n = 257usize;
        let dist = Uniform::new(0.0_f64, 2.0 * std::f64::consts::PI).unwrap();

        let seeds8: [u64; 8] = std::array::from_fn(|k| 0xA5A5_0000 + k as u64 * 17);
        let st8 = S1StateW8::new(n, &seeds8);
        for (lane, &seed) in seeds8.iter().enumerate() {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            for phase in &st8.phases[..n] {
                assert_eq!(phase.0[lane], rad_to_u16(dist.sample(&mut rng)));
            }
        }

        let seeds16: [u64; 16] = std::array::from_fn(|k| 0x5A5A_0000 + k as u64 * 31);
        let st16 = S1StateW16::new(n, &seeds16);
        for (lane, &seed) in seeds16.iter().enumerate() {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            for phase in &st16.phases[..n] {
                assert_eq!(phase.0[lane], rad_to_u16(dist.sample(&mut rng)));
            }
        }
    }

    #[test]
    fn branchless_csr_ring_accumulation_matches_scalar_with_wraparound_and_i8_extremes() {
        let n = 600usize;
        let mut edges: Vec<(u32, u32, i32)> = Vec::new();
        let weight_palette = [i8::MIN, -127, -53, -1, 0, 1, 7, 64, i8::MAX];
        for v in 1..n {
            if v == n - 1 {
                continue;
            }
            let w = i32::from(weight_palette[v % weight_palette.len()]);
            edges.push((0u32, v as u32, w));
        }
        for u in 1..(n - 2) {
            let v = u + 1;
            let w = i32::from(weight_palette[(u * 3) % weight_palette.len()]);
            edges.push((u as u32, v as u32, w));
        }

        let g = Graph::from_edges_csr(n, edges.clone()).unwrap();
        let vc = VertexColoring::compute(&g);
        let s1_csr = S1ColorGraph::from_graph(&g, &vc);
        assert!(matches!(s1_csr.storage, S1ColorStorage::CsrI8 { .. }));

        let S1ColorStorage::CsrI8 {
            colors,
            offsets,
            nbr_idx,
            nbr_w,
        } = &s1_csr.storage
        else {
            unreachable!()
        };

        let seeds16: [u64; 16] = std::array::from_fn(|k| 9000 + k as u64);
        let seeds8: [u64; 8] = std::array::from_fn(|k| seeds16[k]);

        for step_u16 in [1u16, 257, 13_579, 32_768, 65_535] {
            let mut st8 = S1StateW8::new(n, &seeds8);
            let mut ref8: Vec<[u16; 8]> = st8.phases.iter().map(|p| p.0).collect();
            let mut st16 = S1StateW16::new(n, &seeds16);
            let mut ref16: Vec<[u16; 16]> = st16.phases.iter().map(|p| p.0).collect();

            for idxs in colors {
                color_step_csr_w8(
                    &mut st8.phases,
                    ColorClassRef::Slice(idxs),
                    offsets,
                    nbr_idx,
                    nbr_w,
                    step_u16,
                );
                color_step_csr_w16(
                    &mut st16.phases,
                    ColorClassRef::Slice(idxs),
                    offsets,
                    nbr_idx,
                    nbr_w,
                    step_u16,
                );

                for &u in idxs {
                    let i = u as usize;
                    let lo = offsets[i] as usize;
                    let hi = offsets[i + 1] as usize;
                    let pi8 = ref8[i];
                    let mut out8 = pi8;
                    for e in lo..hi {
                        let j = nbr_idx[e] as usize;
                        let w = nbr_w[e];
                        let mag = step_u16.wrapping_mul(w.unsigned_abs() as u16);
                        let wp = if w < 0 { mag.wrapping_neg() } else { mag };
                        let wn = wp.wrapping_neg();
                        let pj = ref8[j];
                        for lane in 0..8 {
                            let diff = pj[lane].wrapping_sub(pi8[lane]);
                            out8[lane] =
                                out8[lane].wrapping_add(if (diff as i16) < 0 { wp } else { wn });
                        }
                    }
                    ref8[i] = out8;

                    let pi16 = ref16[i];
                    let mut out16 = pi16;
                    for e in lo..hi {
                        let j = nbr_idx[e] as usize;
                        let w = nbr_w[e];
                        let mag = step_u16.wrapping_mul(w.unsigned_abs() as u16);
                        let wp = if w < 0 { mag.wrapping_neg() } else { mag };
                        let wn = wp.wrapping_neg();
                        let pj = ref16[j];
                        for lane in 0..16 {
                            let diff = pj[lane].wrapping_sub(pi16[lane]);
                            out16[lane] =
                                out16[lane].wrapping_add(if (diff as i16) < 0 { wp } else { wn });
                        }
                    }
                    ref16[i] = out16;
                }
            }

            for i in 0..n {
                assert_eq!(st8.phases[i].0, ref8[i]);
                assert_eq!(st16.phases[i].0, ref16[i]);
                assert_eq!(st8.phases[i].0, st16.phases[i].0[..8]);
            }
        }

        let fields: Vec<i32> = (0..n)
            .map(|i| match i % 5 {
                0 => 127,
                1 => -127,
                2 => 0,
                3 => 37,
                _ => -19,
            })
            .collect();
        let gf = Graph::from_edges_and_fields(n, edges, fields).unwrap();
        let vcf = VertexColoring::compute(&gf);
        let s1_fast = S1ColorGraph::from_graph(&gf, &vcf);
        let s1_ref = S1ColorGraph::from_graph_force_i64_fallback(&gf, &vcf);
        assert!(s1_fast.is_csr_field_i32_fast());
        assert!(!s1_ref.is_csr_field_i32_fast());

        let mut f8_fast = S1StateW8::new(n, &seeds8);
        let mut f8_ref = S1StateW8::new(n, &seeds8);
        let mut f16_fast = S1StateW16::new(n, &seeds16);
        let mut f16_ref = S1StateW16::new(n, &seeds16);
        f8_fast.step_sweeps(&s1_fast, 5, 11.25_f64.to_radians());
        f8_ref.step_sweeps(&s1_ref, 5, 11.25_f64.to_radians());
        f16_fast.step_sweeps(&s1_fast, 5, 11.25_f64.to_radians());
        f16_ref.step_sweeps(&s1_ref, 5, 11.25_f64.to_radians());
        for i in 0..n {
            assert_eq!(f8_fast.phases[i].0, f8_ref.phases[i].0);
            assert_eq!(f16_fast.phases[i].0, f16_ref.phases[i].0);
            assert_eq!(f8_fast.phases[i].0, f16_fast.phases[i].0[..8]);
        }
    }

    #[test]
    fn bits_only_alignment_and_fill_lane_match_full_unpack_w8_and_w16() {
        let (n, raw_edges) = generate_torus_edges(TorusDim::D2, 9, 41).unwrap();
        assert_ne!(n % 64, 0);
        let g = Graph::from_edges(n, raw_edges.clone()).unwrap();
        let vc = VertexColoring::compute(&g);
        let s1g = S1ColorGraph::from_graph(&g, &vc);

        let fields: Vec<i32> = (0..n).map(|i| ((i % 7) as i32) - 3).collect();
        let gf = Graph::from_edges_and_fields(n, raw_edges, fields).unwrap();

        let seeds8: [u64; 8] = std::array::from_fn(|k| 1200 + k as u64);
        let mut st8 = S1StateW8::new(n, &seeds8);
        let mut st8_ref = S1StateW8::new(n, &seeds8);
        let lane_vals: Vec<u16> = (0..n).map(|i| ((i * 257) & 0xFFFF) as u16).collect();
        st8.fill_lane(3, |i| lane_vals[i]);
        let mut tmp8: Vec<Vec<u16>> = (0..8).map(|_| vec![0u16; n]).collect();
        {
            let mut dst: Vec<&mut [u16]> = tmp8.iter_mut().map(|v| v.as_mut_slice()).collect();
            st8_ref.unpack_into(&mut dst);
        }
        tmp8[3].copy_from_slice(&lane_vals);
        let refs8: Vec<&[u16]> = tmp8.iter().map(|v| v.as_slice()).collect();
        st8_ref.pack_from(&refs8);
        for i in 0..n {
            assert_eq!(st8.phases[i].0, st8_ref.phases[i].0);
        }

        st8.step_sweeps(&s1g, 10, 2.5_f64.to_radians());

        let mut p8: Vec<Vec<u16>> = (0..8).map(|_| vec![0u16; n]).collect();
        let mut b8_full: Vec<Vec<u64>> = (0..8).map(|_| vec![0u64; g.num_words()]).collect();
        let mut b8_ro: Vec<Vec<u64>> = (0..8).map(|_| vec![0u64; g.num_words()]).collect();
        let mut b8_port: Vec<Vec<u64>> = (0..8).map(|_| vec![0u64; g.num_words()]).collect();
        let mut p8_arr: [&mut [u16]; 8] = p8
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut b8f_arr: [&mut [u64]; 8] = b8_full
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut b8r_arr: [&mut [u64]; 8] = b8_ro
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut b8p_arr: [&mut [u64]; 8] = b8_port
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();

        let cuts8_full = st8.align_and_binarize_bisector64(&g, &mut p8_arr, &mut b8f_arr);
        for bits in b8r_arr.iter_mut() {
            bits.fill(u64::MAX);
        }
        for bits in b8p_arr.iter_mut() {
            bits.fill(u64::MAX);
        }
        let cuts8_ro = st8.align_and_binarize_bisector64_bits_only(&g, &mut b8r_arr);
        let (cuts8_port, thetas8_port) = bisector64_best_w8_portable(&st8.phases, g.edges());
        rotate_binarize_w8_portable(&st8.phases, thetas8_port, &mut b8p_arr);
        assert_eq!(cuts8_full, cuts8_ro);
        assert_eq!(cuts8_full, cuts8_port);
        assert_eq!(b8f_arr, b8r_arr);
        assert_eq!(b8f_arr, b8p_arr);

        let obj8_full = st8.unpack_and_binarize_pinned_axis(&gf, &mut p8_arr, &mut b8f_arr);
        for bits in b8r_arr.iter_mut() {
            bits.fill(u64::MAX);
        }
        for bits in b8p_arr.iter_mut() {
            bits.fill(u64::MAX);
        }
        let obj8_ro = st8.binarize_pinned_axis_bits_only(&gf, &mut b8r_arr);
        binarize_pinned_w8_portable(&st8.phases, &mut b8p_arr);
        let obj8_port = pinned_axis_obj_w8_portable(&st8.phases, &gf);
        assert_eq!(obj8_full, obj8_ro);
        assert_eq!(obj8_full, obj8_port);
        assert_eq!(b8_full, b8_ro);
        assert_eq!(b8_full, b8_port);

        let seeds16: [u64; 16] = std::array::from_fn(|k| 1400 + k as u64);
        let mut st16 = S1StateW16::new(n, &seeds16);
        let mut st16_ref = S1StateW16::new(n, &seeds16);
        st16.fill_lane(11, |i| lane_vals[i]);
        let mut tmp16: Vec<Vec<u16>> = (0..16).map(|_| vec![0u16; n]).collect();
        {
            let mut dst: Vec<&mut [u16]> = tmp16.iter_mut().map(|v| v.as_mut_slice()).collect();
            st16_ref.unpack_into(&mut dst);
        }
        tmp16[11].copy_from_slice(&lane_vals);
        let refs16: Vec<&[u16]> = tmp16.iter().map(|v| v.as_slice()).collect();
        st16_ref.pack_from(&refs16);
        for i in 0..n {
            assert_eq!(st16.phases[i].0, st16_ref.phases[i].0);
        }

        st16.step_sweeps(&s1g, 10, 2.5_f64.to_radians());

        let mut p16: Vec<Vec<u16>> = (0..16).map(|_| vec![0u16; n]).collect();
        let mut b16_full: Vec<Vec<u64>> = (0..16).map(|_| vec![0u64; g.num_words()]).collect();
        let mut b16_ro: Vec<Vec<u64>> = (0..16).map(|_| vec![0u64; g.num_words()]).collect();
        let mut b16_port: Vec<Vec<u64>> = (0..16).map(|_| vec![0u64; g.num_words()]).collect();
        let mut p16_arr: [&mut [u16]; 16] = p16
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut b16f_arr: [&mut [u64]; 16] = b16_full
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut b16r_arr: [&mut [u64]; 16] = b16_ro
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut b16p_arr: [&mut [u64]; 16] = b16_port
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();

        let cuts16_full = st16.align_and_binarize_bisector64(&g, &mut p16_arr, &mut b16f_arr);
        for bits in b16r_arr.iter_mut() {
            bits.fill(u64::MAX);
        }
        for bits in b16p_arr.iter_mut() {
            bits.fill(u64::MAX);
        }
        let cuts16_ro = st16.align_and_binarize_bisector64_bits_only(&g, &mut b16r_arr);
        let (cuts16_port, thetas16_port) = bisector64_best_w16_portable(&st16.phases, g.edges());
        rotate_binarize_w16_portable(&st16.phases, thetas16_port, &mut b16p_arr);
        assert_eq!(cuts16_full, cuts16_ro);
        assert_eq!(cuts16_full, cuts16_port);
        assert_eq!(b16f_arr, b16r_arr);
        assert_eq!(b16f_arr, b16p_arr);

        let obj16_full = st16.unpack_and_binarize_pinned_axis(&gf, &mut p16_arr, &mut b16f_arr);
        for bits in b16r_arr.iter_mut() {
            bits.fill(u64::MAX);
        }
        for bits in b16p_arr.iter_mut() {
            bits.fill(u64::MAX);
        }
        let obj16_ro = st16.binarize_pinned_axis_bits_only(&gf, &mut b16r_arr);
        binarize_pinned_w16_portable(&st16.phases, &mut b16p_arr);
        let obj16_port = pinned_axis_obj_w16_portable(&st16.phases, &gf);
        assert_eq!(obj16_full, obj16_ro);
        assert_eq!(obj16_full, obj16_port);
        assert_eq!(b16_full, b16_ro);
        assert_eq!(b16_full, b16_port);

        let n_small = 33usize;
        let e_small: Vec<(u32, u32, i32)> = (0..n_small)
            .map(|i| (i as u32, ((i + 1) % n_small) as u32, if i % 2 == 0 { 1 } else { -1 }))
            .collect();
        let g_small = Graph::from_edges_csr(n_small, e_small.clone()).unwrap();
        let gf_small = Graph::from_edges_and_fields(
            n_small,
            e_small,
            (0..n_small).map(|i| (i % 3) as i32 - 1).collect(),
        )
        .unwrap();
        let st8_sm = S1StateW8::new(n_small, &seeds8);
        let mut ps8: Vec<Vec<u16>> = (0..8).map(|_| vec![0u16; n_small]).collect();
        let mut bs8f: Vec<Vec<u64>> = (0..8).map(|_| vec![0u64; 1]).collect();
        let mut bs8r: Vec<Vec<u64>> = (0..8).map(|_| vec![u64::MAX; 1]).collect();
        let mut ps8_arr: [&mut [u16]; 8] = ps8
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut bs8f_arr: [&mut [u64]; 8] = bs8f
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut bs8r_arr: [&mut [u64]; 8] = bs8r
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        assert_eq!(
            st8_sm.align_and_binarize_bisector64(&g_small, &mut ps8_arr, &mut bs8f_arr),
            st8_sm.align_and_binarize_bisector64_bits_only(&g_small, &mut bs8r_arr)
        );
        assert_eq!(bs8f_arr, bs8r_arr);
        for bits in bs8r_arr.iter_mut() {
            bits.fill(u64::MAX);
        }
        assert_eq!(
            st8_sm.unpack_and_binarize_pinned_axis(&gf_small, &mut ps8_arr, &mut bs8f_arr),
            st8_sm.binarize_pinned_axis_bits_only(&gf_small, &mut bs8r_arr)
        );
        assert_eq!(bs8f_arr, bs8r_arr);

        let st16_sm = S1StateW16::new(n_small, &seeds16);
        let mut ps16: Vec<Vec<u16>> = (0..16).map(|_| vec![0u16; n_small]).collect();
        let mut bs16f: Vec<Vec<u64>> = (0..16).map(|_| vec![0u64; 1]).collect();
        let mut bs16r: Vec<Vec<u64>> = (0..16).map(|_| vec![u64::MAX; 1]).collect();
        let mut ps16_arr: [&mut [u16]; 16] = ps16
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut bs16f_arr: [&mut [u64]; 16] = bs16f
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let mut bs16r_arr: [&mut [u64]; 16] = bs16r
            .iter_mut()
            .map(|v| v.as_mut_slice())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        assert_eq!(
            st16_sm.align_and_binarize_bisector64(&g_small, &mut ps16_arr, &mut bs16f_arr),
            st16_sm.align_and_binarize_bisector64_bits_only(&g_small, &mut bs16r_arr)
        );
        assert_eq!(bs16f_arr, bs16r_arr);
        for bits in bs16r_arr.iter_mut() {
            bits.fill(u64::MAX);
        }
        assert_eq!(
            st16_sm.unpack_and_binarize_pinned_axis(&gf_small, &mut ps16_arr, &mut bs16f_arr),
            st16_sm.binarize_pinned_axis_bits_only(&gf_small, &mut bs16r_arr)
        );
        assert_eq!(bs16f_arr, bs16r_arr);
    }

    #[test]
    fn deg4_ref_matches_owned_u16_and_u32_for_indexed_and_contiguous_colorings() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 16, 404).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        assert!(matches!(g.adj(), Adjacency::UnitDeg4(_)));
        let vc = VertexColoring::compute(&g);
        let (g_rcm, _map) = g.clone().into_reordered_color_contiguous_rcm_guarded(&vc);
        let vc_rcm_indexed = VertexColoring::compute(&g_rcm);
        let vc_rcm_ranges = vc.to_rcm_contiguous_ranges(g_rcm.graph_id());
        assert!(vc_rcm_ranges.is_stored_contiguous());
        assert!(vc_rcm_ranges.heap_bytes() < vc_rcm_indexed.heap_bytes());

        let seeds8: [u64; 8] = std::array::from_fn(|k| 100 + k as u64);
        let seeds16: [u64; 16] = std::array::from_fn(|k| 200 + k as u64);
        let alpha = 2.5_f64.to_radians();

        for (graph, vc_idx, vc_rng) in [
            (&g_rcm, &vc_rcm_indexed, &vc_rcm_ranges),
            (&g, &vc, &vc),
        ] {
            let owned_u16 = S1ColorGraph::from_graph(graph, vc_idx);
            let owned_u32 = S1ColorGraph::from_graph_force_u32(graph, vc_idx);
            let borrowed = S1ColorGraph::from_graph_ref(graph, vc_rng);
            assert!(borrowed.is_borrowed());
            assert!(!borrowed.is_borrowed_csr());
            assert_eq!(borrowed.heap_bytes(), 0);
            assert!(owned_u16.heap_bytes() > 0);
            assert!(owned_u32.heap_bytes() > 0);
            assert_eq!(borrowed.num_colors(), owned_u16.num_colors());

            let nn = graph.num_nodes();
            let mut a8 = S1StateW8::new(nn, &seeds8);
            let mut b8 = S1StateW8::new(nn, &seeds8);
            let mut c8 = S1StateW8::new(nn, &seeds8);
            let mut d8 = S1StateW8::new(nn, &seeds8);
            a8.step_sweeps(&owned_u16, 20, alpha);
            b8.step_sweeps(&owned_u32, 20, alpha);
            c8.step_sweeps_with_graph(&borrowed, graph, vc_idx, 20, alpha);
            d8.step_sweeps_with_graph(&borrowed, graph, vc_rng, 20, alpha);
            let p_a: Vec<[u16; 8]> = a8.phases.iter().map(|p| p.0).collect();
            let p_b: Vec<[u16; 8]> = b8.phases.iter().map(|p| p.0).collect();
            let p_c: Vec<[u16; 8]> = c8.phases.iter().map(|p| p.0).collect();
            let p_d: Vec<[u16; 8]> = d8.phases.iter().map(|p| p.0).collect();
            assert_eq!(p_a, p_b);
            assert_eq!(p_a, p_c);
            assert_eq!(p_a, p_d);

            let mut a16 = S1StateW16::new(nn, &seeds16);
            let mut b16 = S1StateW16::new(nn, &seeds16);
            let mut c16 = S1StateW16::new(nn, &seeds16);
            let mut d16 = S1StateW16::new(nn, &seeds16);
            a16.step_sweeps(&owned_u16, 20, alpha);
            b16.step_sweeps(&owned_u32, 20, alpha);
            c16.step_sweeps_with_graph(&borrowed, graph, vc_idx, 20, alpha);
            d16.step_sweeps_with_graph(&borrowed, graph, vc_rng, 20, alpha);
            let q_a: Vec<[u16; 16]> = a16.phases.iter().map(|p| p.0).collect();
            let q_b: Vec<[u16; 16]> = b16.phases.iter().map(|p| p.0).collect();
            let q_c: Vec<[u16; 16]> = c16.phases.iter().map(|p| p.0).collect();
            let q_d: Vec<[u16; 16]> = d16.phases.iter().map(|p| p.0).collect();
            assert_eq!(q_a, q_b);
            assert_eq!(q_a, q_c);
            assert_eq!(q_a, q_d);
        }
    }

    #[test]
    fn deg4_ref_edge_cases_empty_and_non_mult4_and_empty_class() {
        let g_empty = Graph::from_edges(0, Vec::new()).unwrap();
        let vc_empty = VertexColoring::from_contiguous_ranges(g_empty.graph_id(), 0, true, vec![]);
        let s1_empty = S1ColorGraph::from_graph_ref(&g_empty, &vc_empty);
        assert!(s1_empty.is_borrowed());
        assert_eq!(s1_empty.heap_bytes(), 0);
        let mut st8_e = S1StateW8::new(0, &[1; 8]);
        st8_e.step_sweeps_with_graph(&s1_empty, &g_empty, &vc_empty, 4, 0.1);

        let (n6, e6) = generate_torus_edges(TorusDim::D2, 6, 808).unwrap();
        let g6 = Graph::from_edges(n6, e6).unwrap();
        let (g6_rcm, _) = g6.reorder_color_contiguous_rcm();
        let vc6_idx = VertexColoring::compute(&g6_rcm);
        let vc6_empty_mid = VertexColoring::from_contiguous_ranges(
            g6_rcm.graph_id(),
            n6,
            true,
            vec![(0, 18), (18, 0), (18, 18)],
        );
        let owned = S1ColorGraph::from_graph(&g6_rcm, &vc6_idx);
        let borrowed = S1ColorGraph::from_graph_ref(&g6_rcm, &vc6_empty_mid);
        let mut a8 = S1StateW8::new(n6, &[7; 8]);
        let mut b8 = S1StateW8::new(n6, &[7; 8]);
        a8.step_sweeps(&owned, 8, 2.0_f64.to_radians());
        b8.step_sweeps_with_graph(&borrowed, &g6_rcm, &vc6_empty_mid, 8, 2.0_f64.to_radians());
        let pa: Vec<[u16; 8]> = a8.phases.iter().map(|p| p.0).collect();
        let pb: Vec<[u16; 8]> = b8.phases.iter().map(|p| p.0).collect();
        assert_eq!(pa, pb);
    }

    #[test]
    #[should_panic(expected = "step_sweeps_with_graph")]
    fn deg4_ref_step_sweeps_without_graph_panics() {
        let (n, e) = generate_torus_edges(TorusDim::D2, 6, 809).unwrap();
        let g = Graph::from_edges(n, e).unwrap();
        let vc = VertexColoring::compute(&g);
        let s1_ref = S1ColorGraph::from_graph_ref(&g, &vc);
        let mut st8 = S1StateW8::new(n, &[1; 8]);
        st8.step_sweeps(&s1_ref, 1, 0.1);
    }

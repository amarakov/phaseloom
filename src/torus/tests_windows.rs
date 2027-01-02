use super::windows::*;
use crate::graph::{generate_torus_edges, Graph, TorusDim};
use warpblossom::{BoundaryMode, SolverConfig, Topology, WarmState, WarpBlossomSolver, WeightMode};
    use super::*;
        use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn random_rect_torus(width: usize, height: usize, seed: u64) -> Graph {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let n = width * height;
        let mut edges = Vec::with_capacity(2 * n);
        for y in 0..height {
            let ny = (y + 1) % height;
            for x in 0..width {
                let nx = (x + 1) % width;
                let u = y * width + x;
                let r = y * width + nx;
                let d = ny * width + x;
                for v in [r, d] {
                    let w = if rng.random_bool(0.5) { 1i32 } else { -1i32 };
                    let (a, b) = if u < v {
                        (u as u32, v as u32)
                    } else {
                        (v as u32, u as u32)
                    };
                    edges.push((a, b, w));
                }
            }
        }
        Graph::from_edges(n, edges).unwrap()
    }

    fn brute_force_window_opt(
        graph: &Graph,
        width: usize,
        height: usize,
        base_spins: &[u64],
        x0: usize,
        y0: usize,
    ) -> i64 {
        let iw = width - 2;
        let ih = height - 2;
        let k = iw * ih;
        assert!(k <= 12);
        let ax = x0 % width;
        let ay = y0 % height;
        let mut interior_nodes = Vec::with_capacity(k);
        for iy in 0..ih {
            let ty = (ay + 2 + iy) % height;
            for ix in 0..iw {
                let tx = (ax + 2 + ix) % width;
                interior_nodes.push(ty * width + tx);
            }
        }
        let mut best = i64::MIN;
        let mut trial = base_spins.to_vec();
        for mask in 0u32..(1u32 << k) {
            for (bit_idx, &u) in interior_nodes.iter().enumerate() {
                set_spin_bit(&mut trial, u, ((mask >> bit_idx) & 1) != 0);
            }
            let c = graph.calculate_cut_bits(&trial);
            if c > best {
                best = c;
            }
        }
        best
    }

    fn is_frozen(width: usize, height: usize, x0: usize, y0: usize, u: usize) -> bool {
        let x = u % width;
        let y = u / width;
        let ax = x0 % width;
        let ay = y0 % height;
        x == ax || x == (ax + 1) % width || y == ay || y == (ay + 1) % height
    }

    #[test]
    fn exact_brute_force_window_optimality_on_4x4_and_6x4_tori() {
        for &(width, height, base_seed) in &[(4usize, 4usize, 100u64), (6usize, 4usize, 200u64)] {
            for case in 0..20u64 {
                let g = random_rect_torus(width, height, base_seed + case);
                let mut rng = ChaCha8Rng::seed_from_u64(base_seed * 100 + case + 7);
                let mut init_spins = vec![0u64; g.num_words()];
                for u in 0..g.num_nodes() {
                    set_spin_bit(&mut init_spins, u, rng.random_bool(0.5));
                }
                let x0 = rng.random_range(0..width);
                let y0 = rng.random_range(0..height);

                let expected = brute_force_window_opt(&g, width, height, &init_spins, x0, y0);
                let res = solve_planar_window(&g, &init_spins, x0, y0).unwrap();

                assert_eq!(res.anchor, (x0, y0));
                assert_eq!(res.cut, g.calculate_cut_bits(&res.spins));
                assert!(res.cut >= res.old_cut);
                assert_eq!(res.cut, expected);
                for u in 0..g.num_nodes() {
                    if is_frozen(width, height, x0, y0, u) {
                        assert_eq!(get_spin_bit(&res.spins, u), get_spin_bit(&init_spins, u));
                    }
                }
            }
        }
    }

    #[test]
    fn kw_windows_are_monotonic_valid_and_bounded_on_16x16_and_20x20_tori() {
        for &(side, base_seed) in &[(16usize, 1000u64), (20usize, 2000u64)] {
            for case in 0..10u64 {
                let (n, edges) = generate_torus_edges(TorusDim::D2, side, base_seed + case).unwrap();
                let g = Graph::from_edges(n, edges).unwrap();
                let res = solve_kw_certified_torus(&g, 1, base_seed + case, 4)
                    .unwrap()
                    .unwrap();

                assert_eq!(res.width, side);
                assert_eq!(res.height, side);
                assert_eq!(res.best_cut, g.calculate_cut_bits(&res.best_bits));
                assert!(res.best_cut >= res.init_cut);
                assert!(res.best_cut <= res.upper_bound);
                assert_eq!(res.certified_optimal, res.best_cut == res.upper_bound);

                let mut prev = res.init_cut;
                for rec in &res.window_records {
                    assert_eq!(rec.cut_before, prev);
                    assert!(rec.cut_after >= rec.cut_before);
                    assert!(rec.cut_after <= res.upper_bound);
                    prev = rec.cut_after;
                }
                assert_eq!(prev, res.best_cut);
            }
        }
    }

    #[test]
    fn kw_window_rejects_small_and_non_torus_graphs() {
        let (n3, e3) = generate_torus_edges(TorusDim::D2, 3, 1).unwrap();
        let g3 = Graph::from_edges(n3, e3).unwrap();
        let spins3 = vec![0u64; g3.num_words()];
        assert!(solve_planar_window(&g3, &spins3, 0, 0).is_err());

        let (n3d, e3d) = generate_torus_edges(TorusDim::D3, 4, 2).unwrap();
        let g3d = Graph::from_edges(n3d, e3d).unwrap();
        let spins3d = vec![0u64; g3d.num_words()];
        assert!(solve_planar_window(&g3d, &spins3d, 0, 0).is_err());
        assert!(solve_kw_certified_torus(&g3d, 1, 0, 4).unwrap().is_none());
    }

    #[test]
    fn solve_kw_from_repair_with_warm_ownership_multi_window_parity() {
        let mut tested_multi_window = 0usize;
        let mut tested_cold_serial_multi_window = 0usize;
        let mut tested_mt_warm = 0usize;
        for &(side, base_seed) in &[(16usize, 3000u64), (24usize, 4000u64)] {
            for offset in 0..32u64 {
                let seed = base_seed + offset;
                let (n, edges) = generate_torus_edges(TorusDim::D2, side, seed).unwrap();
                let g = Graph::from_edges(n, edges).unwrap();
                let (dec, repair, torus_warm) =
                    certify_torus_graph_with_options(&g, 1, seed, true, 1, true)
                        .unwrap()
                        .unwrap();
                if dec.has_direct_witness {
                    let kw0 =
                        solve_kw_from_repair_with_warm(&g, &repair, torus_warm, 4, 1).unwrap();
                    assert!(kw0.certified_direct);
                    assert_eq!(kw0.windows_run, 0);
                    assert_eq!(kw0.best_cut, dec.upper_bound);
                    continue;
                }
                assert!(torus_warm.is_some());

                let warm_res =
                    solve_kw_from_repair_with_warm(&g, &repair, torus_warm, 6, 1).unwrap();
                let cold_res = solve_kw_from_repair_with_warm(&g, &repair, None, 6, 1).unwrap();
                let mt_cold_res = solve_kw_from_repair_with_warm(&g, &repair, None, 6, 2).unwrap();

                assert_eq!(warm_res.upper_bound, dec.upper_bound);
                assert_eq!(warm_res.init_cut, cold_res.init_cut);
                assert_eq!(warm_res.best_cut, g.calculate_cut_bits(&warm_res.best_bits));
                assert_eq!(cold_res.best_cut, g.calculate_cut_bits(&cold_res.best_bits));
                assert_eq!(
                    mt_cold_res.best_cut,
                    g.calculate_cut_bits(&mt_cold_res.best_bits)
                );
                assert!(warm_res.best_cut >= warm_res.init_cut);
                assert!(warm_res.best_cut <= dec.upper_bound);
                assert!(cold_res.best_cut >= cold_res.init_cut);
                assert!(cold_res.best_cut <= dec.upper_bound);
                assert!(mt_cold_res.best_cut <= dec.upper_bound);
                assert_eq!(
                    warm_res.certified_optimal,
                    warm_res.best_cut == dec.upper_bound
                );

                if !warm_res.window_records.is_empty() && !cold_res.window_records.is_empty() {
                    assert_eq!(
                        warm_res.window_records[0].odd_faces,
                        cold_res.window_records[0].odd_faces
                    );
                    assert_eq!(
                        warm_res.window_records[0].repair_cost,
                        cold_res.window_records[0].repair_cost
                    );
                    assert_eq!(
                        warm_res.window_records[0].cut_after,
                        cold_res.window_records[0].cut_after
                    );
                }

                let mut prev = warm_res.init_cut;
                for rec in &warm_res.window_records {
                    assert_eq!(rec.cut_before, prev);
                    assert!(rec.cut_after >= rec.cut_before);
                    assert!(rec.cut_after <= dec.upper_bound);
                    prev = rec.cut_after;
                }
                assert_eq!(prev, warm_res.best_cut);

                let mut prev_cold = cold_res.init_cut;
                for rec in &cold_res.window_records {
                    assert_eq!(rec.cut_before, prev_cold);
                    assert!(rec.cut_after >= rec.cut_before);
                    assert!(rec.cut_after <= dec.upper_bound);
                    prev_cold = rec.cut_after;
                }
                assert_eq!(prev_cold, cold_res.best_cut);

                if cold_res.windows_run >= 2 {
                    tested_cold_serial_multi_window += 1;
                }

                let (dec_mt, repair_mt, torus_warm_mt) =
                    certify_torus_graph_with_options(&g, 1, seed, true, 2, true)
                        .unwrap()
                        .unwrap();
                assert_eq!(dec_mt.upper_bound, dec.upper_bound);
                if !dec_mt.has_direct_witness {
                    assert!(torus_warm_mt.is_some());
                    let mt_warm_res =
                        solve_kw_from_repair_with_warm(&g, &repair_mt, torus_warm_mt, 6, 2)
                            .unwrap();
                    let mt_ref_cold =
                        solve_kw_from_repair_with_warm(&g, &repair_mt, None, 6, 2).unwrap();
                    assert_eq!(mt_warm_res.upper_bound, dec_mt.upper_bound);
                    assert_eq!(mt_warm_res.init_cut, mt_ref_cold.init_cut);
                    assert_eq!(
                        mt_warm_res.best_cut,
                        g.calculate_cut_bits(&mt_warm_res.best_bits)
                    );
                    assert!(mt_warm_res.best_cut >= mt_warm_res.init_cut);
                    assert!(mt_warm_res.best_cut <= dec_mt.upper_bound);
                    if !mt_warm_res.window_records.is_empty()
                        && !mt_ref_cold.window_records.is_empty()
                    {
                        assert_eq!(
                            mt_warm_res.window_records[0].cut_after,
                            mt_ref_cold.window_records[0].cut_after
                        );
                        assert_eq!(
                            mt_warm_res.window_records[0].repair_cost,
                            mt_ref_cold.window_records[0].repair_cost
                        );
                    }
                    tested_mt_warm += 1;
                }

                if warm_res.windows_run >= 2 {
                    tested_multi_window += 1;
                    let grid = TorusWindowGrid::from_graph(&g).unwrap();
                    let topo = Topology::PlanarGrid2D {
                        width: (side - 1) as u32,
                        height: (side - 1) as u32,
                        boundary_mode: BoundaryMode::Free,
                    };
                    let cfg = SolverConfig {
                        parallel_threads: 1,
                        enable_dist1_prematch: true,
                        verify_certificate_debug: cfg!(debug_assertions),
                        ..SolverConfig::default()
                    };
                    let mut solver =
                        WarpBlossomSolver::new(topo, WeightMode::UnitWeight, cfg).unwrap();
                    let mut spins = project_mwpm_seam_spins(&repair, side / 2, side / 2);
                    let mut cur_warm: Option<WarmState> = None;
                    let mut prev_cut = g.calculate_cut_bits(&spins);
                    for win_idx in 0..3 {
                        let (ax, ay) = kw_window_anchor(side, side, win_idx);
                        let (wres, next_warm) = grid
                            .solve_window_with_warm(
                                &g,
                                &spins,
                                ax,
                                ay,
                                &mut solver,
                                cur_warm.take(),
                            )
                            .unwrap();
                        cur_warm = Some(next_warm);
                        assert!(wres.cut >= prev_cut);
                        assert!(wres.cut <= dec.upper_bound);
                        assert_eq!(wres.cut, g.calculate_cut_bits(&wres.spins));
                        prev_cut = wres.cut;
                        spins = wres.spins;
                    }
                    drop(cur_warm);
                    if tested_multi_window >= 2
                        && tested_cold_serial_multi_window >= 2
                        && tested_mt_warm >= 2
                    {
                        break;
                    }
                }
            }
        }
        assert!(tested_multi_window >= 2);
        assert!(tested_cold_serial_multi_window >= 2);
        assert!(tested_mt_warm >= 2);
    }

    #[test]
    fn from_repair_and_solve_window_packed_into_known_old_cut_parity() {
        let g = random_rect_torus(17, 19, 777);
        let (_dec, repair, _warm) =
            certify_torus_graph_with_options(&g, 1, 777, true, 1, false)
                .unwrap()
                .unwrap();

        let grid_g = TorusWindowGrid::from_graph(&g).unwrap();
        let grid_r = TorusWindowGrid::from_repair(&repair).unwrap();
        assert_eq!(grid_g.width(), grid_r.width());
        assert_eq!(grid_g.height(), grid_r.height());
        assert_eq!(grid_g.horiz_prefer_cut, grid_r.horiz_prefer_cut);
        assert_eq!(grid_g.vert_prefer_cut, grid_r.vert_prefer_cut);

        let w = repair.width();
        let h = repair.height();
        let dw = w - 1;
        let ih = h - 2;
        let dh = ih + 1;
        let topo = Topology::PlanarGrid2D {
            width: dw as u32,
            height: (h - 1) as u32,
            boundary_mode: BoundaryMode::Free,
        };
        let cfg = SolverConfig {
            parallel_threads: 1,
            enable_dist1_prematch: true,
            verify_certificate_debug: cfg!(debug_assertions),
            ..SolverConfig::default()
        };
        let mut solver_a = WarpBlossomSolver::new(topo, WeightMode::UnitWeight, cfg).unwrap();
        let mut solver_b = WarpBlossomSolver::new(topo, WeightMode::UnitWeight, cfg).unwrap();

        let mut spins_a = project_mwpm_seam_spins(&repair, w / 2, h / 2);
        let mut spins_b = spins_a.clone();
        let mut eff_a = vec![0u64; (dw * ih).div_ceil(64)];
        let mut eff_b = vec![0u64; (dw * ih).div_ceil(64)];
        let mut face_odd_a = vec![0u64; (dw * dh).div_ceil(64)];
        let mut face_odd_b = vec![0u64; (dw * dh).div_ceil(64)];
        let mut warm_a = None;
        let mut warm_b = None;
        let mut cur_cut = g.calculate_cut_bits(&spins_a);

        for win_idx in 0..3 {
            let (ax, ay) = kw_window_anchor(w, h, win_idx);
            let (step_a, next_a) = solve_window_packed_into(
                w,
                h,
                repair.prefer_cut_h(),
                repair.prefer_cut_v(),
                &mut spins_a,
                &mut eff_a,
                &mut face_odd_a,
                ax,
                ay,
                &mut solver_a,
                warm_a.take(),
                None,
            )
            .unwrap();
            let (step_b, next_b) = solve_window_packed_into(
                w,
                h,
                repair.prefer_cut_h(),
                repair.prefer_cut_v(),
                &mut spins_b,
                &mut eff_b,
                &mut face_odd_b,
                ax,
                ay,
                &mut solver_b,
                warm_b.take(),
                Some(cur_cut),
            )
            .unwrap();
            assert_eq!(step_a.anchor, step_b.anchor);
            assert_eq!(step_a.old_cut, step_b.old_cut);
            assert_eq!(step_a.cut, step_b.cut);
            assert_eq!(step_a.odd_faces, step_b.odd_faces);
            assert_eq!(step_a.repair_cost, step_b.repair_cost);
            assert_eq!(spins_a, spins_b);
            assert_eq!(step_b.cut, g.calculate_cut_bits(&spins_b));
            cur_cut = step_b.cut;
            warm_a = Some(next_a);
            warm_b = Some(next_b);
        }

        let mut bad_h = repair.prefer_cut_h().to_vec();
        bad_h.pop();
        let bad_len_repair = repair.clone().with_test_overrides(
            repair.width(),
            repair.height(),
            bad_h,
            repair.upper_bound(),
            repair.graph_id(),
            true,
        );
        assert!(TorusWindowGrid::from_repair(&bad_len_repair).is_err());

        let overflow_repair = repair.clone().with_test_overrides(
            usize::MAX,
            4,
            repair.prefer_cut_h().to_vec(),
            repair.upper_bound(),
            repair.graph_id(),
            true,
        );
        assert!(TorusWindowGrid::from_repair(&overflow_repair).is_err());

        let (n4, e4) = generate_torus_edges(TorusDim::D2, 4, 1).unwrap();
        let pos_edges: Vec<(u32, u32, i32)> = e4.into_iter().map(|(u, v, _)| (u, v, 1)).collect();
        let all_pos = Graph::from_edges(n4, pos_edges).unwrap();
        let (_, real_pos) = certify_torus_graph(&all_pos, 1, 1, true)
            .unwrap()
            .unwrap();
        let forged_untrusted = real_pos.clone().with_test_overrides(
            4,
            4,
            vec![0xffff],
            0,
            all_pos.graph_id(),
            false,
        );
        assert!(solve_kw_from_repair_with_warm(&all_pos, &forged_untrusted, None, 0, 1).is_err());
        let forged_wrong_id = real_pos.clone().with_test_overrides(
            4,
            4,
            vec![0xffff],
            32,
            all_pos.graph_id().wrapping_add(1),
            true,
        );
        assert!(solve_kw_from_repair_with_warm(&all_pos, &forged_wrong_id, None, 0, 1).is_err());
        let forged_mismatch_bonds = real_pos.with_test_overrides(
            4,
            4,
            vec![0x0000],
            0,
            all_pos.graph_id(),
            true,
        );
        assert!(
            solve_kw_from_repair_with_warm(&all_pos, &forged_mismatch_bonds, None, 0, 1).is_err()
        );
    }

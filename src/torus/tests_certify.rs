use super::matching::*;
use super::windows::solve_kw_from_repair_with_warm;
use crate::graph::{detect_signed_torus_dimensions, generate_torus_edges, Graph, TorusDim};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use warpblossom::NodeId;
    use super::*;
    
    fn small_torus_graph(signs: u32) -> Graph {
        let mut edges = Vec::new();
        for u in 0..9usize {
            let (y, x) = (u / 3, u % 3);
            for v in [3 * y + (x + 1) % 3, 3 * ((y + 1) % 3) + x] {
                let w = if signs & (1 << edges.len()) == 0 {
                    -1i32
                } else {
                    1i32
                };
                let (a, b) = if u < v { (u as u32, v as u32) } else { (v as u32, u as u32) };
                edges.push((a, b, w));
            }
        }
        Graph::from_edges(9, edges).unwrap()
    }

    #[test]
    fn certifier_matches_exact_enumeration_on_3x3_tori() {
        for signs in [0u32, 1, 0x15555, 0x295e, 0x37a94, 0x3ffff] {
            let g = small_torus_graph(signs);
            let mut raw_edges = Vec::new();
            for u in 0..9usize {
                let (y, x) = (u / 3, u % 3);
                for v in [3 * y + (x + 1) % 3, 3 * ((y + 1) % 3) + x] {
                    let w = if signs & (1 << raw_edges.len()) == 0 {
                        -1i8
                    } else {
                        1i8
                    };
                    raw_edges.push((u, v, w));
                }
            }
            let mut best = [i64::MIN; 4];
            for spins in (0u32..512).step_by(2) {
                for (twists, slot) in best.iter_mut().enumerate() {
                    let cut: i64 = raw_edges
                        .iter()
                        .enumerate()
                        .filter(|&(e, &(u, v, _))| {
                            let wrap_x = e % 2 == 0 && u % 3 == 2 && (twists & 1) != 0;
                            let wrap_y = e % 2 == 1 && u / 3 == 2 && (twists & 2) != 0;
                            ((((spins >> u) ^ (spins >> v)) & 1) != 0) ^ wrap_x ^ wrap_y
                        })
                        .map(|(_, &(_, _, w))| i64::from(w))
                        .sum();
                    *slot = (*slot).max(cut);
                }
            }
            let (dec, repair) = certify_torus_graph(&g, 4, 0, false).unwrap().unwrap();
            assert_eq!(dec.upper_bound, *best.iter().max().unwrap());
            let projected = project_mwpm_seam_spins(&repair, 1, 2);
            let proj_cut = g.calculate_cut_bits(&projected);
            assert!(proj_cut <= dec.upper_bound);
            assert!(proj_cut >= dec.upper_bound - 2 * ((repair.width + repair.height) as i64));
            if !repair.winding[0] && !repair.winding[1] {
                assert_eq!(proj_cut, dec.upper_bound);
            }
        }
    }

    #[test]
    fn certifier_returns_none_for_3d_torus() {
        let (n, edges) = generate_torus_edges(TorusDim::D3, 4, 9).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        assert!(certify_torus_graph(&g, 1, 0, true).unwrap().is_none());
    }

    #[test]
    fn certifier_returns_none_for_2d_torus_with_fields() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 4, 9).unwrap();
        let mut fields = vec![0i32; n];
        fields[0] = 1;
        let g = Graph::from_edges_and_fields(n, edges, fields).unwrap();
        assert!(detect_signed_torus_dimensions(&g).is_none());
        assert!(certify_torus_graph(&g, 1, 0, true).unwrap().is_none());
    }

    #[test]
    fn certify_torus_graph_with_options_warm_state_consistency_across_attempts() {
        
        let mut saw_direct_single = false;
        let mut saw_nonzero_single = false;
        let mut saw_multi_found = false;
        let mut saw_multi_unfound = false;

        for seed in 1u64..=64 {
            let (n, edges) = generate_torus_edges(TorusDim::D2, 16, seed).unwrap();
            let g = Graph::from_edges(n, edges).unwrap();

            let (d1_nowarm, _r1_nowarm, w1_nowarm) =
                certify_torus_graph_with_options(&g, 1, seed, true, 1, false)
                    .unwrap()
                    .unwrap();
            assert!(w1_nowarm.is_none());

            let (d1, r1, w1) = certify_torus_graph_with_options(&g, 1, seed, true, 1, true)
                .unwrap()
                .unwrap();
            assert_eq!(d1.upper_bound, d1_nowarm.upper_bound);
            if d1.has_direct_witness {
                assert!(w1.is_none());
                assert!(!r1.winding[0] && !r1.winding[1]);
                saw_direct_single = true;
            } else {
                assert!(w1.is_some());
                assert!(r1.winding[0] || r1.winding[1]);
                let kw_warm = solve_kw_from_repair_with_warm(&g, &r1, w1, 4, 1).unwrap();
                let kw_cold = solve_kw_from_repair_with_warm(&g, &r1, None, 4, 1).unwrap();
                assert_eq!(kw_warm.upper_bound, d1.upper_bound);
                assert_eq!(kw_warm.init_cut, kw_cold.init_cut);
                assert_eq!(kw_warm.best_cut, g.calculate_cut_bits(&kw_warm.best_bits));
                assert!(kw_warm.best_cut <= d1.upper_bound);
                if !kw_warm.window_records.is_empty() && !kw_cold.window_records.is_empty() {
                    assert_eq!(
                        kw_warm.window_records[0].cut_after,
                        kw_cold.window_records[0].cut_after
                    );
                    assert_eq!(
                        kw_warm.window_records[0].repair_cost,
                        kw_cold.window_records[0].repair_cost
                    );
                }
                saw_nonzero_single = true;
            }

            let (dm, rm, wm) = certify_torus_graph_with_options(&g, 4, seed, true, 1, true)
                .unwrap()
                .unwrap();
            assert!(wm.is_none());
            assert_eq!(dm.upper_bound, d1.upper_bound);
            if dm.has_direct_witness {
                saw_multi_found = true;
            } else {
                assert_eq!(dm.attempts.len(), 4);
                let kw_multi = solve_kw_from_repair_with_warm(&g, &rm, wm, 4, 1).unwrap();
                assert_eq!(kw_multi.upper_bound, dm.upper_bound);
                assert_eq!(kw_multi.best_cut, g.calculate_cut_bits(&kw_multi.best_bits));
                assert!(kw_multi.best_cut >= kw_multi.init_cut);
                assert!(kw_multi.best_cut <= dm.upper_bound);
                saw_multi_unfound = true;
            }

            let (dm_all, rm_all, wm_all) =
                certify_torus_graph_with_options(&g, 3, seed, false, 1, true)
                    .unwrap()
                    .unwrap();
            assert!(wm_all.is_none());
            assert_eq!(dm_all.attempts.len(), 3);
            assert_eq!(dm_all.upper_bound, d1.upper_bound);
            assert_eq!(
                dm_all.has_direct_witness,
                !rm_all.winding[0] && !rm_all.winding[1]
            );
            if dm_all.has_direct_witness {
                let bits = project_mwpm_seam_spins(&rm_all, 0, 0);
                assert_eq!(g.calculate_cut_bits(&bits), dm_all.upper_bound);
            }

            if saw_direct_single && saw_nonzero_single && saw_multi_found && saw_multi_unfound {
                break;
            }
        }

        assert!(saw_direct_single);
        assert!(saw_nonzero_single);
        assert!(saw_multi_found);
        assert!(saw_multi_unfound);

        let (n, edges) = generate_torus_edges(TorusDim::D2, 4, 1).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        assert!(certify_torus_graph_with_options(&g, 0, 1, true, 1, true).is_err());

        let mut saw_small_nonzero = false;
        for signs in [0u32, 1, 0x15555, 0x295e, 0x37a94, 0x3ffff] {
            let g3 = small_torus_graph(signs);
            let (d3, _r3, w3) = certify_torus_graph_with_options(&g3, 1, 0, true, 1, true)
                .unwrap()
                .unwrap();
            assert!(w3.is_none());
            if !d3.has_direct_witness {
                saw_small_nonzero = true;
            }
        }
        assert!(saw_small_nonzero);
    }

    #[test]
    fn certify_multi_attempt_no_stop_preserves_first_direct_witness_over_later_nonzero_winding() {
        let mut saw_earlier_direct_then_later_nonzero = false;
        for seed in 1u64..=128 {
            let (n, edges) = generate_torus_edges(TorusDim::D2, 16, seed).unwrap();
            let g = Graph::from_edges(n, edges).unwrap();
            let (dec, repair, warm) =
                certify_torus_graph_with_options(&g, 6, seed, false, 1, true)
                    .unwrap()
                    .unwrap();
            assert!(warm.is_none());
            assert_eq!(dec.attempts.len(), 6);
            assert_eq!(
                dec.has_direct_witness,
                !repair.winding[0] && !repair.winding[1]
            );
            if dec.has_direct_witness {
                let first_idx = dec.first_feasible_try.unwrap() - 1;
                let has_later_nonzero = dec.attempts[(first_idx + 1)..]
                    .iter()
                    .any(|a| a.winding[0] || a.winding[1]);
                let bits = project_mwpm_seam_spins(&repair, 0, 0);
                assert_eq!(g.calculate_cut_bits(&bits), dec.upper_bound);
                let bits_mid = project_mwpm_seam_spins(&repair, 7, 11);
                assert_eq!(g.calculate_cut_bits(&bits_mid), dec.upper_bound);
                if has_later_nonzero {
                    saw_earlier_direct_then_later_nonzero = true;
                    break;
                }
            }
        }
        assert!(saw_earlier_direct_then_later_nonzero);
    }

    #[test]
    fn certify_torus_graph_with_dims_validates_valid_transposed_and_invalid_dims() {
        let w = 6usize;
        let h = 4usize;
        let n = w * h;
        let mut rng = ChaCha8Rng::seed_from_u64(4242);
        let mut edges = Vec::with_capacity(2 * n);
        for y in 0..h {
            let ny = if y + 1 == h { 0 } else { y + 1 };
            for x in 0..w {
                let nx = if x + 1 == w { 0 } else { x + 1 };
                let u = y * w + x;
                for v in [y * w + nx, ny * w + x] {
                    let wt = if rng.random_bool(0.5) { 1i32 } else { -1i32 };
                    let (a, b) = if u < v {
                        (u as u32, v as u32)
                    } else {
                        (v as u32, u as u32)
                    };
                    edges.push((a, b, wt));
                }
            }
        }
        let g = Graph::from_edges(n, edges).unwrap();

        let (dec_auto, rep_auto, _) =
            certify_torus_graph_with_dims(&g, None, 1, 1, true, 1, false)
                .unwrap()
                .unwrap();
        let (dec_valid, rep_valid, _) =
            certify_torus_graph_with_dims(&g, Some((w, h)), 1, 1, true, 1, false)
                .unwrap()
                .unwrap();
        assert_eq!(dec_auto, dec_valid);
        assert_eq!(rep_auto, rep_valid);

        assert!(
            certify_torus_graph_with_dims(&g, Some((h, w)), 1, 1, true, 1, false)
                .unwrap()
                .is_none()
        );
        assert!(
            certify_torus_graph_with_dims(&g, Some((w + 1, h)), 1, 1, true, 1, false)
                .unwrap()
                .is_none()
        );
        assert!(
            certify_torus_graph_with_dims(&g, Some((2, 12)), 1, 1, true, 1, false)
                .unwrap()
                .is_none()
        );
        assert!(
            certify_torus_graph_with_dims(&g, Some((usize::MAX, 2)), 1, 1, true, 1, false)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn verify_matches_graph_accepts_matching_csr_and_rejects_mismatch() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 4, 19).unwrap();
        let g_csr = Graph::from_edges_csr(n, edges.clone()).unwrap();
        let g_unit = Graph::from_edges(n, edges).unwrap();
        assert!(!g_csr.uses_unit_deg4_storage());
        assert!(g_unit.uses_unit_deg4_storage());

        let (dec_csr, rep_csr) = certify_torus_graph(&g_csr, 1, 19, true).unwrap().unwrap();
        let (dec_unit, _rep_unit) = certify_torus_graph(&g_unit, 1, 19, true).unwrap().unwrap();
        assert_eq!(dec_csr, dec_unit);
        assert!(rep_csr.verify_matches_graph(&g_csr).is_ok());
        assert!(rep_csr.verify_matches_graph(&g_unit).is_err());

        let mut flipped_h = rep_csr.prefer_cut_h().to_vec();
        flipped_h[0] ^= 1;
        let bad = rep_csr.clone().with_test_overrides(
            rep_csr.width(),
            rep_csr.height(),
            flipped_h,
            rep_csr.upper_bound(),
            rep_csr.graph_id(),
            true,
        );
        assert!(bad.verify_matches_graph(&g_csr).is_err());
    }

    #[test]
    fn shift_defects_linear_matches_sorted_reference_across_all_shifts() {
        let mut scratch = Vec::new();
        for &(w, h, seed) in &[
            (3usize, 3usize, 1u64),
            (4usize, 5usize, 2u64),
            (5usize, 4usize, 3u64),
            (7usize, 9usize, 4u64),
            (8usize, 6usize, 5u64),
        ] {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let n = w * h;
            let mut defects = Vec::new();
            for u in 0..n {
                if rng.random_bool(0.45) {
                    defects.push(NodeId(u as u32));
                }
            }
            for sy in 0..h {
                for sx in 0..w {
                    let mut expected = Vec::with_capacity(defects.len());
                    for &node in &defects {
                        let f = node.index();
                        let fy0 = f / w;
                        let fx0 = f - fy0 * w;
                        let fx = (fx0 + sx) % w;
                        let fy = (fy0 + sy) % h;
                        expected.push(NodeId((fy * w + fx) as u32));
                    }
                    expected.sort_unstable();
                    shift_defects_linear_into(&defects, w, h, sx, sy, &mut scratch);
                    assert_eq!(
                        scratch, expected,
                        "shift mismatch on {}x{} shift ({}, {})",
                        w, h, sx, sy
                    );
                }
            }
        }
        let empty: Vec<NodeId> = Vec::new();
        shift_defects_linear_into(&empty, 5, 7, 3, 4, &mut scratch);
        assert!(scratch.is_empty());
    }

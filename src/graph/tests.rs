    use super::*;
    use super::gset::load_gset_reader_with_cap;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;
    use std::io::Cursor;

    fn verify_valid_vertex_coloring(graph: &Graph, vc: &VertexColoring) {
        let mut assigned = vec![u32::MAX; graph.num_nodes()];
        for (c, verts) in vc.colors().iter().enumerate() {
            for w in verts.windows(2) {
                assert!(w[0] < w[1]);
            }
            for &u in verts {
                assert_eq!(assigned[u as usize], u32::MAX);
                assigned[u as usize] = c as u32;
            }
        }
        assert!(assigned.iter().all(|&c| c != u32::MAX));
        for &(u, v, _) in graph.edges() {
            assert_ne!(assigned[u as usize], assigned[v as usize]);
        }
    }

    #[test]
    fn streaming_gset_parser_validates_strictly() {
        let good = "\n 4 4 \n1 2 1\n2 3 -1\n3 4 2\n4 1 -2\n\n";
        let g = load_gset_reader(Cursor::new(good), "good").unwrap();
        assert_eq!(g.num_nodes(), 4);
        assert_eq!(g.num_edges(), 4);
        assert!(!g.unit_weights());
        assert!(!g.has_fields());
        assert!(g.weights_fit_i8());
        assert_eq!(g.weight_min(), -2);
        assert_eq!(g.weight_max(), 2);

        let with_field = "3 3\n1 2 1000\n2 2 -250\n2 2 50\n";
        let gf = load_gset_reader(Cursor::new(with_field), "with_field").unwrap();
        assert_eq!(gf.num_nodes(), 3);
        assert_eq!(gf.num_edges(), 1);
        assert!(gf.has_fields());
        assert!(!gf.weights_fit_i8());
        assert_eq!(gf.nonzero_fields(), 1);
        assert_eq!(gf.field_at(0), 0);
        assert_eq!(gf.field_at(1), -200);
        assert_eq!(gf.field_at(2), 0);
        assert_eq!(gf.field_min(), -200);
        assert_eq!(gf.field_max(), 0);
        assert_eq!(gf.calculate_cut_bits(&[0b001]), 2 * 1000 - 200);
        assert_eq!(gf.calculate_cut_bits(&[0b010]), 2 * 1000 + 200);
        assert_eq!(gf.calculate_cut_bits(&[0b000]), -200);
        assert_eq!(gf.calculate_cut_bits(&[0b011]), 200);
        assert_eq!(gf.ising_energy_from_objective(gf.calculate_cut_bits(&[0b001])), -800);
        assert_eq!(gf.ising_energy_from_objective(gf.calculate_cut_bits(&[0b010])), -1200);
        assert_eq!(gf.ising_energy_from_objective(gf.calculate_cut_bits(&[0b000])), 1200);
        assert_eq!(gf.ising_energy_from_objective(gf.calculate_cut_bits(&[0b011])), 800);

        let dup = "3 2\n1 2 1\n2 1 -1\n";
        assert!(load_gset_reader(Cursor::new(dup), "dup").is_err());

        let oob = "3 1\n1 4 1\n";
        assert!(load_gset_reader(Cursor::new(oob), "oob").is_err());

        let overflow_w = "3 1\n1 2 3000000000\n";
        assert!(load_gset_reader(Cursor::new(overflow_w), "overflow_w").is_err());

        assert!(Graph::from_edges(3, vec![(1, 1, 1)]).is_err());
    }

    #[test]
    fn vertex_coloring_handles_bipartite_and_odd_torus() {
        let (n_even, e_even) = generate_torus_edges(TorusDim::D2, 6, 42).unwrap();
        let g_even = Graph::from_edges(n_even, e_even).unwrap();
        assert!(matches!(g_even.adj(), Adjacency::UnitDeg4(_)));
        let vc_even = VertexColoring::compute(&g_even);
        assert!(vc_even.is_bipartite());
        assert_eq!(vc_even.num_colors(), 2);
        verify_valid_vertex_coloring(&g_even, &vc_even);

        let (n_odd, e_odd) = generate_torus_edges(TorusDim::D2, 5, 42).unwrap();
        let g_odd = Graph::from_edges(n_odd, e_odd).unwrap();
        let vc_odd = VertexColoring::compute(&g_odd);
        assert!(!vc_odd.is_bipartite());
        assert!(vc_odd.num_colors() >= 3);
        verify_valid_vertex_coloring(&g_odd, &vc_odd);

        let (n_3d, e_3d) = generate_torus_edges(TorusDim::D3, 4, 7).unwrap();
        let g_3d = Graph::from_edges(n_3d, e_3d).unwrap();
        assert_eq!(g_3d.min_degree(), 6);
        assert_eq!(g_3d.max_degree(), 6);
        let vc_3d = VertexColoring::compute(&g_3d);
        assert!(vc_3d.is_bipartite());
        assert_eq!(vc_3d.num_colors(), 2);
        verify_valid_vertex_coloring(&g_3d, &vc_3d);
    }

    #[test]
    fn torus_generator_is_deterministic() {
        let a = generate_torus_edges(TorusDim::D2, 8, 12345).unwrap();
        let b = generate_torus_edges(TorusDim::D2, 8, 12345).unwrap();
        assert_eq!(a, b);
    }

    fn reference_rcm_order(graph: &Graph, coloring: &VertexColoring) -> (Vec<u32>, Vec<u32>) {
        let n = graph.num_nodes();
        if n == 0 {
            return (Vec::new(), Vec::new());
        }
        let degrees: Vec<u32> = match graph.adj() {
            Adjacency::UnitDeg4(_) => vec![4u32; n],
            Adjacency::Csr { offsets, .. } => (0..n).map(|u| offsets[u + 1] - offsets[u]).collect(),
        };
        let mut by_degree: Vec<usize> = (0..n).collect();
        by_degree.sort_unstable_by(|&a, &b| degrees[a].cmp(&degrees[b]).then_with(|| a.cmp(&b)));

        let mut visited = vec![false; n];
        let mut rcm_order = Vec::with_capacity(n);
        let mut comp = Vec::new();
        let mut nbr_buf = Vec::new();
        let mut deg_cursor = 0usize;

        while deg_cursor < n {
            while deg_cursor < n && visited[by_degree[deg_cursor]] {
                deg_cursor += 1;
            }
            if deg_cursor == n {
                break;
            }
            let start = by_degree[deg_cursor];
            deg_cursor += 1;
            visited[start] = true;
            comp.clear();
            comp.push(start);
            let mut head = 0usize;

            while head < comp.len() {
                let u = comp[head];
                head += 1;
                nbr_buf.clear();
                match graph.adj() {
                    Adjacency::UnitDeg4(adj4) => {
                        for &entry in &adj4[u] {
                            let v = (entry & INDEX_MASK_U32) as usize;
                            if !visited[v] {
                                nbr_buf.push(v);
                            }
                        }
                    }
                    Adjacency::Csr {
                        offsets, nbr_idx, ..
                    } => {
                        let lo = offsets[u] as usize;
                        let hi = offsets[u + 1] as usize;
                        for &v_u32 in &nbr_idx[lo..hi] {
                            let v = v_u32 as usize;
                            if !visited[v] {
                                nbr_buf.push(v);
                            }
                        }
                    }
                }
                if nbr_buf.len() > 1 {
                    nbr_buf.sort_unstable_by(|&a, &b| {
                        degrees[a].cmp(&degrees[b]).then_with(|| a.cmp(&b))
                    });
                }
                for &v in &nbr_buf {
                    visited[v] = true;
                    comp.push(v);
                }
            }

            comp.reverse();
            rcm_order.extend_from_slice(&comp);
        }

        let mut vertex_color = vec![0usize; n];
        for (c, verts) in coloring.colors().iter().enumerate() {
            for &u in verts {
                vertex_color[u as usize] = c;
            }
        }
        let mut color_buckets: Vec<Vec<u32>> = coloring
            .colors()
            .iter()
            .map(|verts| Vec::with_capacity(verts.len()))
            .collect();
        for &old_u in &rcm_order {
            color_buckets[vertex_color[old_u]].push(old_u as u32);
        }
        let mut new_to_old = Vec::with_capacity(n);
        for bucket in &color_buckets {
            new_to_old.extend_from_slice(bucket);
        }
        let mut old_to_new = vec![0u32; n];
        for (new_u, &old_u) in new_to_old.iter().enumerate() {
            old_to_new[old_u as usize] = new_u as u32;
        }
        (new_to_old, old_to_new)
    }

    #[test]
    fn rcm_order_matches_reference_algorithm_exactly() {
        let g_empty = Graph::from_edges(0, Vec::new()).unwrap();
        let g_isolated = Graph::from_edges(7, Vec::new()).unwrap();

        let (n_even, e_even) = generate_torus_edges(TorusDim::D2, 10, 42).unwrap();
        let g_unit4 = Graph::from_edges(n_even, e_even.clone()).unwrap();
        let g_reg_csr = Graph::from_edges_csr(n_even, e_even).unwrap();

        let (n_odd, e_odd) = generate_torus_edges(TorusDim::D2, 9, 43).unwrap();
        let g_odd = Graph::from_edges(n_odd, e_odd).unwrap();

        let (n_3d, e_3d) = generate_torus_edges(TorusDim::D3, 4, 44).unwrap();
        let g_3d = Graph::from_edges(n_3d, e_3d).unwrap();

        let mut disc_edges = Vec::new();
        for i in 0..8u32 {
            disc_edges.push((i, (i + 1) % 8, 1));
        }
        disc_edges.push((0, 3, -2));
        disc_edges.push((2, 6, 3));
        for i in 12..25u32 {
            disc_edges.push((i, 12 + ((i - 12 + 1) % 13), -1));
        }
        disc_edges.push((12, 17, 4));
        disc_edges.push((13, 19, -5));
        let g_disc = Graph::from_edges(30, disc_edges).unwrap();

        let mut clique256_edges = Vec::with_capacity(256 * 255 / 2);
        for u in 0..256u32 {
            for v in (u + 1)..256u32 {
                clique256_edges.push((u, v, if ((u + v) & 1) == 0 { 1 } else { -1 }));
            }
        }
        let g_k256 = Graph::from_edges(256, clique256_edges).unwrap();

        let mut clique_edges = Vec::with_capacity(260 * 259 / 2);
        for u in 0..260u32 {
            for v in (u + 1)..260u32 {
                clique_edges.push((u, v, if ((u + v) & 1) == 0 { 1 } else { -1 }));
            }
        }
        let g_k260 = Graph::from_edges(260, clique_edges).unwrap();

        for (name, g) in [
            ("empty", g_empty),
            ("isolated", g_isolated),
            ("unit4", g_unit4),
            ("reg_csr", g_reg_csr),
            ("odd_torus", g_odd),
            ("3d_torus", g_3d),
            ("disconnected", g_disc),
            ("k256_exact_u8_boundary", g_k256),
            ("k260_over_256_colors", g_k260),
        ] {
            let vc = VertexColoring::compute(&g);
            if name == "k256_exact_u8_boundary" {
                assert_eq!(vc.num_colors(), 256);
            }
            if name == "k260_over_256_colors" {
                assert_eq!(vc.num_colors(), 260);
            }
            let actual = g.compute_color_contiguous_rcm_order(&vc);
            let expected = reference_rcm_order(&g, &vc);
            assert_eq!(actual, expected, "RCM permutation mismatch on {}", name);
        }
    }

    #[test]
    fn write_torus_gset_matches_generate_torus_edges_byte_for_byte() {
        let base_dir = std::env::temp_dir().join(format!(
            "phaseloom_stream_gset_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base_dir);
        std::fs::create_dir_all(&base_dir).unwrap();

        let cases = [
            ("d2_l3", TorusDim::D2, 3usize, 11u64),
            ("d2_l11", TorusDim::D2, 11usize, 999u64),
            ("d2_l16", TorusDim::D2, 16usize, 4242u64),
            ("d3_l3", TorusDim::D3, 3usize, 77u64),
            ("d3_l5", TorusDim::D3, 5usize, 888u64),
        ];

        for (tag, dim, length, seed) in cases {
            let path = base_dir.join(format!("{}.txt", tag));
            let (n_written, m_written) = write_torus_gset(&path, dim, length, seed).unwrap();
            let (n_gen, edges_gen) = generate_torus_edges(dim, length, seed).unwrap();
            assert_eq!(n_written, n_gen);
            assert_eq!(m_written, edges_gen.len());

            let mut expected = String::new();
            use std::fmt::Write as _;
            writeln!(&mut expected, "{} {}", n_gen, edges_gen.len()).unwrap();
            for &(u, v, w) in &edges_gen {
                writeln!(&mut expected, "{} {} {}", u + 1, v + 1, w).unwrap();
            }
            let written_bytes = std::fs::read(&path).unwrap();
            assert_eq!(
                written_bytes,
                expected.as_bytes(),
                "byte-for-byte mismatch on {}",
                tag
            );

            let loaded = load_gset_file(&path).unwrap();
            assert_eq!(loaded.num_nodes(), n_gen);
            assert_eq!(loaded.edges(), edges_gen.as_slice());
            assert_eq!(loaded.edges.capacity(), loaded.edges.len());
        }

        let bad_path = base_dir.join("should_not_exist.txt");
        assert!(write_torus_gset(&bad_path, TorusDim::D2, 2, 1).is_err());
        assert!(!bad_path.exists());

        let _ = std::fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn load_gset_file_bounds_preallocation_and_shrinks_excess_capacity() {
        let base_dir = std::env::temp_dir().join(format!(
            "phaseloom_gset_cap_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base_dir);
        std::fs::create_dir_all(&base_dir).unwrap();

        let no_newline_path = base_dir.join("no_newline.txt");
        std::fs::write(&no_newline_path, "2 1\n1 2 1").unwrap();
        let g_no_nl = load_gset_file(&no_newline_path).unwrap();
        assert_eq!(g_no_nl.num_nodes(), 2);
        assert_eq!(g_no_nl.edges(), &[(0, 1, 1)]);
        assert_eq!(g_no_nl.edges.capacity(), g_no_nl.edges.len());

        let fields_path = base_dir.join("with_fields.txt");
        std::fs::write(
            &fields_path,
            "4 5\n1 2 3\n2 3 -4\n1 1 10\n2 2 -20\n4 4 30\n",
        )
        .unwrap();
        let g_fields = load_gset_file(&fields_path).unwrap();
        assert_eq!(g_fields.num_edges(), 2);
        assert_eq!(g_fields.edges.capacity(), g_fields.edges.len());
        assert_eq!(g_fields.fields(), &[10, -20, 0, 30]);

        let malicious_path = base_dir.join("malicious.txt");
        std::fs::write(&malicious_path, "4 1000000000\n1 2 1\n").unwrap();
        assert!(load_gset_file(&malicious_path).is_err());

        let zero_edges_path = base_dir.join("zero.txt");
        std::fs::write(&zero_edges_path, "5 0\n").unwrap();
        let g_zero = load_gset_file(&zero_edges_path).unwrap();
        assert_eq!(g_zero.num_nodes(), 5);
        assert_eq!(g_zero.num_edges(), 0);
        assert_eq!(g_zero.edges.capacity(), 0);

        let reader_fields = "4 4\n1 2 1\n1 1 5\n2 2 -3\n3 3 7\n";
        let g_rf = load_gset_reader(Cursor::new(reader_fields), "reader_fields").unwrap();
        assert_eq!(g_rf.num_edges(), 1);
        assert_eq!(g_rf.edges.capacity(), g_rf.edges.len());

        let _ = std::fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn try_bfs_two_color_u32_queue_handles_disconnected_and_cycles() {
        let mut bip_edges = Vec::new();
        for i in 0..6u32 {
            bip_edges.push((i, (i + 1) % 6, 1));
        }
        bip_edges.push((10, 11, -1));
        bip_edges.push((11, 12, 1));
        let g_bip = Graph::from_edges(15, bip_edges).unwrap();
        let vc_bip = VertexColoring::compute(&g_bip);
        assert!(vc_bip.is_bipartite());
        assert_eq!(vc_bip.num_colors(), 2);
        verify_valid_vertex_coloring(&g_bip, &vc_bip);

        let odd_edges = vec![(0, 1, 1), (1, 2, 1), (2, 0, 1), (4, 5, 1)];
        let g_odd = Graph::from_edges(6, odd_edges).unwrap();
        let vc_odd = VertexColoring::compute(&g_odd);
        assert!(!vc_odd.is_bipartite());
        verify_valid_vertex_coloring(&g_odd, &vc_odd);

        let star_edges: Vec<(u32, u32, i32)> = (1..=50u32).map(|v| (0, v, 1)).collect();
        let g_star = Graph::from_edges(51, star_edges).unwrap();
        let vc_star = VertexColoring::compute(&g_star);
        assert!(vc_star.is_bipartite());
        assert_eq!(vc_star.colors().len(), 2);
        assert_eq!(vc_star.colors()[0].len(), 1);
        assert_eq!(vc_star.colors()[0].capacity(), 1);
        assert_eq!(vc_star.colors()[1].len(), 50);
        assert_eq!(vc_star.colors()[1].capacity(), 50);
        verify_valid_vertex_coloring(&g_star, &vc_star);

        let (n_o5, e_o5) = generate_torus_edges(TorusDim::D2, 11, 55).unwrap();
        let g_o5 = Graph::from_edges(n_o5, e_o5).unwrap();
        let vc_o5 = VertexColoring::compute(&g_o5);
        assert!(!vc_o5.is_bipartite());
        for cls in vc_o5.colors() {
            assert_eq!(cls.capacity(), cls.len());
        }
    }

    #[test]
    fn rcm_reorder_and_guarded_preserve_nonzero_fields_and_drop_zero_fields() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 18, 707).unwrap();
        let g_zero_fields = Graph::from_edges_and_fields(n, edges.clone(), vec![0i32; n]).unwrap();
        assert!(!g_zero_fields.has_fields());
        assert!(g_zero_fields.fields().is_empty());

        let fields: Vec<i32> = (0..n).map(|i| ((i as i32 * 37) % 101) - 50).collect();
        let g = Graph::from_edges_and_fields(n, edges, fields.clone()).unwrap();
        assert!(g.has_fields());

        let (reord_ref, map_ref) = g.reorder_color_contiguous_rcm();
        assert_eq!(reord_ref.fields().len(), n);
        for (new_u, &old_u) in map_ref.iter().enumerate() {
            assert_eq!(reord_ref.field_at(new_u), fields[old_u as usize]);
        }

        let vc = VertexColoring::compute(&g);
        assert!(g.should_rcm_reorder(&vc));
        let (reord_guarded, maybe_map) = g
            .clone()
            .into_reordered_color_contiguous_rcm_guarded(&vc);
        let map_guarded = maybe_map.expect("guarded RCM should apply to L=18 torus with fields");
        assert_eq!(map_guarded, map_ref);
        assert_eq!(reord_guarded.fields(), reord_ref.fields());
        assert_eq!(reord_guarded.edges(), reord_ref.edges());

        let mut rng = ChaCha8Rng::seed_from_u64(808);
        for _ in 0..8 {
            let mut old_bits = vec![0u64; g.num_words()];
            for w in &mut old_bits {
                *w = rng.random();
            }
            if let Some(last) = old_bits.last_mut() {
                *last &= g.last_word_mask();
            }
            let new_bits = permute_bits_old_to_new(&old_bits, &map_guarded, g.last_word_mask());
            let c_orig = g.calculate_cut_bits(&old_bits);
            let c_reord = reord_guarded.calculate_cut_bits(&new_bits);
            assert_eq!(c_orig, c_reord);
            assert_eq!(
                g.ising_energy_from_objective(c_orig),
                reord_guarded.ising_energy_from_objective(c_reord)
            );
        }
    }

    #[test]
    fn small_n_field_heavy_and_dos_gset_headers_bound_capacity() {
        let mut field_heavy = String::from("4 202\n1 2 5\n3 4 -7\n");
        for i in 0..200 {
            let v = (i % 4) + 1;
            field_heavy.push_str(&format!("{} {} 1\n", v, v));
        }
        let g = load_gset_reader_with_cap(
            Cursor::new(field_heavy.as_str()),
            "field_heavy",
            Some(10_000_000),
        )
        .unwrap();
        assert_eq!(g.num_nodes(), 4);
        assert_eq!(g.num_edges(), 2);
        assert_eq!(g.edges.capacity(), g.edges.len());
        assert_eq!(g.fields(), &[50, 50, 50, 50]);

        let huge_decl_small_n = "4 1000000000\n1 2 1\n";
        assert!(load_gset_reader_with_cap(
            Cursor::new(huge_decl_small_n),
            "dos_small_n",
            Some(usize::MAX),
        )
        .is_err());

        let zero_n_huge_decl = "0 1000000000\n";
        assert!(load_gset_reader_with_cap(
            Cursor::new(zero_n_huge_decl),
            "dos_zero_n",
            Some(usize::MAX),
        )
        .is_err());
    }

    #[test]
    fn csr_inplace_offsets_cursor_restores_exact_adjacency_across_edge_cases() {
        let g_empty = Graph::from_edges_csr(0, Vec::new()).unwrap();
        match g_empty.adj() {
            Adjacency::Csr {
                offsets,
                nbr_idx,
                nbr_w,
            } => {
                assert_eq!(offsets, &[0]);
                assert!(nbr_idx.is_empty());
                assert!(nbr_w.is_empty());
            }
            Adjacency::UnitDeg4(_) => panic!("expected CSR"),
        }

        let g_iso = Graph::from_edges_csr(5, Vec::new()).unwrap();
        match g_iso.adj() {
            Adjacency::Csr {
                offsets,
                nbr_idx,
                nbr_w,
            } => {
                assert_eq!(offsets, &[0, 0, 0, 0, 0, 0]);
                assert!(nbr_idx.is_empty());
                assert!(nbr_w.is_empty());
            }
            Adjacency::UnitDeg4(_) => panic!("expected CSR"),
        }

        let mixed_edges = vec![(0, 3, -5), (1, 3, 2), (1, 4, 7), (4, 6, -9)];
        let g_mixed = Graph::from_edges_csr(8, mixed_edges.clone()).unwrap();
        match g_mixed.adj() {
            Adjacency::Csr {
                offsets,
                nbr_idx,
                nbr_w,
            } => {
                assert_eq!(offsets, &[0, 1, 3, 3, 5, 7, 7, 8, 8]);
                assert_eq!(nbr_idx, &[3, 3, 4, 0, 1, 1, 6, 4]);
                assert_eq!(nbr_w, &[-5, 2, 7, -5, 2, 7, -9, -9]);
            }
            Adjacency::UnitDeg4(_) => panic!("expected CSR"),
        }

        let (n_2d, e_2d) = generate_torus_edges(TorusDim::D2, 8, 314).unwrap();
        let g_u4 = Graph::from_edges(n_2d, e_2d.clone()).unwrap();
        let g_csr = Graph::from_edges_csr(n_2d, e_2d).unwrap();
        match (g_u4.adj(), g_csr.adj()) {
            (
                Adjacency::UnitDeg4(adj4),
                Adjacency::Csr {
                    offsets,
                    nbr_idx,
                    nbr_w,
                },
            ) => {
                for u in 0..n_2d {
                    let lo = offsets[u] as usize;
                    let hi = offsets[u + 1] as usize;
                    assert_eq!(hi - lo, 4);
                    for (k, &entry) in adj4[u].iter().enumerate() {
                        assert_eq!(nbr_idx[lo + k], entry & INDEX_MASK_U32);
                        let expected_w = if (entry & SIGN_BIT_U32) != 0 { -1 } else { 1 };
                        assert_eq!(nbr_w[lo + k], expected_w);
                    }
                }
            }
            _ => panic!("expected UnitDeg4 and Csr"),
        }
    }

    #[test]
    fn weight_bounds_reject_i64_objective_and_energy_overflow() {
        let half = i128::from(i64::MAX) / 2;
        assert!(validate_weight_bounds(half, 0, 0).is_ok());
        assert!(validate_weight_bounds(half + 1, 0, 0).is_err());
        assert!(validate_weight_bounds(half, 2, 0).is_err());
        assert!(validate_weight_bounds(half, 1, 0).is_err());
        assert!(validate_weight_bounds(half - 1, 1, 0).is_ok());
        assert!(validate_weight_bounds(10, 0, i128::from(i64::MAX) - 9).is_err());
        assert!(validate_weight_bounds(10, 0, i128::from(i64::MIN) + 9).is_err());
        assert!(validate_weight_bounds(10, 0, i128::from(i64::MAX) - 20).is_ok());
        let g = Graph::from_edges_and_fields(
            3,
            vec![(0, 1, i32::MAX), (1, 2, i32::MIN)],
            vec![i32::MAX, 0, i32::MIN],
        )
        .unwrap();
        let c0 = g.calculate_cut_bits(&[0]);
        let c1 = g.calculate_cut_bits(&[1]);
        let _ = g.ising_energy_from_objective(c0);
        let _ = g.ising_energy_from_objective(c1);
    }

    #[test]
    fn rcm_contiguous_ranges_match_recomputed_coloring_and_roundtrip() {
        let g_empty = Graph::from_edges(0, Vec::new()).unwrap();
        let g_iso = Graph::from_edges(12, Vec::new()).unwrap();
        let (n_even, e_even) = generate_torus_edges(TorusDim::D2, 16, 17).unwrap();
        let g_even = Graph::from_edges(n_even, e_even).unwrap();
        let (n_odd, e_odd) = generate_torus_edges(TorusDim::D2, 15, 19).unwrap();
        let g_odd = Graph::from_edges(n_odd, e_odd).unwrap();
        let (n_3d, e_3d) = generate_torus_edges(TorusDim::D3, 6, 23).unwrap();
        let g_3d = Graph::from_edges(n_3d, e_3d).unwrap();

        let mut disc_edges = Vec::new();
        for i in 0..8u32 {
            disc_edges.push((i, (i + 1) % 8, 1));
        }
        disc_edges.push((0, 3, -1));
        for i in 10..19u32 {
            disc_edges.push((i, 10 + ((i - 10 + 1) % 9), -1));
        }
        let g_disc = Graph::from_edges(24, disc_edges).unwrap();

        for (name, g) in [
            ("empty", g_empty),
            ("isolated", g_iso),
            ("even_2d", g_even),
            ("odd_2d", g_odd),
            ("even_3d", g_3d),
            ("disconnected", g_disc),
        ] {
            let vc = VertexColoring::compute(&g);
            let (reord, _map) = g.reorder_color_contiguous_rcm();
            let vc_recomp = VertexColoring::compute(&reord);
            let vc_direct = vc.to_rcm_contiguous_ranges(reord.graph_id());
            assert!(vc_direct.is_stored_contiguous(), "{}", name);
            assert!(vc_direct.is_contiguous(reord.num_nodes()), "{}", name);
            assert_eq!(vc_direct.is_bipartite(), vc_recomp.is_bipartite(), "{}", name);
            assert_eq!(
                vc_direct.contiguous_ranges().unwrap(),
                vc_recomp.detect_contiguous_ranges().unwrap().as_slice(),
                "{}",
                name
            );
            assert_eq!(
                vc_direct.num_colors() * std::mem::size_of::<(u32, u32)>(),
                vc_direct.heap_bytes(),
                "{}",
                name
            );
            let mut round = vc_direct.clone();
            round.ensure_indexed();
            assert!(!round.is_stored_contiguous(), "{}", name);
            assert_eq!(round.colors(), vc_recomp.colors(), "{}", name);
            let compact = round.into_compact_if_contiguous();
            assert!(compact.is_stored_contiguous(), "{}", name);
            assert_eq!(
                compact.contiguous_ranges(),
                vc_direct.contiguous_ranges(),
                "{}",
                name
            );
            let _ = reord.compute_color_contiguous_rcm_order(&vc_direct);
        }
    }

    #[test]
    fn contiguous_ranges_lazy_colors_clone_reset_and_empty_class() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 6, 71).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        let (reord, _) = g.reorder_color_contiguous_rcm();
        let vc_idx = VertexColoring::compute(&reord);
        let vc_rng = VertexColoring::compute(&g).to_rcm_contiguous_ranges(reord.graph_id());
        assert_eq!(vc_rng.heap_bytes(), 2 * std::mem::size_of::<(u32, u32)>());
        assert_eq!(vc_rng.colors(), vc_idx.colors());
        let expected_cached =
            vc_rng.heap_bytes();
        assert!(expected_cached > 2 * std::mem::size_of::<(u32, u32)>());
        let cloned = vc_rng.clone();
        assert_eq!(cloned.heap_bytes(), 2 * std::mem::size_of::<(u32, u32)>());

        let vc_with_empty = VertexColoring::from_contiguous_ranges(
            reord.graph_id(),
            n,
            true,
            vec![(0, 18), (18, 0), (18, 18)],
        );
        assert_eq!(vc_with_empty.num_colors(), 3);
        assert_eq!(vc_with_empty.colors()[1].len(), 0);
        assert_eq!(vc_with_empty.colors()[2].len(), 18);
        assert!(vc_with_empty.is_contiguous(n));
    }

    #[test]
    fn rcm_guarded_handles_more_than_65536_contiguous_ranges() {
        let half = 1_000usize;
        let n = half * 2;
        let mut edges = Vec::with_capacity(half * 2);
        for i in 0..half {
            let u = i as u32;
            let v0 = (half + ((i * 73) % half)) as u32;
            let v1 = (half + ((i * 73 + 500) % half)) as u32;
            edges.push((u, v0, 1));
            edges.push((u, v1, 1));
        }
        let g = Graph::from_edges(n, edges).unwrap();
        let mut ranges = vec![(0u32, 0u32); 65_536];
        ranges.push((0, half as u32));
        ranges.push((half as u32, half as u32));
        let vc = VertexColoring::from_contiguous_ranges(g.graph_id(), n, true, ranges);
        assert_eq!(vc.num_colors(), 65_538);
        assert!(g.should_rcm_reorder(&vc));
        let (_out_g, _perm) = g.into_reordered_color_contiguous_rcm_guarded(&vc);
    }

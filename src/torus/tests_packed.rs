use super::bundle::*;
use super::matching::*;
use super::packed::*;
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::fs;
use warpblossom::{BlossomDualEntry, NodeId};
    use super::*;
    
    #[test]
    fn bit_packed_torus_cut_matches_graph_calculate_cut_bits() {
        for &(w, h, seed) in &[(16u32, 16u32, 11u64), (32u32, 32u32, 29u64), (17u32, 19u32, 7u64)] {
            let torus = BitPackedTorus::generate_pm1(w, h, seed).unwrap();
            let graph = torus.to_graph().unwrap();
            let mut rng = ChaCha8Rng::seed_from_u64(seed + 1000);
            let n = torus.num_nodes();
            let n_words = torus.num_words();
            let mask = last_word_mask(n);
            for _ in 0..8 {
                let mut spins = vec![0u64; n_words];
                for word in &mut spins {
                    *word = rng.next_u64();
                }
                if let Some(last) = spins.last_mut() {
                    *last &= mask;
                }
                assert_eq!(torus.cut_bits(&spins), graph.calculate_cut_bits(&spins));
            }
            let (dec, _repair) = certify_torus_graph(&graph, 1, seed, true).unwrap().unwrap();
            let res = torus.certify_kw(6, 2, true).unwrap();
            assert_eq!(res.odd_faces, dec.odd_faces);
            assert_eq!(res.upper_bound_u, dec.upper_bound);
            assert_eq!(res.witness_cut, graph.calculate_cut_bits(&res.spins));
            assert!(res.witness_cut <= res.upper_bound_u);
        }
    }

    #[test]
    fn bit_packed_torus_m1_m2_parity_on_rect_40x20_and_square_tori() {
        for &(w, h, seed) in &[
            (40u32, 20u32, 11u64),
            (16u32, 16u32, 3u64),
            (32u32, 32u32, 5u64),
            (64u32, 64u32, 7u64),
        ] {
            let torus = BitPackedTorus::generate_pm1(w, h, seed).unwrap();
            let r1 = torus.certify_kw(4, 1, false).unwrap();
            let r4 = torus.certify_kw(4, 4, true).unwrap();
            assert_eq!(r1.positive_edges_p, r4.positive_edges_p);
            assert_eq!(r1.odd_faces, r4.odd_faces);
            assert_eq!(r1.matching_cost, r4.matching_cost);
            assert_eq!(r1.upper_bound_u, r4.upper_bound_u);
            assert!(r1.witness_cut <= r1.upper_bound_u);
            assert!(r4.witness_cut <= r4.upper_bound_u);
            assert_eq!(r1.witness_cut, torus.cut_bits(&r1.spins));
            assert_eq!(r4.witness_cut, torus.cut_bits(&r4.spins));
        }
    }

    #[test]
    fn bit_torus_certify_kw_parity_threads_keep_dual_and_exact_capacities() {
        let mut saw_direct = false;
        let mut saw_multi_window = false;
        for &(w, h, seed) in &[
            (32u32, 32u32, 1u64),
            (32u32, 32u32, 3u64),
            (32u32, 32u32, 5u64),
            (32u32, 32u32, 6u64),
            (40u32, 20u32, 11u64),
        ] {
            let torus = BitPackedTorus::generate_pm1(w, h, seed).unwrap();
            let defects = torus.odd_face_defects();
            assert_eq!(
                defects.capacity(),
                Vec::<NodeId>::with_capacity(defects.len()).capacity()
            );

            let r1_dual = torus.certify_kw(6, 1, true).unwrap();
            let r1_nodual = torus.certify_kw(6, 1, false).unwrap();
            let r1_kw0_dual = torus.certify_kw(0, 1, true).unwrap();
            let r2_dual = torus.certify_kw(6, 2, true).unwrap();
            let r4_nodual = torus.certify_kw(6, 4, false).unwrap();

            assert!(r1_nodual.dual_cert_bytes.is_none());
            assert!(r4_nodual.dual_cert_bytes.is_none());

            let dc1 = r1_dual.dual_cert_bytes.as_ref().unwrap();
            let dc0 = r1_kw0_dual.dual_cert_bytes.as_ref().unwrap();
            let dc2 = r2_dual.dual_cert_bytes.as_ref().unwrap();
            assert_eq!(
                dc1.capacity(),
                Vec::<u8>::with_capacity(dc1.len()).capacity()
            );
            assert_eq!(
                dc0.capacity(),
                Vec::<u8>::with_capacity(dc0.len()).capacity()
            );
            assert_eq!(
                dc2.capacity(),
                Vec::<u8>::with_capacity(dc2.len()).capacity()
            );
            assert_eq!(dc1, dc0);

            assert_eq!(r1_dual.spins, r1_nodual.spins);
            assert_eq!(r1_dual.witness_cut, r1_nodual.witness_cut);
            assert_eq!(r1_dual.windows_used, r1_nodual.windows_used);

            for r in [&r1_dual, &r1_nodual, &r1_kw0_dual, &r2_dual, &r4_nodual] {
                assert_eq!(r.positive_edges_p, r1_dual.positive_edges_p);
                assert_eq!(r.odd_faces, defects.len());
                assert_eq!(r.matching_cost, r1_dual.matching_cost);
                assert_eq!(r.upper_bound_u, r1_dual.upper_bound_u);
                assert_eq!(r.witness_cut, torus.cut_bits(&r.spins));
                assert!(r.witness_cut >= r.init_cut);
                assert!(r.witness_cut <= r.upper_bound_u);
                assert_eq!(r.certified_optimal, r.witness_cut == r.upper_bound_u);
            }
            assert_eq!(r1_kw0_dual.windows_used, 0);

            if r1_dual.certified_direct {
                saw_direct = true;
            }
            if r1_dual.windows_used >= 2 {
                saw_multi_window = true;
            }
        }
        assert!(saw_direct);
        assert!(saw_multi_window);
    }

    #[test]
    fn bit_torus_zero_defect_and_dual_cert_varint_edge_cases() {
        let all_pos = BitPackedTorus {
            width: 4,
            height: 4,
            j_h: vec![0xFFFFu64],
            j_v: vec![0xFFFFu64],
        };
        let empty_defects = all_pos.odd_face_defects();
        assert!(empty_defects.is_empty());
        assert_eq!(
            empty_defects.capacity(),
            Vec::<NodeId>::with_capacity(0).capacity()
        );
        let r_kw = all_pos.certify_kw(6, 1, true).unwrap();
        let r_kw0 = all_pos.certify_kw(0, 1, true).unwrap();
        assert_eq!(r_kw.odd_faces, 0);
        assert_eq!(r_kw.matching_cost, 0);
        assert_eq!(r_kw.positive_edges_p, 32);
        assert_eq!(r_kw.upper_bound_u, 32);
        assert_eq!(r_kw.witness_cut, 32);
        assert!(r_kw.certified_direct);
        assert!(r_kw.certified_optimal);
        assert_eq!(r_kw.windows_used, 0);
        let dc_kw = r_kw.dual_cert_bytes.as_ref().unwrap();
        let dc_kw0 = r_kw0.dual_cert_bytes.as_ref().unwrap();
        assert_eq!(dc_kw, dc_kw0);
        assert_eq!(dc_kw.len(), 32 + 16);

        let nonzero_wind_zero_defect = BitPackedTorus {
            width: 4,
            height: 4,
            j_h: vec![(1u64 << 0) | (1u64 << 4) | (1u64 << 8) | (1u64 << 12)],
            j_v: vec![0u64],
        };
        assert!(nonzero_wind_zero_defect.odd_face_defects().is_empty());
        let r_wind = nonzero_wind_zero_defect.certify_kw(4, 1, true).unwrap();
        assert_eq!(r_wind.odd_faces, 0);
        assert_eq!(r_wind.matching_cost, 0);
        assert_eq!(r_wind.upper_bound_u, 4);
        assert_eq!(r_wind.winding, [true, false]);
        assert!(!r_wind.certified_direct);
        assert_eq!(r_wind.witness_cut, nonzero_wind_zero_defect.cut_bits(&r_wind.spins));
        assert!(r_wind.witness_cut <= r_wind.upper_bound_u);
        assert!(r_wind.dual_cert_bytes.is_some());

        for &v in &[
            0u32,
            1,
            127,
            128,
            16383,
            16384,
            (1u32 << 21) - 1,
            1u32 << 21,
            (1u32 << 28) - 1,
            1u32 << 28,
            u32::MAX,
        ] {
            let mut buf = Vec::new();
            push_varint_u32(&mut buf, v);
            assert_eq!(buf.len(), varint_u32_len(v));
        }

        let err_len = encode_dual_cert_bytes(4, 4, 0, 0, &[0i32; 15], &[]);
        assert!(err_len.is_err());

        let mut neg_duals = vec![0i32; 16];
        neg_duals[7] = -2;
        let err_neg = encode_dual_cert_bytes(4, 4, 0, 0, &neg_duals, &[]);
        assert!(err_neg.is_err());

        let bad_blossom = BlossomDualEntry {
            blossom_id: warpblossom::BlossomId(10),
            z_2x: 2,
            parent: warpblossom::BlossomId(99),
            direct_member_nodes: vec![NodeId(0), NodeId(1), NodeId(2)],
        };
        let err_parent = encode_dual_cert_bytes(4, 4, 0, 0, &[0i32; 16], &[bad_blossom]);
        assert!(err_parent.is_err());

        let small_torus = BitPackedTorus {
            width: 2,
            height: 4,
            j_h: vec![0u64],
            j_v: vec![0u64],
        };
        assert!(small_torus.certify_kw(0, 1, false).is_err());

        let short_bonds = BitPackedTorus {
            width: 9,
            height: 9,
            j_h: vec![0u64; 1],
            j_v: vec![0u64; 2],
        };
        assert!(short_bonds.certify_kw(0, 1, false).is_err());
    }

    #[test]
    fn packed_kernels_match_scalar_across_word_boundaries_and_dirty_bits() {
        let widths = [1usize, 2, 3, 4, 17, 63, 64, 65, 128, 129];
        let heights = [1usize, 2, 3, 4, 63, 64, 65];

        for (wi, &w) in widths.iter().enumerate() {
            for (hi, &h) in heights.iter().enumerate() {
                let n = w * h;
                let n_words = n.div_ceil(64);
                let seed = ((wi as u64 + 1) << 20) ^ ((hi as u64 + 1) << 10) ^ 0x5A3C;
                let mut rng = ChaCha8Rng::seed_from_u64(seed);
                let mut j_h = vec![0u64; n_words];
                let mut j_v = vec![0u64; n_words];
                let mut spins = vec![0u64; n_words];
                for k in 0..n_words {
                    j_h[k] = rng.next_u64();
                    j_v[k] = rng.next_u64();
                    spins[k] = rng.next_u64();
                }

                let rem = n & 63;
                let dirty_mask = if rem == 0 { 0u64 } else { !((1u64 << rem) - 1) };
                j_h[n_words - 1] |= dirty_mask;
                j_v[n_words - 1] |= dirty_mask;
                spins[n_words - 1] |= dirty_mask;

                let mut scalar_cut = 0i64;
                let mut scalar_defects = Vec::new();
                for y in 0..h {
                    let row = y * w;
                    let next_row = if y + 1 == h { 0 } else { row + w };
                    for x in 0..w {
                        let nx = if x + 1 == w { 0 } else { x + 1 };
                        let u = row + x;
                        let right = row + nx;
                        let down = next_row + x;
                        let su = get_bit(&spins, u);
                        if su != get_bit(&spins, right) {
                            scalar_cut += if get_bit(&j_h, u) { 1 } else { -1 };
                        }
                        if su != get_bit(&spins, down) {
                            scalar_cut += if get_bit(&j_v, u) { 1 } else { -1 };
                        }
                        let odd = get_bit(&j_h, u)
                            ^ get_bit(&j_h, down)
                            ^ get_bit(&j_v, u)
                            ^ get_bit(&j_v, right);
                        if odd {
                            scalar_defects.push(NodeId(u as u32));
                        }
                    }
                }

                assert_eq!(
                    cut_bits_packed(w, h, &j_h, &j_v, &spins),
                    scalar_cut,
                    "cut_bits_packed mismatch on {}x{}",
                    w,
                    h
                );
                assert_eq!(
                    odd_face_defects_packed(w, h, &j_h, &j_v),
                    scalar_defects,
                    "odd_face_defects_packed mismatch on {}x{}",
                    w,
                    h
                );

                let mut rep_h = vec![0u64; n_words];
                let mut rep_v = vec![0u64; n_words];
                for y in 0..h {
                    let row = y * w;
                    let next_row = if y + 1 == h { 0 } else { row + w };
                    for x in 0..w {
                        let nx = if x + 1 == w { 0 } else { x + 1 };
                        let u = row + x;
                        let ch = get_bit(&spins, u) ^ get_bit(&spins, row + nx);
                        let cv = get_bit(&spins, u) ^ get_bit(&spins, next_row + x);
                        set_bit(&mut rep_h, u, get_bit(&j_h, u) ^ ch);
                        set_bit(&mut rep_v, u, get_bit(&j_v, u) ^ cv);
                    }
                }
                rep_h[n_words - 1] |= dirty_mask;
                rep_v[n_words - 1] |= dirty_mask;

                assert!(
                    check_zero_face_parity_xor(w, h, &j_h, &rep_h, &j_v, &rep_v),
                    "check_zero_face_parity_xor failed on {}x{}",
                    w,
                    h
                );
                assert!(
                    verify_spins_match_cut_xor(w, h, &j_h, &rep_h, &j_v, &rep_v, &spins),
                    "verify_spins_match_cut_xor failed on {}x{}",
                    w,
                    h
                );

                for &flip_u in &[0usize, w - 1, n - w, n - 1] {
                    toggle_bit(&mut rep_h, flip_u);
                    assert!(
                        !verify_spins_match_cut_xor(w, h, &j_h, &rep_h, &j_v, &rep_v, &spins),
                        "missed horizontal mismatch at {} on {}x{}",
                        flip_u,
                        w,
                        h
                    );
                    if h >= 2 {
                        assert!(
                            !check_zero_face_parity_xor(w, h, &j_h, &rep_h, &j_v, &rep_v),
                            "missed horizontal face parity at {} on {}x{}",
                            flip_u,
                            w,
                            h
                        );
                    }
                    toggle_bit(&mut rep_h, flip_u);

                    toggle_bit(&mut rep_v, flip_u);
                    assert!(
                        !verify_spins_match_cut_xor(w, h, &j_h, &rep_h, &j_v, &rep_v, &spins),
                        "missed vertical mismatch at {} on {}x{}",
                        flip_u,
                        w,
                        h
                    );
                    if w >= 2 {
                        assert!(
                            !check_zero_face_parity_xor(w, h, &j_h, &rep_h, &j_v, &rep_v),
                            "missed vertical face parity at {} on {}x{}",
                            flip_u,
                            w,
                            h
                        );
                    }
                    toggle_bit(&mut rep_v, flip_u);
                }
            }
        }

        let mut oversized_spins = vec![u64::MAX; 3];
        let eff_h = vec![0u64; 1];
        write_kw_window_spins_packed(4, 4, 0, 0, &eff_h, &mut oversized_spins);
        assert_eq!(oversized_spins[0] & !0xFFFFu64, 0);
    }

    #[test]
    fn project_seam_spins_packed_matches_bfs_across_windings_and_boundary_seams() {
        let shapes = [(4usize, 4usize), (5, 7), (17, 19), (64, 65)];
        for &(w, h) in &shapes {
            let n = w * h;
            let n_words = n.div_ceil(64);
            let mut rng = ChaCha8Rng::seed_from_u64((w as u64) * 1009 + (h as u64) * 9176);
            let mut j_h = vec![0u64; n_words];
            let mut j_v = vec![0u64; n_words];
            let mut base_spins = vec![0u64; n_words];
            for k in 0..n_words {
                j_h[k] = rng.next_u64();
                j_v[k] = rng.next_u64();
                base_spins[k] = rng.next_u64();
            }

            let mut base_cut_h = vec![0u64; n_words];
            let mut base_cut_v = vec![0u64; n_words];
            for y in 0..h {
                let row = y * w;
                let next_row = if y + 1 == h { 0 } else { row + w };
                for x in 0..w {
                    let nx = if x + 1 == w { 0 } else { x + 1 };
                    let u = row + x;
                    set_bit(
                        &mut base_cut_h,
                        u,
                        get_bit(&base_spins, u) ^ get_bit(&base_spins, row + nx),
                    );
                    set_bit(
                        &mut base_cut_v,
                        u,
                        get_bit(&base_spins, u) ^ get_bit(&base_spins, next_row + x),
                    );
                }
            }

            for &(wx, wy) in &[
                (false, false),
                (true, false),
                (false, true),
                (true, true),
            ] {
                let mut cut_h = base_cut_h.clone();
                let mut cut_v = base_cut_v.clone();
                if wx {
                    for y in 0..h {
                        toggle_bit(&mut cut_h, y * w + (w - 1));
                    }
                }
                if wy {
                    for x in 0..w {
                        toggle_bit(&mut cut_v, (h - 1) * w + x);
                    }
                }
                let mut rep_h = vec![0u64; n_words];
                let mut rep_v = vec![0u64; n_words];
                for k in 0..n_words {
                    rep_h[k] = j_h[k] ^ cut_h[k];
                    rep_v[k] = j_v[k] ^ cut_v[k];
                }
                assert!(check_zero_face_parity_xor(w, h, &j_h, &rep_h, &j_v, &rep_v));

                for &sx in &[0usize, 1, w - 2, w - 1] {
                    for &sy in &[0usize, 1, h - 2, h - 1] {
                        let mut visited = vec![false; n];
                        let mut bfs_spin = vec![0u8; n];
                        let mut queue = Vec::with_capacity(n);
                        visited[0] = true;
                        queue.push(0usize);
                        let mut head = 0usize;
                        while head < queue.len() {
                            let u = queue[head];
                            head += 1;
                            let y = u / w;
                            let x = u % w;
                            let su = bfs_spin[u];
                            if !(wx && x == sx) {
                                let v = y * w + (x + 1) % w;
                                let p = (get_bit(&j_h, u) ^ get_bit(&rep_h, u)) as u8;
                                if !visited[v] {
                                    visited[v] = true;
                                    bfs_spin[v] = su ^ p;
                                    queue.push(v);
                                } else {
                                    assert_eq!(bfs_spin[v], su ^ p);
                                }
                            }
                            let lx = (x + w - 1) % w;
                            if !(wx && lx == sx) {
                                let v = y * w + lx;
                                let p = (get_bit(&j_h, v) ^ get_bit(&rep_h, v)) as u8;
                                if !visited[v] {
                                    visited[v] = true;
                                    bfs_spin[v] = su ^ p;
                                    queue.push(v);
                                } else {
                                    assert_eq!(bfs_spin[v], su ^ p);
                                }
                            }
                            if !(wy && y == sy) {
                                let v = ((y + 1) % h) * w + x;
                                let p = (get_bit(&j_v, u) ^ get_bit(&rep_v, u)) as u8;
                                if !visited[v] {
                                    visited[v] = true;
                                    bfs_spin[v] = su ^ p;
                                    queue.push(v);
                                } else {
                                    assert_eq!(bfs_spin[v], su ^ p);
                                }
                            }
                            let uy = (y + h - 1) % h;
                            if !(wy && uy == sy) {
                                let v = uy * w + x;
                                let p = (get_bit(&j_v, v) ^ get_bit(&rep_v, v)) as u8;
                                if !visited[v] {
                                    visited[v] = true;
                                    bfs_spin[v] = su ^ p;
                                    queue.push(v);
                                } else {
                                    assert_eq!(bfs_spin[v], su ^ p);
                                }
                            }
                        }
                        assert_eq!(queue.len(), n);
                        let mut bfs_bits = vec![0u64; n_words];
                        for (u, &s) in bfs_spin.iter().enumerate() {
                            if s != 0 {
                                bfs_bits[u >> 6] |= 1u64 << (u & 63);
                            }
                        }

                        let norm = project_seam_spins_packed(
                            w, h, &j_h, &j_v, &rep_h, &rep_v, sx, sy, true,
                        );
                        assert_eq!(norm, bfs_bits);

                        let unnorm = project_seam_spins_packed(
                            w, h, &j_h, &j_v, &rep_h, &rep_v, sx, sy, false,
                        );
                        let start_u = ((sy + 1) % h) * w + ((sx + 1) % w);
                        assert!(!get_bit(&unnorm, start_u));
                        let mut expected_unnorm = bfs_bits;
                        if get_bit(&expected_unnorm, start_u) {
                            for word in &mut expected_unnorm {
                                *word = !*word;
                            }
                            expected_unnorm[n_words - 1] &= last_word_mask(n);
                        }
                        assert_eq!(unnorm, expected_unnorm);
                    }
                }
            }
        }
    }

    #[test]
    fn dirty_padding_bit63_masked_in_p_and_hash_and_rejected_in_certify_kw() {
        let clean = BitPackedTorus {
            width: 4,
            height: 4,
            j_h: vec![0xFFFFu64],
            j_v: vec![0xFFFFu64],
        };
        let dirty = BitPackedTorus {
            width: 4,
            height: 4,
            j_h: vec![0xFFFFu64 | (1u64 << 63)],
            j_v: vec![0xFFFFu64 | (1u64 << 63)],
        };
        assert_eq!(clean.positive_edges_p(), 32);
        assert_eq!(dirty.positive_edges_p(), clean.positive_edges_p());
        assert_eq!(dirty.bonds_sha256_hex(), clean.bonds_sha256_hex());
        assert!(clean.certify_kw(0, 1, false).is_ok());
        assert!(dirty.certify_kw(0, 1, false).is_err());
        assert!(BitPackedTorus::from_packed_bonds(4, 4, vec![0xFFFFu64], vec![0xFFFFu64]).is_ok());
        assert!(
            BitPackedTorus::from_packed_bonds(4, 4, vec![0xFFFFu64 | (1u64 << 63)], vec![0xFFFFu64])
                .is_err()
        );
        assert!(BitPackedTorus::from_packed_bonds(2, 4, vec![0u64], vec![0u64]).is_err());
        assert!(BitPackedTorus::from_packed_bonds(9, 9, vec![0u64; 1], vec![0u64; 2]).is_err());
    }

    #[test]
    fn certify_kw_streaming_bundle_matches_in_memory_bytes_and_hashes() {
        let base_dir = std::env::temp_dir().join(format!(
            "phaseloom_issue52_stream_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base_dir);
        for &(w, h, seed, kw_windows) in &[
            (16u32, 16u32, 1u64, 0usize),
            (32u32, 32u32, 5u64, 6usize),
            (19u32, 17u32, 13u64, 4usize),
        ] {
            let torus = BitPackedTorus::generate_pm1(w, h, seed).unwrap();
            let dir_mem = base_dir.join(format!("mem_{}x{}_s{}", w, h, seed));
            let dir_stream = base_dir.join(format!("stream_{}x{}_s{}", w, h, seed));

            let res_mem = torus.certify_kw(kw_windows, 1, true).unwrap();
            let man_mem = write_cert_bundle(&dir_mem, &torus, seed, &res_mem).unwrap();

            let (res_stream, man_stream) = torus
                .certify_kw_streaming_bundle(kw_windows, 1, &dir_stream, seed)
                .unwrap();
            assert!(res_stream.dual_cert_bytes.is_none());
            assert_eq!(res_stream.spins, res_mem.spins);
            assert_eq!(res_stream.witness_cut, res_mem.witness_cut);
            assert_eq!(res_stream.upper_bound_u, res_mem.upper_bound_u);
            assert_eq!(res_stream.matching_cost, res_mem.matching_cost);
            assert_eq!(res_stream.windows_used, res_mem.windows_used);
            assert_eq!(res_stream.certified_direct, res_mem.certified_direct);
            assert_eq!(res_stream.certified_optimal, res_mem.certified_optimal);

            assert_eq!(man_stream.sha256.bonds_jh_jv, man_mem.sha256.bonds_jh_jv);
            assert_eq!(man_stream.sha256.spins_bin, man_mem.sha256.spins_bin);
            assert_eq!(
                man_stream.sha256.dual_cert_bin,
                man_mem.sha256.dual_cert_bin
            );
            assert_eq!(
                fs::read(dir_stream.join("dual_cert.bin")).unwrap(),
                fs::read(dir_mem.join("dual_cert.bin")).unwrap()
            );
            assert_eq!(
                fs::read(dir_stream.join("spins.bin")).unwrap(),
                fs::read(dir_mem.join("spins.bin")).unwrap()
            );
        }
        let _ = fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn shared_torus_repair_and_winding_match_graph_certifier() {
        
        for &(w, h, seed) in &[(16u32, 16u32, 7u64), (17u32, 19u32, 11u64), (20u32, 12u32, 3u64)] {
            let torus = BitPackedTorus::generate_pm1(w, h, seed).unwrap();
            let graph = torus.to_graph().unwrap();
            let (dec, repair) = certify_torus_graph(&graph, 1, seed, true).unwrap().unwrap();
            let bt = torus.certify_kw(0, 1, false).unwrap();

            assert_eq!(bt.odd_faces, dec.odd_faces);
            assert_eq!(bt.upper_bound_u, dec.upper_bound);
            assert_eq!(bt.matching_cost as usize, dec.attempts[0].matching_cost);
            assert_eq!(bt.winding, repair.winding());
            assert_eq!(bt.certified_direct, dec.has_direct_witness);
            assert_eq!(
                torus_winding_xor(
                    w as usize,
                    h as usize,
                    torus.j_h(),
                    repair.repaired_h(),
                    torus.j_v(),
                    repair.repaired_v(),
                ),
                repair.winding()
            );
            let proj_graph = project_mwpm_seam_spins(&repair, w as usize / 2, h as usize / 2);
            let proj_packed = torus.project_seam_spins_compact(
                repair.repaired_h(),
                repair.repaired_v(),
                w as usize / 2,
                h as usize / 2,
            );
            let mut proj_packed_norm = proj_packed;
            if (proj_packed_norm[0] & 1) != 0 {
                for word in &mut proj_packed_norm {
                    *word = !*word;
                }
                if let Some(last) = proj_packed_norm.last_mut() {
                    *last &= last_word_mask(torus.num_nodes());
                }
            }
            assert_eq!(proj_graph, proj_packed_norm);
            assert_eq!(torus.cut_bits(&proj_graph), graph.calculate_cut_bits(&proj_graph));
        }
    }

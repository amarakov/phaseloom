#![cfg(all(feature = "cli", feature = "torus-cert"))]
use phaseloom::bit_torus::{cut_bits_packed, BitPackedTorus};
use phaseloom::graph::{generate_torus_edges, write_torus_gset, Graph, TorusDim, VertexColoring};
use phaseloom::kw_window::{
    kw_window_anchor, solve_kw_from_repair_with_warm, TorusWindowGrid,
};
use phaseloom::profile::{GraphProfile, ParallelMode, SolveConfig, TopologyClass};
use phaseloom::solver::{run_solve_batch, BatchRunOptions};
use phaseloom::torus_cert::{
    certify_torus_graph, certify_torus_graph_with_dims, certify_torus_graph_with_options,
    detect_signed_torus_dimensions, project_mwpm_seam_spins, TorusMatchingRepair,
};
use rand::{Rng, RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use warpblossom::{BoundaryMode, NodeId, SolverConfig, Topology, WarpBlossomSolver, WeightMode};

fn get_bit(words: &[u64], idx: usize) -> bool {
    ((words[idx >> 6] >> (idx & 63)) & 1) != 0
}

fn scalar_cut_bits(w: usize, h: usize, j_h: &[u64], j_v: &[u64], spins: &[u64]) -> i64 {
    let mut cut = 0i64;
    for y in 0..h {
        let row = y * w;
        let next_row = ((y + 1) % h) * w;
        for x in 0..w {
            let u = row + x;
            let right = row + (x + 1) % w;
            let down = next_row + x;
            let su = get_bit(spins, u);
            if su != get_bit(spins, right) {
                cut += if get_bit(j_h, u) { 1 } else { -1 };
            }
            if su != get_bit(spins, down) {
                cut += if get_bit(j_v, u) { 1 } else { -1 };
            }
        }
    }
    cut
}

fn scalar_odd_face_defects(w: usize, h: usize, j_h: &[u64], j_v: &[u64]) -> Vec<NodeId> {
    let mut out = Vec::new();
    for y in 0..h {
        let row = y * w;
        let next_row = ((y + 1) % h) * w;
        for x in 0..w {
            let nx = (x + 1) % w;
            let u = row + x;
            let parity = get_bit(j_h, u)
                ^ get_bit(j_h, next_row + x)
                ^ get_bit(j_v, u)
                ^ get_bit(j_v, row + nx);
            if parity {
                out.push(NodeId(u as u32));
            }
        }
    }
    out
}

fn reference_bfs_seam_spins(
    repair: &TorusMatchingRepair,
    seam_x: usize,
    seam_y: usize,
) -> Vec<u64> {
    let w = repair.width();
    let h = repair.height();
    let n = w * h;
    if n == 0 {
        return Vec::new();
    }
    let cut_x = repair.winding()[0];
    let cut_y = repair.winding()[1];
    let sx = seam_x % w;
    let sy = seam_y % h;

    let mut visited = vec![false; n];
    let mut spin = vec![0u8; n];
    let mut queue = Vec::with_capacity(n);

    visited[0] = true;
    spin[0] = 0;
    queue.push(0usize);

    let mut head = 0usize;
    while head < queue.len() {
        let u = queue[head];
        head += 1;
        let y = u / w;
        let x = u % w;
        let su = spin[u];

        if !(cut_x && x == sx) {
            let v = y * w + (x + 1) % w;
            let parity = (get_bit(repair.prefer_cut_h(), u) ^ get_bit(repair.repaired_h(), u)) as u8;
            if !visited[v] {
                visited[v] = true;
                spin[v] = su ^ parity;
                queue.push(v);
            } else {
                assert_eq!(spin[v], su ^ parity);
            }
        }

        let lx = (x + w - 1) % w;
        if !(cut_x && lx == sx) {
            let v = y * w + lx;
            let parity = (get_bit(repair.prefer_cut_h(), v) ^ get_bit(repair.repaired_h(), v)) as u8;
            if !visited[v] {
                visited[v] = true;
                spin[v] = su ^ parity;
                queue.push(v);
            } else {
                assert_eq!(spin[v], su ^ parity);
            }
        }

        if !(cut_y && y == sy) {
            let v = ((y + 1) % h) * w + x;
            let parity = (get_bit(repair.prefer_cut_v(), u) ^ get_bit(repair.repaired_v(), u)) as u8;
            if !visited[v] {
                visited[v] = true;
                spin[v] = su ^ parity;
                queue.push(v);
            } else {
                assert_eq!(spin[v], su ^ parity);
            }
        }

        let uy = (y + h - 1) % h;
        if !(cut_y && uy == sy) {
            let v = uy * w + x;
            let parity = (get_bit(repair.prefer_cut_v(), v) ^ get_bit(repair.repaired_v(), v)) as u8;
            if !visited[v] {
                visited[v] = true;
                spin[v] = su ^ parity;
                queue.push(v);
            } else {
                assert_eq!(spin[v], su ^ parity);
            }
        }
    }
    assert_eq!(queue.len(), n);

    let mut bits = vec![0u64; n.div_ceil(64)];
    for (u, &s) in spin.iter().enumerate() {
        if s != 0 {
            bits[u >> 6] |= 1u64 << (u & 63);
        }
    }
    bits
}

fn random_rect_torus_graph(width: usize, height: usize, seed: u64) -> Graph {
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

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "phaseloom_wave2_pr10_{}_{}",
        std::process::id(),
        tag
    ));
    if dir.exists() {
        let _ = fs::remove_dir_all(&dir);
    }
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn vectorized_cut_bits_and_odd_faces_match_scalar_across_all_widths_and_heights() {
    let widths = [3u32, 4, 5, 17, 63, 64, 65, 127, 128, 129, 200];
    let heights = [3u32, 4, 7, 64, 65];

    for (wi, &w) in widths.iter().enumerate() {
        for (hi, &h) in heights.iter().enumerate() {
            let seed = ((wi as u64 + 1) << 16) ^ ((hi as u64 + 1) << 8) ^ 0xA5A5;
            let torus = BitPackedTorus::generate_pm1(w, h, seed).unwrap();
            let wu = w as usize;
            let hu = h as usize;
            let n = wu * hu;
            let n_words = n.div_ceil(64);

            let defects_vec = torus.odd_face_defects();
            let defects_ref = scalar_odd_face_defects(wu, hu, torus.j_h(), torus.j_v());
            assert_eq!(defects_vec, defects_ref, "odd_faces mismatch on {}x{}", w, h);
            assert_eq!(
                defects_vec.capacity(),
                Vec::<NodeId>::with_capacity(defects_vec.len()).capacity()
            );

            let mut rng = ChaCha8Rng::seed_from_u64(seed.wrapping_add(9999));

            let all_zero = vec![0u64; n_words];
            let all_one_dirty = vec![u64::MAX; n_words];
            assert_eq!(
                torus.cut_bits(&all_zero),
                scalar_cut_bits(wu, hu, torus.j_h(), torus.j_v(), &all_zero)
            );
            assert_eq!(
                torus.cut_bits(&all_one_dirty),
                scalar_cut_bits(wu, hu, torus.j_h(), torus.j_v(), &all_one_dirty)
            );

            for trial in 0..4u64 {
                let mut spins = vec![0u64; n_words];
                if trial == 0 {
                    for u in 0..n {
                        if ((u / wu) + (u % wu)) & 1 == 1 {
                            spins[u >> 6] |= 1u64 << (u & 63);
                        }
                    }
                } else {
                    for word in &mut spins {
                        *word = rng.next_u64();
                    }
                }
                let expected = scalar_cut_bits(wu, hu, torus.j_h(), torus.j_v(), &spins);
                assert_eq!(
                    torus.cut_bits(&spins),
                    expected,
                    "cut_bits mismatch on {}x{} trial {}",
                    w,
                    h,
                    trial
                );

                let rem = n & 63;
                if rem != 0 {
                    let dirty_mask = !((1u64 << rem) - 1);
                    let mut dirty_jh = torus.j_h().to_vec();
                    let mut dirty_jv = torus.j_v().to_vec();
                    let mut dirty_spins = spins.clone();
                    *dirty_jh.last_mut().unwrap() |= dirty_mask;
                    *dirty_jv.last_mut().unwrap() |= dirty_mask;
                    *dirty_spins.last_mut().unwrap() |= dirty_mask;
                    assert_eq!(
                        cut_bits_packed(wu, hu, &dirty_jh, &dirty_jv, &dirty_spins),
                        expected,
                        "dirty high bits affected cut_bits_packed on {}x{}",
                        w,
                        h
                    );
                }
            }

            for &bit_pos in &[0usize, wu - 1, wu, n - wu, n - 1, 63.min(n - 1), 64.min(n - 1)] {
                let mut single = vec![0u64; n_words];
                single[bit_pos >> 6] |= 1u64 << (bit_pos & 63);
                assert_eq!(
                    torus.cut_bits(&single),
                    scalar_cut_bits(wu, hu, torus.j_h(), torus.j_v(), &single),
                    "single-bit mismatch at {} on {}x{}",
                    bit_pos,
                    w,
                    h
                );
            }
        }
    }
}

#[test]
fn bitpacked_torus_cert_and_seam_projection_match_bfs_and_graph_cut() {
    let shapes = [
        (3usize, 3usize, 11u64),
        (4, 4, 23),
        (17, 19, 37),
        (64, 65, 53),
        (128, 128, 71),
    ];

    for &(w, h, seed) in &shapes {
        let g = random_rect_torus_graph(w, h, seed);
        assert_eq!(detect_signed_torus_dimensions(&g), Some((w, h)));

        let (dec_auto, repair_auto, warm_auto) =
            certify_torus_graph_with_dims(&g, None, 1, seed, true, 1, false)
                .unwrap()
                .unwrap();
        assert!(warm_auto.is_none());

        let (dec_dims, repair_dims, _) =
            certify_torus_graph_with_dims(&g, Some((w, h)), 1, seed, true, 1, false)
                .unwrap()
                .unwrap();
        assert_eq!(dec_auto, dec_dims);
        assert_eq!(repair_auto, repair_dims);

        let n_words = (w * h).div_ceil(64);
        assert_eq!(repair_auto.prefer_cut_h().len(), n_words);
        assert_eq!(repair_auto.prefer_cut_v().len(), n_words);
        assert_eq!(repair_auto.repaired_h().len(), n_words);
        assert_eq!(repair_auto.repaired_v().len(), n_words);
        assert_eq!(
            dec_auto.has_direct_witness,
            !repair_auto.winding()[0] && !repair_auto.winding()[1]
        );

        let wrong_dims = if w != h { Some((h, w)) } else { Some((w + 1, h)) };
        assert!(
            certify_torus_graph_with_dims(&g, wrong_dims, 1, seed, true, 1, false)
                .unwrap()
                .is_none()
        );

        if w <= 19 {
            let (dec_multi, repair_multi) = certify_torus_graph(&g, 4, seed, false).unwrap().unwrap();
            assert_eq!(dec_multi.upper_bound, dec_auto.upper_bound);
            assert_eq!(dec_multi.attempts.len(), 4);
            let multi_bits = project_mwpm_seam_spins(&repair_multi, w / 2, h / 2);
            let multi_bfs = reference_bfs_seam_spins(&repair_multi, w / 2, h / 2);
            assert_eq!(multi_bits, multi_bfs);
            assert_eq!(
                cut_bits_packed(
                    w,
                    h,
                    repair_multi.prefer_cut_h(),
                    repair_multi.prefer_cut_v(),
                    &multi_bits
                ),
                g.calculate_cut_bits(&multi_bits)
            );
        }

        for &(sx, sy) in &[(0usize, 0usize), (w / 2, h / 2), (w - 1, h - 1), (w + 3, h + 5)] {
            let linear_bits = project_mwpm_seam_spins(&repair_auto, sx, sy);
            let bfs_bits = reference_bfs_seam_spins(&repair_auto, sx, sy);
            assert_eq!(
                linear_bits, bfs_bits,
                "linear seam projection differed from BFS on {}x{} seam=({},{})",
                w, h, sx, sy
            );
            assert_eq!(linear_bits[0] & 1, 0);
            let packed_cut = cut_bits_packed(
                w,
                h,
                repair_auto.prefer_cut_h(),
                repair_auto.prefer_cut_v(),
                &linear_bits,
            );
            let graph_cut = g.calculate_cut_bits(&linear_bits);
            assert_eq!(packed_cut, graph_cut);
            assert!(graph_cut <= dec_auto.upper_bound);
            if dec_auto.has_direct_witness {
                assert_eq!(graph_cut, dec_auto.upper_bound);
            }
        }
    }

    let mut seen_windings = [false; 4];
    for seed in 1u64..=128 {
        let g = random_rect_torus_graph(17, 19, 500 + seed);
        let (dec, repair) = certify_torus_graph(&g, 1, seed, true).unwrap().unwrap();
        let idx = (usize::from(repair.winding()[0])) | (usize::from(repair.winding()[1]) << 1);
        seen_windings[idx] = true;
        let linear = project_mwpm_seam_spins(&repair, 5, 11);
        let bfs = reference_bfs_seam_spins(&repair, 5, 11);
        assert_eq!(linear, bfs);
        assert_eq!(
            cut_bits_packed(17, 19, repair.prefer_cut_h(), repair.prefer_cut_v(), &linear),
            g.calculate_cut_bits(&linear)
        );
        if dec.has_direct_witness {
            assert_eq!(g.calculate_cut_bits(&linear), dec.upper_bound);
        }
        if seen_windings.iter().all(|&s| s) {
            break;
        }
    }
    assert!(
        seen_windings.iter().all(|&s| s),
        "expected to cover all 4 winding states, saw {:?}",
        seen_windings
    );
}

#[test]
fn bitpacked_kw_window_known_old_cut_from_repair_and_warm_parity() {
    let mut verified_multi = 0usize;
    for &(w, h, base_seed) in &[(16usize, 16usize, 100u64), (17usize, 19usize, 200u64)] {
        for offset in 0..40u64 {
            let seed = base_seed + offset;
            let g = random_rect_torus_graph(w, h, seed);
            let (dec, repair, torus_warm) =
                certify_torus_graph_with_options(&g, 1, seed, true, 1, true)
                    .unwrap()
                    .unwrap();
            if dec.has_direct_witness {
                continue;
            }
            assert!(torus_warm.is_some());

            let kw_warm = solve_kw_from_repair_with_warm(&g, &repair, torus_warm, 6, 1).unwrap();
            let kw_cold = solve_kw_from_repair_with_warm(&g, &repair, None, 6, 1).unwrap();

            assert_eq!(kw_warm.upper_bound, dec.upper_bound);
            assert_eq!(kw_warm.init_cut, kw_cold.init_cut);
            assert_eq!(kw_warm.best_cut, g.calculate_cut_bits(&kw_warm.best_bits));
            assert_eq!(kw_cold.best_cut, g.calculate_cut_bits(&kw_cold.best_bits));
            assert!(kw_warm.best_cut >= kw_warm.init_cut);
            assert!(kw_warm.best_cut <= dec.upper_bound);
            assert!(kw_cold.best_cut >= kw_cold.init_cut);
            assert!(kw_cold.best_cut <= dec.upper_bound);

            let mut prev = kw_warm.init_cut;
            for rec in &kw_warm.window_records {
                assert_eq!(rec.cut_before, prev);
                assert!(rec.cut_after >= rec.cut_before);
                assert!(rec.cut_after <= dec.upper_bound);
                prev = rec.cut_after;
            }
            assert_eq!(prev, kw_warm.best_cut);

            let grid_graph = TorusWindowGrid::from_graph(&g).unwrap();
            let grid_repair = TorusWindowGrid::from_repair(&repair).unwrap();
            let topo = Topology::PlanarGrid2D {
                width: (w - 1) as u32,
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
            let mut warm_a = None;
            let mut warm_b = None;
            let mut cur_cut = g.calculate_cut_bits(&spins_a);

            for win_idx in 0..3 {
                let (ax, ay) = kw_window_anchor(w, h, win_idx);
                let (res_a, next_a) = grid_graph
                    .solve_window_with_warm(&g, &spins_a, ax, ay, &mut solver_a, warm_a.take())
                    .unwrap();
                let (res_b, next_b) = grid_repair
                    .solve_window_with_warm(&g, &spins_b, ax, ay, &mut solver_b, warm_b.take())
                    .unwrap();
                assert_eq!(res_a, res_b);
                assert_eq!(res_b.old_cut, cur_cut);
                assert_eq!(res_b.cut, g.calculate_cut_bits(&res_b.spins));
                assert!(res_b.cut >= cur_cut);
                assert!(res_b.cut <= dec.upper_bound);
                cur_cut = res_b.cut;
                spins_a = res_a.spins;
                spins_b = res_b.spins;
                warm_a = Some(next_a);
                warm_b = Some(next_b);
            }

            if kw_warm.windows_run >= 2 {
                verified_multi += 1;
                break;
            }
        }
    }
    assert!(verified_multi >= 2);

    let g3 = random_rect_torus_graph(3, 3, 999);
    let (_d3, r3) = certify_torus_graph(&g3, 1, 999, true).unwrap().unwrap();
    assert!(TorusWindowGrid::from_repair(&r3).is_err());
}

#[test]
fn bit_torus_and_graph_torus_cert_agree_on_non_multiple_of_64_shapes() {
    for &(w, h, seed) in &[(17u32, 19u32, 7u64), (40, 20, 11), (64, 65, 13)] {
        let torus = BitPackedTorus::generate_pm1(w, h, seed).unwrap();
        let g = torus.to_graph().unwrap();
        let (dec, repair, warm) = certify_torus_graph_with_dims(
            &g,
            Some((w as usize, h as usize)),
            1,
            seed,
            true,
            1,
            true,
        )
        .unwrap()
        .unwrap();
        let bt_res = torus.certify_kw(6, 1, true).unwrap();
        assert_eq!(bt_res.odd_faces, dec.odd_faces);
        assert_eq!(bt_res.upper_bound_u, dec.upper_bound);
        assert_eq!(bt_res.winding, repair.winding());
        assert_eq!(bt_res.certified_direct, dec.has_direct_witness);
        assert_eq!(bt_res.witness_cut, g.calculate_cut_bits(&bt_res.spins));
        assert!(bt_res.dual_cert_bytes.is_some());

        let kw_res = solve_kw_from_repair_with_warm(&g, &repair, warm, 6, 1).unwrap();
        assert_eq!(kw_res.upper_bound, bt_res.upper_bound_u);
        assert_eq!(kw_res.init_cut, bt_res.init_cut);
        assert_eq!(kw_res.best_cut, g.calculate_cut_bits(&kw_res.best_bits));
    }
}

#[test]
fn profile_unit_weight_short_circuit_and_edgeless_field_parity() {
    let (n, edges) = generate_torus_edges(TorusDim::D2, 16, 42).unwrap();
    let g_unit = Graph::from_edges(n, edges).unwrap();
    let vc_unit = VertexColoring::compute(&g_unit);
    let prof_unit = GraphProfile::analyze(&g_unit, &vc_unit);
    assert!(prof_unit.unit_weights);
    assert_eq!(prof_unit.mean_abs_weight, 1.0);
    assert_eq!(
        prof_unit.topology,
        TopologyClass::SignedTorus2D {
            width: 16,
            height: 16
        }
    );

    let g_edgeless_fields =
        Graph::from_edges_and_fields(4, Vec::new(), vec![100, -300, 0, 200]).unwrap();
    assert!(g_edgeless_fields.unit_weights());
    let vc_ef = VertexColoring::compute(&g_edgeless_fields);
    let prof_ef = GraphProfile::analyze(&g_edgeless_fields, &vc_ef);
    assert!((prof_ef.mean_abs_weight - 200.0).abs() < 1e-12);
    assert_eq!(prof_ef.topology, TopologyClass::FieldIsing);

    let mut cfg = SolveConfig::auto_for(&prof_unit, false);
    cfg.kw_windows = 6;
    cfg.sweeps = 16;
    cfg.warmup_sweeps = 8;
    cfg.interval = 8;
    cfg.replicas = 16;
    let rep = run_solve_batch(
        g_unit,
        vc_unit,
        prof_unit,
        cfg,
        BatchRunOptions {
            trials: 1,
            seed: 1,
            cores: 1,
            parallel_mode: ParallelMode::Inside,
            target_cut: None,
            stop_on_target: false,
            emit_spins: false,
        },
    )
    .unwrap();
    assert!(rep.certification.is_none());
    assert_eq!(rep.config.kw_windows, 0);
}

#[test]
fn cli_s3_f32_rejects_zero_trials_and_no_certify_zeros_kw_windows() {
    let dir = temp_test_dir("cli_issue18");
    let gset_path = dir.join("torus8.gset");
    write_torus_gset(&gset_path, TorusDim::D2, 8, 7).unwrap();

    let bin = env!("CARGO_BIN_EXE_phaseloom");

    let out_zero_trials = Command::new(bin)
        .args([
            "solve",
            gset_path.to_str().unwrap(),
            "--kernel",
            "s3-f32",
            "--trials",
            "0",
            "--sweeps",
            "8",
            "--cores",
            "1",
        ])
        .output()
        .expect("execute phaseloom s3-f32 trials=0");
    assert!(!out_zero_trials.status.success());
    let err_txt = String::from_utf8_lossy(&out_zero_trials.stderr);
    assert!(
        err_txt.contains("trials must be >= 1"),
        "unexpected stderr: {}",
        err_txt
    );

    let s3_json = dir.join("s3_f32.json");
    let out_s3_ok = Command::new(bin)
        .args([
            "solve",
            gset_path.to_str().unwrap(),
            "--kernel",
            "s3-f32",
            "--trials",
            "3",
            "--replicas",
            "16",
            "--sweeps",
            "16",
            "--warmup",
            "8",
            "--interval",
            "8",
            "--cores",
            "1",
            "--emit-spins",
            "--json-out",
            s3_json.to_str().unwrap(),
        ])
        .output()
        .expect("execute phaseloom s3-f32");
    assert!(
        out_s3_ok.status.success(),
        "s3-f32 failed: {}",
        String::from_utf8_lossy(&out_s3_ok.stderr)
    );
    let s3_val: Value = serde_json::from_str(&fs::read_to_string(&s3_json).unwrap()).unwrap();
    assert_eq!(s3_val["trials"].as_u64(), Some(3));
    assert_eq!(
        s3_val["executed_kernel"].as_str(),
        Some("s3-f32-cayley")
    );
    assert_eq!(
        s3_val["trial_records"][0]["best_spins"]
            .as_str()
            .map(str::len),
        Some(64)
    );

    let nc_json = dir.join("no_cert_kw.json");
    let out_nc = Command::new(bin)
        .args([
            "solve",
            gset_path.to_str().unwrap(),
            "--no-certify",
            "--kw-windows",
            "6",
            "--replicas",
            "16",
            "--sweeps",
            "16",
            "--warmup",
            "8",
            "--interval",
            "8",
            "--cores",
            "1",
            "--json-out",
            nc_json.to_str().unwrap(),
        ])
        .output()
        .expect("execute phaseloom --no-certify --kw-windows 6");
    assert!(
        out_nc.status.success(),
        "no-certify solve failed: {}",
        String::from_utf8_lossy(&out_nc.stderr)
    );
    let nc_val: Value = serde_json::from_str(&fs::read_to_string(&nc_json).unwrap()).unwrap();
    assert!(nc_val["certification"].is_null());
    assert_eq!(nc_val["config"]["kw_windows"].as_u64(), Some(0));

    let _ = fs::remove_dir_all(&dir);
}

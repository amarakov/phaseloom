use phaseloom::factorized::{
    estimate_factorized_working_set_bytes, factorized_residual_scratch_slot_bytes,
    solve_factorized, FactorizedBatchS1F32, FactorizedBatchS1F32W1, FactorizedBatchS1F32W2,
    FactorizedBatchS1F32W4, FactorizedBatchS3F32, FactorizedBatchS3F32W1, FactorizedBatchS3F32W2,
    FactorizedBatchS3F32W4, FactorizedIsing, FactorizedKernel, FactorizedPrecision,
    FactorizedSolveConfig, FACTORIZED_RESIDUAL_BLOCK_ROWS,
};
use phaseloom::graph::{Graph, VertexColoring};
use phaseloom::rgcx::PairSchedule;
use phaseloom::s3::{
    solve_s3_f32_w8, F32x1 as S3F32x1, F32x2 as S3F32x2, F32x4 as S3F32x4, F32x8 as S3F32x8,
    S3ColorGraph, S3FastConfig, S3RetractionMode, S3StateF32W1, S3StateF32W2, S3StateF32W4,
    S3StateF32W8,
};
use phaseloom::solver::estimate_s3_f32_working_set_bytes;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn build_torus_graph(side: usize, seed: u64) -> Graph {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut edges = Vec::with_capacity(side * side * 2);
    for y in 0..side {
        for x in 0..side {
            let u = (y * side + x) as u32;
            let right = (y * side + (x + 1) % side) as u32;
            let down = (((y + 1) % side) * side + x) as u32;
            edges.push((u, right, if rng.random_bool(0.5) { 1 } else { -1 }));
            edges.push((u, down, if rng.random_bool(0.5) { 1 } else { -1 }));
        }
    }
    Graph::from_edges(side * side, edges).expect("valid torus graph")
}

fn build_csr_graph(n: usize, seed: u64, with_fields: bool) -> Graph {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut edges = Vec::new();
    for u in 0..n {
        for step in [1usize, 3, 5] {
            let v = (u + step) % n;
            if u < v {
                let w = if rng.random_bool(0.5) {
                    rng.random_range(1..=4)
                } else {
                    -rng.random_range(1..=4)
                };
                edges.push((u as u32, v as u32, w));
            }
        }
    }
    let fields = if with_fields {
        (0..n).map(|_| rng.random_range(-3..=3)).collect()
    } else {
        vec![0; n]
    };
    Graph::from_edges_and_fields_csr(n, edges, fields).expect("valid csr graph")
}

fn build_factorized_model(n: usize, m: usize, seed: u64) -> FactorizedIsing {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut col_offsets = Vec::with_capacity(n + 1);
    let mut row_idx = Vec::new();
    let mut values = Vec::new();
    col_offsets.push(0u32);
    for _ in 0..n {
        let k = rng.random_range(2..=5);
        let mut rows = Vec::with_capacity(k);
        while rows.len() < k {
            let r = rng.random_range(0..m) as u32;
            if !rows.contains(&r) {
                rows.push(r);
            }
        }
        rows.sort_unstable();
        for r in rows {
            row_idx.push(r);
            values.push(rng.random_range(-1.5_f64..1.5_f64));
        }
        col_offsets.push(row_idx.len() as u32);
    }
    let b: Vec<f64> = (0..m).map(|_| rng.random_range(-2.0..2.0)).collect();
    let mut reg_edges = Vec::new();
    for i in 0..n.saturating_sub(1) {
        reg_edges.push((i as u32, (i + 1) as u32, rng.random_range(-0.5..0.5)));
    }
    let linear: Vec<f64> = (0..n).map(|_| rng.random_range(-0.4..0.4)).collect();
    FactorizedIsing::new(m, n, col_offsets, row_idx, values, b, 0.7, reg_edges, linear)
        .expect("valid factorized model")
}

#[test]
fn s3_f32_lane_widths_have_exact_sizes_and_bit_exact_trajectories() {
    assert_eq!(std::mem::size_of::<S3F32x1>(), 4);
    assert_eq!(std::mem::size_of::<S3F32x2>(), 8);
    assert_eq!(std::mem::size_of::<S3F32x4>(), 16);
    assert_eq!(std::mem::size_of::<S3F32x8>(), 32);

    let g_torus = build_torus_graph(8, 44_001);
    let vc_torus = VertexColoring::compute(&g_torus);
    let s3_torus = S3ColorGraph::from_graph(&g_torus, &vc_torus);

    let g_csr = build_csr_graph(48, 44_002, false);
    let vc_csr = VertexColoring::compute(&g_csr);
    let s3_csr = S3ColorGraph::from_graph(&g_csr, &vc_csr);

    let g_field = build_csr_graph(48, 44_003, true);
    let vc_field = VertexColoring::compute(&g_field);
    let s3_field = S3ColorGraph::from_graph(&g_field, &vc_field);

    let seeds8 = [101u64, 202, 303, 404, 505, 606, 707, 808];

    for (label, g, vc, s3g) in [
        ("torus", &g_torus, &vc_torus, &s3_torus),
        ("csr", &g_csr, &vc_csr, &s3_csr),
        ("field", &g_field, &vc_field, &s3_field),
    ] {
        let n = g.num_nodes();
        for mode in [S3RetractionMode::Cayley, S3RetractionMode::Projective] {
            let mut st8 = S3StateF32W8::new(n, &seeds8);
            let mut st4_lo = S3StateF32W4::new(n, &seeds8[..4]);
            let mut st4_hi = S3StateF32W4::new(n, &seeds8[4..]);
            let mut st2s: Vec<S3StateF32W2> = seeds8
                .chunks_exact(2)
                .map(|c| S3StateF32W2::new(n, c))
                .collect();
            let mut st1s: Vec<S3StateF32W1> = seeds8
                .iter()
                .map(|&s| S3StateF32W1::new(n, &[s]))
                .collect();

            for _ in 0..3 {
                st8.step_sweeps_with_mode_and_graph(s3g, g, vc, 12, 0.08, mode);
                st4_lo.step_sweeps_with_mode_and_graph(s3g, g, vc, 12, 0.08, mode);
                st4_hi.step_sweeps_with_mode_and_graph(s3g, g, vc, 12, 0.08, mode);
                for st2 in &mut st2s {
                    st2.step_sweeps_with_mode_and_graph(s3g, g, vc, 12, 0.08, mode);
                }
                for st1 in &mut st1s {
                    st1.step_sweeps_with_mode_and_graph(s3g, g, vc, 12, 0.08, mode);
                }

                let mut ref8 = vec![vec![[0.0_f32; 4]; n]; 8];
                {
                    let mut refs: Vec<&mut [[f32; 4]]> =
                        ref8.iter_mut().map(|v| v.as_mut_slice()).collect();
                    st8.unpack_into_f32(&mut refs);
                }

                let mut out4 = vec![vec![[0.0_f32; 4]; n]; 8];
                {
                    let (lo, hi) = out4.split_at_mut(4);
                    let mut lo_refs: Vec<&mut [[f32; 4]]> =
                        lo.iter_mut().map(|v| v.as_mut_slice()).collect();
                    let mut hi_refs: Vec<&mut [[f32; 4]]> =
                        hi.iter_mut().map(|v| v.as_mut_slice()).collect();
                    st4_lo.unpack_into_f32(&mut lo_refs);
                    st4_hi.unpack_into_f32(&mut hi_refs);
                }

                for l in 0..8 {
                    let mut out1 = vec![[0.0_f32; 4]; n];
                    st1s[l].unpack_into_f32(&mut [out1.as_mut_slice()]);
                    let pair = l / 2;
                    let sub = l % 2;
                    let mut pair_a = vec![[0.0_f32; 4]; n];
                    let mut pair_b = vec![[0.0_f32; 4]; n];
                    st2s[pair].unpack_into_f32(&mut [pair_a.as_mut_slice(), pair_b.as_mut_slice()]);
                    let out2 = if sub == 0 { &pair_a } else { &pair_b };

                    for u in 0..n {
                        for c in 0..4 {
                            let expected = ref8[l][u][c].to_bits();
                            assert_eq!(
                                out4[l][u][c].to_bits(),
                                expected,
                                "W4 mismatch on {} {:?} lane {} node {} comp {}",
                                label,
                                mode,
                                l,
                                u,
                                c
                            );
                            assert_eq!(
                                out2[u][c].to_bits(),
                                expected,
                                "W2 mismatch on {} {:?} lane {} node {} comp {}",
                                label,
                                mode,
                                l,
                                u,
                                c
                            );
                            assert_eq!(
                                out1[u][c].to_bits(),
                                expected,
                                "W1 mismatch on {} {:?} lane {} node {} comp {}",
                                label,
                                mode,
                                l,
                                u,
                                c
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn solve_s3_f32_adaptive_batches_parity_across_replica_matrix() {
    let g_torus = build_torus_graph(8, 44_101);
    let vc_torus = VertexColoring::compute(&g_torus);
    let g_field = build_csr_graph(48, 44_102, true);
    let vc_field = VertexColoring::compute(&g_field);

    let replica_counts = [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15];

    for (label, g, vc) in [("torus", &g_torus, &vc_torus), ("field", &g_field, &vc_field)] {
        for no_rgcx in [true, false] {
            for rc in [4usize, 10usize] {
                let ref8_cfg = S3FastConfig {
                    replicas: 8,
                    sweeps: 32,
                    warmup_sweeps: 8,
                    interval: 8,
                    alpha_deg: 2.5,
                    retraction: S3RetractionMode::Projective,
                    no_rgcx: true,
                    pair_schedule: PairSchedule::Butterfly2,
                    s3_random_cuts: rc,
                    seed: 44_200,
                    cores: 1,
                };
                let ref8 = solve_s3_f32_w8(g, vc, &ref8_cfg).expect("ref8 solve");

                for &r in &replica_counts {
                    let cfg1 = S3FastConfig {
                        replicas: r,
                        sweeps: 32,
                        warmup_sweeps: 8,
                        interval: 8,
                        alpha_deg: 2.5,
                        retraction: S3RetractionMode::Projective,
                        no_rgcx,
                        pair_schedule: PairSchedule::Butterfly2,
                        s3_random_cuts: rc,
                        seed: 44_200,
                        cores: 1,
                    };
                    let mut cfg4 = cfg1.clone();
                    cfg4.cores = 4;
                    let r1 = solve_s3_f32_w8(g, vc, &cfg1).expect("cores=1 solve");
                    let r4 = solve_s3_f32_w8(g, vc, &cfg4).expect("cores=4 solve");

                    assert_eq!(r1.best_cut, r4.best_cut, "{} r={} norgcx={} rc={}", label, r, no_rgcx, rc);
                    assert_eq!(r1.best_ising_energy, r4.best_ising_energy);
                    assert_eq!(r1.cuts, r4.cuts);
                    assert_eq!(r1.best_bits, r4.best_bits);
                    assert_eq!(r1.pass_stats, r4.pass_stats);
                    assert_eq!(r1.sweeps_executed, r4.sweeps_executed);

                    if no_rgcx && r <= 8 {
                        assert_eq!(
                            r1.cuts[..r],
                            ref8.cuts[..r],
                            "lane parity mismatch on {} r={} rc={}",
                            label,
                            r,
                            rc
                        );
                    }
                    if no_rgcx && r == 1 {
                        assert_eq!(r1.best_cut, ref8.cuts[0]);
                    }
                }
            }
        }
    }
}

#[test]
fn factorized_f32_lane_widths_bit_exact_and_solve_parity_matrix() {
    assert_eq!(std::mem::size_of::<phaseloom::factorized::F32x1>(), 4);
    assert_eq!(std::mem::size_of::<phaseloom::factorized::F32x2>(), 8);
    assert_eq!(std::mem::size_of::<phaseloom::factorized::F32x4>(), 16);
    assert_eq!(std::mem::size_of::<phaseloom::factorized::F32x8>(), 32);

    let model = build_factorized_model(48, 36, 44_300);
    let n = model.num_vars();
    let _m = model.num_meas();
    let mut rng = ChaCha8Rng::seed_from_u64(44_301);

    let init_s1: Vec<Vec<[f64; 2]>> = (0..8)
        .map(|_| {
            (0..n)
                .map(|_| {
                    let ang = rng.random_range(0.0_f64..std::f64::consts::TAU);
                    let (s, c) = ang.sin_cos();
                    [c, s]
                })
                .collect()
        })
        .collect();
    let refs_s1: Vec<&[[f64; 2]]> = init_s1.iter().map(|v| v.as_slice()).collect();

    let mut s1_w8 = FactorizedBatchS1F32::new(&model, 8, 9901);
    s1_w8.pack_from_slices(&model, &refs_s1);
    let mut s1_w4_lo = FactorizedBatchS1F32W4::new(&model, 4, 9901);
    s1_w4_lo.pack_from_slices(&model, &refs_s1[..4]);
    let mut s1_w4_hi = FactorizedBatchS1F32W4::new(&model, 4, 9901);
    s1_w4_hi.pack_from_slices(&model, &refs_s1[4..]);
    let mut s1_w2s: Vec<FactorizedBatchS1F32W2> = refs_s1
        .chunks_exact(2)
        .map(|c| {
            let mut b = FactorizedBatchS1F32W2::new(&model, 2, 9901);
            b.pack_from_slices(&model, c);
            b
        })
        .collect();
    let mut s1_w1s: Vec<FactorizedBatchS1F32W1> = refs_s1
        .iter()
        .map(|&s| {
            let mut b = FactorizedBatchS1F32W1::new(&model, 1, 9901);
            b.pack_from_slices(&model, &[s]);
            b
        })
        .collect();

    s1_w8.step_sweeps(&model, 18, 0.35);
    s1_w4_lo.step_sweeps(&model, 18, 0.35);
    s1_w4_hi.step_sweeps(&model, 18, 0.35);
    for b in &mut s1_w2s {
        b.step_sweeps(&model, 18, 0.35);
    }
    for b in &mut s1_w1s {
        b.step_sweeps(&model, 18, 0.35);
    }

    let mut out8_s1 = vec![vec![[0.0_f64; 2]; n]; 8];
    {
        let mut refs: Vec<&mut [[f64; 2]]> = out8_s1.iter_mut().map(|v| v.as_mut_slice()).collect();
        s1_w8.unpack_into_slices(&mut refs);
    }
    let mut out4_s1 = vec![vec![[0.0_f64; 2]; n]; 8];
    {
        let (lo, hi) = out4_s1.split_at_mut(4);
        let mut lo_r: Vec<&mut [[f64; 2]]> = lo.iter_mut().map(|v| v.as_mut_slice()).collect();
        let mut hi_r: Vec<&mut [[f64; 2]]> = hi.iter_mut().map(|v| v.as_mut_slice()).collect();
        s1_w4_lo.unpack_into_slices(&mut lo_r);
        s1_w4_hi.unpack_into_slices(&mut hi_r);
    }
    for l in 0..8 {
        let mut out1 = vec![[0.0_f64; 2]; n];
        s1_w1s[l].unpack_into_slices(&mut [out1.as_mut_slice()]);
        let mut pair_a = vec![[0.0_f64; 2]; n];
        let mut pair_b = vec![[0.0_f64; 2]; n];
        s1_w2s[l / 2].unpack_into_slices(&mut [pair_a.as_mut_slice(), pair_b.as_mut_slice()]);
        let out2 = if l % 2 == 0 { &pair_a } else { &pair_b };
        for i in 0..n {
            for c in 0..2 {
                let expected = out8_s1[l][i][c].to_bits();
                assert_eq!(out4_s1[l][i][c].to_bits(), expected);
                assert_eq!(out2[i][c].to_bits(), expected);
                assert_eq!(out1[i][c].to_bits(), expected);
            }
        }
        let lf8 = s1_w8.local_field_lanes(&model, l);
        let lf1 = s1_w1s[l].local_field_lanes(&model, l);
        assert_eq!(lf1[0][0].to_bits(), lf8[l][0].to_bits());
        assert_eq!(lf1[0][1].to_bits(), lf8[l][1].to_bits());
    }

    let init_s3: Vec<Vec<[f64; 4]>> = (0..8)
        .map(|_| {
            (0..n)
                .map(|_| {
                    let a = rng.random_range(-1.0_f64..1.0_f64);
                    let b = rng.random_range(-1.0_f64..1.0_f64);
                    let c = rng.random_range(-1.0_f64..1.0_f64);
                    let d = rng.random_range(-1.0_f64..1.0_f64);
                    let inv = 1.0 / (a * a + b * b + c * c + d * d).sqrt();
                    [a * inv, b * inv, c * inv, d * inv]
                })
                .collect()
        })
        .collect();
    let refs_s3: Vec<&[[f64; 4]]> = init_s3.iter().map(|v| v.as_slice()).collect();

    let mut s3_w8 = FactorizedBatchS3F32::new(&model, 8, 9902);
    s3_w8.pack_from_slices(&model, &refs_s3);
    let mut s3_w4_lo = FactorizedBatchS3F32W4::new(&model, 4, 9902);
    s3_w4_lo.pack_from_slices(&model, &refs_s3[..4]);
    let mut s3_w4_hi = FactorizedBatchS3F32W4::new(&model, 4, 9902);
    s3_w4_hi.pack_from_slices(&model, &refs_s3[4..]);
    let mut s3_w2s: Vec<FactorizedBatchS3F32W2> = refs_s3
        .chunks_exact(2)
        .map(|c| {
            let mut b = FactorizedBatchS3F32W2::new(&model, 2, 9902);
            b.pack_from_slices(&model, c);
            b
        })
        .collect();
    let mut s3_w1s: Vec<FactorizedBatchS3F32W1> = refs_s3
        .iter()
        .map(|&s| {
            let mut b = FactorizedBatchS3F32W1::new(&model, 1, 9902);
            b.pack_from_slices(&model, &[s]);
            b
        })
        .collect();

    s3_w8.step_sweeps(&model, 18, 0.35);
    s3_w4_lo.step_sweeps(&model, 18, 0.35);
    s3_w4_hi.step_sweeps(&model, 18, 0.35);
    for b in &mut s3_w2s {
        b.step_sweeps(&model, 18, 0.35);
    }
    for b in &mut s3_w1s {
        b.step_sweeps(&model, 18, 0.35);
    }

    let mut out8_s3 = vec![vec![[0.0_f64; 4]; n]; 8];
    {
        let mut refs: Vec<&mut [[f64; 4]]> = out8_s3.iter_mut().map(|v| v.as_mut_slice()).collect();
        s3_w8.unpack_into_slices(&mut refs);
    }
    let mut out4_s3 = vec![vec![[0.0_f64; 4]; n]; 8];
    {
        let (lo, hi) = out4_s3.split_at_mut(4);
        let mut lo_r: Vec<&mut [[f64; 4]]> = lo.iter_mut().map(|v| v.as_mut_slice()).collect();
        let mut hi_r: Vec<&mut [[f64; 4]]> = hi.iter_mut().map(|v| v.as_mut_slice()).collect();
        s3_w4_lo.unpack_into_slices(&mut lo_r);
        s3_w4_hi.unpack_into_slices(&mut hi_r);
    }
    for l in 0..8 {
        let mut out1 = vec![[0.0_f64; 4]; n];
        s3_w1s[l].unpack_into_slices(&mut [out1.as_mut_slice()]);
        let mut pair_a = vec![[0.0_f64; 4]; n];
        let mut pair_b = vec![[0.0_f64; 4]; n];
        s3_w2s[l / 2].unpack_into_slices(&mut [pair_a.as_mut_slice(), pair_b.as_mut_slice()]);
        let out2 = if l % 2 == 0 { &pair_a } else { &pair_b };
        for i in 0..n {
            for c in 0..4 {
                let expected = out8_s3[l][i][c].to_bits();
                assert_eq!(out4_s3[l][i][c].to_bits(), expected);
                assert_eq!(out2[i][c].to_bits(), expected);
                assert_eq!(out1[i][c].to_bits(), expected);
            }
        }
        let lf8 = s3_w8.local_field_lanes(&model, l);
        let lf1 = s3_w1s[l].local_field_lanes(&model, l);
        for c in 0..4 {
            assert_eq!(lf1[0][c].to_bits(), lf8[l][c].to_bits());
        }
    }

    let replica_counts = [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15];
    for kernel in [FactorizedKernel::S1, FactorizedKernel::S3] {
        for no_rgcx in [true, false] {
            for &r in &replica_counts {
                let cfg1 = FactorizedSolveConfig {
                    kernel,
                    replicas: r,
                    sweeps: 24,
                    warmup: 8,
                    interval: 8,
                    alpha_deg: Some(25.0),
                    temperature: None,
                    temp_final: None,
                    quench: false,
                    no_rgcx,
                    pair_schedule: PairSchedule::Butterfly2,
                    time_limit_s: None,
                    seed: 44_400,
                    cores: 1,
                    exact_f64: false,
                };
                let mut cfg4 = cfg1.clone();
                cfg4.cores = 4;
                let r1 = solve_factorized(&model, &cfg1).expect("cores=1 solve");
                let r4 = solve_factorized(&model, &cfg4).expect("cores=4 solve");
                assert!(r1.f32_simd_used);
                assert_eq!(r1.best_x, r4.best_x);
                assert_eq!(r1.best_energy.to_bits(), r4.best_energy.to_bits());
                assert_eq!(r1.rgcx_stats, r4.rgcx_stats);
                assert_eq!(r1.sweeps_executed, r4.sweeps_executed);
            }
        }
    }
}

#[test]
fn active_lane_ram_estimators_charge_exact_tail_widths() {
    let n = 100_000_000usize;
    let ws_r1 = estimate_s3_f32_working_set_bytes(n, false, 1, true, 4, 1);
    let ws_r8 = estimate_s3_f32_working_set_bytes(n, false, 8, true, 4, 1);
    let ws_r9 = estimate_s3_f32_working_set_bytes(n, false, 9, true, 4, 1);
    let ws_r16 = estimate_s3_f32_working_set_bytes(n, false, 16, true, 4, 1);

    let one_lane_phase = n * 16;
    assert_eq!(one_lane_phase, 1_600_000_000);
    assert!(ws_r1 < 2_500_000_000, "R=1 S3-f32 estimator too large: {}", ws_r1);
    assert_eq!(ws_r16 - ws_r8, 8 * (n.div_ceil(64) * 8 + one_lane_phase));
    assert_eq!(ws_r9 - ws_r8, n.div_ceil(64) * 8 + one_lane_phase);

    let ws_r6 = estimate_s3_f32_working_set_bytes(n, false, 6, true, 4, 1);
    let ws_r4 = estimate_s3_f32_working_set_bytes(n, false, 4, true, 4, 1);
    assert_eq!(ws_r6 - ws_r4, 2 * (n.div_ceil(64) * 8 + one_lane_phase));

    let m = 100_000_000usize;
    let nnz = 1_000_000_000usize;
    let f_s3_r1 = estimate_factorized_working_set_bytes(
        n,
        m,
        nnz,
        n,
        FactorizedKernel::S3,
        1,
        8,
        FactorizedPrecision::F32,
        false,
        1,
    );
    let f_s3_r8 = estimate_factorized_working_set_bytes(
        n,
        m,
        nnz,
        n,
        FactorizedKernel::S3,
        8,
        8,
        FactorizedPrecision::F32,
        false,
        1,
    );
    let f_s3_r9 = estimate_factorized_working_set_bytes(
        n,
        m,
        nnz,
        n,
        FactorizedKernel::S3,
        9,
        8,
        FactorizedPrecision::F32,
        false,
        1,
    );
    let f_s3_r16 = estimate_factorized_working_set_bytes(
        n,
        m,
        nnz,
        n,
        FactorizedKernel::S3,
        16,
        8,
        FactorizedPrecision::F32,
        false,
        1,
    );
    let slot_w1 = factorized_residual_scratch_slot_bytes(
        m,
        n,
        4 * 8,
        FACTORIZED_RESIDUAL_BLOCK_ROWS,
    );
    let slot_w8 = factorized_residual_scratch_slot_bytes(
        m,
        n,
        4 * 8 * 8,
        FACTORIZED_RESIDUAL_BLOCK_ROWS,
    );
    assert_eq!(slot_w8, slot_w1 * 8);
    let per_lane_s3 = (n * 2 + m * 8) + (n + m) * 16;
    let order_bytes = n * 4;
    assert_eq!(f_s3_r8 - f_s3_r1, 7 * per_lane_s3 + (slot_w8 - slot_w1));
    assert_eq!(f_s3_r9 - f_s3_r8, per_lane_s3 + order_bytes);
    assert_eq!(f_s3_r16 - f_s3_r8, 8 * per_lane_s3 + order_bytes);
}

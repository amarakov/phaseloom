use phaseloom::graph::{generate_torus_edges, Graph, TorusDim, VertexColoring};
use phaseloom::rgcx::{
    ContinuousReplica, PairSchedule, RgcxEngine, RgcxPassStats, RgcxReplica, S3ReplicaF32,
    S3ReplicaF64,
};
use phaseloom::s1::{rad_to_u16, S1ColorGraph, S1StateW16, S1StateW8, U16_HALF_TURN};
use phaseloom::s3::{
    align_and_binarize_s3_emergent_plane, align_and_binarize_s3_emergent_plane_f32,
    householder_align_to_e0_f32, householder_align_to_e0_f64, solve_s3_f32_w8,
    solve_s3_f32_w8_with_color_graph, S3AlignScratch, S3ColorGraph, S3FastConfig,
    S3RetractionMode, S3StateF32W4, S3StateF32W8, S3StateF64, S3StateF64W4,
};
use rand::distr::{Distribution, Uniform};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::StandardNormal;

fn ref_random_unit_4d(rng: &mut ChaCha8Rng) -> [f64; 4] {
    loop {
        let x0: f64 = StandardNormal.sample(rng);
        let x1: f64 = StandardNormal.sample(rng);
        let x2: f64 = StandardNormal.sample(rng);
        let x3: f64 = StandardNormal.sample(rng);
        let n2 = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        if n2 > 1e-24 && n2.is_finite() {
            let inv = 1.0 / n2.sqrt();
            return [x0 * inv, x1 * inv, x2 * inv, x3 * inv];
        }
    }
}

fn ref_jacobi_eigen_4x4(mut a: [[f64; 4]; 4]) -> ([f64; 4], [[f64; 4]; 4]) {
    let mut v = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    for _ in 0..16 {
        let mut max_off = 0.0_f64;
        for p in 0..4 {
            for q in (p + 1)..4 {
                let apq = a[p][q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq < 1e-15 {
                    continue;
                }
                let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let app = a[p][p] - t * apq;
                let aqq = a[q][q] + t * apq;
                a[p][p] = app;
                a[q][q] = aqq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;
                for r in 0..4 {
                    if r != p && r != q {
                        let arp = a[r][p];
                        let arq = a[r][q];
                        let nrp = c * arp - s * arq;
                        let nrq = s * arp + c * arq;
                        a[r][p] = nrp;
                        a[p][r] = nrp;
                        a[r][q] = nrq;
                        a[q][r] = nrq;
                    }
                }
                for row in &mut v {
                    let vp = row[p];
                    let vq = row[q];
                    row[p] = c * vp - s * vq;
                    row[q] = s * vp + c * vq;
                }
            }
        }
        if max_off < 1e-14 {
            break;
        }
    }
    let mut pairs: [(f64, usize); 4] = [(a[0][0], 0), (a[1][1], 1), (a[2][2], 2), (a[3][3], 3)];
    pairs.sort_by(|x, y| y.0.total_cmp(&x.0));
    let mut evals = [0.0; 4];
    let mut evecs = [[0.0; 4]; 4];
    for (rank, &(ev, col)) in pairs.iter().enumerate() {
        evals[rank] = ev;
        for (row, v_row) in v.iter().enumerate() {
            evecs[rank][row] = v_row[col];
        }
    }
    (evals, evecs)
}

fn ref_unfused_align_and_binarize_f64(
    graph: &Graph,
    rep: &mut RgcxReplica<S3ReplicaF64>,
    num_random_cuts: usize,
    rng: &mut ChaCha8Rng,
) {
    const K: usize = 64;
    const RAD_TO_U16_F64: f64 = 65536.0 / (2.0 * std::f64::consts::PI);
    let n = graph.num_nodes();
    let mut tmp_bits = vec![0u64; graph.num_words()];
    let mut bits = vec![0u64; graph.num_words()];
    let vecs = rep.state().0.clone();
    assert_eq!(vecs.len(), n);

    for (i, v) in vecs.iter().enumerate() {
        if v[0] >= 0.0 {
            bits[i >> 6] |= 1u64 << (i & 63);
        }
    }
    if graph.has_fields() {
        let cut = graph.calculate_cut_bits(&bits);
        rep.set_bits_and_cut(bits, cut);
        return;
    }

    let mut best_cut = graph.calculate_cut_bits(&bits);
    let mut best_normal = [1.0_f64, 0.0, 0.0, 0.0];
    let mut need_householder = false;

    let mut cov = [[0.0_f64; 4]; 4];
    for v in vecs.iter() {
        for r in 0..4 {
            for c in r..4 {
                cov[r][c] += v[r] * v[c];
            }
        }
    }
    for r in 0..4 {
        for c in 0..r {
            cov[r][c] = cov[c][r];
        }
    }
    let (_evals, evecs) = ref_jacobi_eigen_4x4(cov);
    let v1 = evecs[0];
    let v2 = evecs[1];

    let mut k_flip = vec![0u8; n];
    tmp_bits.fill(0);
    for (i, p) in vecs.iter().enumerate() {
        let x = p[0] * v1[0] + p[1] * v1[1] + p[2] * v1[2] + p[3] * v1[3];
        let y = p[0] * v2[0] + p[1] * v2[1] + p[2] * v2[2] + p[3] * v2[3];
        if x == 0.0 && y == 0.0 {
            tmp_bits[i >> 6] |= 1u64 << (i & 63);
            k_flip[i] = K as u8;
            continue;
        }
        let ang = y.atan2(x);
        let ang_pos = if ang < 0.0 {
            ang + 2.0 * std::f64::consts::PI
        } else {
            ang
        };
        let p_u16 = (ang_pos * RAD_TO_U16_F64) as u32 as u16;
        if p_u16 < U16_HALF_TURN {
            tmp_bits[i >> 6] |= 1u64 << (i & 63);
        }
        let q = p_u16 & 0x7FFF;
        k_flip[i] = ((q >> 9) + 1) as u8;
    }

    let mut diff = [0i64; K + 1];
    for &(u, v, w) in graph.edges() {
        let ui = u as usize;
        let vi = v as usize;
        let w64 = i64::from(w);
        let su = (tmp_bits[ui >> 6] >> (ui & 63)) & 1;
        let sv = (tmp_bits[vi >> 6] >> (vi & 63)) & 1;
        let ku = k_flip[ui] as usize;
        let kv = k_flip[vi] as usize;
        let (ka, kb) = if ku <= kv { (ku, kv) } else { (kv, ku) };
        if su != sv {
            diff[0] += w64;
            if ka < kb {
                diff[ka] -= w64;
                diff[kb] += w64;
            }
        } else if ka < kb {
            diff[ka] += w64;
            diff[kb] -= w64;
        }
    }

    let mut cur = 0i64;
    let mut best_est = i64::MIN;
    let mut best_k = 0usize;
    for (k, &d) in diff.iter().take(K).enumerate() {
        cur += d;
        if cur > best_est {
            best_est = cur;
            best_k = k;
        }
    }
    let theta = (best_k as f64) * (std::f64::consts::PI / (K as f64));
    let (st, ct) = theta.sin_cos();
    let plane_normal = [
        -st * v1[0] + ct * v2[0],
        -st * v1[1] + ct * v2[1],
        -st * v1[2] + ct * v2[2],
        -st * v1[3] + ct * v2[3],
    ];
    let pnorm = (plane_normal[0] * plane_normal[0]
        + plane_normal[1] * plane_normal[1]
        + plane_normal[2] * plane_normal[2]
        + plane_normal[3] * plane_normal[3])
    .sqrt();
    if pnorm >= 1e-15 && pnorm.is_finite() {
        let m = [
            plane_normal[0] / pnorm,
            plane_normal[1] / pnorm,
            plane_normal[2] / pnorm,
            plane_normal[3] / pnorm,
        ];
        let eval_n = if m[0] > 0.0 && m[0] <= 1.0 - 1e-13 {
            [-m[0], -m[1], -m[2], -m[3]]
        } else {
            m
        };
        tmp_bits.fill(0);
        for (i, v) in vecs.iter().enumerate() {
            let dot = v[0] * eval_n[0] + v[1] * eval_n[1] + v[2] * eval_n[2] + v[3] * eval_n[3];
            if dot >= 0.0 {
                tmp_bits[i >> 6] |= 1u64 << (i & 63);
            }
        }
        let exact_plane_cut = graph.calculate_cut_bits(&tmp_bits);
        if exact_plane_cut > best_cut {
            best_cut = exact_plane_cut;
            best_normal = eval_n;
            need_householder = true;
        }
    }

    for _ in 0..num_random_cuts {
        let n_rand = ref_random_unit_4d(rng);
        tmp_bits.fill(0);
        for (i, v) in vecs.iter().enumerate() {
            let dot = v[0] * n_rand[0] + v[1] * n_rand[1] + v[2] * n_rand[2] + v[3] * n_rand[3];
            if dot >= 0.0 {
                tmp_bits[i >> 6] |= 1u64 << (i & 63);
            }
        }
        let c = graph.calculate_cut_bits(&tmp_bits);
        if c > best_cut {
            best_cut = c;
            best_normal = n_rand;
            need_householder = true;
        }
    }

    let mut vecs = vecs;
    if need_householder {
        householder_align_to_e0_f64(&mut vecs, best_normal);
        bits.fill(0);
        for (i, v) in vecs.iter().enumerate() {
            if v[0] >= 0.0 {
                bits[i >> 6] |= 1u64 << (i & 63);
            }
        }
        let cut = graph.calculate_cut_bits(&bits);
        *rep.state_mut() = S3ReplicaF64(vecs);
        rep.set_bits_and_cut(bits, cut);
    } else {
        rep.set_bits_and_cut(bits, best_cut);
    }
}

#[test]
fn s3_node_outer_init_and_tiled_pack_unpack_match_reference() {
    for &n in &[0usize, 1, 15, 16, 17, 31, 32, 33, 64, 131] {
        let seeds8: [u64; 8] = std::array::from_fn(|l| 700 + (l as u64) * 19);

        let st_f64_w2 = S3StateF64::new(n, &seeds8[..2]);
        let st_f64_w4 = S3StateF64W4::new(n, &seeds8[..4]);
        let st_f32_w4 = S3StateF32W4::new(n, &seeds8[..4]);
        let st_f32_w8 = S3StateF32W8::new(n, &seeds8);

        let mut expected_f64 = vec![vec![[0.0_f64; 4]; n]; 8];
        let mut expected_f32 = vec![vec![[0.0_f32; 4]; n]; 8];
        for (l, &seed) in seeds8.iter().enumerate() {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            for i in 0..n {
                let v = ref_random_unit_4d(&mut rng);
                expected_f64[l][i] = v;
                let x0 = v[0] as f32;
                let x1 = v[1] as f32;
                let x2 = v[2] as f32;
                let x3 = v[3] as f32;
                let inv = 1.0_f32 / (x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3).sqrt();
                expected_f32[l][i] = [x0 * inv, x1 * inv, x2 * inv, x3 * inv];
            }
        }

        let mut out_w2 = vec![vec![[0.0_f64; 4]; n]; 2];
        {
            let mut refs: Vec<&mut [[f64; 4]]> =
                out_w2.iter_mut().map(|v| v.as_mut_slice()).collect();
            st_f64_w2.unpack_into(&mut refs);
        }
        assert_eq!(out_w2[0], expected_f64[0]);
        assert_eq!(out_w2[1], expected_f64[1]);

        let mut out_w4 = vec![vec![[0.0_f64; 4]; n]; 4];
        {
            let mut refs: Vec<&mut [[f64; 4]]> =
                out_w4.iter_mut().map(|v| v.as_mut_slice()).collect();
            st_f64_w4.unpack_into(&mut refs);
        }
        for l in 0..4 {
            assert_eq!(out_w4[l], expected_f64[l]);
        }

        let mut out32_w4 = vec![vec![[0.0_f32; 4]; n]; 4];
        {
            let mut refs: Vec<&mut [[f32; 4]]> =
                out32_w4.iter_mut().map(|v| v.as_mut_slice()).collect();
            st_f32_w4.unpack_into_f32(&mut refs);
        }
        for l in 0..4 {
            assert_eq!(out32_w4[l], expected_f32[l]);
        }

        let mut out32_w8 = vec![vec![[0.0_f32; 4]; n]; 8];
        {
            let mut refs: Vec<&mut [[f32; 4]]> =
                out32_w8.iter_mut().map(|v| v.as_mut_slice()).collect();
            st_f32_w8.unpack_into_f32(&mut refs);
        }
        let mut out64_from_f32 = vec![vec![[0.0_f64; 4]; n]; 8];
        {
            let mut refs: Vec<&mut [[f64; 4]]> = out64_from_f32
                .iter_mut()
                .map(|v| v.as_mut_slice())
                .collect();
            st_f32_w8.unpack_into(&mut refs);
        }
        for l in 0..8 {
            assert_eq!(out32_w8[l], expected_f32[l]);
            for i in 0..n {
                for c in 0..4 {
                    assert_eq!(out64_from_f32[l][i][c], f64::from(expected_f32[l][i][c]));
                }
            }
        }

        let mut partial_w8 = S3StateF32W8::new(n, &[0; 8]);
        let src_partial: Vec<&[[f32; 4]]> = expected_f32[..3].iter().map(|v| v.as_slice()).collect();
        partial_w8.pack_from_f32(&src_partial);
        let mut rt_partial = vec![vec![[0.0_f32; 4]; n]; 8];
        {
            let mut refs: Vec<&mut [[f32; 4]]> =
                rt_partial.iter_mut().map(|v| v.as_mut_slice()).collect();
            partial_w8.unpack_into_f32(&mut refs);
        }
        for l in 0..3 {
            assert_eq!(rt_partial[l], expected_f32[l]);
        }
        for lane in rt_partial.iter().take(8).skip(3) {
            assert_eq!(lane, &expected_f32[0]);
        }

        let mut partial_f64 = S3StateF64W4::new(n, &[0; 4]);
        let src_f64_p: Vec<&[[f64; 4]]> = expected_f64[..2].iter().map(|v| v.as_slice()).collect();
        partial_f64.pack_from(&src_f64_p);
        let mut rt_f64_p = vec![vec![[0.0_f64; 4]; n]; 4];
        {
            let mut refs: Vec<&mut [[f64; 4]]> =
                rt_f64_p.iter_mut().map(|v| v.as_mut_slice()).collect();
            partial_f64.unpack_into(&mut refs);
        }
        assert_eq!(rt_f64_p[0], expected_f64[0]);
        assert_eq!(rt_f64_p[1], expected_f64[1]);
        assert_eq!(rt_f64_p[2], expected_f64[0]);
        assert_eq!(rt_f64_p[3], expected_f64[0]);
    }
}

#[test]
fn fused_align_and_binarize_s3_matches_unfused_reference_for_f64_and_f32() {
    let (n_torus, e_torus) = generate_torus_edges(TorusDim::D2, 8, 53).unwrap();
    let g_torus = Graph::from_edges(n_torus, e_torus).unwrap();

    let n_irreg = 131usize;
    let mut e_irreg = Vec::new();
    for u in 0..n_irreg {
        for &off in &[1usize, 7, 19, 43] {
            let v = (u + off) % n_irreg;
            if u < v {
                let w = ((u * 13 + v * 7) % 11) as i32 - 5;
                e_irreg.push((u as u32, v as u32, if w == 0 { 1 } else { w }));
            }
        }
    }
    let g_csr = Graph::from_edges_csr(n_irreg, e_irreg.clone()).unwrap();
    let fields: Vec<i32> = (0..n_irreg).map(|i| ((i % 7) as i32) - 3).collect();
    let g_field = Graph::from_edges_and_fields(n_irreg, e_irreg, fields).unwrap();

    let g_empty = Graph::from_edges_csr(0, vec![]).unwrap();

    for graph in [&g_torus, &g_csr, &g_field, &g_empty] {
        let n = graph.num_nodes();
        let vc = VertexColoring::compute(graph);
        let s3g = S3ColorGraph::from_graph(graph, &vc);
        let mut st = S3StateF32W8::new(n, &[11, 22, 33, 44, 55, 66, 77, 88]);
        st.step_sweeps_with_mode(&s3g, 12, 5.0_f64.to_radians(), S3RetractionMode::Projective);

        let mut vecs_f32 = vec![vec![[0.0_f32; 4]; n]; 1];
        {
            let mut refs = [vecs_f32[0].as_mut_slice()];
            st.unpack_into_f32(&mut refs);
        }
        let mut vecs_f32_0 = vecs_f32.pop().unwrap();
        if n > 5 {
            vecs_f32_0[0] = [0.0_f32, 0.0, 0.0, 1.0];
            vecs_f32_0[1] = [0.0_f32, 0.0, 0.0, 0.0];
        }
        let vecs_f64_0: Vec<[f64; 4]> = vecs_f32_0
            .iter()
            .map(|v| [f64::from(v[0]), f64::from(v[1]), f64::from(v[2]), f64::from(v[3])])
            .collect();

        let mut scratch = S3AlignScratch::default();
        for &rc in &[0usize, 1, 4, 7, 8, 63, 64, 70] {
            let mut rep_ref =
                RgcxReplica::new(vec![0u64; graph.num_words()], 0, S3ReplicaF64(vecs_f64_0.clone()));
            let mut rep_f64 =
                RgcxReplica::new(vec![0u64; graph.num_words()], 0, S3ReplicaF64(vecs_f64_0.clone()));
            let mut rep_f32 =
                RgcxReplica::new(vec![0u64; graph.num_words()], 0, S3ReplicaF32(vecs_f32_0.clone()));

            let mut rng_ref = ChaCha8Rng::seed_from_u64(1000 + rc as u64);
            let mut rng_f64 = ChaCha8Rng::seed_from_u64(1000 + rc as u64);
            let mut rng_f32 = ChaCha8Rng::seed_from_u64(1000 + rc as u64);

            ref_unfused_align_and_binarize_f64(graph, &mut rep_ref, rc, &mut rng_ref);
            align_and_binarize_s3_emergent_plane(
                graph,
                &mut rep_f64,
                rc,
                &mut rng_f64,
                &mut scratch,
            );
            align_and_binarize_s3_emergent_plane_f32(
                graph,
                &mut rep_f32,
                rc,
                &mut rng_f32,
                &mut scratch,
            );

            let next_ref = rng_ref.next_u64();
            assert_eq!(next_ref, rng_f64.next_u64());
            assert_eq!(next_ref, rng_f32.next_u64());

            assert_eq!(rep_f64.cut(), rep_ref.cut());
            assert_eq!(rep_f64.bits(), rep_ref.bits());
            assert_eq!(rep_f64.state().0, rep_ref.state().0);
            assert_eq!(rep_f64.cut(), graph.calculate_cut_bits(rep_f64.bits()));

            assert_eq!(rep_f32.cut(), graph.calculate_cut_bits(rep_f32.bits()));
            assert_eq!(rep_f32.cut(), rep_ref.cut());
            assert_eq!(rep_f32.bits(), rep_ref.bits());
            for i in 0..n {
                let bit = ((rep_f32.bits()[i >> 6] >> (i & 63)) & 1) != 0;
                assert_eq!(bit, rep_f32.state().0[i][0] >= 0.0_f32);
                for c in 0..4 {
                    assert_eq!(rep_f32.state().0[i][c], rep_ref.state().0[i][c] as f32);
                }
            }
        }
    }

    let g_neg = Graph::from_edges_csr(2, vec![(0, 1, 1)]).unwrap();
    let v_f32 = vec![[-1.0_f32, 0.0, 0.0, 0.0], [1.0_f32, 0.0, 0.0, 0.0]];
    let mut h_f32 = v_f32.clone();
    householder_align_to_e0_f32(&mut h_f32, [-1.0, 0.0, 0.0, 0.0]);
    assert_eq!(h_f32[0], [1.0_f32, 0.0, 0.0, 0.0]);
    assert_eq!(h_f32[1], [-1.0_f32, 0.0, 0.0, 0.0]);
    let mut rep_neg = RgcxReplica::new(vec![0u64; g_neg.num_words()], 0, S3ReplicaF32(v_f32));
    let mut rng = ChaCha8Rng::seed_from_u64(77);
    let mut scratch = S3AlignScratch::default();
    align_and_binarize_s3_emergent_plane_f32(&g_neg, &mut rep_neg, 4, &mut rng, &mut scratch);
    assert_eq!(rep_neg.cut(), 1);
    assert_eq!(rep_neg.cut(), g_neg.calculate_cut_bits(rep_neg.bits()));
}

#[test]
fn solve_s3_f32_w8_handles_no_rgcx_single_thread_partial_batches_and_dirty_gating() {
    let (n_t, e_t) = generate_torus_edges(TorusDim::D2, 8, 83).unwrap();
    let g_torus = Graph::from_edges(n_t, e_t).unwrap();
    let vc_torus = VertexColoring::compute(&g_torus);
    let s3_torus = S3ColorGraph::from_graph(&g_torus, &vc_torus);

    let g_ferro = Graph::from_edges_csr(4, vec![(0, 1, -1), (1, 2, -1), (2, 3, -1), (3, 0, -1)])
        .unwrap();
    let vc_ferro = VertexColoring::compute(&g_ferro);

    for &no_rgcx in &[false, true] {
        for &replicas in &[1usize, 3, 12, 16, 24] {
            for &retraction in &[S3RetractionMode::Cayley, S3RetractionMode::Projective] {
                let cfg0 = S3FastConfig {
                    replicas,
                    sweeps: 48,
                    warmup_sweeps: 16,
                    interval: 16,
                    alpha_deg: 2.5,
                    retraction,
                    no_rgcx,
                    pair_schedule: PairSchedule::Butterfly2,
                    s3_random_cuts: 4,
                    seed: 1234,
                    cores: 0,
                };
                let mut cfg1 = cfg0.clone();
                cfg1.cores = 1;
                let mut cfg4 = cfg0.clone();
                cfg4.cores = 4;

                let r0 = solve_s3_f32_w8(&g_torus, &vc_torus, &cfg0).unwrap();
                let r1 = solve_s3_f32_w8_with_color_graph(&g_torus, &s3_torus, &cfg1).unwrap();
                let r4 = solve_s3_f32_w8(&g_torus, &vc_torus, &cfg4).unwrap();

                assert_eq!(r0.cores, 1);
                assert_eq!(r1.cores, 1);
                assert_eq!(r4.cores, 4usize.min(replicas));

                assert_eq!(r0.best_cut, r1.best_cut);
                assert_eq!(r0.best_bits, r1.best_bits);
                assert_eq!(r0.cuts, r1.cuts);

                assert_eq!(r1.best_cut, r4.best_cut);
                assert_eq!(r1.best_ising_energy, r4.best_ising_energy);
                assert_eq!(r1.best_bits, r4.best_bits);
                assert_eq!(r1.cuts, r4.cuts);
                assert_eq!(r1.rgcx_calls, r4.rgcx_calls);
                assert_eq!(r1.pass_stats, r4.pass_stats);
                assert_eq!(r1.best_cut, g_torus.calculate_cut_bits(&r1.best_bits));

                if no_rgcx || replicas < 2 {
                    assert_eq!(r1.rgcx_calls, 0);
                    assert_eq!(r1.pass_stats, RgcxPassStats::default());
                } else {
                    assert_eq!(r1.rgcx_calls, 3);
                }
            }
        }
    }

    let cfg_clean_1 = S3FastConfig {
        replicas: 16,
        sweeps: 80,
        warmup_sweeps: 20,
        interval: 20,
        alpha_deg: 10.0,
        retraction: S3RetractionMode::Projective,
        no_rgcx: false,
        pair_schedule: PairSchedule::All,
        s3_random_cuts: 4,
        seed: 7,
        cores: 1,
    };
    let mut cfg_clean_4 = cfg_clean_1.clone();
    cfg_clean_4.cores = 4;
    let cfg_zero_sweeps = S3FastConfig {
        sweeps: 0,
        ..S3FastConfig::default()
    };
    assert!(solve_s3_f32_w8(&g_torus, &vc_torus, &cfg_zero_sweeps).is_err());
    assert!(solve_s3_f32_w8_with_color_graph(&g_torus, &s3_torus, &cfg_zero_sweeps).is_err());

    let rf1 = solve_s3_f32_w8(&g_ferro, &vc_ferro, &cfg_clean_1).unwrap();
    let rf4 = solve_s3_f32_w8(&g_ferro, &vc_ferro, &cfg_clean_4).unwrap();
    assert_eq!(rf1.best_cut, 0);
    assert_eq!(rf1.best_cut, rf4.best_cut);
    assert_eq!(rf1.best_bits, rf4.best_bits);
    assert_eq!(rf1.pass_stats, rf4.pass_stats);
    assert_eq!(rf1.rgcx_calls, 4);
    assert!(rf1.pass_stats.skipped_identical_pairs > 0);
    assert_eq!(rf1.pass_stats.exchanged_clusters, 0);

    for &rc in &[0usize, 4, 8, 70] {
        let cfg_no_rgcx_1 = S3FastConfig {
            replicas: 12,
            sweeps: 48,
            warmup_sweeps: 16,
            interval: 16,
            alpha_deg: 2.5,
            retraction: S3RetractionMode::Projective,
            no_rgcx: true,
            pair_schedule: PairSchedule::Butterfly2,
            s3_random_cuts: rc,
            seed: 777 + rc as u64,
            cores: 1,
        };
        let mut cfg_no_rgcx_4 = cfg_no_rgcx_1.clone();
        cfg_no_rgcx_4.cores = 4;
        let res_no_rgcx_1 = solve_s3_f32_w8(&g_torus, &vc_torus, &cfg_no_rgcx_1).unwrap();
        let res_no_rgcx_4 = solve_s3_f32_w8(&g_torus, &vc_torus, &cfg_no_rgcx_4).unwrap();
        assert_eq!(res_no_rgcx_1.best_cut, res_no_rgcx_4.best_cut);
        assert_eq!(res_no_rgcx_1.best_bits, res_no_rgcx_4.best_bits);
        assert_eq!(res_no_rgcx_1.cuts, res_no_rgcx_4.cuts);

        let mut manual_batches = vec![
            S3StateF32W8::new(
                g_torus.num_nodes(),
                &std::array::from_fn::<u64, 8, _>(|l| cfg_no_rgcx_1.seed.wrapping_add(l as u64)),
            ),
            S3StateF32W8::new(
                g_torus.num_nodes(),
                &std::array::from_fn::<u64, 8, _>(|l| {
                    cfg_no_rgcx_1.seed.wrapping_add((8 + l).min(11) as u64)
                }),
            ),
        ];
        let mut manual_reps: Vec<RgcxReplica<S3ReplicaF64>> = (0..12)
            .map(|_| {
                RgcxReplica::new(
                    vec![0u64; g_torus.num_words()],
                    i64::MIN,
                    S3ReplicaF64(vec![[0.0; 4]; g_torus.num_nodes()]),
                )
            })
            .collect();
        let mut manual_best_cut = i64::MIN;
        let mut manual_best_bits = vec![0u64; g_torus.num_words()];
        for pass_idx in 0..3usize {
            for b in &mut manual_batches {
                b.step_sweeps_with_mode(
                    &s3_torus,
                    16,
                    cfg_no_rgcx_1.alpha_deg.to_radians(),
                    cfg_no_rgcx_1.retraction,
                );
            }
            for (batch, rep_chunk) in manual_batches.iter().zip(manual_reps.chunks_mut(8)) {
                let mut dst: Vec<&mut [[f64; 4]]> = rep_chunk
                    .iter_mut()
                    .map(|rep| rep.state_mut().0.as_mut_slice())
                    .collect();
                batch.unpack_into(&mut dst);
            }
            for (rep_idx, rep) in manual_reps.iter_mut().enumerate() {
                let align_seed = cfg_no_rgcx_1
                    .seed
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add((pass_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                    .wrapping_add((rep_idx as u64).wrapping_mul(0x94D0_49BB_1331_11EB))
                    ^ 0x517C_C1B7_2722_0A95;
                let mut rng = ChaCha8Rng::seed_from_u64(align_seed);
                ref_unfused_align_and_binarize_f64(
                    &g_torus,
                    rep,
                    cfg_no_rgcx_1.s3_random_cuts,
                    &mut rng,
                );
                if rep.cut() > manual_best_cut {
                    manual_best_cut = rep.cut();
                    manual_best_bits.clear();
                    manual_best_bits.extend_from_slice(rep.bits());
                }
            }
        }
        let manual_cuts: Vec<i64> = manual_reps.iter().map(|r| r.cut()).collect();
        assert_eq!(res_no_rgcx_1.best_cut, manual_best_cut);
        assert_eq!(res_no_rgcx_1.best_bits, manual_best_bits);
        assert_eq!(res_no_rgcx_1.cuts, manual_cuts);
    }

    let (n_multi, e_multi) = generate_torus_edges(TorusDim::D2, 72, 19).unwrap();
    assert!(n_multi > 4096);
    let g_multi = Graph::from_edges(n_multi, e_multi).unwrap();
    let vc_multi = VertexColoring::compute(&g_multi);
    for &rc in &[4usize, 8] {
        let cfg_m1 = S3FastConfig {
            replicas: 10,
            sweeps: 8,
            warmup_sweeps: 8,
            interval: 8,
            alpha_deg: 2.0,
            retraction: S3RetractionMode::Projective,
            no_rgcx: true,
            pair_schedule: PairSchedule::Butterfly2,
            s3_random_cuts: rc,
            seed: 313 + rc as u64,
            cores: 1,
        };
        let mut cfg_m4 = cfg_m1.clone();
        cfg_m4.cores = 4;
        let rm1 = solve_s3_f32_w8(&g_multi, &vc_multi, &cfg_m1).unwrap();
        let rm4 = solve_s3_f32_w8(&g_multi, &vc_multi, &cfg_m4).unwrap();
        assert_eq!(rm1.best_cut, rm4.best_cut);
        assert_eq!(rm1.best_bits, rm4.best_bits);
        assert_eq!(rm1.cuts, rm4.cuts);
        assert_eq!(rm1.best_cut, g_multi.calculate_cut_bits(&rm1.best_bits));
    }

    let mut e_field = Vec::new();
    for i in 0..24u32 {
        e_field.push((i, (i + 1) % 24, if i % 2 == 0 { 3 } else { -2 }));
        e_field.push((i, (i + 5) % 24, if i % 3 == 0 { -4 } else { 2 }));
    }
    let h_field: Vec<i32> = (0..24).map(|i| (i % 5) - 2).collect();
    let g_field = Graph::from_edges_and_fields(24, e_field, h_field).unwrap();
    let vc_field = VertexColoring::compute(&g_field);
    let s3_field = S3ColorGraph::from_graph(&g_field, &vc_field);
    for &no_rgcx in &[false, true] {
        let cfg1 = S3FastConfig {
            replicas: 12,
            sweeps: 48,
            warmup_sweeps: 16,
            interval: 16,
            alpha_deg: 2.0,
            retraction: S3RetractionMode::Cayley,
            no_rgcx,
            pair_schedule: PairSchedule::Butterfly2,
            s3_random_cuts: 4,
            seed: 91,
            cores: 1,
        };
        let mut cfg4 = cfg1.clone();
        cfg4.cores = 4;
        let rf1 = solve_s3_f32_w8(&g_field, &vc_field, &cfg1).unwrap();
        let rf4 = solve_s3_f32_w8(&g_field, &vc_field, &cfg4).unwrap();
        assert_eq!(rf1.best_cut, rf4.best_cut);
        assert_eq!(rf1.best_bits, rf4.best_bits);
        assert_eq!(rf1.cuts, rf4.cuts);
        assert_eq!(rf1.best_cut, g_field.calculate_cut_bits(&rf1.best_bits));

        if no_rgcx {
            let mut f_batches = vec![
                S3StateF32W8::new(
                    g_field.num_nodes(),
                    &std::array::from_fn::<u64, 8, _>(|l| cfg1.seed.wrapping_add(l as u64)),
                ),
                S3StateF32W8::new(
                    g_field.num_nodes(),
                    &std::array::from_fn::<u64, 8, _>(|l| {
                        cfg1.seed.wrapping_add((8 + l).min(11) as u64)
                    }),
                ),
            ];
            let mut f_reps: Vec<RgcxReplica<S3ReplicaF64>> = (0..12)
                .map(|_| {
                    RgcxReplica::new(
                        vec![0u64; g_field.num_words()],
                        i64::MIN,
                        S3ReplicaF64(vec![[0.0; 4]; g_field.num_nodes()]),
                    )
                })
                .collect();
            let mut f_best_cut = i64::MIN;
            let mut f_best_bits = vec![0u64; g_field.num_words()];
            for pass_idx in 0..3usize {
                for b in &mut f_batches {
                    b.step_sweeps_with_mode(
                        &s3_field,
                        16,
                        cfg1.alpha_deg.to_radians(),
                        cfg1.retraction,
                    );
                }
                for (batch, rep_chunk) in f_batches.iter().zip(f_reps.chunks_mut(8)) {
                    let mut dst: Vec<&mut [[f64; 4]]> = rep_chunk
                        .iter_mut()
                        .map(|rep| rep.state_mut().0.as_mut_slice())
                        .collect();
                    batch.unpack_into(&mut dst);
                }
                for (rep_idx, rep) in f_reps.iter_mut().enumerate() {
                    let align_seed = cfg1
                        .seed
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        .wrapping_add((pass_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                        .wrapping_add((rep_idx as u64).wrapping_mul(0x94D0_49BB_1331_11EB))
                        ^ 0x517C_C1B7_2722_0A95;
                    let mut rng = ChaCha8Rng::seed_from_u64(align_seed);
                    ref_unfused_align_and_binarize_f64(&g_field, rep, cfg1.s3_random_cuts, &mut rng);
                    if rep.cut() > f_best_cut {
                        f_best_cut = rep.cut();
                        f_best_bits.clear();
                        f_best_bits.extend_from_slice(rep.bits());
                    }
                }
            }
            let f_cuts: Vec<i64> = f_reps.iter().map(|r| r.cut()).collect();
            assert_eq!(rf1.best_cut, f_best_cut);
            assert_eq!(rf1.best_bits, f_best_bits);
            assert_eq!(rf1.cuts, f_cuts);
        }
    }
}

#[test]
fn s1_node_outer_init_and_branchless_csr_parity_integration() {
    let n = 300usize;
    let dist = Uniform::new(0.0_f64, 2.0 * std::f64::consts::PI).unwrap();
    let seeds16: [u64; 16] = std::array::from_fn(|l| 0x1234_0000 + l as u64);
    let seeds8: [u64; 8] = std::array::from_fn(|l| seeds16[l]);

    let st8 = S1StateW8::new(n, &seeds8);
    let st16 = S1StateW16::new(n, &seeds16);
    let mut u8_bufs = vec![vec![0u16; n]; 8];
    let mut u16_bufs = vec![vec![0u16; n]; 16];
    {
        let mut s8: Vec<&mut [u16]> = u8_bufs.iter_mut().map(|v| v.as_mut_slice()).collect();
        st8.unpack_into(&mut s8);
        let mut s16: Vec<&mut [u16]> = u16_bufs.iter_mut().map(|v| v.as_mut_slice()).collect();
        st16.unpack_into(&mut s16);
    }
    for (l, &seed) in seeds16.iter().enumerate() {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        for i in 0..n {
            let expected = rad_to_u16(dist.sample(&mut rng));
            assert_eq!(u16_bufs[l][i], expected);
            if l < 8 {
                assert_eq!(u8_bufs[l][i], expected);
            }
        }
    }

    let mut edges = Vec::new();
    let weights = [i8::MIN, -77, -1, 0, 1, 42, i8::MAX];
    for v in 1..(n - 1) {
        edges.push((0u32, v as u32, i32::from(weights[v % weights.len()])));
    }
    let g = Graph::from_edges_csr(n, edges).unwrap();
    let vc = VertexColoring::compute(&g);
    let s1_fast = S1ColorGraph::from_graph(&g, &vc);
    let s1_ref = S1ColorGraph::from_graph_force_i64_fallback(&g, &vc);

    let mut f8 = S1StateW8::new(n, &seeds8);
    let mut r8 = S1StateW8::new(n, &seeds8);
    let mut f16 = S1StateW16::new(n, &seeds16);
    let mut r16 = S1StateW16::new(n, &seeds16);

    f8.step_sweeps(&s1_fast, 7, 7.5_f64.to_radians());
    r8.step_sweeps(&s1_ref, 7, 7.5_f64.to_radians());
    f16.step_sweeps(&s1_fast, 7, 7.5_f64.to_radians());
    r16.step_sweeps(&s1_ref, 7, 7.5_f64.to_radians());

    let mut fb8 = vec![vec![0u16; n]; 8];
    let mut rb8 = vec![vec![0u16; n]; 8];
    let mut fb16 = vec![vec![0u16; n]; 16];
    let mut rb16 = vec![vec![0u16; n]; 16];
    {
        let mut s: Vec<&mut [u16]> = fb8.iter_mut().map(|v| v.as_mut_slice()).collect();
        f8.unpack_into(&mut s);
        let mut s: Vec<&mut [u16]> = rb8.iter_mut().map(|v| v.as_mut_slice()).collect();
        r8.unpack_into(&mut s);
        let mut s: Vec<&mut [u16]> = fb16.iter_mut().map(|v| v.as_mut_slice()).collect();
        f16.unpack_into(&mut s);
        let mut s: Vec<&mut [u16]> = rb16.iter_mut().map(|v| v.as_mut_slice()).collect();
        r16.unpack_into(&mut s);
    }
    assert_eq!(fb8, rb8);
    assert_eq!(fb16, rb16);
    assert_eq!(fb8[..], fb16[..8]);
}

#[test]
fn s3_replica_f32_direct_trait_ops_and_rgcx_all_schedule() {
    let mut a = S3ReplicaF32(vec![[1.0, 2.0, 3.0, 4.0], [-5.0, 6.0, -7.0, 8.0]]);
    let mut b = S3ReplicaF32(vec![[9.0, -10.0, 11.0, -12.0], [13.0, 14.0, 15.0, 16.0]]);
    a.swap_cluster(&mut b, &[1], false);
    assert_eq!(a.0[1], [13.0, 14.0, 15.0, 16.0]);
    assert_eq!(b.0[1], [-5.0, 6.0, -7.0, 8.0]);
    a.swap_cluster(&mut b, &[0], true);
    assert_eq!(a.0[0], [-9.0, 10.0, -11.0, 12.0]);
    assert_eq!(b.0[0], [-1.0, -2.0, -3.0, -4.0]);
    a.global_flip();
    assert_eq!(a.0[0], [9.0, -10.0, 11.0, -12.0]);
    assert_eq!(a.0[1], [-13.0, -14.0, -15.0, -16.0]);

    let (n, edges) = generate_torus_edges(TorusDim::D2, 8, 97).unwrap();
    let g = Graph::from_edges(n, edges).unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(555);
    let mut reps: Vec<RgcxReplica<S3ReplicaF32>> = (0..12)
        .map(|_| {
            let mut vecs = Vec::with_capacity(n);
            let mut bits = vec![0u64; g.num_words()];
            for i in 0..n {
                let u = ref_random_unit_4d(&mut rng);
                let q = [u[0] as f32, u[1] as f32, u[2] as f32, u[3] as f32];
                if q[0] >= 0.0 {
                    bits[i >> 6] |= 1u64 << (i & 63);
                }
                vecs.push(q);
            }
            let cut = g.calculate_cut_bits(&bits);
            RgcxReplica::new_for_graph(&g, bits, cut, S3ReplicaF32(vecs))
        })
        .collect();
    let sum_before: i64 = reps.iter().map(|r| r.cut()).sum();
    let mut reps_par = reps.clone();

    let mut eng_seq = RgcxEngine::new(&g, 12, false);
    let mut eng_par = RgcxEngine::new(&g, 12, true);
    let (st_seq, d_seq) = eng_seq.run_pass(&g, &mut reps, false, PairSchedule::All);
    let (st_par, d_par) = eng_par.run_pass(&g, &mut reps_par, true, PairSchedule::All);
    assert_eq!(st_seq, st_par);
    assert_eq!(d_seq, d_par);
    let sum_after: i64 = reps.iter().map(|r| r.cut()).sum();
    assert_eq!(sum_before, sum_after);
    for (ra, rb) in reps.iter().zip(reps_par.iter()) {
        assert_eq!(ra.cut(), g.calculate_cut_bits(ra.bits()));
        assert_eq!(ra.cut(), rb.cut());
        assert_eq!(ra.bits(), rb.bits());
        assert_eq!(ra.state(), rb.state());
    }
}

#![cfg(feature = "torus-cert")]
use phaseloom::graph::{generate_torus_edges, Graph, TorusDim, VertexColoring};
use phaseloom::profile::{GraphProfile, KernelKind, S3Dynamics, SolveConfig};
use phaseloom::rgcx::{best_cut_and_idx, PairSchedule, RgcxReplica, S1Replica, S3ReplicaF64};
use phaseloom::s1::{S1StateW16, S1StateW8};
use phaseloom::s3::{
    align_and_binarize_s3_emergent_plane, S3AlignScratch, S3StateF64, S3StateF64W4,
};
use phaseloom::solver::{run_single_trial, PreparedSolver};
use phaseloom::torus_cert::{
    certify_torus_graph_with_dims, project_mwpm_seam_spins, warm_start_seam_coords,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use sha2::{Digest, Sha256};

fn base_cfg(kernel: KernelKind, replicas: usize, no_rgcx: bool) -> SolveConfig {
    SolveConfig {
        kernel,
        s3_dynamics: S3Dynamics::Auto,
        replicas,
        sweeps: 48,
        warmup_sweeps: 16,
        interval: 16,
        alpha_deg: 2.0,
        temperature: 0.46,
        temp_final: None,
        quench: false,
        no_rgcx,
        s3_random_cuts: 4,
        pair_schedule: PairSchedule::Butterfly2,
        certify_torus: false,
        certify_attempts: 1,
        warm_start_mwpm: false,
        warm_start_jitter_deg: 5.0,
        warm_start_random_frac: 0.5,
        kw_windows: 0,
        enable_rcm_reorder: false,
    }
}

fn build_field_graph(n: usize) -> Graph {
    let mut edges = Vec::with_capacity(n * 2);
    for i in 0..n {
        let j1 = (i + 1) % n;
        let j2 = (i + 5) % n;
        let (u1, v1) = if i < j1 { (i, j1) } else { (j1, i) };
        let (u2, v2) = if i < j2 { (i, j2) } else { (j2, i) };
        edges.push((u1 as u32, v1 as u32, if i % 2 == 0 { 3 } else { -2 }));
        edges.push((u2 as u32, v2 as u32, if i % 3 == 0 { -4 } else { 2 }));
    }
    let fields: Vec<i32> = (0..n).map(|i| ((i % 5) as i32) - 2).collect();
    Graph::from_edges_and_fields(n, edges, fields).unwrap()
}

fn compute_fingerprint(best_cut: i64, cuts: &[i64], best_bits: &[u64]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(best_cut.to_le_bytes());
    for &c in cuts {
        hasher.update(c.to_le_bytes());
    }
    for &w in best_bits {
        hasher.update(w.to_le_bytes());
    }
    format!("{:x}", hasher.finalize())
}

fn derive_s3_align_seed(run_seed: u64, pass_idx: usize, rep_idx: usize) -> u64 {
    run_seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((pass_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .wrapping_add((rep_idx as u64).wrapping_mul(0x94D0_49BB_1331_11EB))
        ^ 0x517C_C1B7_2722_0A95
}

fn build_scrambled_torus(l: usize, seed: u64) -> Graph {
    let (n, edges) = generate_torus_edges(TorusDim::D2, l, seed).unwrap();
    let perm: Vec<u32> = (0..n).map(|i| ((i * 73 + 19) % n) as u32).collect();
    let mut scrambled = Vec::with_capacity(edges.len());
    for (u, v, w) in edges {
        let pu = perm[u as usize];
        let pv = perm[v as usize];
        if pu < pv {
            scrambled.push((pu, pv, w));
        } else {
            scrambled.push((pv, pu, w));
        }
    }
    Graph::from_edges_csr(n, scrambled).unwrap()
}

struct ManualRefResult {
    best_cut: i64,
    best_bits: Vec<u64>,
    state_fingerprint: String,
    checkpoint_cuts: Vec<(usize, i64)>,
}

fn manual_s1_three_checkpoint_ref(
    prep: &PreparedSolver,
    cfg: &SolveConfig,
    seed: u64,
) -> ManualRefResult {
    let graph = prep.graph();
    let coloring = prep.coloring();
    let s1_graph = prep.s1_graph().unwrap();
    let n = graph.num_nodes();
    let r = cfg.replicas;
    let num_words = graph.num_words();
    let alpha_rad = cfg.alpha_deg.to_radians();

    enum Batches {
        W16(Vec<S1StateW16>),
        W8(Vec<S1StateW8>),
    }

    let mut batches = if r % 16 == 0 {
        let vec = (0..(r / 16))
            .map(|b| {
                let s: [u64; 16] = std::array::from_fn(|l| seed.wrapping_add((b * 16 + l) as u64));
                S1StateW16::new(n, &s)
            })
            .collect();
        Batches::W16(vec)
    } else {
        let vec = (0..(r / 8))
            .map(|b| {
                let s: [u64; 8] = std::array::from_fn(|l| seed.wrapping_add((b * 8 + l) as u64));
                S1StateW8::new(n, &s)
            })
            .collect();
        Batches::W8(vec)
    };

    let mut reps: Vec<RgcxReplica<S1Replica>> = (0..r)
        .map(|_| RgcxReplica::new(vec![0u64; num_words], i64::MIN, S1Replica(vec![0u16; n])))
        .collect();
    let (pos_phase, neg_phase): (u16, u16) = if graph.has_fields() {
        (0x0000, 0x8000)
    } else {
        (0x4000, 0xC000)
    };

    let mut kw_injected = false;
    if cfg.warm_start_mwpm {
        if let Some(repair) = prep.torus_repair() {
            let rand_frac = cfg.warm_start_random_frac.clamp(0.0, 1.0);
            let n_warm = (((1.0 - rand_frac) * (r as f64)).round() as usize).min(r);
            if n_warm > 0 {
                kw_injected = prep.kw_seed_bits().is_some();
                let ws_jitter_u16: i32 = if cfg.warm_start_jitter_deg > 0.0 {
                    ((cfg.warm_start_jitter_deg * (65536.0 / 360.0)).round() as i32).max(1)
                } else {
                    0
                };
                match &batches {
                    Batches::W16(vec) => {
                        for (b, rep_chunk) in vec.iter().zip(reps.chunks_mut(16)) {
                            let mut dst: Vec<&mut [u16]> =
                                rep_chunk.iter_mut().map(|rp| rp.state_mut().0.as_mut_slice()).collect();
                            b.unpack_into(&mut dst);
                        }
                    }
                    Batches::W8(vec) => {
                        for (b, rep_chunk) in vec.iter().zip(reps.chunks_mut(8)) {
                            let mut dst: Vec<&mut [u16]> =
                                rep_chunk.iter_mut().map(|rp| rp.state_mut().0.as_mut_slice()).collect();
                            b.unpack_into(&mut dst);
                        }
                    }
                }
                for (idx, rep) in reps[..n_warm].iter_mut().enumerate() {
                    if idx == 0 {
                        if let Some(kw_bits) = prep.kw_seed_bits() {
                            for (u, slot) in rep.state_mut().0.iter_mut().enumerate() {
                                let bit = (kw_bits[u >> 6] >> (u & 63)) & 1;
                                *slot = if bit != 0 { pos_phase } else { neg_phase };
                            }
                            continue;
                        }
                    }
                    let (sx, sy) = warm_start_seam_coords(
                        repair.width(),
                        repair.height(),
                        repair.winding(),
                        idx,
                        n_warm,
                    );
                    let raw_bits = project_mwpm_seam_spins(repair, sx, sy);
                    let bits = prep.permute_old_bits_to_internal(&raw_bits);
                    let mut wrng = ChaCha8Rng::seed_from_u64(
                        seed.wrapping_mul(0xD1B5_4A32_D192_ED03)
                            .wrapping_add((idx as u64) ^ 0x5741_524D_5354_4152),
                    );
                    for (u, slot) in rep.state_mut().0.iter_mut().enumerate() {
                        let bit = (bits[u >> 6] >> (u & 63)) & 1;
                        let base: u16 = if bit != 0 { pos_phase } else { neg_phase };
                        *slot = if ws_jitter_u16 > 0 {
                            let d = wrng.random_range(-ws_jitter_u16..=ws_jitter_u16) as i16 as u16;
                            base.wrapping_add(d)
                        } else {
                            base
                        };
                    }
                }
                match &mut batches {
                    Batches::W16(vec) => {
                        for (b, rep_chunk) in vec.iter_mut().zip(reps.chunks(16)) {
                            let src: Vec<&[u16]> =
                                rep_chunk.iter().map(|rp| rp.state().0.as_slice()).collect();
                            b.pack_from(&src);
                        }
                    }
                    Batches::W8(vec) => {
                        for (b, rep_chunk) in vec.iter_mut().zip(reps.chunks(8)) {
                            let src: Vec<&[u16]> =
                                rep_chunk.iter().map(|rp| rp.state().0.as_slice()).collect();
                            b.pack_from(&src);
                        }
                    }
                }
            }
        }
    }
    if !kw_injected {
        if let Some(kw_bits) = prep.kw_seed_bits() {
            match &mut batches {
                Batches::W16(vec) => {
                    let mut dst: Vec<&mut [u16]> =
                        reps[..16].iter_mut().map(|rp| rp.state_mut().0.as_mut_slice()).collect();
                    vec[0].unpack_into(&mut dst);
                    for (u, slot) in reps[0].state_mut().0.iter_mut().enumerate() {
                        let bit = (kw_bits[u >> 6] >> (u & 63)) & 1;
                        *slot = if bit != 0 { pos_phase } else { neg_phase };
                    }
                    let src: Vec<&[u16]> =
                        reps[..16].iter().map(|rp| rp.state().0.as_slice()).collect();
                    vec[0].pack_from(&src);
                }
                Batches::W8(vec) => {
                    let mut dst: Vec<&mut [u16]> =
                        reps[..8].iter_mut().map(|rp| rp.state_mut().0.as_mut_slice()).collect();
                    vec[0].unpack_into(&mut dst);
                    for (u, slot) in reps[0].state_mut().0.iter_mut().enumerate() {
                        let bit = (kw_bits[u >> 6] >> (u & 63)) & 1;
                        *slot = if bit != 0 { pos_phase } else { neg_phase };
                    }
                    let src: Vec<&[u16]> =
                        reps[..8].iter().map(|rp| rp.state().0.as_slice()).collect();
                    vec[0].pack_from(&src);
                }
            }
        }
    }

    let (mut best_cut, mut best_bits) = if let Some(kw_bits) = prep.kw_seed_bits() {
        let mut bits = kw_bits.to_vec();
        if let Some(last) = bits.last_mut() {
            *last &= graph.last_word_mask();
        }
        (graph.calculate_cut_bits(&bits), bits)
    } else {
        (i64::MIN, vec![0u64; num_words])
    };
    let mut checkpoint_cuts = Vec::new();
    let mut sweep = 0usize;
    let mut first = true;
    while sweep < cfg.sweeps {
        let step_len = if first {
            first = false;
            cfg.warmup_sweeps.max(cfg.interval).min(cfg.sweeps - sweep)
        } else {
            cfg.interval.min(cfg.sweeps - sweep)
        };
        sweep += step_len;

        match &mut batches {
            Batches::W16(vec) => {
                for b in vec.iter_mut() {
                    match coloring {
                        Some(c) => b.step_sweeps_with_graph(s1_graph, graph, c, step_len, alpha_rad),
                        None => b.step_sweeps(s1_graph, step_len, alpha_rad),
                    }
                }
                for (b, rep_chunk) in vec.iter().zip(reps.chunks_mut(16)) {
                    let [r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15] =
                        rep_chunk
                    else {
                        unreachable!()
                    };
                    let mut p_slices = [
                        r0.state_mut().0.as_mut_slice(),
                        r1.state_mut().0.as_mut_slice(),
                        r2.state_mut().0.as_mut_slice(),
                        r3.state_mut().0.as_mut_slice(),
                        r4.state_mut().0.as_mut_slice(),
                        r5.state_mut().0.as_mut_slice(),
                        r6.state_mut().0.as_mut_slice(),
                        r7.state_mut().0.as_mut_slice(),
                        r8.state_mut().0.as_mut_slice(),
                        r9.state_mut().0.as_mut_slice(),
                        r10.state_mut().0.as_mut_slice(),
                        r11.state_mut().0.as_mut_slice(),
                        r12.state_mut().0.as_mut_slice(),
                        r13.state_mut().0.as_mut_slice(),
                        r14.state_mut().0.as_mut_slice(),
                        r15.state_mut().0.as_mut_slice(),
                    ];
                    let mut tmp_bits = vec![vec![0u64; graph.num_words()]; 16];
                    let (t0, rest) = tmp_bits.split_at_mut(1);
                    let (t1, rest) = rest.split_at_mut(1);
                    let (t2, rest) = rest.split_at_mut(1);
                    let (t3, rest) = rest.split_at_mut(1);
                    let (t4, rest) = rest.split_at_mut(1);
                    let (t5, rest) = rest.split_at_mut(1);
                    let (t6, rest) = rest.split_at_mut(1);
                    let (t7, rest) = rest.split_at_mut(1);
                    let (t8, rest) = rest.split_at_mut(1);
                    let (t9, rest) = rest.split_at_mut(1);
                    let (t10, rest) = rest.split_at_mut(1);
                    let (t11, rest) = rest.split_at_mut(1);
                    let (t12, rest) = rest.split_at_mut(1);
                    let (t13, rest) = rest.split_at_mut(1);
                    let (t14, t15) = rest.split_at_mut(1);
                    let mut b_slices = [
                        t0[0].as_mut_slice(),
                        t1[0].as_mut_slice(),
                        t2[0].as_mut_slice(),
                        t3[0].as_mut_slice(),
                        t4[0].as_mut_slice(),
                        t5[0].as_mut_slice(),
                        t6[0].as_mut_slice(),
                        t7[0].as_mut_slice(),
                        t8[0].as_mut_slice(),
                        t9[0].as_mut_slice(),
                        t10[0].as_mut_slice(),
                        t11[0].as_mut_slice(),
                        t12[0].as_mut_slice(),
                        t13[0].as_mut_slice(),
                        t14[0].as_mut_slice(),
                        t15[0].as_mut_slice(),
                    ];
                    let cuts = if graph.has_fields() {
                        b.unpack_and_binarize_pinned_axis(graph, &mut p_slices, &mut b_slices)
                    } else {
                        b.align_and_binarize_bisector64(graph, &mut p_slices, &mut b_slices)
                    };
                    for ((rp, bits), &c) in rep_chunk
                        .iter_mut()
                        .zip(tmp_bits)
                        .zip(cuts.iter())
                    {
                        rp.set_bits_and_cut(bits, c);
                    }
                }
            }
            Batches::W8(vec) => {
                for b in vec.iter_mut() {
                    match coloring {
                        Some(c) => b.step_sweeps_with_graph(s1_graph, graph, c, step_len, alpha_rad),
                        None => b.step_sweeps(s1_graph, step_len, alpha_rad),
                    }
                }
                for (b, rep_chunk) in vec.iter().zip(reps.chunks_mut(8)) {
                    let [r0, r1, r2, r3, r4, r5, r6, r7] = rep_chunk else {
                        unreachable!()
                    };
                    let mut p_slices = [
                        r0.state_mut().0.as_mut_slice(),
                        r1.state_mut().0.as_mut_slice(),
                        r2.state_mut().0.as_mut_slice(),
                        r3.state_mut().0.as_mut_slice(),
                        r4.state_mut().0.as_mut_slice(),
                        r5.state_mut().0.as_mut_slice(),
                        r6.state_mut().0.as_mut_slice(),
                        r7.state_mut().0.as_mut_slice(),
                    ];
                    let mut tmp_bits = vec![vec![0u64; graph.num_words()]; 8];
                    let (t0, rest) = tmp_bits.split_at_mut(1);
                    let (t1, rest) = rest.split_at_mut(1);
                    let (t2, rest) = rest.split_at_mut(1);
                    let (t3, rest) = rest.split_at_mut(1);
                    let (t4, rest) = rest.split_at_mut(1);
                    let (t5, rest) = rest.split_at_mut(1);
                    let (t6, t7) = rest.split_at_mut(1);
                    let mut b_slices = [
                        t0[0].as_mut_slice(),
                        t1[0].as_mut_slice(),
                        t2[0].as_mut_slice(),
                        t3[0].as_mut_slice(),
                        t4[0].as_mut_slice(),
                        t5[0].as_mut_slice(),
                        t6[0].as_mut_slice(),
                        t7[0].as_mut_slice(),
                    ];
                    let cuts = if graph.has_fields() {
                        b.unpack_and_binarize_pinned_axis(graph, &mut p_slices, &mut b_slices)
                    } else {
                        b.align_and_binarize_bisector64(graph, &mut p_slices, &mut b_slices)
                    };
                    for ((rp, bits), &c) in rep_chunk
                        .iter_mut()
                        .zip(tmp_bits)
                        .zip(cuts.iter())
                    {
                        rp.set_bits_and_cut(bits, c);
                    }
                }
            }
        }
        let (post_best, post_idx) = best_cut_and_idx(&reps);
        if post_best > best_cut {
            best_cut = post_best;
            best_bits.clear();
            best_bits.extend_from_slice(reps[post_idx].bits());
        }
        checkpoint_cuts.push((sweep, post_best));
    }
    let best_bits_orig = prep.unpermute_internal_bits_to_old(&best_bits);
    let cuts: Vec<i64> = reps.iter().map(|rp| rp.cut()).collect();
    let state_fingerprint = compute_fingerprint(best_cut, &cuts, &best_bits_orig);
    ManualRefResult {
        best_cut,
        best_bits: best_bits_orig,
        state_fingerprint,
        checkpoint_cuts,
    }
}

fn manual_s3_f64_three_checkpoint_ref(
    prep: &PreparedSolver,
    cfg: &SolveConfig,
    seed: u64,
) -> ManualRefResult {
    let graph = prep.graph();
    let coloring = prep.coloring().unwrap();
    let s3_graph = prep.s3_graph().unwrap();
    let n = graph.num_nodes();
    let r = cfg.replicas;
    let num_words = graph.num_words();
    let alpha_rad = cfg.alpha_deg.to_radians();

    enum Batches {
        W4(Vec<S3StateF64W4>),
        W2(Vec<S3StateF64>),
    }

    let mut batches = if r % 4 == 0 {
        let vec = (0..(r / 4))
            .map(|b| {
                let s: [u64; 4] = std::array::from_fn(|l| seed.wrapping_add((b * 4 + l) as u64));
                S3StateF64W4::new(n, &s)
            })
            .collect();
        Batches::W4(vec)
    } else {
        let vec = (0..(r / 2))
            .map(|b| {
                let s: [u64; 2] = std::array::from_fn(|l| seed.wrapping_add((b * 2 + l) as u64));
                S3StateF64::new(n, &s)
            })
            .collect();
        Batches::W2(vec)
    };

    let mut reps: Vec<RgcxReplica<S3ReplicaF64>> = (0..r)
        .map(|_| {
            RgcxReplica::new(
                vec![0u64; num_words],
                i64::MIN,
                S3ReplicaF64(vec![[0.0; 4]; n]),
            )
        })
        .collect();

    if let Some(kw_bits) = prep.kw_seed_bits() {
        match &batches {
            Batches::W4(vec) => {
                let mut dst: Vec<&mut [[f64; 4]]> =
                    reps[..4].iter_mut().map(|rp| rp.state_mut().0.as_mut_slice()).collect();
                vec[0].unpack_into(&mut dst);
            }
            Batches::W2(vec) => {
                let mut dst: Vec<&mut [[f64; 4]]> =
                    reps[..2].iter_mut().map(|rp| rp.state_mut().0.as_mut_slice()).collect();
                vec[0].unpack_into(&mut dst);
            }
        }
        for (u, slot) in reps[0].state_mut().0.iter_mut().enumerate() {
            let bit = (kw_bits[u >> 6] >> (u & 63)) & 1;
            *slot = if bit != 0 {
                [1.0, 0.0, 0.0, 0.0]
            } else {
                [-1.0, 0.0, 0.0, 0.0]
            };
        }
        if r >= 2 {
            let jitter_rad = 5.0_f64.to_radians();
            let cos_j = jitter_rad.cos();
            let sin_j = jitter_rad.sin();
            let mut wrng = ChaCha8Rng::seed_from_u64(
                seed.wrapping_mul(0xD1B5_4A32_D192_ED03) ^ 0x4B57_5333_5345_4544,
            );
            for (u, slot) in reps[1].state_mut().0.iter_mut().enumerate() {
                let bit = (kw_bits[u >> 6] >> (u & 63)) & 1;
                let sgn = if bit != 0 { 1.0 } else { -1.0 };
                let x1 = wrng.random_range(-1.0_f64..1.0_f64);
                let x2 = wrng.random_range(-1.0_f64..1.0_f64);
                let x3 = wrng.random_range(-1.0_f64..1.0_f64);
                let n2 = x1 * x1 + x2 * x2 + x3 * x3;
                let (d1, d2, d3) = if n2 > 1e-18 {
                    let inv = sin_j / n2.sqrt();
                    (x1 * inv, x2 * inv, x3 * inv)
                } else {
                    (sin_j, 0.0, 0.0)
                };
                *slot = [sgn * cos_j, d1, d2, d3];
            }
        }
        match &mut batches {
            Batches::W4(vec) => {
                let src: Vec<&[[f64; 4]]> =
                    reps[..4].iter().map(|rp| rp.state().0.as_slice()).collect();
                vec[0].pack_from(&src);
            }
            Batches::W2(vec) => {
                let src: Vec<&[[f64; 4]]> =
                    reps[..2].iter().map(|rp| rp.state().0.as_slice()).collect();
                vec[0].pack_from(&src);
            }
        }
    }

    let (mut best_cut, mut best_bits) = if let Some(kw_bits) = prep.kw_seed_bits() {
        let mut bits = kw_bits.to_vec();
        if let Some(last) = bits.last_mut() {
            *last &= graph.last_word_mask();
        }
        (graph.calculate_cut_bits(&bits), bits)
    } else {
        (i64::MIN, vec![0u64; num_words])
    };
    let mut scratch = S3AlignScratch::default();
    let mut checkpoint_cuts = Vec::new();
    let mut sweep = 0usize;
    let mut pass_idx = 0usize;
    let mut first = true;
    while sweep < cfg.sweeps {
        let step_len = if first {
            first = false;
            cfg.warmup_sweeps.max(cfg.interval).min(cfg.sweeps - sweep)
        } else {
            cfg.interval.min(cfg.sweeps - sweep)
        };
        sweep += step_len;

        match &mut batches {
            Batches::W4(vec) => {
                for b in vec.iter_mut() {
                    b.step_sweeps_with_graph(s3_graph, graph, coloring, step_len, alpha_rad);
                }
                for (b, rep_chunk) in vec.iter().zip(reps.chunks_mut(4)) {
                    let mut dst: Vec<&mut [[f64; 4]]> =
                        rep_chunk.iter_mut().map(|rp| rp.state_mut().0.as_mut_slice()).collect();
                    b.unpack_into(&mut dst);
                }
            }
            Batches::W2(vec) => {
                for b in vec.iter_mut() {
                    b.step_sweeps_with_graph(s3_graph, graph, coloring, step_len, alpha_rad);
                }
                for (b, rep_chunk) in vec.iter().zip(reps.chunks_mut(2)) {
                    let mut dst: Vec<&mut [[f64; 4]]> =
                        rep_chunk.iter_mut().map(|rp| rp.state_mut().0.as_mut_slice()).collect();
                    b.unpack_into(&mut dst);
                }
            }
        }
        for (rep_idx, rep) in reps.iter_mut().enumerate() {
            let mut rng =
                ChaCha8Rng::seed_from_u64(derive_s3_align_seed(seed, pass_idx, rep_idx));
            align_and_binarize_s3_emergent_plane(
                graph,
                rep,
                cfg.s3_random_cuts,
                &mut rng,
                &mut scratch,
            );
        }
        let (post_best, post_idx) = best_cut_and_idx(&reps);
        if post_best > best_cut {
            best_cut = post_best;
            best_bits.clear();
            best_bits.extend_from_slice(reps[post_idx].bits());
        }
        checkpoint_cuts.push((sweep, post_best));
        pass_idx += 1;
    }
    let best_bits_orig = prep.unpermute_internal_bits_to_old(&best_bits);
    let cuts: Vec<i64> = reps.iter().map(|rp| rp.cut()).collect();
    let state_fingerprint = compute_fingerprint(best_cut, &cuts, &best_bits_orig);
    ManualRefResult {
        best_cut,
        best_bits: best_bits_orig,
        state_fingerprint,
        checkpoint_cuts,
    }
}

#[test]
fn s1_three_checkpoint_manual_ref_parity_w8_w16_fields_warm_start_kw_and_rcm() {
    let (n_t, e_t) = generate_torus_edges(TorusDim::D2, 9, 17).unwrap();
    let g_torus = Graph::from_edges(n_t, e_t).unwrap();
    let vc_t = VertexColoring::compute(&g_torus);
    let prof_t = GraphProfile::analyze(&g_torus, &vc_t);
    let prep_torus =
        PreparedSolver::build_with_rcm(g_torus.clone(), vc_t, prof_t, KernelKind::S1, None, false)
            .unwrap();

    let g_field = build_field_graph(73);
    let vc_f = VertexColoring::compute(&g_field);
    let prof_f = GraphProfile::analyze(&g_field, &vc_f);
    let prep_field =
        PreparedSolver::build_with_rcm(g_field.clone(), vc_f, prof_f, KernelKind::S1, None, false)
            .unwrap();

    let l_ws = 8usize;
    let (n_ws, e_ws) = generate_torus_edges(TorusDim::D2, l_ws, 31).unwrap();
    let g_ws = Graph::from_edges(n_ws, e_ws).unwrap();
    let vc_ws = VertexColoring::compute(&g_ws);
    let prof_ws = GraphProfile::analyze(&g_ws, &vc_ws);
    let (_, repair, _) = certify_torus_graph_with_dims(&g_ws, Some((l_ws, l_ws)), 1, 7, false, 1, false)
        .unwrap()
        .expect("torus repair");
    let mut kw_bits = vec![0u64; g_ws.num_words()];
    kw_bits[0] = 0xA55A_1234_5678_9ABCu64 & g_ws.last_word_mask();
    let prep_ws_kw = PreparedSolver::build_with_rcm(
        g_ws.clone(),
        vc_ws.clone(),
        prof_ws.clone(),
        KernelKind::S1,
        Some(repair.clone()),
        false,
    )
    .unwrap()
    .with_kw_seed(Some(kw_bits.clone()));
    let prep_ws_only = PreparedSolver::build_with_rcm(
        g_ws.clone(),
        vc_ws.clone(),
        prof_ws.clone(),
        KernelKind::S1,
        Some(repair),
        false,
    )
    .unwrap();
    let prep_kw_only =
        PreparedSolver::build_with_rcm(g_ws.clone(), vc_ws, prof_ws, KernelKind::S1, None, false)
            .unwrap()
            .with_kw_seed(Some(kw_bits));

    let g_rcm = build_scrambled_torus(16, 43);
    let vc_rcm = VertexColoring::compute(&g_rcm);
    let prof_rcm = GraphProfile::analyze(&g_rcm, &vc_rcm);
    let mut kw_rcm = vec![0u64; g_rcm.num_words()];
    kw_rcm[0] = 0x1357_9BDF_2468_ACE0u64;
    let prep_rcm = PreparedSolver::build_with_rcm(
        g_rcm.clone(),
        vc_rcm,
        prof_rcm,
        KernelKind::S1,
        None,
        true,
    )
    .unwrap()
    .with_kw_seed(Some(kw_rcm));
    assert!(prep_rcm.new_to_old().is_some());

    let pool4 = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();

    let cases = [
        (&prep_torus, &g_torus, false, 0.5, 5.0, false),
        (&prep_field, &g_field, false, 0.5, 5.0, false),
        (&prep_ws_kw, &g_ws, true, 0.5, 5.0, false),
        (&prep_ws_only, &g_ws, true, 0.75, 0.0, false),
        (&prep_kw_only, &g_ws, false, 0.5, 5.0, false),
        (&prep_rcm, &g_rcm, false, 0.5, 5.0, true),
    ];

    for (prep, g, use_mwpm, frac, jitter, use_rcm) in cases {
        for &r in &[8usize, 16, 24, 32] {
            let mut cfg = base_cfg(KernelKind::S1, r, true);
            cfg.warm_start_mwpm = use_mwpm;
            cfg.warm_start_random_frac = frac;
            cfg.warm_start_jitter_deg = jitter;
            cfg.enable_rcm_reorder = use_rcm;

            let expected = manual_s1_three_checkpoint_ref(prep, &cfg, 202);
            assert_eq!(expected.checkpoint_cuts.len(), 3);

            let ro_seq = run_single_trial(prep, &cfg, 0, 202, None, false, false).unwrap();
            let ro_par = pool4.install(|| run_single_trial(prep, &cfg, 0, 202, None, false, true)).unwrap();

            assert_eq!(ro_seq.rgcx_calls, 0);
            assert_eq!(ro_seq.timing.rgcx_s, 0.0);
            assert_eq!(ro_seq.best_cut, expected.best_cut);
            assert_eq!(ro_seq.best_bits, expected.best_bits);
            assert_eq!(ro_seq.state_fingerprint, expected.state_fingerprint);
            assert_eq!(ro_seq.best_cut, g.calculate_cut_bits(&ro_seq.best_bits));
            assert_eq!(ro_seq.checkpoints.len(), 3);
            for (ck, &(sw, cut)) in ro_seq
                .checkpoints
                .iter()
                .zip(expected.checkpoint_cuts.iter())
            {
                assert_eq!(ck.sweep, sw);
                assert_eq!(ck.best_cut_post_dynamics, cut);
                assert_eq!(ck.best_cut_post_rgcx, cut);
            }

            assert_eq!(ro_par.rgcx_calls, 0);
            assert_eq!(ro_par.best_cut, expected.best_cut);
            assert_eq!(ro_par.best_bits, expected.best_bits);
            assert_eq!(ro_par.state_fingerprint, expected.state_fingerprint);
            for (ck, &(sw, cut)) in ro_par
                .checkpoints
                .iter()
                .zip(expected.checkpoint_cuts.iter())
            {
                assert_eq!(ck.sweep, sw);
                assert_eq!(ck.best_cut_post_dynamics, cut);
                assert_eq!(ck.best_cut_post_rgcx, cut);
            }
        }
    }
}

#[test]
fn s3_f64_three_checkpoint_manual_ref_parity_w2_w4_fields_and_kw_seed() {
    let (n, edges) = generate_torus_edges(TorusDim::D2, 8, 29).unwrap();
    let g_torus = Graph::from_edges(n, edges).unwrap();
    let vc_t = VertexColoring::compute(&g_torus);
    let prof_t = GraphProfile::analyze(&g_torus, &vc_t);
    let mut kw_bits = vec![0u64; g_torus.num_words()];
    kw_bits[0] = 0x5A3C_96F0_DEAD_BEEFu64 & g_torus.last_word_mask();

    let prep_torus = PreparedSolver::build_with_rcm(
        g_torus.clone(),
        vc_t.clone(),
        prof_t.clone(),
        KernelKind::S3,
        None,
        false,
    )
    .unwrap();
    let prep_torus_kw =
        PreparedSolver::build_with_rcm(g_torus.clone(), vc_t, prof_t, KernelKind::S3, None, false)
            .unwrap()
            .with_kw_seed(Some(kw_bits));

    let g_field = build_field_graph(65);
    let vc_f = VertexColoring::compute(&g_field);
    let prof_f = GraphProfile::analyze(&g_field, &vc_f);
    let prep_field =
        PreparedSolver::build_with_rcm(g_field.clone(), vc_f, prof_f, KernelKind::S3, None, false)
            .unwrap();

    let pool4 = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();

    for (prep, g) in [
        (&prep_torus, &g_torus),
        (&prep_torus_kw, &g_torus),
        (&prep_field, &g_field),
    ] {
        for &r in &[2usize, 4, 6, 10, 12] {
            for &rc in &[0usize, 4, 8, 70] {
                let mut cfg = base_cfg(KernelKind::S3, r, true);
                cfg.sweeps = 36;
                cfg.warmup_sweeps = 12;
                cfg.interval = 12;
                cfg.s3_random_cuts = rc;

                let expected = manual_s3_f64_three_checkpoint_ref(prep, &cfg, 505);
                assert_eq!(expected.checkpoint_cuts.len(), 3);

                let ro_seq = run_single_trial(prep, &cfg, 0, 505, None, false, false).unwrap();
                let ro_par =
                    pool4.install(|| run_single_trial(prep, &cfg, 0, 505, None, false, true)).unwrap();

                assert_eq!(ro_seq.rgcx_calls, 0);
                assert_eq!(ro_seq.timing.rgcx_s, 0.0);
                assert_eq!(ro_seq.best_cut, expected.best_cut);
                assert_eq!(ro_seq.best_bits, expected.best_bits);
                assert_eq!(ro_seq.state_fingerprint, expected.state_fingerprint);
                assert_eq!(ro_seq.best_cut, g.calculate_cut_bits(&ro_seq.best_bits));
                assert_eq!(ro_seq.checkpoints.len(), 3);
                for (ck, &(sw, cut)) in ro_seq
                    .checkpoints
                    .iter()
                    .zip(expected.checkpoint_cuts.iter())
                {
                    assert_eq!(ck.sweep, sw);
                    assert_eq!(ck.best_cut_post_dynamics, cut);
                    assert_eq!(ck.best_cut_post_rgcx, cut);
                }

                assert_eq!(ro_par.rgcx_calls, 0);
                assert_eq!(ro_par.best_cut, expected.best_cut);
                assert_eq!(ro_par.best_bits, expected.best_bits);
                assert_eq!(ro_par.state_fingerprint, expected.state_fingerprint);
                for (ck, &(sw, cut)) in ro_par
                    .checkpoints
                    .iter()
                    .zip(expected.checkpoint_cuts.iter())
                {
                    assert_eq!(ck.sweep, sw);
                    assert_eq!(ck.best_cut_post_dynamics, cut);
                    assert_eq!(ck.best_cut_post_rgcx, cut);
                }
            }
        }
    }

    let (n_multi, e_multi) = generate_torus_edges(TorusDim::D2, 66, 37).unwrap();
    assert!(n_multi > 4096);
    let g_multi = Graph::from_edges(n_multi, e_multi).unwrap();
    let vc_multi = VertexColoring::compute(&g_multi);
    let prof_multi = GraphProfile::analyze(&g_multi, &vc_multi);
    let prep_multi = PreparedSolver::build_with_rcm(
        g_multi.clone(),
        vc_multi,
        prof_multi,
        KernelKind::S3,
        None,
        false,
    )
    .unwrap();
    let mut cfg_m = base_cfg(KernelKind::S3, 4, true);
    cfg_m.sweeps = 6;
    cfg_m.warmup_sweeps = 2;
    cfg_m.interval = 2;
    cfg_m.s3_random_cuts = 10;
    let rm_seq = run_single_trial(&prep_multi, &cfg_m, 0, 606, None, false, false).unwrap();
    let rm_par = pool4.install(|| run_single_trial(&prep_multi, &cfg_m, 0, 606, None, false, true)).unwrap();
    assert_eq!(rm_seq.checkpoints.len(), 3);
    assert_eq!(rm_seq.best_cut, rm_par.best_cut);
    assert_eq!(rm_seq.best_bits, rm_par.best_bits);
    assert_eq!(rm_seq.state_fingerprint, rm_par.state_fingerprint);
    assert_eq!(rm_seq.best_cut, g_multi.calculate_cut_bits(&rm_seq.best_bits));
}

#[test]
fn ram_estimator_and_parallelism_for_s1_and_s3f64_no_rgcx() {
    let g = build_field_graph(10_000);
    let vc = VertexColoring::compute(&g);
    let prof = GraphProfile::analyze(&g, &vc);
    let prep_s1 = PreparedSolver::build_with_rcm(
        g.clone(),
        vc.clone(),
        prof.clone(),
        KernelKind::S1,
        None,
        false,
    )
    .unwrap();
    let prep_s3 =
        PreparedSolver::build_with_rcm(g.clone(), vc, prof, KernelKind::S3, None, false).unwrap();

    let n = g.num_nodes();
    let r_s1 = 16usize;
    let words = n.div_ceil(64);
    let s1_cfg_rgcx = base_cfg(KernelKind::S1, r_s1, false);
    let s1_cfg_ro = base_cfg(KernelKind::S1, r_s1, true);
    let ws_s1_rgcx = prep_s1.estimate_trial_working_set_bytes(&s1_cfg_rgcx, 4);
    let ws_s1_ro = prep_s1.estimate_trial_working_set_bytes(&s1_cfg_ro, 4);
    let expected_s1_ro = (r_s1 + 1) * words * 8 + r_s1 * n * 2;
    assert_eq!(ws_s1_ro, expected_s1_ro);
    assert!(ws_s1_rgcx >= ws_s1_ro + r_s1 * n * 2);

    let (n_t, e_t) = generate_torus_edges(TorusDim::D2, 8, 91).unwrap();
    let g_t = Graph::from_edges(n_t, e_t).unwrap();
    let vc_t = VertexColoring::compute(&g_t);
    let prof_t = GraphProfile::analyze(&g_t, &vc_t);
    let (_, repair_t, _) =
        certify_torus_graph_with_dims(&g_t, Some((8, 8)), 1, 13, false, 1, false)
            .unwrap()
            .expect("torus repair");
    let prep_s1_ws = PreparedSolver::build_with_rcm(
        g_t,
        vc_t,
        prof_t,
        KernelKind::S1,
        Some(repair_t),
        false,
    )
    .unwrap();
    let mut cfg_s1_ws = base_cfg(KernelKind::S1, 16, true);
    cfg_s1_ws.warm_start_mwpm = true;
    assert_eq!(prep_s1_ws.max_inside_parallelism(&cfg_s1_ws), 1);
    cfg_s1_ws.replicas = 32;
    assert_eq!(prep_s1_ws.max_inside_parallelism(&cfg_s1_ws), 2);
    cfg_s1_ws.replicas = 24;
    assert_eq!(prep_s1_ws.max_inside_parallelism(&cfg_s1_ws), 3);

    let s1_cfg_r1 = base_cfg(KernelKind::S1, 1, false);
    assert_eq!(
        prep_s1.estimate_trial_working_set_bytes(&s1_cfg_r1, 4),
        2 * words * 8 + n * 2
    );

    let r_s3 = 12usize;
    let s3_cfg_rgcx = base_cfg(KernelKind::S3, r_s3, false);
    let s3_cfg_ro = base_cfg(KernelKind::S3, r_s3, true);
    let ws_s3_rgcx = prep_s3.estimate_trial_working_set_bytes(&s3_cfg_rgcx, 8);
    let ws_s3_ro = prep_s3.estimate_trial_working_set_bytes(&s3_cfg_ro, 8);
    let expected_s3_cont_saved = r_s3 * n * 32;
    assert!(ws_s3_rgcx >= ws_s3_ro + expected_s3_cont_saved);

    let ws_s3_ro_w1 = prep_s3.estimate_trial_working_set_bytes(&s3_cfg_ro, 1);
    assert_eq!(ws_s3_ro, ws_s3_ro_w1);

    let s3_cfg_r1_rgcx = base_cfg(KernelKind::S3, 1, false);
    let s3_cfg_r1_ro = base_cfg(KernelKind::S3, 1, true);
    assert_eq!(
        prep_s3.estimate_trial_working_set_bytes(&s3_cfg_r1_rgcx, 4),
        prep_s3.estimate_trial_working_set_bytes(&s3_cfg_r1_ro, 4)
    );
}

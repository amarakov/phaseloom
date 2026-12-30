use phaseloom::factorized::{
    butterfly2_recombine_binary_pair, solve_factorized, ButterflyWorkspace, FactorizedBatchS1F32,
    FactorizedBatchS3F32, FactorizedIsing, FactorizedKernel, FactorizedSolveConfig,
};
use phaseloom::rgcx::PairSchedule;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};
use std::fs;
use std::path::PathBuf;

fn build_random_factorized(
    num_meas: usize,
    rows: usize,
    cols: usize,
    mu: f64,
    tv_w: f64,
    seed: u64,
) -> FactorizedIsing {
    let n = rows * cols;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut col_offsets = Vec::with_capacity(n + 1);
    let mut row_idx = Vec::new();
    let mut values = Vec::new();
    col_offsets.push(0u32);
    for _ in 0..n {
        let k = rng.random_range(2..=7.min(num_meas));
        let mut chosen = Vec::with_capacity(k);
        while chosen.len() < k {
            let m = rng.random_range(0..num_meas) as u32;
            if !chosen.contains(&m) {
                chosen.push(m);
            }
        }
        chosen.sort_unstable();
        for m in chosen {
            row_idx.push(m);
            values.push(rng.random_range(0.1_f64..1.5_f64));
        }
        col_offsets.push(row_idx.len() as u32);
    }

    let mut b = Vec::with_capacity(num_meas);
    for _ in 0..num_meas {
        b.push(rng.random_range(0.0_f64..8.0_f64));
    }

    let mut reg_edges = Vec::new();
    for c in 0..cols {
        for r in 0..rows {
            let u = (r + c * rows) as u32;
            if r + 1 < rows {
                let w = tv_w * rng.random_range(0.5_f64..1.5_f64);
                reg_edges.push((u, u + 1, w));
            }
            if c + 1 < cols {
                let w = tv_w * rng.random_range(0.5_f64..1.5_f64);
                reg_edges.push((u, u + rows as u32, w));
            }
        }
    }

    let mut linear = Vec::with_capacity(n);
    for _ in 0..n {
        linear.push(rng.random_range(-1.5_f64..1.5_f64));
    }

    FactorizedIsing::new(
        num_meas,
        n,
        col_offsets,
        row_idx,
        values,
        b,
        mu,
        reg_edges,
        linear,
    )
    .expect("valid random factorized model")
}

fn build_synthetic_tomo_16x16() -> (FactorizedIsing, Vec<u8>) {
    let h = 16usize;
    let w = 16usize;
    let n = h * w;
    let mut x_true = vec![0u8; n];
    let cy = 7.5_f64;
    let cx = 7.5_f64;
    for c in 0..w {
        for r in 0..h {
            let dy = (r as f64) - cy;
            let dx = (c as f64) - cx;
            let r2 = dy * dy + dx * dx;
            let hole1 = ((r as f64) - 5.5).powi(2) + ((c as f64) - 6.0).powi(2);
            let hole2 = ((r as f64) - 9.5).powi(2) + ((c as f64) - 9.5).powi(2);
            if r2 <= 30.0 && hole1 > 3.2 && hole2 > 2.8 {
                x_true[r + c * h] = 1;
            }
        }
    }

    let n_views = 5usize;
    let n_det = 24usize;
    let num_meas = n_views * n_det;
    let mut col_rows: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n];

    for v in 0..n_views {
        let ang = (v as f64) * std::f64::consts::PI / (n_views as f64);
        let (sa, ca) = ang.sin_cos();
        for c in 0..w {
            for r in 0..h {
                let y = (r as f64) - cy;
                let x = (c as f64) - cx;
                let s = x * ca + y * sa + ((n_det as f64) - 1.0) * 0.5;
                let lo = s.floor() as isize;
                let frac = s - (lo as f64);
                let col_idx = r + c * h;
                if lo >= 0 && (lo as usize) < n_det {
                    let wt = 1.0 - frac;
                    if wt > 1e-6 {
                        col_rows[col_idx].push(((v * n_det + lo as usize) as u32, wt));
                    }
                }
                let hi = lo + 1;
                if hi >= 0 && (hi as usize) < n_det {
                    let wt = frac;
                    if wt > 1e-6 {
                        col_rows[col_idx].push(((v * n_det + hi as usize) as u32, wt));
                    }
                }
            }
        }
    }

    let mut col_offsets = Vec::with_capacity(n + 1);
    let mut row_idx = Vec::new();
    let mut values = Vec::new();
    col_offsets.push(0u32);
    for entries in &mut col_rows {
        entries.sort_unstable_by_key(|&(m, _)| m);
        for &(m, val) in entries.iter() {
            row_idx.push(m);
            values.push(val);
        }
        col_offsets.push(row_idx.len() as u32);
    }

    let mu = 0.25_f64;
    let mut b = vec![0.0_f64; num_meas];
    for (i, &xi) in x_true.iter().enumerate() {
        if xi != 0 {
            let lo = col_offsets[i] as usize;
            let hi = col_offsets[i + 1] as usize;
            for idx in lo..hi {
                b[row_idx[idx] as usize] += mu * values[idx];
            }
        }
    }

    let mut reg_edges = Vec::new();
    let lam = 0.015_f64;
    for c in 0..w {
        for r in 0..h {
            let u = (r + c * h) as u32;
            if r + 1 < h {
                reg_edges.push((u, u + 1, lam));
            }
            if c + 1 < w {
                reg_edges.push((u, u + h as u32, lam));
            }
        }
    }

    let model = FactorizedIsing::new(
        num_meas,
        n,
        col_offsets,
        row_idx,
        values,
        b,
        mu,
        reg_edges,
        Vec::new(),
    )
    .expect("valid synthetic 16x16 tomography");
    (model, x_true)
}

#[test]
fn energy_matrix_free_matches_explicit_ata() {
    let model = build_random_factorized(60, 6, 8, 0.73, 0.42, 101);
    let explicit = model.to_explicit_ising_qubo();
    let mut rng = ChaCha8Rng::seed_from_u64(202);
    let n = model.num_vars();

    for _ in 0..50 {
        let x: Vec<u8> = (0..n).map(|_| u8::from(rng.random::<bool>())).collect();
        let e_mf = model.eval_binary(&x);
        let e_ex = explicit.eval_binary(&x);
        let err = (e_mf - e_ex).abs();
        assert!(
            err < 1e-10,
            "energy mismatch: mf={} explicit={} err={}",
            e_mf,
            e_ex,
            err
        );
    }
}

#[test]
fn local_fields_s1_and_s3_match_explicit_ata_and_incremental_residual() {
    let model = build_random_factorized(54, 6, 7, 1.15, 0.65, 303);
    let explicit = model.to_explicit_ising_qubo();
    let mut rng = ChaCha8Rng::seed_from_u64(404);
    let n = model.num_vars();

    let mut u_s1: Vec<[f64; 2]> = (0..n)
        .map(|_| {
            let ang = rng.random_range(0.0_f64..(2.0 * std::f64::consts::PI));
            let (s, c) = ang.sin_cos();
            [c, s]
        })
        .collect();
    let mut ray_s1 = model.compute_ray_residual_s1(&u_s1);

    for i in 0..n {
        let f_mf = model.local_field_s1(&u_s1, &ray_s1, i);
        let f_ex = explicit.local_field_s1(&u_s1, i);
        for c in 0..2 {
            let err = (f_mf[c] - f_ex[c]).abs();
            assert!(
                err < 1e-10,
                "S1 local field mismatch at i={} c={}: mf={} ex={} err={}",
                i,
                c,
                f_mf[c],
                f_ex[c],
                err
            );
        }
    }

    for _ in 0..200 {
        let i = rng.random_range(0..n);
        let old = u_s1[i];
        let ang = rng.random_range(0.0_f64..(2.0 * std::f64::consts::PI));
        let (s, c) = ang.sin_cos();
        let nu = [c, s];
        let du = [nu[0] - old[0], nu[1] - old[1]];
        u_s1[i] = nu;
        let lo = model.col_offsets()[i] as usize;
        let hi = model.col_offsets()[i + 1] as usize;
        for idx in lo..hi {
            let m = model.row_idx()[idx] as usize;
            let a = model.values()[idx];
            ray_s1[m][0] = a.mul_add(du[0], ray_s1[m][0]);
            ray_s1[m][1] = a.mul_add(du[1], ray_s1[m][1]);
        }
    }
    let fresh_s1 = model.compute_ray_residual_s1(&u_s1);
    for m in 0..model.num_meas() {
        for c in 0..2 {
            let err = (ray_s1[m][c] - fresh_s1[m][c]).abs();
            assert!(
                err < 1e-11,
                "S1 incremental ray residual drift at m={} c={}: err={}",
                m,
                c,
                err
            );
        }
    }

    let mut q_s3: Vec<[f64; 4]> = (0..n)
        .map(|_| {
            let v: [f64; 4] = [
                StandardNormal.sample(&mut rng),
                StandardNormal.sample(&mut rng),
                StandardNormal.sample(&mut rng),
                StandardNormal.sample(&mut rng),
            ];
            let inv = 1.0 / (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]).sqrt();
            [v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv]
        })
        .collect();
    let mut ray_s3 = model.compute_ray_residual_s3(&q_s3);

    for i in 0..n {
        let f_mf = model.local_field_s3(&q_s3, &ray_s3, i);
        let f_ex = explicit.local_field_s3(&q_s3, i);
        for c in 0..4 {
            let err = (f_mf[c] - f_ex[c]).abs();
            assert!(
                err < 1e-10,
                "S3 local field mismatch at i={} c={}: mf={} ex={} err={}",
                i,
                c,
                f_mf[c],
                f_ex[c],
                err
            );
        }
    }

    for _ in 0..200 {
        let i = rng.random_range(0..n);
        let old = q_s3[i];
        let v: [f64; 4] = [
            StandardNormal.sample(&mut rng),
            StandardNormal.sample(&mut rng),
            StandardNormal.sample(&mut rng),
            StandardNormal.sample(&mut rng),
        ];
        let inv = 1.0 / (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]).sqrt();
        let nq = [v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv];
        let dq = [
            nq[0] - old[0],
            nq[1] - old[1],
            nq[2] - old[2],
            nq[3] - old[3],
        ];
        q_s3[i] = nq;
        let lo = model.col_offsets()[i] as usize;
        let hi = model.col_offsets()[i + 1] as usize;
        for idx in lo..hi {
            let m = model.row_idx()[idx] as usize;
            let a = model.values()[idx];
            for (rm, &dqc) in ray_s3[m].iter_mut().zip(dq.iter()) {
                *rm = a.mul_add(dqc, *rm);
            }
        }
    }
    let fresh_s3 = model.compute_ray_residual_s3(&q_s3);
    for m in 0..model.num_meas() {
        for c in 0..4 {
            let err = (ray_s3[m][c] - fresh_s3[m][c]).abs();
            assert!(
                err < 1e-11,
                "S3 incremental ray residual drift at m={} c={}: err={}",
                m,
                c,
                err
            );
        }
    }
}

#[test]
fn sa_single_flip_delta_matches_exact_energy_across_500_flips() {
    let model = build_random_factorized(75, 8, 8, 0.85, 0.55, 505);
    let mut rng = ChaCha8Rng::seed_from_u64(606);
    let n = model.num_vars();

    let mut x: Vec<u8> = (0..n).map(|_| u8::from(rng.random::<bool>())).collect();
    let mut res = model.compute_scalar_residual(&x);
    let mut cur_e = model.eval_binary(&x);

    for step in 0..500 {
        let i = rng.random_range(0..n);
        let de = model.single_flip_delta(&x, &res, i);
        let mut x_check = x.clone();
        x_check[i] ^= 1;
        let e_after = model.eval_binary(&x_check);
        let exact_de = e_after - cur_e;
        let err = (de - exact_de).abs();
        assert!(
            err < 1e-10,
            "SA single_flip_delta mismatch at step {}: pred={} exact={} err={}",
            step,
            de,
            exact_de,
            err
        );
        model.apply_single_flip(&mut x, &mut res, i);
        cur_e += de;
    }

    let fresh_res = model.compute_scalar_residual(&x);
    for m in 0..model.num_meas() {
        let err = (res[m] - fresh_res[m]).abs();
        assert!(err < 1e-11, "SA residual drift at m={}: err={}", m, err);
    }
    let fresh_e = model.eval_binary(&x);
    assert!((cur_e - fresh_e).abs() < 1e-10);
}

#[test]
fn butterfly2_cluster_delta_and_recombination_exact() {
    let model = build_random_factorized(70, 8, 8, 0.9, 0.8, 707);
    let mut rng = ChaCha8Rng::seed_from_u64(808);
    let n = model.num_vars();
    let mut ws = ButterflyWorkspace::new(&model);

    for _ in 0..25 {
        let x: Vec<u8> = (0..n).map(|_| u8::from(rng.random::<bool>())).collect();
        let res = model.compute_scalar_residual(&x);
        let e_before = model.eval_binary(&x);

        let cluster_size = rng.random_range(1..=14);
        let mut cluster = Vec::with_capacity(cluster_size);
        while cluster.len() < cluster_size {
            let v = rng.random_range(0..n) as u32;
            if !cluster.contains(&v) {
                cluster.push(v);
            }
        }
        let pred_de = model.eval_cluster_delta(&x, &res, &cluster, &mut ws);
        let mut x_after = x.clone();
        for &v in &cluster {
            x_after[v as usize] ^= 1;
        }
        let exact_de = model.eval_binary(&x_after) - e_before;
        let err = (pred_de - exact_de).abs();
        assert!(
            err < 1e-10,
            "cluster delta mismatch: pred={} exact={} err={}",
            pred_de,
            exact_de,
            err
        );
    }

    for trial in 0..20 {
        let mut x_a: Vec<u8> = (0..n).map(|_| u8::from(rng.random::<bool>())).collect();
        let mut x_b = x_a.clone();
        for bit in &mut x_b {
            if rng.random::<f64>() < 0.25 {
                *bit ^= 1;
            }
        }
        let mut res_a = model.compute_scalar_residual(&x_a);
        let mut res_b = model.compute_scalar_residual(&x_b);
        let mut e_a = model.eval_binary(&x_a);
        let mut e_b = model.eval_binary(&x_b);
        let best_before = e_a.min(e_b);

        let stats = butterfly2_recombine_binary_pair(
            &model,
            &mut ws,
            &mut x_a,
            &mut res_a,
            &mut e_a,
            &mut x_b,
            &mut res_b,
            &mut e_b,
        );

        let exact_ea = model.eval_binary(&x_a);
        let exact_eb = model.eval_binary(&x_b);
        assert!(
            (e_a - exact_ea).abs() < 1e-10,
            "trial {}: e_a mismatch tracked={} exact={}",
            trial,
            e_a,
            exact_ea
        );
        assert!(
            (e_b - exact_eb).abs() < 1e-10,
            "trial {}: e_b mismatch tracked={} exact={}",
            trial,
            e_b,
            exact_eb
        );
        assert!(
            e_a.min(e_b) <= best_before + 1e-12,
            "trial {}: min energy regressed {} -> {}",
            trial,
            best_before,
            e_a.min(e_b)
        );
        let gain_actual = best_before - e_a.min(e_b);
        assert!(
            (gain_actual - stats.total_energy_gain).abs() < 1e-10,
            "trial {}: energy gain mismatch tracked={} actual={}",
            trial,
            stats.total_energy_gain,
            gain_actual
        );

        let fresh_ra = model.compute_scalar_residual(&x_a);
        let fresh_rb = model.compute_scalar_residual(&x_b);
        for m in 0..model.num_meas() {
            assert!((res_a[m] - fresh_ra[m]).abs() < 1e-11);
            assert!((res_b[m] - fresh_rb[m]).abs() < 1e-11);
        }
    }
}

#[test]
fn synthetic_16x16_5view_binary_tomography_recovery() {
    let (model, x_true) = build_synthetic_tomo_16x16();
    let e_true = model.eval_binary(&x_true);

    for kernel in [
        FactorizedKernel::S1,
        FactorizedKernel::S3,
        FactorizedKernel::Sa,
    ] {
        let cfg = FactorizedSolveConfig {
            kernel,
            replicas: 8,
            sweeps: 128,
            warmup: 32,
            interval: 32,
            alpha_deg: None,
            temperature: None,
            temp_final: None,
            quench: true,
            no_rgcx: false,
            pair_schedule: PairSchedule::Butterfly2,
            time_limit_s: None,
            seed: 42,
            cores: 2,
            ..Default::default()
        };
        let res = solve_factorized(&model, &cfg).expect("solve succeeded");
        let mut inter = 0usize;
        let mut sa = 0usize;
        let mut sg = 0usize;
        for (&a, &g) in res.best_x.iter().zip(x_true.iter()) {
            if a != 0 {
                sa += 1;
            }
            if g != 0 {
                sg += 1;
            }
            if a != 0 && g != 0 {
                inter += 1;
            }
        }
        let dice = (2.0 * (inter as f64)) / ((sa + sg).max(1) as f64);
        assert!(
            dice >= 0.98,
            "kernel {:?} failed 16x16 tomography recovery: dice={:.4} best_E={:.6} true_E={:.6}",
            kernel,
            dice,
            res.best_energy,
            e_true
        );
        assert!(
            res.best_energy <= e_true + 1e-6,
            "kernel {:?} energy {:.6} exceeded true_E {:.6}",
            kernel,
            res.best_energy,
            e_true
        );
    }
}

#[test]
fn plf_binary_roundtrip_and_seq_par_determinism() {
    let model = build_random_factorized(48, 5, 6, 0.65, 0.35, 909);
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.push("target");
    path.push("test_factorized_roundtrip.plf");
    model.write_plf_file(&path).expect("write PLF");
    let loaded = FactorizedIsing::load_plf_file(&path).expect("load PLF");
    let _ = fs::remove_file(&path);

    assert_eq!(model.num_meas(), loaded.num_meas());
    assert_eq!(model.num_vars(), loaded.num_vars());
    assert_eq!(model.nnz(), loaded.nnz());
    assert_eq!(model.num_reg_edges(), loaded.num_reg_edges());
    for i in 0..model.num_vars() {
        assert!((model.ising_field()[i] - loaded.ising_field()[i]).abs() < 1e-12);
    }

    for kernel in [
        FactorizedKernel::S1,
        FactorizedKernel::S3,
        FactorizedKernel::Sa,
    ] {
        let cfg_seq = FactorizedSolveConfig {
            kernel,
            replicas: 8,
            sweeps: 48,
            warmup: 16,
            interval: 16,
            alpha_deg: None,
            temperature: None,
            temp_final: None,
            quench: true,
            no_rgcx: false,
            pair_schedule: PairSchedule::Butterfly2,
            time_limit_s: None,
            seed: 77,
            cores: 1,
            ..Default::default()
        };
        let mut cfg_par = cfg_seq.clone();
        cfg_par.cores = 4;

        let r_seq = solve_factorized(&loaded, &cfg_seq).expect("seq solve");
        let r_par = solve_factorized(&loaded, &cfg_par).expect("par solve");
        assert_eq!(
            r_seq.best_x, r_par.best_x,
            "seq/par mismatch for {:?}",
            kernel
        );
        assert!(
            (r_seq.best_energy - r_par.best_energy).abs() < 1e-12,
            "seq/par energy mismatch for {:?}",
            kernel
        );
    }
}

#[test]
fn duplicate_csc_rows_coalesced_and_match_explicit_across_all_operators() {
    let num_meas = 4usize;
    let num_vars = 3usize;
    let dup_col_offsets = vec![0u32, 4, 8, 11];
    let dup_row_idx = vec![2u32, 0, 2, 1, 3, 1, 1, 0, 2, 2, 3];
    let dup_values = vec![
        0.7, 0.5, 0.3, 0.0, 0.8, 0.6, -0.6, 0.4, -0.25, 1.25, 0.9,
    ];
    let b = vec![1.2, -0.4, 2.1, 0.85];
    let mu = 0.8;
    let reg_edges = vec![(0u32, 1u32, 0.35), (1, 2, 0.2), (1, 0, 0.15)];
    let linear = vec![-0.3, 0.45, -0.1];

    let model_dup = FactorizedIsing::new(
        num_meas,
        num_vars,
        dup_col_offsets,
        dup_row_idx,
        dup_values,
        b.clone(),
        mu,
        reg_edges.clone(),
        linear.clone(),
    )
    .expect("duplicate CSC entries should coalesce cleanly");

    let canon_col_offsets = vec![0u32, 2, 4, 6];
    let canon_row_idx = vec![0u32, 2, 0, 3, 2, 3];
    let canon_values = vec![0.5, 1.0, 0.4, 0.8, 1.0, 0.9];
    let model_canon = FactorizedIsing::new(
        num_meas,
        num_vars,
        canon_col_offsets,
        canon_row_idx,
        canon_values,
        b,
        mu,
        reg_edges,
        linear,
    )
    .expect("canonical CSC model");

    assert_eq!(model_dup.nnz(), model_canon.nnz());
    assert_eq!(model_dup.col_offsets(), model_canon.col_offsets());
    assert_eq!(model_dup.row_idx(), model_canon.row_idx());

    let explicit_dup = model_dup.to_explicit_ising_qubo();
    let explicit_canon = model_canon.to_explicit_ising_qubo();

    for mask in 0u8..8u8 {
        let x = vec![mask & 1, (mask >> 1) & 1, (mask >> 2) & 1];
        let e_dup = model_dup.eval_binary(&x);
        let e_canon = model_canon.eval_binary(&x);
        let e_ex_dup = explicit_dup.eval_binary(&x);
        let e_ex_canon = explicit_canon.eval_binary(&x);
        assert!((e_dup - e_canon).abs() < 1e-10);
        assert!((e_dup - e_ex_dup).abs() < 1e-10);
        assert!((e_dup - e_ex_canon).abs() < 1e-10);

        let res_dup = model_dup.compute_scalar_residual(&x);
        for i in 0..num_vars {
            let de_pred = model_dup.single_flip_delta(&x, &res_dup, i);
            let mut x_flip = x.clone();
            x_flip[i] ^= 1;
            let de_exact = model_dup.eval_binary(&x_flip) - e_dup;
            assert!((de_pred - de_exact).abs() < 1e-10);
        }
    }

    let u_s1 = vec![[0.6, 0.8], [-0.8, 0.6], [0.28, -0.96]];
    let ray_s1 = model_dup.compute_ray_residual_s1(&u_s1);
    for i in 0..num_vars {
        let f_mf = model_dup.local_field_s1(&u_s1, &ray_s1, i);
        let f_ex = explicit_dup.local_field_s1(&u_s1, i);
        for c in 0..2 {
            assert!((f_mf[c] - f_ex[c]).abs() < 1e-10);
        }
    }

    let q_s3 = [
        [0.5_f64, 0.5, 0.5, 0.5],
        [-0.5, 0.5, -0.5, 0.5],
        [0.1, -0.3, 0.3, 0.9],
    ]
    .into_iter()
    .map(|v: [f64; 4]| {
        let inv = 1.0 / (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]).sqrt();
        [v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv]
    })
    .collect::<Vec<_>>();
    let ray_s3 = model_dup.compute_ray_residual_s3(&q_s3);
    for i in 0..num_vars {
        let f_mf = model_dup.local_field_s3(&q_s3, &ray_s3, i);
        let f_ex = explicit_dup.local_field_s3(&q_s3, i);
        for c in 0..4 {
            assert!((f_mf[c] - f_ex[c]).abs() < 1e-10);
        }
    }

    let overflow_csc = FactorizedIsing::new(
        1,
        1,
        vec![0, 2],
        vec![0, 0],
        vec![f64::MAX, f64::MAX],
        vec![0.0],
        1.0,
        Vec::new(),
        Vec::new(),
    );
    assert!(overflow_csc.is_err());

    let overflow_reg = FactorizedIsing::new(
        1,
        2,
        vec![0, 0, 0],
        Vec::new(),
        Vec::new(),
        vec![0.0],
        1.0,
        vec![(0, 1, f64::MAX), (1, 0, f64::MAX)],
        Vec::new(),
    );
    assert!(overflow_reg.is_err());
}

fn write_raw_plf_bytes(name: &str, bytes: &[u8]) -> PathBuf {
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.push("target");
    path.push(name);
    fs::write(&path, bytes).expect("write raw test PLF");
    path
}

fn build_plf_header(
    num_meas: u64,
    num_vars: u64,
    nnz: u64,
    num_reg: u64,
    has_linear: u64,
    mu: f64,
) -> Vec<u8> {
    let mut buf = Vec::with_capacity(56);
    buf.extend_from_slice(phaseloom::factorized::PLF_MAGIC);
    buf.extend_from_slice(&num_meas.to_le_bytes());
    buf.extend_from_slice(&num_vars.to_le_bytes());
    buf.extend_from_slice(&nnz.to_le_bytes());
    buf.extend_from_slice(&num_reg.to_le_bytes());
    buf.extend_from_slice(&has_linear.to_le_bytes());
    buf.extend_from_slice(&mu.to_le_bytes());
    assert_eq!(buf.len(), 56);
    buf
}

#[test]
fn plf_parser_rejects_malformed_oom_trailing_nan_oob_and_unsorted() {
    let forged_oom = build_plf_header(1, 1_000_000_000, 0, 0, 0, 1.0);
    let p_oom = write_raw_plf_bytes("test_malformed_oom.plf", &forged_oom);
    let res_oom = FactorizedIsing::load_plf_file(&p_oom);
    let _ = fs::remove_file(&p_oom);
    assert!(res_oom.is_err(), "forged 1B-var 56-byte PLF must be rejected");

    let model = build_random_factorized(8, 2, 2, 0.7, 0.2, 1234);
    let mut p_trail = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p_trail.push("target");
    p_trail.push("test_malformed_trailing.plf");
    model.write_plf_file(&p_trail).expect("write valid PLF");
    let mut raw = fs::read(&p_trail).expect("read valid PLF");
    raw.push(0xAA);
    fs::write(&p_trail, &raw).expect("write trailing-garbage PLF");
    let res_trail = FactorizedIsing::load_plf_file(&p_trail);
    let _ = fs::remove_file(&p_trail);
    assert!(res_trail.is_err(), "PLF with trailing bytes must be rejected");

    let mut nan_mu = build_plf_header(1, 1, 0, 0, 0, f64::NAN);
    nan_mu.extend_from_slice(&0u32.to_le_bytes());
    nan_mu.extend_from_slice(&0u32.to_le_bytes());
    nan_mu.extend_from_slice(&0.0_f64.to_le_bytes());
    let p_nan = write_raw_plf_bytes("test_malformed_nan_mu.plf", &nan_mu);
    let res_nan = FactorizedIsing::load_plf_file(&p_nan);
    let _ = fs::remove_file(&p_nan);
    assert!(res_nan.is_err(), "PLF with NaN mu must be rejected");

    let mut oob_row = build_plf_header(2, 1, 1, 0, 0, 1.0);
    oob_row.extend_from_slice(&0u32.to_le_bytes());
    oob_row.extend_from_slice(&1u32.to_le_bytes());
    oob_row.extend_from_slice(&2u32.to_le_bytes());
    oob_row.extend_from_slice(&1.0_f64.to_le_bytes());
    oob_row.extend_from_slice(&0.0_f64.to_le_bytes());
    oob_row.extend_from_slice(&0.0_f64.to_le_bytes());
    let p_oob = write_raw_plf_bytes("test_malformed_oob_row.plf", &oob_row);
    let res_oob = FactorizedIsing::load_plf_file(&p_oob);
    let _ = fs::remove_file(&p_oob);
    assert!(res_oob.is_err(), "PLF with OOB row_idx must be rejected");

    let mut unsorted_off = build_plf_header(2, 2, 1, 0, 0, 1.0);
    unsorted_off.extend_from_slice(&0u32.to_le_bytes());
    unsorted_off.extend_from_slice(&2u32.to_le_bytes());
    unsorted_off.extend_from_slice(&1u32.to_le_bytes());
    unsorted_off.extend_from_slice(&0u32.to_le_bytes());
    unsorted_off.extend_from_slice(&1.0_f64.to_le_bytes());
    unsorted_off.extend_from_slice(&0.0_f64.to_le_bytes());
    unsorted_off.extend_from_slice(&0.0_f64.to_le_bytes());
    let p_unsorted = write_raw_plf_bytes("test_malformed_unsorted_off.plf", &unsorted_off);
    let res_unsorted = FactorizedIsing::load_plf_file(&p_unsorted);
    let _ = fs::remove_file(&p_unsorted);
    assert!(
        res_unsorted.is_err(),
        "PLF with unsorted col_offsets must be rejected"
    );
}

#[test]
fn sa_time_limit_validation_and_generous_timeout_matches_no_limit() {
    let model = build_random_factorized(40, 5, 5, 0.75, 0.35, 2026);
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -1.0] {
        let cfg = FactorizedSolveConfig {
            kernel: FactorizedKernel::Sa,
            replicas: 4,
            sweeps: 32,
            warmup: 16,
            interval: 16,
            time_limit_s: Some(bad),
            seed: 9,
            cores: 1,
            ..Default::default()
        };
        assert!(
            solve_factorized(&model, &cfg).is_err(),
            "time_limit_s={:?} must be rejected",
            bad
        );
    }

    for no_rgcx in [false, true] {
        let cfg_none = FactorizedSolveConfig {
            kernel: FactorizedKernel::Sa,
            replicas: 4,
            sweeps: 64,
            warmup: 16,
            interval: 16,
            alpha_deg: None,
            temperature: None,
            temp_final: None,
            quench: false,
            no_rgcx,
            pair_schedule: PairSchedule::Butterfly2,
            time_limit_s: None,
            seed: 55,
            cores: 1,
            ..Default::default()
        };
        let mut cfg_generous = cfg_none.clone();
        cfg_generous.time_limit_s = Some(60.0);

        let r_none = solve_factorized(&model, &cfg_none).expect("SA without time limit");
        let r_gen = solve_factorized(&model, &cfg_generous).expect("SA with generous time limit");

        assert_eq!(r_none.sweeps_executed, r_gen.sweeps_executed);
        assert_eq!(
            r_none.best_x, r_gen.best_x,
            "generous time limit must produce identical SA cooling (no_rgcx={})",
            no_rgcx
        );
        assert!((r_none.best_energy - r_gen.best_energy).abs() < 1e-12);
    }
}

#[test]
fn butterfly2_total_energy_gain_accounts_for_partner_becoming_new_best() {
    let model = FactorizedIsing::new(
        1,
        2,
        vec![0, 1, 2],
        vec![0, 0],
        vec![1.0, 1.0],
        vec![1.0],
        1.0,
        Vec::new(),
        vec![-0.02, 0.01],
    )
    .expect("valid 2-variable model");

    let mut x_a = vec![1u8, 1u8];
    let mut x_b = vec![0u8, 0u8];
    let mut res_a = model.compute_scalar_residual(&x_a);
    let mut res_b = model.compute_scalar_residual(&x_b);
    let mut e_a = model.eval_binary(&x_a);
    let mut e_b = model.eval_binary(&x_b);
    assert!((e_a - 0.49).abs() < 1e-12);
    assert!((e_b - 0.50).abs() < 1e-12);

    let mut ws = ButterflyWorkspace::new(&model);
    let stats = butterfly2_recombine_binary_pair(
        &model,
        &mut ws,
        &mut x_a,
        &mut res_a,
        &mut e_a,
        &mut x_b,
        &mut res_b,
        &mut e_b,
    );

    assert_eq!(stats.exchanged_clusters, 1);
    assert!((e_a.min(e_b) - (-0.02)).abs() < 1e-10);
    assert!(
        (stats.total_energy_gain - 0.51).abs() < 1e-10,
        "expected total_energy_gain=0.51, got {}",
        stats.total_energy_gain
    );
}

#[test]
fn field_scale_not_shift_inflated_and_all_pairs_schedule_exact() {
    let (model, _) = build_synthetic_tomo_16x16();
    assert!(model.field_scale() > 0.0 && model.field_scale().is_finite());
    assert!(
        model.field_scale() < 5.0 * model.energy_scale(),
        "field_scale {} should not be shift-inflated relative to energy_scale {}",
        model.field_scale(),
        model.energy_scale()
    );

    let cfg = FactorizedSolveConfig {
        kernel: FactorizedKernel::S1,
        replicas: 6,
        sweeps: 32,
        warmup: 16,
        interval: 16,
        quench: true,
        no_rgcx: false,
        pair_schedule: PairSchedule::All,
        seed: 7,
        cores: 2,
        ..Default::default()
    };
    let res = solve_factorized(&model, &cfg).expect("PairSchedule::All solve");
    let exact_e = model.eval_binary(&res.best_x);
    assert!((res.best_energy - exact_e).abs() < 1e-10);
}

fn build_balanced_model(
    n: usize,
    mu: f64,
    reg_edges: Vec<(u32, u32, f64)>,
    linear: Vec<f64>,
) -> FactorizedIsing {
    assert_eq!(n % 2, 0);
    let col_offsets: Vec<u32> = (0..=(n as u32)).collect();
    let row_idx = vec![0u32; n];
    let values = vec![1.0_f64; n];
    let b = vec![mu * ((n / 2) as f64)];
    FactorizedIsing::new(1, n, col_offsets, row_idx, values, b, mu, reg_edges, linear)
        .expect("valid balanced bisection model")
}

#[test]
fn balanced_bisection_rgcx_pair_and_asymmetric_multicluster_exact() {
    let reg_a = vec![
        (0u32, 4u32, 2.0),
        (0, 5, 2.0),
        (0, 6, 2.0),
        (1, 8, 2.0),
        (1, 9, 2.0),
        (1, 10, 2.0),
        (2, 8, 2.0),
        (2, 9, 2.0),
        (2, 10, 2.0),
        (2, 11, 2.0),
        (3, 4, 2.0),
        (3, 5, 2.0),
        (3, 6, 2.0),
        (3, 7, 2.0),
    ];
    let lin_a = vec![
        -0.5, 0.5, 0.25, -0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let model_a = build_balanced_model(12, 100.0, reg_a, lin_a);
    let mut x_t = vec![0u8, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0];
    let mut x_u = vec![1u8, 0, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0];
    let mut res_t = model_a.compute_scalar_residual(&x_t);
    let mut res_u = model_a.compute_scalar_residual(&x_u);
    let mut e_t = model_a.eval_binary(&x_t);
    let mut e_u = model_a.eval_binary(&x_u);
    assert!((e_t - 12.25).abs() < 1e-10);
    assert!((e_u - 15.75).abs() < 1e-10);
    let best_before_a = e_t.min(e_u);
    let mut ws_a = ButterflyWorkspace::new(&model_a);

    let stats_a = butterfly2_recombine_binary_pair(
        &model_a,
        &mut ws_a,
        &mut x_t,
        &mut res_t,
        &mut e_t,
        &mut x_u,
        &mut res_u,
        &mut e_u,
    );

    assert_eq!(stats_a.exchanged_clusters, 2);
    assert!((e_t - (-0.75)).abs() < 1e-9);
    assert!((e_u - 28.75).abs() < 1e-9);
    assert!((e_t - model_a.eval_binary(&x_t)).abs() < 1e-9);
    assert!((e_u - model_a.eval_binary(&x_u)).abs() < 1e-9);
    assert_eq!(x_t.iter().map(|&v| v as usize).sum::<usize>(), 6);
    assert_eq!(x_u.iter().map(|&v| v as usize).sum::<usize>(), 6);
    let fresh_rt = model_a.compute_scalar_residual(&x_t);
    let fresh_ru = model_a.compute_scalar_residual(&x_u);
    assert!((res_t[0] - fresh_rt[0]).abs() < 1e-10);
    assert!((res_u[0] - fresh_ru[0]).abs() < 1e-10);
    assert!((stats_a.total_energy_gain - (best_before_a - e_t.min(e_u))).abs() < 1e-9);

    let reg_b = vec![
        (0u32, 1u32, 3.0),
        (0, 6, 2.5),
        (0, 7, 2.5),
        (1, 8, 2.5),
        (1, 9, 2.5),
        (2, 6, 1.0),
        (3, 7, 1.0),
        (4, 11, 2.0),
        (4, 12, 2.0),
        (5, 8, 2.5),
        (5, 9, 2.5),
    ];
    let mut lin_b = vec![0.0_f64; 16];
    lin_b[0] = -0.2;
    lin_b[1] = -0.3;
    lin_b[2] = -0.25;
    lin_b[3] = -0.25;
    let model_b = build_balanced_model(16, 100.0, reg_b, lin_b);
    let mut x_bt = vec![0u8, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
    let mut x_bu = vec![1u8, 1, 0, 0, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
    let mut res_bt = model_b.compute_scalar_residual(&x_bt);
    let mut res_bu = model_b.compute_scalar_residual(&x_bu);
    let mut e_bt = model_b.eval_binary(&x_bt);
    let mut e_bu = model_b.eval_binary(&x_bu);
    assert!(e_bt < e_bu);
    let best_before_b = e_bt.min(e_bu);
    let mut ws_b = ButterflyWorkspace::new(&model_b);

    let stats_b = butterfly2_recombine_binary_pair(
        &model_b,
        &mut ws_b,
        &mut x_bt,
        &mut res_bt,
        &mut e_bt,
        &mut x_bu,
        &mut res_bu,
        &mut e_bu,
    );

    assert_eq!(stats_b.exchanged_clusters, 3);
    assert!((e_bt - (best_before_b - 8.0)).abs() < 1e-9);
    assert!((e_bt - model_b.eval_binary(&x_bt)).abs() < 1e-9);
    assert!((e_bu - model_b.eval_binary(&x_bu)).abs() < 1e-9);
    assert_eq!(x_bt.iter().map(|&v| v as usize).sum::<usize>(), 8);
    assert_eq!(x_bu.iter().map(|&v| v as usize).sum::<usize>(), 8);
    let fresh_rbt = model_b.compute_scalar_residual(&x_bt);
    let fresh_rbu = model_b.compute_scalar_residual(&x_bu);
    assert!((res_bt[0] - fresh_rbt[0]).abs() < 1e-10);
    assert!((res_bu[0] - fresh_rbu[0]).abs() < 1e-10);
    assert!((stats_b.total_energy_gain - (best_before_b - e_bt.min(e_bu))).abs() < 1e-9);

    let reg_bridge = vec![
        (0u32, 1u32, 3.0),
        (0, 11, 0.5),
        (2, 11, 2.0),
        (3, 12, 2.0),
        (4, 13, 3.0),
        (5, 6, 3.0),
    ];
    let model_bridge = build_balanced_model(16, 100.0, reg_bridge, Vec::new());
    let mut x_br_t = vec![0u8, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
    let mut x_br_u = vec![1u8, 1, 0, 0, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
    let mut res_br_t = model_bridge.compute_scalar_residual(&x_br_t);
    let mut res_br_u = model_bridge.compute_scalar_residual(&x_br_u);
    let mut e_br_t = model_bridge.eval_binary(&x_br_t);
    let mut e_br_u = model_bridge.eval_binary(&x_br_u);
    let before_br = e_br_t.min(e_br_u);
    let mut ws_br = ButterflyWorkspace::new(&model_bridge);
    let stats_br = butterfly2_recombine_binary_pair(
        &model_bridge,
        &mut ws_br,
        &mut x_br_t,
        &mut res_br_t,
        &mut e_br_t,
        &mut x_br_u,
        &mut res_br_u,
        &mut e_br_u,
    );
    assert_eq!(stats_br.exchanged_clusters, 3);
    assert!((e_br_t - (before_br - 3.5)).abs() < 1e-9);
    assert!((e_br_t - model_bridge.eval_binary(&x_br_t)).abs() < 1e-9);
    assert!((e_br_u - model_bridge.eval_binary(&x_br_u)).abs() < 1e-9);
    assert_eq!(x_br_t.iter().map(|&v| v as usize).sum::<usize>(), 8);
    assert_eq!(x_br_u.iter().map(|&v| v as usize).sum::<usize>(), 8);

    let mut rng = ChaCha8Rng::seed_from_u64(4242);
    let n_rand = 32usize;
    let mut reg_r = Vec::new();
    for u in 0..n_rand {
        for v in (u + 1)..n_rand {
            if rng.random::<f64>() < 0.14 {
                reg_r.push((u as u32, v as u32, rng.random_range(0.5_f64..3.0_f64)));
            }
        }
    }
    let lin_r: Vec<f64> = (0..n_rand).map(|_| rng.random_range(-1.0..1.0)).collect();
    let model_r = build_balanced_model(n_rand, 100.0, reg_r, lin_r);
    let mut ws_r = ButterflyWorkspace::new(&model_r);
    let mut total_exchanged_rand = 0usize;
    for trial in 0..30 {
        let mut perm_a: Vec<usize> = (0..n_rand).collect();
        let mut perm_b: Vec<usize> = (0..n_rand).collect();
        for i in (1..n_rand).rev() {
            let j1 = rng.random_range(0..=i);
            perm_a.swap(i, j1);
            let j2 = rng.random_range(0..=i);
            perm_b.swap(i, j2);
        }
        let mut xa = vec![0u8; n_rand];
        let mut xb = vec![0u8; n_rand];
        for k in 0..(n_rand / 2) {
            xa[perm_a[k]] = 1;
            xb[perm_b[k]] = 1;
        }
        let mut ra = model_r.compute_scalar_residual(&xa);
        let mut rb = model_r.compute_scalar_residual(&xb);
        let mut ea = model_r.eval_binary(&xa);
        let mut eb = model_r.eval_binary(&xb);
        let before = ea.min(eb);
        let st = butterfly2_recombine_binary_pair(
            &model_r,
            &mut ws_r,
            &mut xa,
            &mut ra,
            &mut ea,
            &mut xb,
            &mut rb,
            &mut eb,
        );
        total_exchanged_rand += st.exchanged_clusters;
        assert!((ea - model_r.eval_binary(&xa)).abs() < 1e-9, "trial {}", trial);
        assert!((eb - model_r.eval_binary(&xb)).abs() < 1e-9, "trial {}", trial);
        assert!(ea.min(eb) <= before + 1e-10, "trial {}", trial);
        assert_eq!(xa.iter().map(|&v| v as usize).sum::<usize>(), n_rand / 2);
        assert_eq!(xb.iter().map(|&v| v as usize).sum::<usize>(), n_rand / 2);
        let fra = model_r.compute_scalar_residual(&xa);
        let frb = model_r.compute_scalar_residual(&xb);
        assert!((ra[0] - fra[0]).abs() < 1e-10);
        assert!((rb[0] - frb[0]).abs() < 1e-10);
        assert!((st.total_energy_gain - (before - ea.min(eb))).abs() < 1e-9);
    }
    assert!(total_exchanged_rand > 0);
}

#[test]
fn balanced_bisection_quench_escapes_one_flip_trap_non_adjacent_and_adjacent() {
    let mut reg_nonadj = Vec::new();
    for u in 0..4u32 {
        for v in (u + 1)..4u32 {
            reg_nonadj.push((u, v, 2.0));
            reg_nonadj.push((u + 4, v + 4, 2.0));
        }
    }
    let model_nonadj = build_balanced_model(8, 100.0, reg_nonadj, Vec::new());
    let mut x1 = vec![1u8, 1, 1, 0, 1, 0, 0, 0];
    let mut res1 = model_nonadj.compute_scalar_residual(&x1);
    let e1_before = model_nonadj.eval_binary(&x1);
    assert!((e1_before - 12.0).abs() < 1e-10);
    for i in 0..8 {
        assert!(model_nonadj.single_flip_delta(&x1, &res1, i) > 4990.0);
    }
    let (e1_after, flips1) = model_nonadj.quench_binary(&mut x1, &mut res1, 16);
    assert!(flips1 >= 2);
    assert!(e1_after < 1e-9, "expected 0.0 cut, got {}", e1_after);
    assert!((e1_after - model_nonadj.eval_binary(&x1)).abs() < 1e-10);
    assert_eq!(x1.iter().map(|&v| v as usize).sum::<usize>(), 4);
    assert!(res1[0].abs() < 1e-10);

    let reg_adj = vec![
        (0u32, 1u32, 3.0),
        (0, 2, 3.0),
        (1, 2, 3.0),
        (3, 4, 3.0),
        (3, 5, 3.0),
        (4, 5, 3.0),
        (2, 3, 1.0),
    ];
    let model_adj = build_balanced_model(6, 100.0, reg_adj, Vec::new());
    let mut x2 = vec![1u8, 1, 0, 1, 0, 0];
    let mut res2 = model_adj.compute_scalar_residual(&x2);
    let e2_before = model_adj.eval_binary(&x2);
    assert!((e2_before - 13.0).abs() < 1e-10);
    for i in 0..6 {
        assert!(model_adj.single_flip_delta(&x2, &res2, i) > 4990.0);
    }
    let (e2_after, flips2) = model_adj.quench_binary(&mut x2, &mut res2, 16);
    assert!(flips2 >= 2);
    assert!((e2_after - 1.0).abs() < 1e-9, "expected 1.0 cut, got {}", e2_after);
    assert!((e2_after - model_adj.eval_binary(&x2)).abs() < 1e-10);
    assert_eq!(x2.iter().map(|&v| v as usize).sum::<usize>(), 3);
    assert!(res2[0].abs() < 1e-10);

    let model_signed = FactorizedIsing::new(
        1,
        4,
        vec![0, 1, 2, 2, 2],
        vec![0, 0],
        vec![1.0, -1.0],
        vec![0.0],
        100.0,
        Vec::new(),
        vec![-2.0, -2.0, 0.0, 0.0],
    )
    .expect("valid signed equality constraint model");
    let mut x3 = vec![0u8, 0, 0, 0];
    let mut res3 = model_signed.compute_scalar_residual(&x3);
    for i in 0..4 {
        assert!(model_signed.single_flip_delta(&x3, &res3, i) >= 0.0);
    }
    let (e3_after, flips3) = model_signed.quench_binary(&mut x3, &mut res3, 16);
    assert!(flips3 >= 2);
    assert!((e3_after - (-4.0)).abs() < 1e-9, "expected -4.0, got {}", e3_after);
    assert_eq!(x3, vec![1u8, 1, 0, 0]);
    assert!(res3[0].abs() < 1e-10);
}

#[test]
fn balanced_graph_bisection_end_to_end_benchmark() {
    let rows = 8usize;
    let cols = 16usize;
    let n = rows * cols;
    let mut reg_edges = Vec::new();
    for c in 0..cols {
        for r in 0..rows {
            let u = (r + c * rows) as u32;
            if r + 1 < rows {
                reg_edges.push((u, u + 1, 1.0));
            }
            if c + 1 < cols {
                reg_edges.push((u, u + rows as u32, 1.0));
            }
        }
    }
    let model = build_balanced_model(n, 100.0, reg_edges, Vec::new());

    for kernel in [
        FactorizedKernel::S1,
        FactorizedKernel::S3,
        FactorizedKernel::Sa,
    ] {
        let cfg_seq = FactorizedSolveConfig {
            kernel,
            replicas: 8,
            sweeps: 128,
            warmup: 32,
            interval: 32,
            alpha_deg: None,
            temperature: None,
            temp_final: None,
            quench: true,
            no_rgcx: false,
            pair_schedule: PairSchedule::Butterfly2,
            time_limit_s: None,
            seed: 11,
            cores: 1,
            ..Default::default()
        };
        let mut cfg_par = cfg_seq.clone();
        cfg_par.cores = 2;

        let res = solve_factorized(&model, &cfg_seq).expect("seq solve succeeded");
        let res_par = solve_factorized(&model, &cfg_par).expect("par solve succeeded");
        assert_eq!(res.best_x, res_par.best_x);
        assert!((res.best_energy - res_par.best_energy).abs() < 1e-12);
        let exact_e = model.eval_binary(&res.best_x);
        assert!((res.best_energy - exact_e).abs() < 1e-9);
        assert_eq!(res.best_x.iter().map(|&v| v as usize).sum::<usize>(), n / 2);
        assert!(res.best_data_energy < 1e-9);
        let best_res_vec = model.compute_scalar_residual(&res.best_x);
        let mut min_pair_de = f64::INFINITY;
        for i in 0..n {
            for j in (i + 1)..n {
                let d = model.pair_flip_delta(&res.best_x, &best_res_vec, i, j);
                if d < min_pair_de {
                    min_pair_de = d;
                }
            }
        }
        assert!(
            min_pair_de >= -1e-6,
            "kernel {:?} best_x is NOT a 2-flip local minimum: min_pair_de={}",
            kernel,
            min_pair_de
        );
        assert!(
            res.best_reg_energy <= 40.0,
            "kernel {:?} achieved poor balanced bisection cut {:.2} (expected <= 40.0, opt=8.0)",
            kernel,
            res.best_reg_energy
        );
    }

    let n_comm = 64usize;
    let mut rng_c = ChaCha8Rng::seed_from_u64(999);
    let mut comm_edges = Vec::new();
    let mut planted_cut = 0.0_f64;
    for u in 0..n_comm {
        for v in (u + 1)..n_comm {
            let same = (u < n_comm / 2) == (v < n_comm / 2);
            let p = if same { 0.35 } else { 0.04 };
            if rng_c.random::<f64>() < p {
                comm_edges.push((u as u32, v as u32, 1.0));
                if !same {
                    planted_cut += 1.0;
                }
            }
        }
    }
    let comm_model = build_balanced_model(n_comm, 100.0, comm_edges, Vec::new());
    for kernel in [
        FactorizedKernel::S1,
        FactorizedKernel::S3,
        FactorizedKernel::Sa,
    ] {
        let cfg = FactorizedSolveConfig {
            kernel,
            replicas: 8,
            sweeps: 128,
            warmup: 32,
            interval: 32,
            alpha_deg: None,
            temperature: None,
            temp_final: None,
            quench: true,
            no_rgcx: false,
            pair_schedule: PairSchedule::Butterfly2,
            time_limit_s: None,
            seed: 19,
            cores: 2,
            ..Default::default()
        };
        let res = solve_factorized(&comm_model, &cfg).expect("2-community solve succeeded");
        assert_eq!(
            res.best_x.iter().map(|&v| v as usize).sum::<usize>(),
            n_comm / 2
        );
        assert!(res.best_data_energy < 1e-9);
        assert!((res.best_energy - comm_model.eval_binary(&res.best_x)).abs() < 1e-9);
        assert!(
            res.best_reg_energy <= planted_cut + 1e-9,
            "kernel {:?} failed 2-community bisection: cut={:.2} planted={:.2}",
            kernel,
            res.best_reg_energy,
            planted_cut
        );
    }
}

#[test]
fn pair_flip_delta_and_apply_pair_flip_match_exact_energy() {
    let mut rng = ChaCha8Rng::seed_from_u64(31415);
    let num_meas = 20usize;
    let n = 24usize;
    let mut col_offsets = Vec::with_capacity(n + 1);
    let mut row_idx = Vec::new();
    let mut values = Vec::new();
    col_offsets.push(0u32);
    for _ in 0..n {
        let k = rng.random_range(1..=5);
        let mut chosen = Vec::with_capacity(k);
        while chosen.len() < k {
            let m = rng.random_range(0..num_meas) as u32;
            if !chosen.contains(&m) {
                chosen.push(m);
            }
        }
        chosen.sort_unstable();
        for m in chosen {
            row_idx.push(m);
            let sign = if rng.random::<bool>() { 1.0 } else { -1.0 };
            values.push(sign * rng.random_range(0.2_f64..1.8_f64));
        }
        col_offsets.push(row_idx.len() as u32);
    }
    let b: Vec<f64> = (0..num_meas).map(|_| rng.random_range(-3.0..3.0)).collect();
    let mut reg_edges = Vec::new();
    for u in 0..n {
        for v in (u + 1)..n {
            if rng.random::<f64>() < 0.25 {
                let sign = if rng.random::<bool>() { 1.0 } else { -1.0 };
                reg_edges.push((u as u32, v as u32, sign * rng.random_range(0.3..2.5)));
            }
        }
    }
    let linear: Vec<f64> = (0..n).map(|_| rng.random_range(-2.0..2.0)).collect();
    let model = FactorizedIsing::new(
        num_meas,
        n,
        col_offsets,
        row_idx,
        values,
        b,
        5.0,
        reg_edges,
        linear,
    )
    .expect("valid mixed-sign model");

    let mut x: Vec<u8> = (0..n).map(|_| u8::from(rng.random::<bool>())).collect();
    let mut res = model.compute_scalar_residual(&x);
    let mut cur_e = model.eval_binary(&x);

    for step in 0..200 {
        let i = rng.random_range(0..n);
        let mut j = rng.random_range(0..n);
        while j == i {
            j = rng.random_range(0..n);
        }
        let pred_de = model.pair_flip_delta(&x, &res, i, j);
        let mut x_check = x.clone();
        x_check[i] ^= 1;
        x_check[j] ^= 1;
        let exact_de = model.eval_binary(&x_check) - cur_e;
        assert!(
            (pred_de - exact_de).abs() < 1e-9,
            "step {}: pair_flip_delta mismatch pred={} exact={}",
            step,
            pred_de,
            exact_de
        );
        model.apply_pair_flip(&mut x, &mut res, i, j);
        cur_e += pred_de;
        let fresh_res = model.compute_scalar_residual(&x);
        for m in 0..num_meas {
            assert!((res[m] - fresh_res[m]).abs() < 1e-10);
        }
        assert!((cur_e - model.eval_binary(&x)).abs() < 1e-9);
    }
}

#[test]
fn factorized_f32_w8_fixed_potential_gradient_unit_norm_and_monotone_descent() {
    let model = build_random_factorized(50, 6, 7, 0.9, 0.55, 2027);
    assert!(model.f32_ready());
    let n = model.num_vars();
    let m = model.num_meas();
    let mut rng = ChaCha8Rng::seed_from_u64(8080);

    let diag_offset = 0.125 * model.mu() * model.mu() * model.col_norm_sq().iter().sum::<f64>();
    for _ in 0..10 {
        let x: Vec<u8> = (0..n).map(|_| u8::from(rng.random::<bool>())).collect();
        let e_bin = model.eval_binary(&x);
        let u_bin: Vec<[f64; 2]> = x
            .iter()
            .map(|&b| [if b != 0 { 1.0 } else { -1.0 }, 0.0])
            .collect();
        let q_bin: Vec<[f64; 4]> = x
            .iter()
            .map(|&b| [if b != 0 { 1.0 } else { -1.0 }, 0.0, 0.0, 0.0])
            .collect();
        assert!((model.eval_fixed_potential_s1(&u_bin) + diag_offset - e_bin).abs() < 1e-10);
        assert!((model.eval_fixed_potential_s3(&q_bin) + diag_offset - e_bin).abs() < 1e-10);
    }

    let mut u_lanes: Vec<Vec<[f64; 2]>> = (0..8)
        .map(|_| {
            (0..n)
                .map(|_| {
                    let ang = rng.random_range(0.0_f64..(2.0 * std::f64::consts::PI));
                    let (s, c) = ang.sin_cos();
                    [c, s]
                })
                .collect()
        })
        .collect();

    let ray_s1_0 = model.compute_ray_residual_s1(&u_lanes[0]);
    let eps_fd = 1e-6_f64;
    for i in 0..n.min(8) {
        let f_ana = model.local_field_fixed_s1(&u_lanes[0], &ray_s1_0, i);
        for (c, &fa) in f_ana.iter().enumerate() {
            let mut u_plus = u_lanes[0].clone();
            let mut u_minus = u_lanes[0].clone();
            u_plus[i][c] += eps_fd;
            u_minus[i][c] -= eps_fd;
            let fd = -(model.eval_fixed_potential_s1(&u_plus)
                - model.eval_fixed_potential_s1(&u_minus))
                / (2.0 * eps_fd);
            let scale = fa.abs().max(1.0);
            assert!(
                (fa - fd).abs() < 1e-5 * scale,
                "S1 fixed potential grad mismatch i={} c={}: ana={} fd={}",
                i,
                c,
                fa,
                fd
            );
        }
    }

    let mut b_s1 = FactorizedBatchS1F32::new(n, m, 8, 9001);
    {
        let refs: Vec<&[[f64; 2]]> = u_lanes.iter().map(|v| v.as_slice()).collect();
        b_s1.pack_from_slices(&model, &refs);
    }
    let ray_s1_all: Vec<Vec<[f64; 2]>> = u_lanes
        .iter()
        .map(|u| model.compute_ray_residual_s1(u))
        .collect();
    for i in 0..n {
        let f_simd = b_s1.local_field_lanes(&model, i);
        for l in 0..8 {
            let f_ex = model.local_field_fixed_s1(&u_lanes[l], &ray_s1_all[l], i);
            let scale = f_ex[0].abs().max(f_ex[1].abs()).max(1.0);
            for (c, &ex_c) in f_ex.iter().enumerate() {
                let err = (f64::from(f_simd[l][c]) - ex_c).abs();
                assert!(
                    err < 1e-4 * scale,
                    "S1 W8 local field mismatch i={} l={} c={}: simd={} ex={} err={}",
                    i,
                    l,
                    c,
                    f_simd[l][c],
                    ex_c,
                    err
                );
            }
        }
    }

    let mut prev_e_s1: Vec<f64> = u_lanes
        .iter()
        .map(|u| model.eval_fixed_potential_s1(u))
        .collect();
    for sw in 0..17 {
        b_s1.step_sweeps(&model, 1, 20.0_f64.to_radians());
        {
            let mut refs: Vec<&mut [[f64; 2]]> =
                u_lanes.iter_mut().map(|v| v.as_mut_slice()).collect();
            b_s1.unpack_into_slices(&mut refs);
        }
        for (l, lane) in u_lanes.iter().enumerate() {
            for u in lane {
                let nrm = u[0].hypot(u[1]);
                assert!(
                    (nrm - 1.0).abs() < 1e-5,
                    "S1 W8 norm violation at sweep {}: |nrm-1|={}",
                    sw,
                    (nrm - 1.0).abs()
                );
            }
            let e_cur = model.eval_fixed_potential_s1(lane);
            assert!(
                e_cur <= prev_e_s1[l] + 1e-3,
                "S1 W8 lane {} fixed potential increased at sweep {}: prev={} cur={}",
                l,
                sw,
                prev_e_s1[l],
                e_cur
            );
            prev_e_s1[l] = e_cur;
        }
    }

    let mut q_lanes: Vec<Vec<[f64; 4]>> = (0..8)
        .map(|_| {
            (0..n)
                .map(|_| {
                    let v: [f64; 4] = [
                        StandardNormal.sample(&mut rng),
                        StandardNormal.sample(&mut rng),
                        StandardNormal.sample(&mut rng),
                        StandardNormal.sample(&mut rng),
                    ];
                    let inv = 1.0 / (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]).sqrt();
                    [v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv]
                })
                .collect()
        })
        .collect();

    let ray_s3_0 = model.compute_ray_residual_s3(&q_lanes[0]);
    for i in 0..n.min(8) {
        let f_ana = model.local_field_fixed_s3(&q_lanes[0], &ray_s3_0, i);
        for (c, &fa) in f_ana.iter().enumerate() {
            let mut q_plus = q_lanes[0].clone();
            let mut q_minus = q_lanes[0].clone();
            q_plus[i][c] += eps_fd;
            q_minus[i][c] -= eps_fd;
            let fd = -(model.eval_fixed_potential_s3(&q_plus)
                - model.eval_fixed_potential_s3(&q_minus))
                / (2.0 * eps_fd);
            let scale = fa.abs().max(1.0);
            assert!(
                (fa - fd).abs() < 1e-5 * scale,
                "S3 fixed potential grad mismatch i={} c={}: ana={} fd={}",
                i,
                c,
                fa,
                fd
            );
        }
    }

    let mut b_s3 = FactorizedBatchS3F32::new(n, m, 8, 9002);
    {
        let refs: Vec<&[[f64; 4]]> = q_lanes.iter().map(|v| v.as_slice()).collect();
        b_s3.pack_from_slices(&model, &refs);
    }
    let ray_s3_all: Vec<Vec<[f64; 4]>> = q_lanes
        .iter()
        .map(|q| model.compute_ray_residual_s3(q))
        .collect();
    for i in 0..n {
        let f_simd = b_s3.local_field_lanes(&model, i);
        for l in 0..8 {
            let f_ex = model.local_field_fixed_s3(&q_lanes[l], &ray_s3_all[l], i);
            let scale = f_ex.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
            for (c, &ex_c) in f_ex.iter().enumerate() {
                let err = (f64::from(f_simd[l][c]) - ex_c).abs();
                assert!(
                    err < 1e-4 * scale,
                    "S3 W8 local field mismatch i={} l={} c={}: simd={} ex={} err={}",
                    i,
                    l,
                    c,
                    f_simd[l][c],
                    ex_c,
                    err
                );
            }
        }
    }

    let mut prev_e_s3: Vec<f64> = q_lanes
        .iter()
        .map(|q| model.eval_fixed_potential_s3(q))
        .collect();
    for sw in 0..17 {
        b_s3.step_sweeps(&model, 1, 20.0_f64.to_radians());
        {
            let mut refs: Vec<&mut [[f64; 4]]> =
                q_lanes.iter_mut().map(|v| v.as_mut_slice()).collect();
            b_s3.unpack_into_slices(&mut refs);
        }
        for (l, lane) in q_lanes.iter().enumerate() {
            for q in lane {
                let nrm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
                assert!(
                    (nrm - 1.0).abs() < 1e-5,
                    "S3 W8 norm violation at sweep {}: |nrm-1|={}",
                    sw,
                    (nrm - 1.0).abs()
                );
            }
            let e_cur = model.eval_fixed_potential_s3(lane);
            assert!(
                e_cur <= prev_e_s3[l] + 1e-3,
                "S3 W8 lane {} fixed potential increased at sweep {}: prev={} cur={}",
                l,
                sw,
                prev_e_s3[l],
                e_cur
            );
            prev_e_s3[l] = e_cur;
        }
    }
}

#[test]
fn factorized_f32_w8_and_exact_f64_determinism_across_cores() {
    let model = build_random_factorized(45, 5, 6, 0.8, 0.4, 5150);

    for kernel in [FactorizedKernel::S1, FactorizedKernel::S3] {
        for (replicas, exact_f64) in [(16usize, false), (10usize, false), (8usize, true)] {
            let cfg1 = FactorizedSolveConfig {
                kernel,
                replicas,
                sweeps: 48,
                warmup: 16,
                interval: 16,
                quench: true,
                no_rgcx: false,
                pair_schedule: PairSchedule::Butterfly2,
                seed: 123,
                cores: 1,
                exact_f64,
                ..Default::default()
            };
            let mut cfg4 = cfg1.clone();
            cfg4.cores = 4;

            let r1 = solve_factorized(&model, &cfg1).expect("cores=1 solve");
            let r4 = solve_factorized(&model, &cfg4).expect("cores=4 solve");
            assert_eq!(r1.f32_simd_used, !exact_f64);
            assert_eq!(r4.f32_simd_used, !exact_f64);
            assert_eq!(r1.best_x, r4.best_x);
            assert!((r1.best_energy - r4.best_energy).abs() < 1e-12);
            assert_eq!(r1.rgcx_stats, r4.rgcx_stats);
            assert_eq!(r1.quench_flips, r4.quench_flips);
            assert!((r1.best_energy - model.eval_binary(&r1.best_x)).abs() < 1e-10);
        }
    }
}

#[test]
fn factorized_fixed_transverse_potential_eliminates_equatorial_null_space() {
    let n = 32usize;
    let m = 4usize;
    let mut col_offsets = Vec::with_capacity(n + 1);
    let mut row_idx = Vec::with_capacity(n);
    let mut values = Vec::with_capacity(n);
    col_offsets.push(0u32);
    for i in 0..n {
        row_idx.push((i % m) as u32);
        values.push(1.0_f64);
        col_offsets.push(row_idx.len() as u32);
    }
    let mu = 1.0_f64;
    let b = vec![0.5 * mu * ((n / m) as f64); m];
    let model = FactorizedIsing::new(
        m,
        n,
        col_offsets,
        row_idx,
        values,
        b,
        mu,
        Vec::new(),
        Vec::new(),
    )
    .expect("underdetermined null-space model");

    let mut rng = ChaCha8Rng::seed_from_u64(7777);
    let mut u_lanes: Vec<Vec<[f64; 2]>> = (0..8)
        .map(|_| {
            (0..n)
                .map(|_| {
                    let c = rng.random_range(-0.15_f64..0.15_f64);
                    let s = (1.0 - c * c).sqrt() * if rng.random::<bool>() { 1.0 } else { -1.0 };
                    [c, s]
                })
                .collect()
        })
        .collect();
    let init_mean_u0: f64 = u_lanes
        .iter()
        .flat_map(|lane| lane.iter().map(|u| u[0].abs()))
        .sum::<f64>()
        / ((8 * n) as f64);
    assert!(init_mean_u0 < 0.15);

    let mut b_s1 = FactorizedBatchS1F32::new(n, m, 8, 1234);
    {
        let refs: Vec<&[[f64; 2]]> = u_lanes.iter().map(|v| v.as_slice()).collect();
        b_s1.pack_from_slices(&model, &refs);
    }
    b_s1.step_sweeps(&model, 64, 30.0_f64.to_radians());
    {
        let mut refs: Vec<&mut [[f64; 2]]> = u_lanes.iter_mut().map(|v| v.as_mut_slice()).collect();
        b_s1.unpack_into_slices(&mut refs);
    }
    let final_mean_u0: f64 = u_lanes
        .iter()
        .flat_map(|lane| lane.iter().map(|u| u[0].abs()))
        .sum::<f64>()
        / ((8 * n) as f64);
    assert!(
        final_mean_u0 > 0.9,
        "S1 fixed potential did not leave equatorial null space: init={:.4} final={:.4}",
        init_mean_u0,
        final_mean_u0
    );

    let mut q_lanes: Vec<Vec<[f64; 4]>> = (0..8)
        .map(|_| {
            (0..n)
                .map(|_| {
                    let q0 = rng.random_range(-0.15_f64..0.15_f64);
                    let r1: f64 = StandardNormal.sample(&mut rng);
                    let r2: f64 = StandardNormal.sample(&mut rng);
                    let r3: f64 = StandardNormal.sample(&mut rng);
                    let rem = ((1.0 - q0 * q0) / (r1 * r1 + r2 * r2 + r3 * r3).max(1e-12)).sqrt();
                    [q0, r1 * rem, r2 * rem, r3 * rem]
                })
                .collect()
        })
        .collect();
    let init_mean_q0: f64 = q_lanes
        .iter()
        .flat_map(|lane| lane.iter().map(|q| q[0].abs()))
        .sum::<f64>()
        / ((8 * n) as f64);
    assert!(init_mean_q0 < 0.15);

    let mut b_s3 = FactorizedBatchS3F32::new(n, m, 8, 5678);
    {
        let refs: Vec<&[[f64; 4]]> = q_lanes.iter().map(|v| v.as_slice()).collect();
        b_s3.pack_from_slices(&model, &refs);
    }
    b_s3.step_sweeps(&model, 64, 30.0_f64.to_radians());
    {
        let mut refs: Vec<&mut [[f64; 4]]> = q_lanes.iter_mut().map(|v| v.as_mut_slice()).collect();
        b_s3.unpack_into_slices(&mut refs);
    }
    let final_mean_q0: f64 = q_lanes
        .iter()
        .flat_map(|lane| lane.iter().map(|q| q[0].abs()))
        .sum::<f64>()
        / ((8 * n) as f64);
    assert!(
        final_mean_q0 > 0.9,
        "S3 fixed potential did not leave equatorial null space: init={:.4} final={:.4}",
        init_mean_q0,
        final_mean_q0
    );
}

#[test]
fn lazy_f32_shadows_not_allocated_for_sa_or_exact_f64() {
    let model = build_random_factorized(36, 4, 6, 0.75, 0.4, 9101);
    assert!(model.f32_ready());
    assert!(!model.f32_shadows_initialized());

    let cloned = model.clone();
    assert!(!cloned.f32_shadows_initialized());

    for cores in [1usize, 2] {
        let cfg_sa = FactorizedSolveConfig {
            kernel: FactorizedKernel::Sa,
            replicas: 4,
            sweeps: 16,
            warmup: 8,
            interval: 8,
            quench: true,
            seed: 11,
            cores,
            ..Default::default()
        };
        let r_sa = solve_factorized(&model, &cfg_sa).expect("SA solve");
        assert!(!r_sa.f32_simd_used);
        assert!(!model.f32_shadows_initialized());
    }

    for kernel in [FactorizedKernel::S1, FactorizedKernel::S3] {
        let cfg_f64 = FactorizedSolveConfig {
            kernel,
            replicas: 4,
            sweeps: 16,
            warmup: 8,
            interval: 8,
            quench: false,
            seed: 12,
            cores: 2,
            exact_f64: true,
            ..Default::default()
        };
        let r_f64 = solve_factorized(&model, &cfg_f64).expect("exact f64 solve");
        assert!(!r_f64.f32_simd_used);
        assert!(!model.f32_shadows_initialized());
    }

    let cfg_zero_sw = FactorizedSolveConfig {
        kernel: FactorizedKernel::S1,
        replicas: 4,
        sweeps: 0,
        warmup: 0,
        interval: 8,
        seed: 13,
        cores: 1,
        exact_f64: false,
        ..Default::default()
    };
    let r_zero = solve_factorized(&model, &cfg_zero_sw).expect("zero-sweep solve");
    assert!(r_zero.f32_simd_used);
    assert!(!model.f32_shadows_initialized());

    let cfg_f32 = FactorizedSolveConfig {
        kernel: FactorizedKernel::S1,
        replicas: 4,
        sweeps: 16,
        warmup: 8,
        interval: 8,
        seed: 14,
        cores: 2,
        exact_f64: false,
        ..Default::default()
    };
    let r_f32 = solve_factorized(&model, &cfg_f32).expect("f32 W8 solve");
    assert!(r_f32.f32_simd_used);
    assert!(model.f32_shadows_initialized());
    assert!(!cloned.f32_shadows_initialized());

    let non_f32_model = FactorizedIsing::new(
        2,
        2,
        vec![0, 1, 2],
        vec![0, 1],
        vec![1e13, 1.0],
        vec![0.0, 0.0],
        1.0,
        Vec::new(),
        Vec::new(),
    )
    .expect("valid large-value model");
    assert!(!non_f32_model.f32_ready());
    assert!(!non_f32_model.f32_shadows_initialized());
    let r_fallback = solve_factorized(&non_f32_model, &cfg_f32).expect("fallback f64 solve");
    assert!(!r_fallback.f32_simd_used);
    assert!(!non_f32_model.f32_shadows_initialized());
}

#[test]
fn f32_w8_rgcx_quench_and_partial_batch_matrix_exact_and_deterministic() {
    let model = build_random_factorized(42, 5, 6, 0.85, 0.45, 9202);
    assert!(model.f32_ready());

    for kernel in [FactorizedKernel::S1, FactorizedKernel::S3] {
        for no_rgcx in [false, true] {
            for quench in [false, true] {
                for replicas in [1usize, 3, 7, 9, 13] {
                    let cfg1 = FactorizedSolveConfig {
                        kernel,
                        replicas,
                        sweeps: 24,
                        warmup: 8,
                        interval: 8,
                        quench,
                        no_rgcx,
                        pair_schedule: PairSchedule::Butterfly2,
                        seed: 313,
                        cores: 1,
                        exact_f64: false,
                        ..Default::default()
                    };
                    let mut cfg4 = cfg1.clone();
                    cfg4.cores = 4;

                    let r1 = solve_factorized(&model, &cfg1).expect("cores=1 solve");
                    let r4 = solve_factorized(&model, &cfg4).expect("cores=4 solve");

                    assert!(r1.f32_simd_used);
                    assert!(r4.f32_simd_used);
                    assert_eq!(r1.rgcx_enabled, !no_rgcx && replicas >= 2);
                    assert_eq!(r1.best_x, r4.best_x);
                    assert!((r1.best_energy - r4.best_energy).abs() < 1e-12);
                    assert_eq!(r1.rgcx_stats, r4.rgcx_stats);
                    assert_eq!(r1.quench_flips, r4.quench_flips);

                    let exact = model.eval_binary_breakdown(&r1.best_x);
                    assert!((r1.best_energy - exact.total).abs() < 1e-10);
                    assert!((r1.best_data_energy - exact.data).abs() < 1e-10);
                    assert!((r1.best_reg_energy - exact.reg).abs() < 1e-10);
                    assert!((r1.best_linear_energy - exact.linear).abs() < 1e-10);
                }
            }
        }

        let cfg_timed_no_rgcx = FactorizedSolveConfig {
            kernel,
            replicas: 10,
            sweeps: 24,
            warmup: 8,
            interval: 8,
            quench: true,
            no_rgcx: true,
            time_limit_s: Some(60.0),
            seed: 414,
            cores: 2,
            exact_f64: false,
            ..Default::default()
        };
        let r_timed = solve_factorized(&model, &cfg_timed_no_rgcx).expect("timed no_rgcx solve");
        assert!(r_timed.f32_simd_used);
        assert!(!r_timed.rgcx_enabled);
        assert_eq!(r_timed.sweeps_executed, 24);
        assert!((r_timed.best_energy - model.eval_binary(&r_timed.best_x)).abs() < 1e-10);

        let cfg_all_1 = FactorizedSolveConfig {
            kernel,
            replicas: 10,
            sweeps: 24,
            warmup: 8,
            interval: 8,
            quench: true,
            no_rgcx: false,
            pair_schedule: PairSchedule::All,
            seed: 515,
            cores: 1,
            exact_f64: false,
            ..Default::default()
        };
        let mut cfg_all_4 = cfg_all_1.clone();
        cfg_all_4.cores = 4;
        let r_all_1 = solve_factorized(&model, &cfg_all_1).expect("PairSchedule::All cores=1");
        let r_all_4 = solve_factorized(&model, &cfg_all_4).expect("PairSchedule::All cores=4");
        assert_eq!(r_all_1.best_x, r_all_4.best_x);
        assert_eq!(r_all_1.rgcx_stats, r_all_4.rgcx_stats);
        assert!((r_all_1.best_energy - model.eval_binary(&r_all_1.best_x)).abs() < 1e-10);
    }
}

#[test]
fn partial_batch_active_lanes_s1_and_s3_exact_field_and_lazy_chunk_parity() {
    let model = build_random_factorized(40, 5, 6, 0.85, 0.5, 9303);
    let n = model.num_vars();
    let m = model.num_meas();
    let alpha = 22.0_f64.to_radians();

    for active in [1usize, 3, 5] {
        let mut rng = ChaCha8Rng::seed_from_u64(9303 + active as u64);
        let u_init: Vec<Vec<[f64; 2]>> = (0..active)
            .map(|_| {
                (0..n)
                    .map(|_| {
                        let ang = rng.random_range(0.0_f64..(2.0 * std::f64::consts::PI));
                        let (s, c) = ang.sin_cos();
                        [c, s]
                    })
                    .collect()
            })
            .collect();
        let u_refs: Vec<&[[f64; 2]]> = u_init.iter().map(|v| v.as_slice()).collect();

        let mut b_single = FactorizedBatchS1F32::new(n, m, active, 7001 + active as u64);
        let mut b_chunked = FactorizedBatchS1F32::new(n, m, active, 7001 + active as u64);
        b_single.pack_from_slices(&model, &u_refs);
        b_chunked.pack_from_slices(&model, &u_refs);

        let ray_all: Vec<Vec<[f64; 2]>> = u_init
            .iter()
            .map(|u| model.compute_ray_residual_s1(u))
            .collect();
        for i in 0..n {
            let f_simd = b_single.local_field_lanes(&model, i);
            for l in 0..active {
                let f_ex = model.local_field_fixed_s1(&u_init[l], &ray_all[l], i);
                let scale = f_ex[0].abs().max(f_ex[1].abs()).max(1.0);
                for (c, &ex_c) in f_ex.iter().enumerate() {
                    assert!((f64::from(f_simd[l][c]) - ex_c).abs() < 1e-4 * scale);
                }
            }
        }

        let e0: Vec<f64> = u_init
            .iter()
            .map(|u| model.eval_fixed_potential_s1(u))
            .collect();
        b_single.step_sweeps(&model, 16, alpha);
        b_chunked.step_sweeps(&model, 8, alpha);
        b_chunked.step_sweeps(&model, 8, alpha);

        let mut out_single = vec![vec![[0.0_f64; 2]; n]; active];
        let mut out_chunked = vec![vec![[0.0_f64; 2]; n]; active];
        {
            let mut refs_s: Vec<&mut [[f64; 2]]> =
                out_single.iter_mut().map(|v| v.as_mut_slice()).collect();
            let mut refs_c: Vec<&mut [[f64; 2]]> =
                out_chunked.iter_mut().map(|v| v.as_mut_slice()).collect();
            b_single.unpack_into_slices(&mut refs_s);
            b_chunked.unpack_into_slices(&mut refs_c);
        }
        assert_eq!(out_single, out_chunked);
        for l in 0..active {
            for u in &out_single[l] {
                assert!((u[0].hypot(u[1]) - 1.0).abs() < 1e-5);
            }
            assert!(model.eval_fixed_potential_s1(&out_single[l]) <= e0[l] + 1e-3);
        }

        let q_init: Vec<Vec<[f64; 4]>> = (0..active)
            .map(|_| {
                (0..n)
                    .map(|_| {
                        let v: [f64; 4] = [
                            StandardNormal.sample(&mut rng),
                            StandardNormal.sample(&mut rng),
                            StandardNormal.sample(&mut rng),
                            StandardNormal.sample(&mut rng),
                        ];
                        let inv = 1.0 / (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]).sqrt();
                        [v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv]
                    })
                    .collect()
            })
            .collect();
        let q_refs: Vec<&[[f64; 4]]> = q_init.iter().map(|v| v.as_slice()).collect();

        let mut b3_single = FactorizedBatchS3F32::new(n, m, active, 8001 + active as u64);
        let mut b3_chunked = FactorizedBatchS3F32::new(n, m, active, 8001 + active as u64);
        b3_single.pack_from_slices(&model, &q_refs);
        b3_chunked.pack_from_slices(&model, &q_refs);

        let ray3_all: Vec<Vec<[f64; 4]>> = q_init
            .iter()
            .map(|q| model.compute_ray_residual_s3(q))
            .collect();
        for i in 0..n {
            let f_simd = b3_single.local_field_lanes(&model, i);
            for l in 0..active {
                let f_ex = model.local_field_fixed_s3(&q_init[l], &ray3_all[l], i);
                let scale = f_ex.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
                for (c, &ex_c) in f_ex.iter().enumerate() {
                    assert!((f64::from(f_simd[l][c]) - ex_c).abs() < 1e-4 * scale);
                }
            }
        }

        let e3_0: Vec<f64> = q_init
            .iter()
            .map(|q| model.eval_fixed_potential_s3(q))
            .collect();
        b3_single.step_sweeps(&model, 16, alpha);
        b3_chunked.step_sweeps(&model, 8, alpha);
        b3_chunked.step_sweeps(&model, 8, alpha);

        let mut out3_single = vec![vec![[0.0_f64; 4]; n]; active];
        let mut out3_chunked = vec![vec![[0.0_f64; 4]; n]; active];
        {
            let mut refs_s: Vec<&mut [[f64; 4]]> =
                out3_single.iter_mut().map(|v| v.as_mut_slice()).collect();
            let mut refs_c: Vec<&mut [[f64; 4]]> =
                out3_chunked.iter_mut().map(|v| v.as_mut_slice()).collect();
            b3_single.unpack_into_slices(&mut refs_s);
            b3_chunked.unpack_into_slices(&mut refs_c);
        }
        assert_eq!(out3_single, out3_chunked);
        for l in 0..active {
            for q in &out3_single[l] {
                let nrm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
                assert!((nrm - 1.0).abs() < 1e-5);
            }
            assert!(model.eval_fixed_potential_s3(&out3_single[l]) <= e3_0[l] + 1e-3);
        }
    }
}

#[test]
fn inplace_csc_and_reg_coalescing_edge_cases() {
    let empty_model = FactorizedIsing::new(
        0,
        0,
        vec![0],
        Vec::new(),
        Vec::new(),
        Vec::new(),
        1.0,
        Vec::new(),
        Vec::new(),
    )
    .expect("empty model");
    assert_eq!(empty_model.num_vars(), 0);
    assert_eq!(empty_model.num_meas(), 0);
    assert_eq!(empty_model.nnz(), 0);

    let model = FactorizedIsing::new(
        5,
        6,
        vec![0, 0, 2, 5, 5, 8, 10],
        vec![1, 3, 2, 2, 0, 4, 1, 4, 0, 3],
        vec![0.5, 1.2, 0.7, -0.7, 0.0, 0.4, 0.9, 0.6, 0.3, 0.8],
        vec![0.5, -0.2, 1.1, 0.4, 0.9],
        0.9,
        vec![
            (4, 1, 0.3),
            (1, 4, -0.3),
            (5, 2, 0.4),
            (2, 5, 0.25),
            (0, 5, 0.15),
            (5, 3, 0.2),
            (1, 3, 0.1),
        ],
        vec![0.1, -0.2, 0.3, -0.4, 0.5, -0.1],
    )
    .expect("edge-case coalesced model");

    assert_eq!(model.col_offsets(), &[0, 0, 2, 2, 2, 4, 6]);
    assert_eq!(model.row_idx(), &[1, 3, 1, 4, 0, 3]);
    assert_eq!(model.reg_edges().len(), 4);

    let explicit = model.to_explicit_ising_qubo();
    for mask in 0u8..64u8 {
        let x: Vec<u8> = (0..6).map(|k| (mask >> k) & 1).collect();
        let e_mf = model.eval_binary(&x);
        let e_ex = explicit.eval_binary(&x);
        assert!((e_mf - e_ex).abs() < 1e-10);
    }
}

#[test]
fn swap_quench_large_n_bounded_candidates_and_mixed_signs_exact() {
    let n = 600usize;
    let col_offsets: Vec<u32> = (0..=(n as u32)).collect();
    let row_idx = vec![0u32; n];
    let mut values = vec![1.0_f64; n];
    for v in values.iter_mut().skip(n / 2) {
        *v = -1.0;
    }
    let mu = 100.0_f64;
    let b = vec![0.0_f64];
    let mut reg_edges = Vec::new();
    for i in 0..10 {
        reg_edges.push(((2 * i) as u32, (n / 2 + 2 * i) as u32, 0.5));
        reg_edges.push(((2 * i + 1) as u32, (2 * i) as u32, 0.25));
    }
    let mut linear = vec![0.1_f64; n];
    for k in 0..12 {
        linear[k] = -3.0;
        linear[n / 2 + k] = -3.0;
    }
    let model = FactorizedIsing::new(1, n, col_offsets, row_idx, values, b, mu, reg_edges, linear)
        .expect("valid 600-var mixed-sign model");

    let mut x = vec![0u8; n];
    let mut res = model.compute_scalar_residual(&x);
    let e_before = model.eval_binary(&x);
    for i in 0..n {
        assert!(model.single_flip_delta(&x, &res, i) > 4900.0);
    }
    let (e_after, flips) = model.quench_binary(&mut x, &mut res, 16);
    assert!(flips >= 24);
    assert!(e_after < e_before - 50.0);
    assert!((e_after - model.eval_binary(&x)).abs() < 1e-9);
    let fresh_res = model.compute_scalar_residual(&x);
    assert!((res[0] - fresh_res[0]).abs() < 1e-10);
    assert!(res[0].abs() < 1e-10);
}

#[test]
fn public_step_sweeps_keeps_ray_res_fresh_and_zeros_inactive_local_field_lanes() {
    let model = build_random_factorized(36, 5, 6, 0.85, 0.45, 9404);
    let n = model.num_vars();
    let m = model.num_meas();
    let active = 3usize;
    let alpha = 20.0_f64.to_radians();
    let mut rng = ChaCha8Rng::seed_from_u64(9405);

    let mut u_lanes: Vec<Vec<[f64; 2]>> = (0..active)
        .map(|_| {
            (0..n)
                .map(|_| {
                    let ang = rng.random_range(0.0_f64..(2.0 * std::f64::consts::PI));
                    let (s, c) = ang.sin_cos();
                    [c, s]
                })
                .collect()
        })
        .collect();
    let mut b_s1 = FactorizedBatchS1F32::new(n, m, active, 9406);
    assert!(b_s1.ray_res_stale());
    {
        let refs: Vec<&[[f64; 2]]> = u_lanes.iter().map(|v| v.as_slice()).collect();
        b_s1.pack_from_slices(&model, &refs);
    }
    assert!(!b_s1.ray_res_stale());
    b_s1.step_sweeps(&model, 8, alpha);
    assert!(!b_s1.ray_res_stale());
    {
        let mut refs: Vec<&mut [[f64; 2]]> =
            u_lanes.iter_mut().map(|v| v.as_mut_slice()).collect();
        b_s1.unpack_into_slices(&mut refs);
    }
    let ray_s1: Vec<Vec<[f64; 2]>> = u_lanes
        .iter()
        .map(|u| model.compute_ray_residual_s1(u))
        .collect();
    for i in 0..n {
        let f_simd = b_s1.local_field_lanes(&model, i);
        for l in 0..active {
            let f_ex = model.local_field_fixed_s1(&u_lanes[l], &ray_s1[l], i);
            let scale = f_ex[0].abs().max(f_ex[1].abs()).max(1.0);
            for (c, &ex_c) in f_ex.iter().enumerate() {
                assert!((f64::from(f_simd[l][c]) - ex_c).abs() < 1e-4 * scale);
            }
        }
        for inactive in f_simd.iter().skip(active) {
            assert_eq!(*inactive, [0.0_f32; 2]);
        }
    }

    let mut q_lanes: Vec<Vec<[f64; 4]>> = (0..active)
        .map(|_| {
            (0..n)
                .map(|_| {
                    let v: [f64; 4] = [
                        StandardNormal.sample(&mut rng),
                        StandardNormal.sample(&mut rng),
                        StandardNormal.sample(&mut rng),
                        StandardNormal.sample(&mut rng),
                    ];
                    let inv = 1.0 / (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]).sqrt();
                    [v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv]
                })
                .collect()
        })
        .collect();
    let mut b_s3 = FactorizedBatchS3F32::new(n, m, active, 9407);
    assert!(b_s3.ray_res_stale());
    {
        let refs: Vec<&[[f64; 4]]> = q_lanes.iter().map(|v| v.as_slice()).collect();
        b_s3.pack_from_slices(&model, &refs);
    }
    assert!(!b_s3.ray_res_stale());
    b_s3.step_sweeps(&model, 8, alpha);
    assert!(!b_s3.ray_res_stale());
    {
        let mut refs: Vec<&mut [[f64; 4]]> =
            q_lanes.iter_mut().map(|v| v.as_mut_slice()).collect();
        b_s3.unpack_into_slices(&mut refs);
    }
    let ray_s3: Vec<Vec<[f64; 4]>> = q_lanes
        .iter()
        .map(|q| model.compute_ray_residual_s3(q))
        .collect();
    for i in 0..n {
        let f_simd = b_s3.local_field_lanes(&model, i);
        for l in 0..active {
            let f_ex = model.local_field_fixed_s3(&q_lanes[l], &ray_s3[l], i);
            let scale = f_ex.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
            for (c, &ex_c) in f_ex.iter().enumerate() {
                assert!((f64::from(f_simd[l][c]) - ex_c).abs() < 1e-4 * scale);
            }
        }
        for inactive in f_simd.iter().skip(active) {
            assert_eq!(*inactive, [0.0_f32; 4]);
        }
    }
}

#[test]
#[should_panic(expected = "ray_res is stale")]
fn local_field_lanes_panics_when_ray_res_is_stale_s1() {
    let model = build_random_factorized(12, 3, 3, 0.8, 0.3, 9408);
    let b_s1 = FactorizedBatchS1F32::new(model.num_vars(), model.num_meas(), 3, 1);
    assert!(b_s1.ray_res_stale());
    let _ = b_s1.local_field_lanes(&model, 0);
}

#[test]
#[should_panic(expected = "ray_res is stale")]
fn local_field_lanes_panics_when_ray_res_is_stale_s3() {
    let model = build_random_factorized(12, 3, 3, 0.8, 0.3, 9409);
    let b_s3 = FactorizedBatchS3F32::new(model.num_vars(), model.num_meas(), 3, 2);
    assert!(b_s3.ray_res_stale());
    let _ = b_s3.local_field_lanes(&model, 0);
}

#[test]
fn zero_sweeps_with_quench_omits_f32_shadows_and_preserves_determinism() {
    let model = build_random_factorized(36, 5, 6, 0.85, 0.45, 9505);
    assert!(model.f32_ready());
    assert!(!model.f32_shadows_initialized());

    for kernel in [
        FactorizedKernel::S1,
        FactorizedKernel::S3,
        FactorizedKernel::Sa,
    ] {
        for no_rgcx in [false, true] {
            for replicas in [1usize, 4, 10] {
                let cfg_no_q = FactorizedSolveConfig {
                    kernel,
                    replicas,
                    sweeps: 0,
                    warmup: 0,
                    interval: 8,
                    quench: false,
                    no_rgcx,
                    seed: 606,
                    cores: 1,
                    exact_f64: false,
                    ..Default::default()
                };
                let r_no_q = solve_factorized(&model, &cfg_no_q).expect("sweeps=0 no quench");
                assert_eq!(r_no_q.sweeps_executed, 0);
                assert_eq!(r_no_q.rgcx_passes, 0);
                assert!(!model.f32_shadows_initialized());

                let mut cfg_q1 = cfg_no_q.clone();
                cfg_q1.quench = true;
                let mut cfg_q4 = cfg_q1.clone();
                cfg_q4.cores = 4;

                let r_q1 = solve_factorized(&model, &cfg_q1).expect("sweeps=0 quench cores=1");
                let r_q4 = solve_factorized(&model, &cfg_q4).expect("sweeps=0 quench cores=4");
                assert_eq!(r_q1.sweeps_executed, 0);
                assert_eq!(r_q1.rgcx_passes, 0);
                assert!(!model.f32_shadows_initialized());
                assert_eq!(r_q1.best_x, r_q4.best_x);
                assert_eq!(r_q1.quench_flips, r_q4.quench_flips);
                assert!((r_q1.best_energy - r_q4.best_energy).abs() < 1e-12);
                assert!(r_q1.best_energy <= r_no_q.best_energy + 1e-12);
                assert!((r_q1.best_energy - model.eval_binary(&r_q1.best_x)).abs() < 1e-10);
            }
        }
    }
}

#[test]
fn exact_f64_matrix_across_rgcx_quench_schedule_and_time_limit() {
    let model = build_random_factorized(36, 5, 6, 0.85, 0.45, 9606);
    assert!(!model.f32_shadows_initialized());

    for kernel in [FactorizedKernel::S1, FactorizedKernel::S3] {
        for no_rgcx in [false, true] {
            for quench in [false, true] {
                for pair_schedule in [PairSchedule::Butterfly2, PairSchedule::All] {
                    for time_limit_s in [None, Some(60.0)] {
                        let cfg1 = FactorizedSolveConfig {
                            kernel,
                            replicas: 6,
                            sweeps: 24,
                            warmup: 8,
                            interval: 8,
                            quench,
                            no_rgcx,
                            pair_schedule,
                            time_limit_s,
                            seed: 707,
                            cores: 1,
                            exact_f64: true,
                            ..Default::default()
                        };
                        let mut cfg4 = cfg1.clone();
                        cfg4.cores = 4;

                        let r1 = solve_factorized(&model, &cfg1).expect("exact_f64 cores=1");
                        let r4 = solve_factorized(&model, &cfg4).expect("exact_f64 cores=4");

                        assert!(!r1.f32_simd_used);
                        assert!(!r4.f32_simd_used);
                        assert!(!model.f32_shadows_initialized());
                        assert_eq!(r1.sweeps_executed, 24);
                        assert_eq!(r1.best_x, r4.best_x);
                        assert!((r1.best_energy - r4.best_energy).abs() < 1e-12);
                        assert_eq!(r1.rgcx_stats, r4.rgcx_stats);
                        assert_eq!(r1.quench_flips, r4.quench_flips);
                        assert!((r1.best_energy - model.eval_binary(&r1.best_x)).abs() < 1e-10);
                    }
                }
            }
        }
    }
}

#[test]
fn multi_pass_rgcx_large_threshold_release_and_final_drop_exact() {
    let n = 16_384usize;
    let m = 128usize;
    let col_offsets: Vec<u32> = (0..=(n as u32)).collect();
    let row_idx: Vec<u32> = (0..n).map(|i| (i % m) as u32).collect();
    let values = vec![0.5_f64; n];
    let b = vec![32.0_f64; m];
    let mut reg_edges = Vec::with_capacity(n / 2);
    for i in (0..n).step_by(2) {
        reg_edges.push((i as u32, (i + 1) as u32, 0.25));
    }
    let model = FactorizedIsing::new(
        m,
        n,
        col_offsets,
        row_idx,
        values,
        b,
        0.5,
        reg_edges,
        Vec::new(),
    )
    .expect("valid 16384-var sparse model");

    for kernel in [FactorizedKernel::S1, FactorizedKernel::S3] {
        let cfg1 = FactorizedSolveConfig {
            kernel,
            replicas: 4,
            sweeps: 16,
            warmup: 8,
            interval: 8,
            quench: false,
            no_rgcx: false,
            pair_schedule: PairSchedule::Butterfly2,
            seed: 808,
            cores: 1,
            exact_f64: false,
            ..Default::default()
        };
        let mut cfg2 = cfg1.clone();
        cfg2.cores = 2;

        let r1 = solve_factorized(&model, &cfg1).expect("large-threshold cores=1");
        let r2 = solve_factorized(&model, &cfg2).expect("large-threshold cores=2");
        assert!(r1.f32_simd_used);
        assert_eq!(r1.rgcx_passes, 2);
        assert_eq!(r1.best_x, r2.best_x);
        assert_eq!(r1.rgcx_stats, r2.rgcx_stats);
        assert!((r1.best_energy - model.eval_binary(&r1.best_x)).abs() < 1e-8);
    }
}

use phaseloom::factorized::{
    butterfly2_recombine_binary_pair, solve_factorized, ButterflyWorkspace, FactorizedIsing,
    FactorizedKernel, FactorizedSolveConfig,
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

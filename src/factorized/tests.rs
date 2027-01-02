use super::*;
use super::batches::*;
use super::exchange::*;
use super::replica::*;
use super::model::median_positive;
use super::quench::SwapQuenchScratch;
use super::resources::*;
use super::simd::*;
use super::solve::update_global_best;
use crate::exchange::fill_all_pairs_round;
use crate::kernels::s3::random_unit_4d;
use crate::exchange::PairSchedule;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

    fn build_small_test_model(n: usize, m: usize, seed: u64) -> FactorizedIsing {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut col_offsets = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::new();
        let mut values = Vec::new();
        col_offsets.push(0u32);
        for _ in 0..n {
            let k = rng.random_range(1..=4.min(m));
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
                values.push(rng.random_range(0.2_f64..1.4_f64));
            }
            col_offsets.push(row_idx.len() as u32);
        }
        let b: Vec<f64> = (0..m).map(|_| rng.random_range(0.5..4.0)).collect();
        let mut reg_edges = Vec::new();
        for i in 0..n.saturating_sub(1) {
            reg_edges.push((i as u32, (i + 1) as u32, 0.35));
        }
        let linear: Vec<f64> = (0..n).map(|_| rng.random_range(-0.5..0.5)).collect();
        FactorizedIsing::new(m, n, col_offsets, row_idx, values, b, 0.8, reg_edges, linear)
            .expect("valid test model")
    }

    #[test]
    fn batch_lazy_refresh_and_scratch_pool_bounds() {
        let model = build_small_test_model(24, 16, 1001);
        let n = model.num_vars();
        let m = model.num_meas();

        let mut b_s1 = FactorizedBatchS1F32::new(&model, 3, 42);
        assert!(b_s1.ray_res_stale());
        let u_init: Vec<Vec<[f32; 2]>> = (0..3).map(|_| vec![[0.6_f32, 0.8_f32]; n]).collect();
        let u_refs: Vec<&[[f32; 2]]> = u_init.iter().map(|v| v.as_slice()).collect();
        let mut scratch_s1 = ResidualBlockScratch::<2>::new(m, n);
        b_s1.pack_from_f32_slices_with_scratch(&model, &u_refs, &mut scratch_s1);
        assert!(!b_s1.ray_res_stale());

        let pool_zero = BoundedScratchPool::new(1);
        b_s1.step_sweeps_with_pool(&model, 4, 25.0_f64.to_radians(), &pool_zero, 8);
        assert!(b_s1.ray_res_stale());
        assert_eq!(pool_zero.free_len(), 0);

        let pool_one = BoundedScratchPool::new(1);
        b_s1.step_sweeps_with_pool(&model, 4, 25.0_f64.to_radians(), &pool_one, 8);
        assert!(b_s1.ray_res_stale());
        assert_eq!(pool_one.free_len(), 1);

        let mut b_s3 = FactorizedBatchS3F32::new(&model, 5, 43);
        assert!(b_s3.ray_res_stale());
        let q_init: Vec<Vec<[f32; 4]>> = (0..5)
            .map(|_| vec![[0.5_f32, 0.5_f32, 0.5_f32, 0.5_f32]; n])
            .collect();
        let q_refs: Vec<&[[f32; 4]]> = q_init.iter().map(|v| v.as_slice()).collect();
        let mut scratch_s3 = ResidualBlockScratch::<4>::new(m, n);
        b_s3.pack_from_f32_slices_with_scratch(&model, &q_refs, &mut scratch_s3);
        assert!(!b_s3.ray_res_stale());

        let pool_s3_zero = BoundedScratchPool::new(1);
        b_s3.step_sweeps_with_pool(&model, 4, 25.0_f64.to_radians(), &pool_s3_zero, 8);
        assert!(b_s3.ray_res_stale());
        assert_eq!(pool_s3_zero.free_len(), 0);

        let pool_s3_reuse = BoundedScratchPool::new(1);
        b_s3.step_sweeps_with_pool(&model, 16, 25.0_f64.to_radians(), &pool_s3_reuse, 8);
        assert!(b_s3.ray_res_stale());
        assert_eq!(pool_s3_reuse.free_len(), 1);
    }

    #[test]
    fn bounded_scratch_pool_enforces_max_slots_under_rayon_contention() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let pool = BoundedScratchPool::<usize>::new(2);
        let active = AtomicUsize::new(0);
        let peak_active = AtomicUsize::new(0);
        let total_allocs = AtomicUsize::new(0);
        let completed = AtomicUsize::new(0);

        let tp = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .expect("build test thread pool");
        tp.install(|| {
            (0..64usize).into_par_iter().for_each(|task_id| {
                let mut guard = pool.checkout(|| total_allocs.fetch_add(1, Ordering::SeqCst));
                let cur = active.fetch_add(1, Ordering::SeqCst) + 1;
                let mut prev = peak_active.load(Ordering::SeqCst);
                while cur > prev {
                    match peak_active.compare_exchange_weak(
                        prev,
                        cur,
                        Ordering::SeqCst,
                        Ordering::SeqCst,
                    ) {
                        Ok(_) => break,
                        Err(actual) => prev = actual,
                    }
                }
                assert!(cur <= 2);
                *guard = task_id;
                for _ in 0..8 {
                    std::thread::yield_now();
                }
                active.fetch_sub(1, Ordering::SeqCst);
                completed.fetch_add(1, Ordering::SeqCst);
            });
        });

        assert_eq!(completed.load(Ordering::SeqCst), 64);
        assert!(peak_active.load(Ordering::SeqCst) <= 2);
        assert!(total_allocs.load(Ordering::SeqCst) <= 2);
        assert!(pool.free_len() <= 2);

        pool.clear();
        assert_eq!(pool.free_len(), 0);
        {
            let guard = pool.checkout(|| 77usize);
            assert_eq!(*guard, 77);
        }
        assert_eq!(pool.free_len(), 1);
    }

    #[test]
    fn replica_memory_variants_omit_order_and_cont_when_appropriate() {
        let model = build_small_test_model(32, 20, 2002);

        let rep_s1_f32 =
            FactorizedReplica::new(&model, FactorizedKernel::S1, 1, ReplicaContInit::F32, false);
        assert_eq!(rep_s1_f32.order.capacity(), 0);
        assert!(matches!(rep_s1_f32.cont, ContState::S1F32 { .. }));

        let rep_s3_f32 =
            FactorizedReplica::new(&model, FactorizedKernel::S3, 2, ReplicaContInit::F32, false);
        assert_eq!(rep_s3_f32.order.capacity(), 0);
        assert!(matches!(rep_s3_f32.cont, ContState::S3F32 { .. }));

        let rep_s1_f64 =
            FactorizedReplica::new(&model, FactorizedKernel::S1, 3, ReplicaContInit::F64, true);
        assert_eq!(rep_s1_f64.order.len(), 32);
        assert!(matches!(rep_s1_f64.cont, ContState::S1 { .. }));

        let rep_zero_s1 =
            FactorizedReplica::new(&model, FactorizedKernel::S1, 4, ReplicaContInit::None, false);
        assert_eq!(rep_zero_s1.order.capacity(), 0);
        assert!(matches!(rep_zero_s1.cont, ContState::None));

        let rep_zero_s3 =
            FactorizedReplica::new(&model, FactorizedKernel::S3, 5, ReplicaContInit::None, false);
        assert_eq!(rep_zero_s3.order.capacity(), 0);
        assert!(matches!(rep_zero_s3.cont, ContState::None));

        let seeds = [10u64, 20, 30];
        let (_b1, reps_s1) = init_s1_batch_no_rgcx_w::<F32x8, 8>(&model, 3, 99, &seeds);
        assert_eq!(reps_s1.len(), 3);
        for rep in &reps_s1 {
            assert_eq!(rep.order.capacity(), 0);
            assert!(matches!(rep.cont, ContState::None));
        }

        let (_b3, reps_s3) = init_s3_batch_no_rgcx_w::<F32x8, 8>(&model, 3, 100, &seeds);
        assert_eq!(reps_s3.len(), 3);
        for rep in &reps_s3 {
            assert_eq!(rep.order.capacity(), 0);
            assert!(matches!(rep.cont, ContState::None));
        }
    }

    #[test]
    fn butterfly_workspace_u16_stamps_handle_wraparound() {
        let model = build_small_test_model(32, 24, 3003);
        let mut ws = ButterflyWorkspace::new(&model);
        assert_eq!(std::mem::size_of_val(&ws.cur_visit_stamp), 2);
        assert_eq!(std::mem::size_of_val(&ws.cur_ray_stamp), 2);

        ws.visit_stamp.fill(u16::MAX);
        ws.cur_visit_stamp = u16::MAX;
        ws.ray_stamp.fill(u16::MAX);
        ws.cur_ray_stamp = u16::MAX;

        let mut rng = ChaCha8Rng::seed_from_u64(3004);
        let n = model.num_vars();
        let x: Vec<u8> = (0..n).map(|_| u8::from(rng.random::<bool>())).collect();
        let cand = BinaryCandidate::new(&model, x.clone()).unwrap();
        let e0 = model.eval_binary(&x);
        let cluster = vec![0u32, 1, 2, 7, 15, 22];
        let pred = model.eval_cluster_delta(&cand, &cluster, &mut ws);
        let mut x2 = x.clone();
        for &v in &cluster {
            x2[v as usize] ^= 1;
        }
        let exact = model.eval_binary(&x2) - e0;
        assert!((pred - exact).abs() < 1e-10);
        assert_eq!(ws.cur_visit_stamp, 1);
        assert_eq!(ws.cur_ray_stamp, 1);

        ws.visit_stamp.fill(u16::MAX);
        ws.cur_visit_stamp = u16::MAX;
        ws.ray_stamp.fill(u16::MAX);
        ws.cur_ray_stamp = u16::MAX;
        let xa = x.clone();
        let mut xb = x;
        for (idx, bit) in xb.iter_mut().enumerate() {
            if idx % 3 == 0 {
                *bit ^= 1;
            }
        }
        let mut cand_a = BinaryCandidate::new(&model, xa).unwrap();
        let mut cand_b = BinaryCandidate::new(&model, xb).unwrap();
        let _ = butterfly2_recombine_binary_pair(&model, &mut ws, &mut cand_a, &mut cand_b);
        assert!((cand_a.energy() - model.eval_binary(cand_a.x())).abs() < 1e-10);
        assert!((cand_b.energy() - model.eval_binary(cand_b.x())).abs() < 1e-10);
    }

    #[test]
    fn swap_quench_scratch_stays_bounded_and_reusable() {
        let n = 600usize;
        let col_offsets: Vec<u32> = (0..=(n as u32)).collect();
        let row_idx = vec![0u32; n];
        let values = vec![1.0_f64; n];
        let mu = 100.0_f64;
        let b = vec![mu * ((n / 2) as f64)];
        let mut reg_edges = Vec::new();
        for i in 0..(n / 2 - 1) {
            reg_edges.push((i as u32, (i + 1) as u32, 2.0));
            reg_edges.push(((n / 2 + i) as u32, (n / 2 + i + 1) as u32, 2.0));
        }
        let model =
            FactorizedIsing::new(1, n, col_offsets, row_idx, values, b, mu, reg_edges, Vec::new())
                .expect("valid 600-var balanced model");

        let mut x = vec![0u8; n];
        for slot in x.iter_mut().take(n / 2) {
            *slot = 1;
        }
        for k in 0..8 {
            x[k * 10 + 1] = 0;
            x[n / 2 + k * 10 + 1] = 1;
        }
        let mut res = model.compute_scalar_residual(&x);
        let e_before = model.eval_binary(&x);

        let mut scratch = SwapQuenchScratch::new();
        let (e_after, flips) = model.quench_binary_with_scratch(&mut x, &mut res, 16, &mut scratch);
        assert!(flips >= 16);
        assert!(e_after < e_before);
        assert!((e_after - model.eval_binary(&x)).abs() < 1e-9);
        assert!(scratch.ones.len() <= 256);
        assert!(scratch.zeros.len() <= 256);
        assert!(scratch.ones.capacity() <= 256);
        assert!(scratch.zeros.capacity() <= 256);
        assert!(scratch.g_ones.capacity() <= 256);
        assert!(scratch.g_zeros.capacity() <= 256);
        assert!(scratch.used_ones.capacity() <= 256);
        assert!(scratch.used_zeros.capacity() <= 256);
        assert!(scratch.cand_by_vid.capacity() <= 512);

        let cap_ones_before = scratch.ones.capacity();
        let cap_zeros_before = scratch.zeros.capacity();
        let (e_second, flips_second) =
            model.quench_binary_with_scratch(&mut x, &mut res, 4, &mut scratch);
        assert_eq!(flips_second, 0);
        assert!((e_second - e_after).abs() < 1e-12);
        assert_eq!(scratch.ones.capacity(), cap_ones_before);
        assert_eq!(scratch.zeros.capacity(), cap_zeros_before);
    }

    #[test]
    fn greedy_cluster_seed_respects_ray_op_budget() {
        let num_meas = 2000usize;
        let num_vars = 64usize;
        let col_offsets = vec![0u32; num_vars + 1];
        let model = FactorizedIsing::new(
            num_meas,
            num_vars,
            col_offsets,
            Vec::new(),
            Vec::new(),
            vec![0.0; num_meas],
            1.0,
            Vec::new(),
            Vec::new(),
        )
        .expect("valid budget test model");
        let mut ws = ButterflyWorkspace::new(&model);
        let num_rej = 64usize;
        let rays_per_cluster = 1000usize;
        ws.rej_ray_offsets.push(0);
        for k in 0..num_rej {
            for r in 0..rays_per_cluster {
                let m = ((k * 13 + r) % num_meas) as u32;
                let sign = if (k + r) % 2 == 0 { 1.0 } else { -1.0 };
                ws.rej_ray_idx.push(m);
                ws.rej_ray_val.push(sign);
            }
            ws.rej_ray_offsets.push(ws.rej_ray_idx.len() as u32);
            ws.rej_d_reg.push(0.0);
            ws.rej_d_lin.push(0.0);
            ws.rej_norm_sq.push(rays_per_cluster as f64);
            ws.rej_g_cur.push(-200.0);
            ws.rej_de_cur.push(300.0);
            ws.rej_used.push(0);
            ws.rej_in_subset.push(0);
            ws.rej_order.push(k);
        }

        let mut best_de = -1e-9;
        let mut total_ray_ops = 0usize;
        run_greedy_cluster_seed(
            &mut ws,
            0,
            MAX_GREEDY_CHAIN,
            -200.0 * (num_rej as f64),
            1e-9,
            &mut best_de,
            &mut total_ray_ops,
        );
        assert!(total_ray_ops <= MULTI_CLUSTER_RAY_OP_BUDGET + 2 * rays_per_cluster + num_meas);
        assert!(ws.rej_in_subset.iter().all(|&v| v == 0));
    }

    #[test]
    fn greedy_cluster_seed_exact_recheck_guards_extreme_mu_cancellation() {
        let model = FactorizedIsing::new(
            2,
            4,
            vec![0, 0, 0, 0, 0],
            Vec::new(),
            Vec::new(),
            vec![0.0, 0.0],
            1.0,
            Vec::new(),
            Vec::new(),
        )
        .expect("valid extreme cancellation model");
        let mut ws = ButterflyWorkspace::new(&model);
        let big = 1.0e8_f64;
        ws.rej_ray_offsets = vec![0, 2, 4, 6];
        ws.rej_ray_idx = vec![0, 1, 0, 1, 0, 1];
        ws.rej_ray_val = vec![big, 1.0, -big, -1.0, 0.0, 3.0];
        ws.rej_d_reg = vec![0.0; 3];
        ws.rej_d_lin = vec![0.0; 3];
        ws.rej_norm_sq = vec![big * big + 1.0, big * big + 1.0, 9.0];
        ws.rej_g_cur = vec![-5.0, -5.0, -1.0];
        ws.rej_de_cur = vec![
            -5.0 + 0.5 * (big * big + 1.0),
            -5.0 + 0.5 * (big * big + 1.0),
            3.5,
        ];
        ws.rej_used = vec![0; 3];
        ws.rej_in_subset = vec![0; 3];
        ws.rej_order = vec![0, 1, 2];

        let mut best_de = -1e-9;
        let mut total_ray_ops = 0usize;
        run_greedy_cluster_seed(
            &mut ws,
            0,
            3,
            -11.0,
            1e-9,
            &mut best_de,
            &mut total_ray_ops,
        );
        assert_eq!(ws.best_subset, vec![0, 1]);
        assert!((best_de - (-10.0)).abs() < 1e-9);
        assert!(total_ray_ops > 0);
    }

    fn assert_ray_res_bits_eq<const C: usize>(a: &[[F32x8; C]], b: &[[F32x8; C]]) {
        assert_eq!(a.len(), b.len());
        for (row_idx, (ra, rb)) in a.iter().zip(b.iter()).enumerate() {
            for c in 0..C {
                let mut ba = [0.0_f32; 8];
                let mut bb = [0.0_f32; 8];
                ra[c].store_slice(&mut ba);
                rb[c].store_slice(&mut bb);
                for l in 0..8 {
                    assert_eq!(
                        ba[l].to_bits(),
                        bb[l].to_bits(),
                        "mismatch at row {} comp {} lane {}: {} vs {}",
                        row_idx,
                        c,
                        l,
                        ba[l],
                        bb[l]
                    );
                }
            }
        }
    }

    #[test]
    fn blocked_residual_rebuild_bit_exact_across_all_paths() {
        let m = 260usize;
        let n = 40usize;
        let mut rng = ChaCha8Rng::seed_from_u64(47_001);
        let mut col_offsets = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::new();
        let mut values = Vec::new();
        col_offsets.push(0u32);
        for col in 0..n {
            if col % 9 == 0 {
                col_offsets.push(row_idx.len() as u32);
                continue;
            }
            let k = rng.random_range(1..=14);
            let mut rows = Vec::with_capacity(k);
            while rows.len() < k {
                let r = rng.random_range(0..m) as u32;
                if (21..28).contains(&r) {
                    continue;
                }
                if !rows.contains(&r) {
                    rows.push(r);
                }
            }
            rows.sort_unstable();
            for r in rows {
                row_idx.push(r);
                values.push(rng.random_range(-2.5_f64..2.5_f64));
            }
            col_offsets.push(row_idx.len() as u32);
        }
        let b: Vec<f64> = (0..m).map(|_| rng.random_range(-3.0..3.0)).collect();
        let model = FactorizedIsing::new(
            m,
            n,
            col_offsets,
            row_idx,
            values,
            b,
            0.75,
            Vec::new(),
            Vec::new(),
        )
        .expect("valid tiled test model");

        for active in [5usize, 8usize] {
            let mut bs1 = FactorizedBatchS1F32::new(&model, active, 47_002);
            for slot in &mut bs1.u {
                let mut a0 = [1.0_f32; 8];
                let mut a1 = [0.0_f32; 8];
                for l in 0..active {
                    let ang = rng.random_range(0.0_f64..std::f64::consts::TAU);
                    let (s, c) = ang.sin_cos();
                    a0[l] = c as f32;
                    a1[l] = s as f32;
                }
                slot[0] = F32x8::load_slice(&a0);
                slot[1] = F32x8::load_slice(&a1);
            }
            let mut ref_res = vec![[F32x8::splat(0.0); 2]; m];
            let mut s_full = ResidualBlockScratch::<2>::new_with_block_rows(m, n, m);
            s_full.rebuild::<F32x8, 8>(&model, &bs1.u, &mut ref_res, active);

            let mut lin_res = vec![[F32x8::splat(0.0); 2]; m];
            let mut s_lin = ResidualBlockScratch::<2>::new_with_block_rows(m, n, 17);
            assert!(s_lin.col_cursor.capacity() > 0);
            assert!(s_lin.bucket_head.is_empty());
            s_lin.rebuild::<F32x8, 8>(&model, &bs1.u, &mut lin_res, active);
            assert_ray_res_bits_eq(&ref_res, &lin_res);

            let mut bkt_res = vec![[F32x8::splat(0.0); 2]; m];
            let mut s_bkt = ResidualBlockScratch::<2>::new_with_block_rows(m, n, 7);
            assert!(!s_bkt.bucket_head.is_empty());
            s_bkt.rebuild::<F32x8, 8>(&model, &bs1.u, &mut bkt_res, active);
            assert_ray_res_bits_eq(&ref_res, &bkt_res);

            let mut bkt_res_2 = vec![[F32x8::splat(0.0); 2]; m];
            s_bkt.rebuild::<F32x8, 8>(&model, &bs1.u, &mut bkt_res_2, active);
            assert_ray_res_bits_eq(&ref_res, &bkt_res_2);

            let mut curless_res = vec![[F32x8::splat(0.0); 2]; m];
            let mut s_curless = ResidualBlockScratch::<2>::new_cursorless_with_block_rows(m, 7);
            s_curless.rebuild::<F32x8, 8>(&model, &bs1.u, &mut curless_res, active);
            assert_ray_res_bits_eq(&ref_res, &curless_res);

            let mut bs3 = FactorizedBatchS3F32::new(&model, active, 47_003);
            for slot in &mut bs3.q {
                let mut a = [[0.0_f32; 8]; 4];
                a[0].fill(1.0);
                for l in 0..active {
                    let v = random_unit_4d(&mut rng);
                    for (ac, &vc) in a.iter_mut().zip(v.iter()) {
                        ac[l] = vc as f32;
                    }
                }
                for c in 0..4 {
                    slot[c] = F32x8::load_slice(&a[c]);
                }
            }
            let mut ref3 = vec![[F32x8::splat(0.0); 4]; m];
            let mut s3_full = ResidualBlockScratch::<4>::new_with_block_rows(m, n, m);
            s3_full.rebuild::<F32x8, 8>(&model, &bs3.q, &mut ref3, active);

            let mut lin3 = vec![[F32x8::splat(0.0); 4]; m];
            let mut s3_lin = ResidualBlockScratch::<4>::new_with_block_rows(m, n, 17);
            assert!(s3_lin.bucket_head.is_empty());
            s3_lin.rebuild::<F32x8, 8>(&model, &bs3.q, &mut lin3, active);
            assert_ray_res_bits_eq(&ref3, &lin3);

            let mut bkt3 = vec![[F32x8::splat(0.0); 4]; m];
            let mut s3_bkt = ResidualBlockScratch::<4>::new_with_block_rows(m, n, 7);
            assert!(!s3_bkt.bucket_head.is_empty());
            s3_bkt.rebuild::<F32x8, 8>(&model, &bs3.q, &mut bkt3, active);
            assert_ray_res_bits_eq(&ref3, &bkt3);

            let mut curless3 = vec![[F32x8::splat(0.0); 4]; m];
            let mut s3_curless = ResidualBlockScratch::<4>::new_cursorless_with_block_rows(m, 7);
            s3_curless.rebuild::<F32x8, 8>(&model, &bs3.q, &mut curless3, active);
            assert_ray_res_bits_eq(&ref3, &curless3);
        }
    }

    #[test]
    fn median_positive_matches_sorted_reference() {
        let mut rng = ChaCha8Rng::seed_from_u64(47_010);
        assert_eq!(median_positive(&mut []), None);
        assert_eq!(median_positive(&mut [0.0]), None);
        assert_eq!(median_positive(&mut [-3.0, -1.0]), None);
        for len in [1usize, 2, 3, 4, 5, 6, 7, 16, 17, 64, 65] {
            for _ in 0..8 {
                let mut v1: Vec<f64> = (0..len)
                    .map(|k| {
                        if k % 5 == 0 {
                            1.5
                        } else {
                            rng.random_range(0.01..100.0)
                        }
                    })
                    .collect();
                let mut v2 = v1.clone();
                v2.sort_unstable_by(|a, b| a.total_cmp(b));
                let mid = len / 2;
                let expected = if len % 2 == 1 {
                    v2[mid]
                } else {
                    0.5 * (v2[mid - 1] + v2[mid])
                };
                assert_eq!(
                    median_positive(&mut v1).map(f64::to_bits),
                    Some(expected.to_bits())
                );
            }
        }
    }

    #[test]
    fn all_pairs_streamed_matches_reference_rounds() {
        for r in 0..=32usize {
            let mut expected = Vec::new();
            if r >= 2 {
                let max_diag = 2 * r - 3;
                for diag in 1..=max_diag {
                    let p_min = diag.saturating_sub(r - 1);
                    let p_max = ((diag - 1) / 2).min(r - 2);
                    assert!(p_min <= p_max);
                    let mut round = Vec::with_capacity(p_max - p_min + 1);
                    for p in p_min..=p_max {
                        round.push((p, diag - p));
                    }
                    expected.push(round);
                }
            }
            let mut actual = Vec::new();
            let mut buf = Vec::with_capacity(r / 2);
            if r >= 2 {
                let max_diag = 2 * r - 3;
                for diag in 1..=max_diag {
                    fill_all_pairs_round(r, diag, &mut buf);
                    if !buf.is_empty() {
                        actual.push(buf.clone());
                    }
                }
            }
            assert_eq!(actual, expected);
            assert!(buf.capacity() <= r / 2 + 1);
        }
    }

    #[test]
    fn sparse_linear_and_inplace_reg_csr_and_f32_ready() {
        let model_empty = FactorizedIsing::new(
            2,
            4,
            vec![0, 1, 2, 3, 4],
            vec![0, 0, 1, 1],
            vec![1.0, 2.0, -1.0, 3.0],
            vec![0.5, -0.5],
            0.5,
            vec![(3, 0, 1.0), (0, 3, 0.5), (2, 1, -0.25)],
            Vec::new(),
        )
        .expect("empty linear model");
        assert!(!model_empty.has_linear());
        assert!(model_empty.linear().is_empty());
        assert!(model_empty.f32_ready());
        assert_eq!(model_empty.reg_offsets, vec![0, 1, 2, 3, 4]);
        assert_eq!(model_empty.reg_nbr, vec![3, 2, 1, 0]);
        assert_eq!(model_empty.reg_w, vec![1.5, -0.25, -0.25, 1.5]);

        let model_zeros = FactorizedIsing::new(
            2,
            4,
            vec![0, 1, 2, 3, 4],
            vec![0, 0, 1, 1],
            vec![1.0, 2.0, -1.0, 3.0],
            vec![0.5, -0.5],
            0.5,
            vec![(0, 3, 1.5), (1, 2, -0.25)],
            vec![0.0; 4],
        )
        .expect("all-zero linear model");
        assert!(!model_zeros.has_linear());
        assert!(model_zeros.linear().is_empty());
        assert_eq!(model_empty.ising_field, model_zeros.ising_field);
        assert_eq!(model_empty.ising_const, model_zeros.ising_const);

        let model_nz = FactorizedIsing::new(
            2,
            4,
            vec![0, 1, 2, 3, 4],
            vec![0, 0, 1, 1],
            vec![1.0, 2.0, -1.0, 3.0],
            vec![0.5, -0.5],
            0.5,
            vec![(0, 3, 1.5), (1, 2, -0.25)],
            vec![0.0, 0.25, 0.0, -0.5],
        )
        .expect("nonzero linear model");
        assert!(model_nz.has_linear());
        assert_eq!(model_nz.linear(), &[0.0, 0.25, 0.0, -0.5]);

        let bad_val = FactorizedIsing::new(
            1,
            2,
            vec![0, 1, 2],
            vec![0, 0],
            vec![1.0e13, 1.0],
            vec![0.0],
            1.0,
            Vec::new(),
            Vec::new(),
        )
        .expect("bad val model");
        assert!(!bad_val.f32_ready());

        let bad_reg = FactorizedIsing::new(
            1,
            2,
            vec![0, 1, 2],
            vec![0, 0],
            vec![1.0, 1.0],
            vec![0.0],
            1.0,
            vec![(0, 1, 2.0e12)],
            Vec::new(),
        )
        .expect("bad reg model");
        assert!(!bad_reg.f32_ready());

        let bad_field = FactorizedIsing::new(
            1,
            2,
            vec![0, 1, 2],
            vec![0, 0],
            vec![1.0, 1.0],
            vec![0.0],
            1.0,
            Vec::new(),
            vec![4.0e12, 0.0],
        )
        .expect("bad field model");
        assert!(!bad_field.f32_ready());
    }

    #[test]
    fn shared_scratch_pool_single_allocation_and_w8_reference_parity_matrix() {
        let m_big = 3_000_000usize;
        let n_big = 65_000_000usize;
        for r in [15usize, 23usize] {
            let max_w = max_decomposed_batch_width(r);
            assert_eq!(max_w, 8);
            let num_batches = decompose_batch_count(r);
            let slot_s3 = factorized_residual_scratch_slot_bytes(
                m_big,
                n_big,
                4 * max_w * 8,
                FACTORIZED_RESIDUAL_BLOCK_ROWS,
            );
            let max_par = 4usize.min(num_batches).max(1);
            let slots = F64_SCRATCH_RAM_BUDGET_BYTES
                .checked_div(slot_s3)
                .map_or(max_par, |s| s.clamp(1, max_par));
            assert_eq!(slots, 1);
            assert!(slots * slot_s3 <= F64_SCRATCH_RAM_BUDGET_BYTES);
            let ws_c1 = estimate_factorized_working_set_bytes(
                n_big,
                m_big,
                n_big,
                0,
                FactorizedKernel::S3,
                r,
                8,
                FactorizedPrecision::F32,
                false,
                slots,
            );
            let ws_c4 = estimate_factorized_working_set_bytes(
                n_big,
                m_big,
                n_big,
                0,
                FactorizedKernel::S3,
                r,
                8,
                FactorizedPrecision::F32,
                false,
                slots,
            );
            assert_eq!(ws_c1, ws_c4);
        }

        let s_w1 = ResidualBlockScratch::<2>::new_with_lane_cap(1024, 256, 1);
        let s_w8 = ResidualBlockScratch::<2>::new_with_lane_cap(1024, 256, 8);
        assert_eq!(s_w1.buf.len(), 1024 * 2);
        assert_eq!(s_w8.buf.len(), 1024 * 2 * 8);

        let model = build_small_test_model(32, 24, 44_777);
        let alpha_deg = 25.0_f64;
        let alpha_rad = alpha_deg.to_radians();
        for kernel in [FactorizedKernel::S1, FactorizedKernel::S3] {
            for no_rgcx in [true, false] {
                for r in 1usize..=15usize {
                    let cfg = FactorizedSolveConfig {
                        kernel,
                        replicas: r,
                        sweeps: 24,
                        warmup: 8,
                        interval: 8,
                        alpha_deg: Some(alpha_deg),
                        temperature: None,
                        temp_final: None,
                        quench: false,
                        no_rgcx,
                        pair_schedule: PairSchedule::Butterfly2,
                        time_limit_s: None,
                        seed: 44_888,
                        cores: 1,
                        exact_f64: false,
                    };
                    let adaptive = solve_factorized(&model, &cfg).expect("adaptive solve");

                    let seeds: Vec<u64> = (0..r)
                        .map(|idx| {
                            cfg.seed
                                .wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                        })
                        .collect();
                    let rgcx_enabled = !no_rgcx && r >= 2;
                    let ref_specs: Vec<(usize, usize)> = if rgcx_enabled {
                        decompose_batch_specs(r)
                    } else {
                        let nb_w8 = r.div_ceil(8);
                        (0..nb_w8)
                            .map(|b| (b * 8, (r - b * 8).min(8)))
                            .collect()
                    };
                    let s1_pool = BoundedScratchPool::<ResidualBlockScratch<2>>::new(1);
                    let s3_pool = BoundedScratchPool::<ResidualBlockScratch<4>>::new(1);
                    let mut ref_s1 = Vec::new();
                    let mut ref_s3 = Vec::new();
                    let mut ref_reps: Vec<FactorizedReplica> = if !rgcx_enabled {
                        let mut reps = Vec::with_capacity(r);
                        for &(start, active) in &ref_specs {
                            if kernel == FactorizedKernel::S1 {
                                let (batch, mut chunk) = init_s1_batch_no_rgcx_w::<F32x8, 8>(
                                    &model,
                                    active,
                                    derive_factorized_batch_seed(cfg.seed, start / 8),
                                    &seeds[start..start + active],
                                );
                                ref_s1.push(batch);
                                reps.append(&mut chunk);
                            } else {
                                let (batch, mut chunk) = init_s3_batch_no_rgcx_w::<F32x8, 8>(
                                    &model,
                                    active,
                                    derive_factorized_batch_seed(cfg.seed, start / 8),
                                    &seeds[start..start + active],
                                );
                                ref_s3.push(batch);
                                reps.append(&mut chunk);
                            }
                        }
                        reps
                    } else {
                        let reps: Vec<FactorizedReplica> = seeds
                            .iter()
                            .map(|&s| {
                                FactorizedReplica::new(
                                    &model,
                                    kernel,
                                    s,
                                    ReplicaContInit::F32,
                                    false,
                                )
                            })
                            .collect();
                        for &(start, active) in &ref_specs {
                            if kernel == FactorizedKernel::S1 {
                                ref_s1.push(FactorizedBatchS1F32::new(
                                    &model,
                                    active,
                                    derive_factorized_batch_seed(cfg.seed, start / 8),
                                ));
                            } else {
                                ref_s3.push(FactorizedBatchS3F32::new(
                                    &model,
                                    active,
                                    derive_factorized_batch_seed(cfg.seed, start / 8),
                                ));
                            }
                        }
                        reps
                    };

                    let schedule = if rgcx_enabled {
                        Some(FactorizedRgcxSchedule::new(r, cfg.pair_schedule))
                    } else {
                        None
                    };
                    let ws_pool = BoundedScratchPool::new(1);
                    let mut rgcx_order = Vec::with_capacity(r);
                    let mut best_energy = f64::INFINITY;
                    let mut best_x = Vec::new();
                    let mut ref_stats = FactorizedRgcxStats::default();
                    update_global_best(&ref_reps, &mut best_energy, &mut best_x);
                    let mut sweep = 0usize;
                    let mut first = true;
                    while sweep < cfg.sweeps {
                        let step_len = if first {
                            first = false;
                            if rgcx_enabled {
                                cfg.warmup.max(cfg.interval).min(cfg.sweeps - sweep)
                            } else {
                                cfg.sweeps - sweep
                            }
                        } else {
                            cfg.interval.min(cfg.sweeps - sweep)
                        };
                        let mut rem = ref_reps.as_mut_slice();
                        let mut ref_slices: Vec<&mut [FactorizedReplica]> =
                            Vec::with_capacity(ref_specs.len());
                        for &(_, width) in &ref_specs {
                            let (head, tail) = rem.split_at_mut(width);
                            ref_slices.push(head);
                            rem = tail;
                        }
                        if kernel == FactorizedKernel::S1 {
                            for (batch, chunk) in ref_s1.iter_mut().zip(ref_slices.iter_mut()) {
                                if rgcx_enabled {
                                    let need_pack = chunk.iter().any(|rep| {
                                        matches!(rep.cont, ContState::S1F32 { dirty: true, .. })
                                    });
                                    if need_pack {
                                        let mut sc = s1_pool.checkout(|| {
                                            ResidualBlockScratch::<2>::new(
                                                model.num_meas,
                                                model.num_vars,
                                            )
                                        });
                                        pack_s1_batch_from_replicas_w(
                                            &model, batch, chunk, &mut sc,
                                        );
                                    }
                                    batch.step_sweeps_with_pool(
                                        &model, step_len, alpha_rad, &s1_pool, 8,
                                    );
                                    unpack_s1_batch_into_replicas_w(&model, batch, chunk);
                                } else {
                                    batch.step_sweeps_with_pool(
                                        &model, step_len, alpha_rad, &s1_pool, 8,
                                    );
                                    unpack_s1_batch_binary_into_replicas_w(&model, batch, chunk);
                                }
                            }
                        } else {
                            for (batch, chunk) in ref_s3.iter_mut().zip(ref_slices.iter_mut()) {
                                if rgcx_enabled {
                                    let need_pack = chunk.iter().any(|rep| {
                                        matches!(rep.cont, ContState::S3F32 { dirty: true, .. })
                                    });
                                    if need_pack {
                                        let mut sc = s3_pool.checkout(|| {
                                            ResidualBlockScratch::<4>::new(
                                                model.num_meas,
                                                model.num_vars,
                                            )
                                        });
                                        pack_s3_batch_from_replicas_w(
                                            &model, batch, chunk, &mut sc,
                                        );
                                    }
                                    batch.step_sweeps_with_pool(
                                        &model, step_len, alpha_rad, &s3_pool, 8,
                                    );
                                    unpack_s3_batch_into_replicas_w(&model, batch, chunk);
                                } else {
                                    batch.step_sweeps_with_pool(
                                        &model, step_len, alpha_rad, &s3_pool, 8,
                                    );
                                    unpack_s3_batch_binary_into_replicas_w(&model, batch, chunk);
                                }
                            }
                        }
                        sweep += step_len;
                        update_global_best(&ref_reps, &mut best_energy, &mut best_x);
                        if let Some(sched_ref) = &schedule {
                            let st = run_rgcx_pass(
                                &model,
                                &mut ref_reps,
                                &ws_pool,
                                sched_ref,
                                &mut rgcx_order,
                                false,
                            );
                            ref_stats.merge(st);
                            update_global_best(&ref_reps, &mut best_energy, &mut best_x);
                        }
                    }

                    let ref_energy = model.eval_binary_breakdown(&best_x).total;
                    assert_eq!(
                        adaptive.best_x, best_x,
                        "W8 parity mismatch best_x {:?} no_rgcx={} r={}",
                        kernel, no_rgcx, r
                    );
                    assert_eq!(
                        adaptive.best_energy.to_bits(),
                        ref_energy.to_bits(),
                        "W8 parity mismatch best_energy {:?} no_rgcx={} r={}",
                        kernel,
                        no_rgcx,
                        r
                    );
                    assert_eq!(
                        adaptive.rgcx_stats, ref_stats,
                        "W8 parity mismatch rgcx_stats {:?} no_rgcx={} r={}",
                        kernel, no_rgcx, r
                    );
                }
            }
        }
    }

    #[test]
    fn model_id_unique_and_clone_preserved_and_binary_candidate_validates() {
        let model_a = build_small_test_model(12, 8, 9101);
        let model_b = build_small_test_model(12, 8, 9101);
        let model_a_clone = model_a.clone();
        assert_ne!(model_a.model_id(), model_b.model_id());
        assert_eq!(model_a.model_id(), model_a_clone.model_id());

        let x = vec![0u8, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1];
        let mut cand = BinaryCandidate::new(&model_a, x.clone()).unwrap();
        assert_eq!(cand.model_id(), model_a.model_id());
        assert_eq!(cand.x(), x.as_slice());

        let (cx, cres, ce) = cand.clone().into_parts();
        assert!(BinaryCandidate::from_parts_checked(&model_a, cx.clone(), cres.clone(), ce).is_ok());

        let mut stale_res = cres.clone();
        stale_res[0] += 1.0;
        assert!(BinaryCandidate::from_parts_checked(&model_a, cx.clone(), stale_res, ce).is_err());

        assert!(BinaryCandidate::from_parts_checked(&model_a, cx.clone(), cres.clone(), ce + 1.0).is_err());
        assert!(BinaryCandidate::from_parts_checked(&model_a, vec![0u8; 3], cres.clone(), ce).is_err());
        assert!(BinaryCandidate::from_parts_checked(&model_a, cx.clone(), vec![0.0; 2], ce).is_err());
        let mut bad_x = cx;
        bad_x[0] = 2;
        assert!(BinaryCandidate::from_parts_checked(&model_a, bad_x, cres, ce).is_err());

        let de = cand.single_flip_delta(0);
        let e0 = cand.energy();
        assert_eq!(cand.apply_single_flip(0), de);
        assert!((cand.energy() - (e0 + de)).abs() < 1e-10);
        cand.refresh();
        assert!((cand.energy() - model_a.eval_binary(cand.x())).abs() < 1e-10);

        let pde = cand.pair_flip_delta(1, 2);
        let e1 = cand.energy();
        assert_eq!(cand.apply_pair_flip(1, 2), pde);
        assert!((cand.energy() - (e1 + pde)).abs() < 1e-10);

        let _ = cand.quench(8);
        assert!((cand.energy() - model_a.eval_binary(cand.x())).abs() < 1e-10);

        let b_s1 = FactorizedBatchS1F32::new(&model_a, 4, 1);
        let b_s3 = FactorizedBatchS3F32::new(&model_a, 4, 2);
        assert_eq!(b_s1.model_id(), model_a.model_id());
        assert_eq!(b_s3.model_id(), model_a.model_id());
    }

    #[test]
    fn from_parts_checked_rejects_large_scale_stale_residual_and_nonfinite_energy() {
        let model_big_b = FactorizedIsing::new(
            1,
            1,
            vec![0, 1],
            vec![0],
            vec![1.0],
            vec![1e10],
            1.0,
            Vec::new(),
            Vec::new(),
        )
        .unwrap();
        let x0 = vec![0u8];
        let exp_e = model_big_b.eval_binary(&x0);
        assert!(exp_e.is_finite());
        assert!(BinaryCandidate::from_parts_checked(&model_big_b, x0.clone(), vec![0.0], exp_e).is_err());
        assert!(BinaryCandidate::from_parts_checked(&model_big_b, x0, vec![-1e10], exp_e).is_ok());

        let model_ovf = FactorizedIsing::new(
            1,
            2,
            vec![0, 1, 2],
            vec![0, 0],
            vec![8e153, -8e153],
            vec![0.0],
            2.0,
            Vec::new(),
            Vec::new(),
        )
        .unwrap();
        let x_ovf = vec![1u8, 0];
        let exp_res_ovf = model_ovf.compute_scalar_residual(&x_ovf);
        assert!(exp_res_ovf[0].is_finite());
        assert!(!model_ovf.eval_binary(&x_ovf).is_finite());
        assert!(BinaryCandidate::from_parts_checked(&model_ovf, x_ovf.clone(), vec![0.0], 0.0).is_err());
        assert!(
            BinaryCandidate::from_parts_checked(&model_ovf, x_ovf, exp_res_ovf, f64::INFINITY)
                .is_err()
        );
    }

    #[test]
    #[should_panic(expected = "model_id")]
    fn eval_binary_from_residual_rejects_mismatched_model() {
        let model_a = build_small_test_model(12, 8, 9201);
        let model_b = build_small_test_model(12, 8, 9202);
        let cand_a = BinaryCandidate::new(&model_a, vec![0u8; 12]).unwrap();
        let _ = model_b.eval_binary_from_residual(&cand_a);
    }

    #[test]
    #[should_panic(expected = "model_id")]
    fn recombine_rejects_mismatched_candidate_model() {
        let model_a = build_small_test_model(12, 8, 9203);
        let model_b = build_small_test_model(12, 8, 9204);
        let mut ws = ButterflyWorkspace::new(&model_a);
        let mut cand_a = BinaryCandidate::new(&model_a, vec![0u8; 12]).unwrap();
        let mut cand_b = BinaryCandidate::new(&model_b, vec![1u8; 12]).unwrap();
        let _ = butterfly2_recombine_binary_pair(&model_a, &mut ws, &mut cand_a, &mut cand_b);
    }

    #[test]
    #[should_panic(expected = "model_id")]
    fn s1_batch_step_sweeps_rejects_mismatched_model() {
        let model_a = build_small_test_model(12, 8, 9205);
        let model_b = build_small_test_model(12, 8, 9206);
        let mut batch = FactorizedBatchS1F32::new(&model_a, 4, 7);
        batch.step_sweeps(&model_b, 1, 0.1);
    }

    #[test]
    #[should_panic(expected = "model_id")]
    fn s3_batch_step_sweeps_rejects_mismatched_model() {
        let model_a = build_small_test_model(12, 8, 9207);
        let model_b = build_small_test_model(12, 8, 9208);
        let mut batch = FactorizedBatchS3F32::new(&model_a, 4, 8);
        batch.step_sweeps(&model_b, 1, 0.1);
    }

    #[test]
    #[should_panic(expected = "model_id")]
    fn s1_batch_pack_rejects_mismatched_model() {
        let model_a = build_small_test_model(12, 8, 9209);
        let model_b = build_small_test_model(12, 8, 9210);
        let mut batch = FactorizedBatchS1F32::new(&model_a, 1, 9);
        let u = vec![[1.0_f64, 0.0]; 12];
        batch.pack_from_slices(&model_b, &[&u]);
    }

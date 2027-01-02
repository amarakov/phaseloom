use super::*;
use super::batch::finalize_certification_from_best_cut;
#[cfg(feature = "torus-cert")]
use super::trial::compute_state_fingerprint;
#[cfg(feature = "torus-cert")]
use crate::exchange::{best_cut_and_idx, RgcxEngine, RgcxReplica};
#[cfg(feature = "torus-cert")]
use crate::kernels::metropolis::FastXoshiro256Pp;
use crate::kernels::s3::S3RetractionMode;
use crate::exchange::PairSchedule;
use crate::graph::{generate_torus_edges, Graph, TorusDim, VertexColoring};
use crate::optimization::profile::{GraphProfile, KernelKind, ParallelMode, S3Dynamics, SolveConfig};
#[cfg(feature = "torus-cert")]
use crate::torus::kw_window::solve_kw_from_repair;
#[cfg(feature = "torus-cert")]
use crate::torus::torus_cert::{certify_torus_graph, project_mwpm_seam_spins, warm_start_seam_coords};

    #[test]
    fn s1_s3_and_msc_are_seq_par_bit_identical() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 8, 21).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        let vc = VertexColoring::compute(&g);
        let prof = GraphProfile::analyze(&g, &vc);

        for (kernel, replicas) in [
            (KernelKind::S1, 16usize),
            (KernelKind::S3, 8usize),
            (KernelKind::MetropolisMsc, 64usize),
        ] {
            let prep = PreparedSolver::build(g.clone(), vc.clone(), prof.clone(), kernel, None)
                .unwrap();
            let cfg = SolveConfig {
                kernel,
                s3_dynamics: S3Dynamics::Auto,
                replicas,
                sweeps: 128,
                warmup_sweeps: 64,
                interval: 64,
                alpha_deg: 3.5,
                temperature: 0.46,
                temp_final: None,
                quench: false,
                no_rgcx: false,
                s3_random_cuts: 4,
                pair_schedule: PairSchedule::Butterfly2,
                certify_torus: false,
                certify_attempts: 1,
                warm_start_mwpm: false,
                warm_start_jitter_deg: 15.0,
                warm_start_random_frac: 0.5,
                kw_windows: 0,
                enable_rcm_reorder: false,
            };
            let seq = run_single_trial(&prep, &cfg, 0, 42, None, false, false).unwrap();
            let par = run_single_trial(&prep, &cfg, 0, 42, None, false, true).unwrap();
            assert_eq!(seq.best_cut, par.best_cut);
            assert_eq!(seq.state_fingerprint, par.state_fingerprint);
            assert_eq!(seq.best_bits, par.best_bits);
            assert_eq!(seq.best_cut, g.calculate_cut_bits(&seq.best_bits));
        }
    }

    #[test]
    fn brute_force_4x4_frustrated_torus_with_fields_exact_optimum_s1_s3_and_metropolis() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 4, 31415).unwrap();
        assert_eq!(n, 16);
        let fields: Vec<i32> = vec![
            1, -2, 0, 1, -1, 2, -1, 0, 2, -1, 1, -2, 0, 1, -1, 2,
        ];
        let g = Graph::from_edges_and_fields(n, edges.clone(), fields.clone()).unwrap();
        assert!(g.has_fields());

        let mut exact_opt_obj = i64::MIN;
        let mut exact_min_ising = i64::MAX;
        let mut saw_asymmetry = false;
        for state in 0u32..(1u32 << 16) {
            let bits = [state as u64];
            let obj = g.calculate_cut_bits(&bits);
            let mut direct_pair_cut = 0i64;
            let mut direct_ising = 0i64;
            for &(u, v, w) in &edges {
                let su = if ((state >> u) & 1) != 0 { 1i64 } else { -1i64 };
                let sv = if ((state >> v) & 1) != 0 { 1i64 } else { -1i64 };
                if su != sv {
                    direct_pair_cut += i64::from(w);
                }
                direct_ising += i64::from(w) * su * sv;
            }
            let mut direct_field_sum = 0i64;
            for (i, &h) in fields.iter().enumerate() {
                let si = if ((state >> i) & 1) != 0 { 1i64 } else { -1i64 };
                direct_field_sum += i64::from(h) * si;
            }
            let direct_obj = 2 * direct_pair_cut - direct_field_sum;
            direct_ising += direct_field_sum;
            assert_eq!(obj, direct_obj);
            assert_eq!(g.ising_energy_from_objective(obj), direct_ising);
            if obj > exact_opt_obj {
                exact_opt_obj = obj;
            }
            if direct_ising < exact_min_ising {
                exact_min_ising = direct_ising;
            }
            if state == 0 {
                let comp = g.calculate_cut_bits(&[0xFFFFu64]);
                if obj != comp {
                    saw_asymmetry = true;
                }
            }
        }
        assert!(saw_asymmetry);
        assert_eq!(g.ising_energy_from_objective(exact_opt_obj), exact_min_ising);

        let vc = VertexColoring::compute(&g);
        let prof = GraphProfile::analyze(&g, &vc);
        assert!(prof.has_fields);

        for (kernel, replicas, alpha_deg, temp) in [
            (KernelKind::S1, 32usize, 2.0, 0.9),
            (KernelKind::S3, 16usize, 2.0, 0.9),
            (KernelKind::MetropolisMsc, 64usize, 2.0, 0.9),
        ] {
            let prep = PreparedSolver::build(g.clone(), vc.clone(), prof.clone(), kernel, None)
                .unwrap();
            let cfg = SolveConfig {
                kernel,
                s3_dynamics: S3Dynamics::Auto,
                replicas,
                sweeps: 512,
                warmup_sweeps: 64,
                interval: 64,
                alpha_deg,
                temperature: temp,
                temp_final: None,
                quench: false,
                no_rgcx: false,
                s3_random_cuts: 4,
                pair_schedule: PairSchedule::Butterfly2,
                certify_torus: false,
                certify_attempts: 1,
                warm_start_mwpm: false,
                warm_start_jitter_deg: 15.0,
                warm_start_random_frac: 0.5,
                kw_windows: 0,
                enable_rcm_reorder: false,
            };
            let seq = run_single_trial(&prep, &cfg, 0, 77, None, false, false).unwrap();
            let par = run_single_trial(&prep, &cfg, 0, 77, None, false, true).unwrap();
            assert_eq!(seq.best_cut, par.best_cut);
            assert_eq!(seq.state_fingerprint, par.state_fingerprint);
            assert_eq!(seq.best_bits, par.best_bits);
            assert_eq!(seq.best_cut, g.calculate_cut_bits(&seq.best_bits));
            assert_eq!(
                seq.best_cut,
                exact_opt_obj,
                "kernel {} missed exact brute-force optimum {} (got {})",
                kernel.as_str(),
                exact_opt_obj,
                seq.best_cut
            );
        }

        let auto_cfg = SolveConfig::auto_for(&prof, true);
        assert!(!auto_cfg.certify_torus);
        assert!(!auto_cfg.warm_start_mwpm);
        assert_eq!(auto_cfg.kw_windows, 0);
        let mut quick_cfg = auto_cfg;
        quick_cfg.sweeps = 512;
        quick_cfg.warmup_sweeps = 64;
        quick_cfg.kw_windows = 4;
        let report = run_solve_batch(
            g,
            vc,
            prof,
            quick_cfg,
            BatchRunOptions {
                trials: 1,
                seed: 77,
                cores: 1,
                parallel_mode: ParallelMode::Inside,
                target_cut: Some(exact_opt_obj),
                stop_on_target: true,
                emit_spins: false,
            },
        )
        .unwrap();
        assert!(report.certification.is_none());
        assert_eq!(report.config.kw_windows, 0);
        assert_eq!(report.best_cut, exact_opt_obj);
        assert_eq!(report.best_ising_energy, exact_min_ising);
        assert_eq!(report.hits, 1);
    }

    #[test]
    fn scaled_i32_fixed_point_4x4_with_fields_exact_optimum_s1_and_s3() {
        let (n, raw_edges) = generate_torus_edges(TorusDim::D2, 4, 27182).unwrap();
        let edges: Vec<(u32, u32, i32)> = raw_edges
            .into_iter()
            .enumerate()
            .map(|(idx, (u, v, w))| {
                let jitter = ((idx as i32 % 5) - 2) * 75;
                (u, v, w * 1000 + jitter)
            })
            .collect();
        let fields: Vec<i32> = (0..n)
            .map(|i| match i % 4 {
                0 => 450,
                1 => -625,
                2 => 300,
                _ => -175,
            })
            .collect();
        let g = Graph::from_edges_and_fields(n, edges, fields).unwrap();
        assert!(g.has_fields());
        assert!(!g.weights_fit_i8());

        let mut exact_opt_obj = i64::MIN;
        for state in 0u32..(1u32 << 16) {
            let obj = g.calculate_cut_bits(&[state as u64]);
            if obj > exact_opt_obj {
                exact_opt_obj = obj;
            }
        }

        let vc = VertexColoring::compute(&g);
        let prof = GraphProfile::analyze(&g, &vc);
        let auto_cfg = SolveConfig::auto_for(&prof, true);
        assert_eq!(auto_cfg.kernel, KernelKind::S3);
        assert!(!auto_cfg.certify_torus);

        for (kernel, replicas) in [(KernelKind::S1, 32usize), (KernelKind::S3, 16usize)] {
            let prep = PreparedSolver::build(g.clone(), vc.clone(), prof.clone(), kernel, None)
                .unwrap();
            let cfg = SolveConfig {
                kernel,
                s3_dynamics: S3Dynamics::Auto,
                replicas,
                sweeps: 512,
                warmup_sweeps: 64,
                interval: 64,
                alpha_deg: auto_cfg.alpha_deg,
                temperature: 250.0,
                temp_final: None,
                quench: false,
                no_rgcx: false,
                s3_random_cuts: 4,
                pair_schedule: PairSchedule::Butterfly2,
                certify_torus: false,
                certify_attempts: 1,
                warm_start_mwpm: false,
                warm_start_jitter_deg: 15.0,
                warm_start_random_frac: 0.5,
                kw_windows: 0,
                enable_rcm_reorder: false,
            };
            let res = run_single_trial(&prep, &cfg, 0, 123, None, false, false).unwrap();
            assert_eq!(res.best_cut, g.calculate_cut_bits(&res.best_bits));
            assert_eq!(
                res.best_cut,
                exact_opt_obj,
                "scaled i32 kernel {} missed exact optimum {} (got {})",
                kernel.as_str(),
                exact_opt_obj,
                res.best_cut
            );
        }
    }

    #[cfg(feature = "torus-cert")]
    #[test]
    fn kw_hybrid_run_solve_batch_certifies_and_falls_back_cleanly() {
        let mut saw_nontrivial = false;
        for seed in 1u64..=12 {
            let (n, edges) = generate_torus_edges(TorusDim::D2, 12, seed).unwrap();
            let g = Graph::from_edges(n, edges).unwrap();
            let vc = VertexColoring::compute(&g);
            let prof = GraphProfile::analyze(&g, &vc);
            let mut cfg = SolveConfig::auto_for(&prof, true);
            cfg.replicas = 16;
            cfg.sweeps = 128;
            cfg.kw_windows = 4;

            let rep = run_solve_batch(
                g,
                vc,
                prof,
                cfg,
                BatchRunOptions {
                    trials: 1,
                    seed,
                    cores: 1,
                    parallel_mode: ParallelMode::Inside,
                    target_cut: None,
                    stop_on_target: false,
                    emit_spins: false,
                },
            )
            .unwrap();

            let cert = rep.certification.as_ref().unwrap();
            let u = cert.upper_bound.unwrap();
            assert!(rep.best_cut <= u);
            if !cert.certified_direct {
                saw_nontrivial = true;
                assert!(cert.kw_windows_run >= 1);
                assert!(cert.kw_windows_run <= 4);
                let kw_best = cert.kw_best_cut.unwrap();
                assert!(rep.best_cut >= kw_best);
                if cert.kw_certified {
                    assert_eq!(rep.best_cut, u);
                    assert_eq!(rep.trials, 0);
                    assert!(cert.certified_optimal);
                    assert_eq!(cert.optimality_gap, Some(0));
                }
            }
        }
        assert!(saw_nontrivial);
    }

    #[test]
    fn raw_ising_energy_matches_exact_hamiltonian_zero_error() {
        let eval_raw_ising = |text: &str, bits: &[u64]| -> i64 {
            let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty());
            let _header = lines.next().expect("header");
            let mut energy = 0i64;
            for line in lines {
                let mut it = line.split_whitespace();
                let u = it.next().unwrap().parse::<usize>().unwrap() - 1;
                let v = it.next().unwrap().parse::<usize>().unwrap() - 1;
                let w = it.next().unwrap().parse::<i64>().unwrap();
                let su = if ((bits[u >> 6] >> (u & 63)) & 1) != 0 {
                    1i64
                } else {
                    -1i64
                };
                if u == v {
                    energy += w * su;
                } else {
                    let sv = if ((bits[v >> 6] >> (v & 63)) & 1) != 0 {
                        1i64
                    } else {
                        -1i64
                    };
                    energy += w * su * sv;
                }
            }
            energy
        };

        let sample = "4 6\n1 2 1000\n2 3 -500\n3 4 750\n4 1 -250\n1 1 300\n3 3 -450\n";
        let g = crate::graph::load_gset_reader(std::io::Cursor::new(sample), "sample").unwrap();
        let vc = VertexColoring::compute(&g);
        let prof = GraphProfile::analyze(&g, &vc);
        let prep = PreparedSolver::build(g.clone(), vc.clone(), prof.clone(), KernelKind::S1, None)
            .unwrap();
        let cfg = SolveConfig {
            kernel: KernelKind::S1,
            s3_dynamics: S3Dynamics::Auto,
            replicas: 8,
            sweeps: 64,
            warmup_sweeps: 16,
            interval: 16,
            alpha_deg: 0.002,
            temperature: 100.0,
            temp_final: None,
            quench: false,
            no_rgcx: false,
            s3_random_cuts: 4,
            pair_schedule: PairSchedule::Butterfly2,
            certify_torus: false,
            certify_attempts: 1,
            warm_start_mwpm: false,
            warm_start_jitter_deg: 15.0,
            warm_start_random_frac: 0.5,
            kw_windows: 0,
            enable_rcm_reorder: false,
        };
        let trial = run_single_trial(&prep, &cfg, 0, 1, None, false, false).unwrap();
        let raw_e = eval_raw_ising(sample, &trial.best_bits);
        assert_eq!(g.ising_energy_from_objective(trial.best_cut), raw_e);

        if let Ok(path) = std::env::var("PHASELOOM_VERIFY_ISING_FILE") {
            let text = std::fs::read_to_string(&path).expect("readable ising file");
            let gf = crate::graph::load_gset_reader(std::io::Cursor::new(text.as_str()), &path)
                .expect("valid ising graph");
            assert!(gf.has_fields());
            let vcf = VertexColoring::compute(&gf);
            let proff = GraphProfile::analyze(&gf, &vcf);
            let mut cfgf = SolveConfig::auto_for(&proff, true);
            cfgf.kernel = KernelKind::S1;
            cfgf.replicas = 8;
            cfgf.sweeps = 32;
            cfgf.warmup_sweeps = 16;
            cfgf.interval = 16;
            let prepf = PreparedSolver::build(
                gf.clone(),
                vcf.clone(),
                proff.clone(),
                cfgf.kernel,
                None,
            )
            .unwrap();
            let tr = run_single_trial(&prepf, &cfgf, 0, 1, None, false, false).unwrap();
            let expected_raw_e = eval_raw_ising(&text, &tr.best_bits);
            assert_eq!(gf.ising_energy_from_objective(tr.best_cut), expected_raw_e);
            let batch = run_solve_batch(
                gf,
                vcf,
                proff,
                cfgf,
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
            assert_eq!(batch.best_cut, tr.best_cut);
            assert_eq!(batch.best_ising_energy, expected_raw_e);
        }
    }

    #[test]
    fn emit_spins_matches_exact_energy_cut_and_preserves_fingerprint() {
        let eval_spin_string = |g: &Graph, spin_str: &str| -> (i64, i64) {
            assert_eq!(spin_str.len(), g.num_nodes());
            let spins: Vec<i64> = spin_str
                .bytes()
                .map(|b| match b {
                    b'1' => 1i64,
                    b'0' => -1i64,
                    other => panic!("unexpected spin char byte {}", other),
                })
                .collect();
            let mut pair_cut = 0i64;
            let mut ising_e = 0i64;
            for &(u, v, w) in g.edges() {
                let su = spins[u as usize];
                let sv = spins[v as usize];
                let wi = i64::from(w);
                if su != sv {
                    pair_cut += wi;
                }
                ising_e += wi * su * sv;
            }
            if !g.has_fields() {
                (pair_cut, ising_e)
            } else {
                let mut field_sum = 0i64;
                for (i, &h) in g.fields().iter().enumerate() {
                    field_sum += i64::from(h) * spins[i];
                }
                (2 * pair_cut - field_sum, ising_e + field_sum)
            }
        };

        let (n0, edges0) = generate_torus_edges(TorusDim::D2, 6, 99).unwrap();
        let g_no_field = Graph::from_edges(n0, edges0.clone()).unwrap();

        let fields1: Vec<i32> = (0..n0)
            .map(|i| match i % 5 {
                0 => 3,
                1 => -2,
                2 => 0,
                3 => 4,
                _ => -5,
            })
            .collect();
        let weighted_edges1: Vec<(u32, u32, i32)> = edges0
            .into_iter()
            .enumerate()
            .map(|(k, (u, v, w))| (u, v, w * (1 + (k as i32 % 3))))
            .collect();
        let g_with_field = Graph::from_edges_and_fields(n0, weighted_edges1, fields1).unwrap();

        for g in [g_no_field, g_with_field] {
            let vc = VertexColoring::compute(&g);
            let prof = GraphProfile::analyze(&g, &vc);
            let cfg = SolveConfig {
                kernel: KernelKind::S1,
                s3_dynamics: S3Dynamics::Auto,
                replicas: 16,
                sweeps: 128,
                warmup_sweeps: 64,
                interval: 64,
                alpha_deg: 2.5,
                temperature: 0.9,
                temp_final: None,
                quench: false,
                no_rgcx: false,
                s3_random_cuts: 4,
                pair_schedule: PairSchedule::Butterfly2,
                certify_torus: false,
                certify_attempts: 1,
                warm_start_mwpm: false,
                warm_start_jitter_deg: 15.0,
                warm_start_random_frac: 0.5,
                kw_windows: 0,
                enable_rcm_reorder: false,
            };

            let rep_without = run_solve_batch(
                g.clone(),
                vc.clone(),
                prof.clone(),
                cfg.clone(),
                BatchRunOptions {
                    trials: 2,
                    seed: 17,
                    cores: 2,
                    parallel_mode: ParallelMode::Inside,
                    target_cut: None,
                    stop_on_target: false,
                    emit_spins: false,
                },
            )
            .unwrap();

            let rep_with = run_solve_batch(
                g.clone(),
                vc,
                prof,
                cfg,
                BatchRunOptions {
                    trials: 2,
                    seed: 17,
                    cores: 2,
                    parallel_mode: ParallelMode::Inside,
                    target_cut: None,
                    stop_on_target: false,
                    emit_spins: true,
                },
            )
            .unwrap();

            assert_eq!(rep_without.best_cut, rep_with.best_cut);
            assert_eq!(rep_without.best_ising_energy, rep_with.best_ising_energy);
            assert_eq!(rep_without.trial_records.len(), 2);
            assert_eq!(rep_with.trial_records.len(), 2);

            let json_without = serde_json::to_string(&rep_without).unwrap();
            assert!(!json_without.contains("best_spins"));
            let json_with = serde_json::to_string(&rep_with).unwrap();
            assert!(json_with.contains("best_spins"));

            let mut best_eval_cut = i64::MIN;
            let mut best_eval_ising = i64::MAX;
            for (tr0, tr1) in rep_without
                .trial_records
                .iter()
                .zip(rep_with.trial_records.iter())
            {
                assert_eq!(tr0.best_cut, tr1.best_cut);
                assert_eq!(tr0.state_fingerprint, tr1.state_fingerprint);
                assert!(tr0.best_spins.is_none());
                let spin_str = tr1.best_spins.as_ref().expect("best_spins present");
                let (eval_cut, eval_ising) = eval_spin_string(&g, spin_str);
                assert_eq!(eval_cut, tr1.best_cut);
                assert_eq!(eval_ising, g.ising_energy_from_objective(tr1.best_cut));
                if eval_cut > best_eval_cut {
                    best_eval_cut = eval_cut;
                }
                if eval_ising < best_eval_ising {
                    best_eval_ising = eval_ising;
                }
            }
            assert_eq!(best_eval_cut, rep_with.best_cut);
            assert_eq!(best_eval_ising, rep_with.best_ising_energy);
        }
    }

    #[test]
    fn sa_cooling_and_quench_reach_local_minimum_and_report_honest_executed_kernel() {
        let assert_local_min = |g: &Graph, bits: &[u64]| {
            let base_e = g.ising_energy_from_objective(g.calculate_cut_bits(bits));
            let mut trial = bits.to_vec();
            for u in 0..g.num_nodes() {
                trial[u >> 6] ^= 1u64 << (u & 63);
                let flipped_e = g.ising_energy_from_objective(g.calculate_cut_bits(&trial));
                assert!(
                    flipped_e >= base_e,
                    "vertex {} flip lowered Ising energy from {} to {}",
                    u,
                    base_e,
                    flipped_e
                );
                trial[u >> 6] ^= 1u64 << (u & 63);
            }
        };

        let (n, edges) = generate_torus_edges(TorusDim::D2, 8, 53).unwrap();
        let g_torus = Graph::from_edges(n, edges.clone()).unwrap();
        let vc_torus = VertexColoring::compute(&g_torus);
        let prof_torus = GraphProfile::analyze(&g_torus, &vc_torus);

        let cfg_metro_msc = SolveConfig {
            kernel: KernelKind::MetropolisMsc,
            s3_dynamics: S3Dynamics::Auto,
            replicas: 64,
            sweeps: 64,
            warmup_sweeps: 32,
            interval: 32,
            alpha_deg: 1.5,
            temperature: 0.46,
            temp_final: None,
            quench: false,
            no_rgcx: false,
            s3_random_cuts: 4,
            pair_schedule: PairSchedule::Butterfly2,
            certify_torus: false,
            certify_attempts: 1,
            warm_start_mwpm: false,
            warm_start_jitter_deg: 15.0,
            warm_start_random_frac: 0.5,
            kw_windows: 0,
            enable_rcm_reorder: false,
        };
        let rep_msc = run_solve_batch(
            g_torus.clone(),
            vc_torus.clone(),
            prof_torus.clone(),
            cfg_metro_msc.clone(),
            BatchRunOptions {
                trials: 1,
                seed: 11,
                cores: 1,
                parallel_mode: ParallelMode::Inside,
                target_cut: None,
                stop_on_target: false,
                emit_spins: false,
            },
        )
        .unwrap();
        assert_eq!(rep_msc.executed_kernel, "metropolis-msc");

        let mut cfg_sa_msc = cfg_metro_msc;
        cfg_sa_msc.temperature = 4.0;
        cfg_sa_msc.temp_final = Some(0.2);
        cfg_sa_msc.quench = true;
        let prep_msc = PreparedSolver::build(
            g_torus.clone(),
            vc_torus.clone(),
            prof_torus.clone(),
            KernelKind::MetropolisMsc,
            None,
        )
        .unwrap();
        assert_eq!(prep_msc.executed_kernel_name(&cfg_sa_msc), "sa-msc-64way");
        let seq_msc = run_single_trial(&prep_msc, &cfg_sa_msc, 0, 11, None, false, false).unwrap();
        let par_msc = run_single_trial(&prep_msc, &cfg_sa_msc, 0, 11, None, false, true).unwrap();
        assert_eq!(seq_msc.best_cut, par_msc.best_cut);
        assert_eq!(seq_msc.best_bits, par_msc.best_bits);
        assert_eq!(seq_msc.state_fingerprint, par_msc.state_fingerprint);
        assert_eq!(seq_msc.best_cut, g_torus.calculate_cut_bits(&seq_msc.best_bits));
        assert_local_min(&g_torus, &seq_msc.best_bits);

        let fields: Vec<i32> = (0..n).map(|i| ((i as i32 % 5) - 2) * 2).collect();
        let g_field = Graph::from_edges_and_fields(n, edges, fields).unwrap();
        let vc_field = VertexColoring::compute(&g_field);
        let prof_field = GraphProfile::analyze(&g_field, &vc_field);

        let cfg_metro_scalar = SolveConfig {
            kernel: KernelKind::MetropolisMsc,
            s3_dynamics: S3Dynamics::Auto,
            replicas: 64,
            sweeps: 128,
            warmup_sweeps: 64,
            interval: 64,
            alpha_deg: 1.5,
            temperature: 8.0,
            temp_final: None,
            quench: false,
            no_rgcx: true,
            s3_random_cuts: 4,
            pair_schedule: PairSchedule::Butterfly2,
            certify_torus: false,
            certify_attempts: 1,
            warm_start_mwpm: false,
            warm_start_jitter_deg: 15.0,
            warm_start_random_frac: 0.5,
            kw_windows: 0,
            enable_rcm_reorder: false,
        };
        let rep_scalar = run_solve_batch(
            g_field.clone(),
            vc_field.clone(),
            prof_field.clone(),
            cfg_metro_scalar.clone(),
            BatchRunOptions {
                trials: 1,
                seed: 23,
                cores: 1,
                parallel_mode: ParallelMode::Inside,
                target_cut: None,
                stop_on_target: false,
                emit_spins: false,
            },
        )
        .unwrap();
        assert_eq!(rep_scalar.executed_kernel, "metropolis-csr-scalar");

        let mut cfg_sa_scalar = cfg_metro_scalar;
        cfg_sa_scalar.temp_final = Some(0.2);
        cfg_sa_scalar.quench = true;
        let rep_sa_scalar = run_solve_batch(
            g_field.clone(),
            vc_field.clone(),
            prof_field.clone(),
            cfg_sa_scalar.clone(),
            BatchRunOptions {
                trials: 1,
                seed: 23,
                cores: 1,
                parallel_mode: ParallelMode::Inside,
                target_cut: None,
                stop_on_target: false,
                emit_spins: false,
            },
        )
        .unwrap();
        assert_eq!(rep_sa_scalar.executed_kernel, "sa-csr-scalar");
        assert!(rep_sa_scalar.best_cut > rep_scalar.best_cut);

        let prep_scalar = PreparedSolver::build(
            g_field.clone(),
            vc_field,
            prof_field,
            KernelKind::MetropolisMsc,
            None,
        )
        .unwrap();
        let seq_s = run_single_trial(&prep_scalar, &cfg_sa_scalar, 0, 23, None, false, false).unwrap();
        let par_s = run_single_trial(&prep_scalar, &cfg_sa_scalar, 0, 23, None, false, true).unwrap();
        assert_eq!(seq_s.best_cut, par_s.best_cut);
        assert_eq!(seq_s.best_bits, par_s.best_bits);
        assert_eq!(seq_s.state_fingerprint, par_s.state_fingerprint);
        assert_eq!(seq_s.best_cut, g_field.calculate_cut_bits(&seq_s.best_bits));
        assert_local_min(&g_field, &seq_s.best_bits);
    }

    #[test]
    fn with_kw_seed_on_field_graph_preserves_exact_spin_bits_without_inversion() {
        let n = 16usize;
        let edges: Vec<(u32, u32, i32)> = (0..n)
            .map(|i| (i as u32, ((i + 1) % n) as u32, 1))
            .collect();
        let seed_word = 0b1011_0100_1101_0010u64;
        let fields: Vec<i32> = (0..n)
            .map(|i| {
                if ((seed_word >> i) & 1) != 0 {
                    -50
                } else {
                    50
                }
            })
            .collect();
        let g = Graph::from_edges_and_fields(n, edges, fields).unwrap();
        assert!(g.has_fields());

        let seed_bits = vec![seed_word];
        let seed_cut = g.calculate_cut_bits(&seed_bits);
        let inv_cut = g.calculate_cut_bits(&[(!seed_word) & g.last_word_mask()]);
        assert!(seed_cut > inv_cut + 1000);

        let vc = VertexColoring::compute(&g);
        let prof = GraphProfile::analyze(&g, &vc);
        let prep = PreparedSolver::build(g.clone(), vc, prof, KernelKind::S1, None)
            .unwrap()
            .with_kw_seed(Some(seed_bits.clone()));
        let cfg = SolveConfig {
            kernel: KernelKind::S1,
            s3_dynamics: S3Dynamics::Auto,
            replicas: 8,
            sweeps: 2,
            warmup_sweeps: 2,
            interval: 2,
            alpha_deg: 0.05,
            temperature: 0.46,
            temp_final: None,
            quench: false,
            no_rgcx: true,
            s3_random_cuts: 4,
            pair_schedule: PairSchedule::Butterfly2,
            certify_torus: false,
            certify_attempts: 1,
            warm_start_mwpm: false,
            warm_start_jitter_deg: 15.0,
            warm_start_random_frac: 0.5,
            kw_windows: 0,
            enable_rcm_reorder: false,
        };
        let res = run_single_trial(&prep, &cfg, 0, 99, None, false, false).unwrap();
        assert_eq!(res.checkpoints.len(), 1);
        assert_eq!(res.checkpoints[0].best_cut_post_dynamics, seed_cut);
        assert_eq!(res.best_cut, seed_cut);
        assert_eq!(res.best_bits, seed_bits);
    }

    #[test]
    fn no_rgcx_executes_zero_rgcx_passes_across_all_kernels() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 6, 61).unwrap();
        let g_torus = Graph::from_edges(n, edges.clone()).unwrap();
        let fields: Vec<i32> = (0..n).map(|i| if i % 2 == 0 { 1 } else { -1 }).collect();
        let g_field = Graph::from_edges_and_fields(n, edges, fields).unwrap();

        let cases = [
            (g_torus.clone(), KernelKind::S1, 16usize, "s1"),
            (g_torus.clone(), KernelKind::S3, 8usize, "s3-f32-projective"),
            (
                g_torus,
                KernelKind::MetropolisMsc,
                64usize,
                "metropolis-msc",
            ),
            (
                g_field,
                KernelKind::MetropolisMsc,
                64usize,
                "metropolis-csr-scalar",
            ),
        ];

        for (g, kernel, replicas, expected_exec) in cases {
            let vc = VertexColoring::compute(&g);
            let prof = GraphProfile::analyze(&g, &vc);
            let cfg = SolveConfig {
                kernel,
                s3_dynamics: S3Dynamics::Auto,
                replicas,
                sweeps: 128,
                warmup_sweeps: 32,
                interval: 32,
                alpha_deg: 2.0,
                temperature: 0.9,
                temp_final: None,
                quench: false,
                no_rgcx: true,
                s3_random_cuts: 4,
                pair_schedule: PairSchedule::Butterfly2,
                certify_torus: false,
                certify_attempts: 1,
                warm_start_mwpm: false,
                warm_start_jitter_deg: 15.0,
                warm_start_random_frac: 0.5,
                kw_windows: 0,
                enable_rcm_reorder: false,
            };
            let rep = run_solve_batch(
                g.clone(),
                vc,
                prof,
                cfg,
                BatchRunOptions {
                    trials: 2,
                    seed: 5,
                    cores: 1,
                    parallel_mode: ParallelMode::Inside,
                    target_cut: None,
                    stop_on_target: false,
                    emit_spins: true,
                },
            )
            .unwrap();
            assert_eq!(rep.executed_kernel, expected_exec);
            assert_eq!(rep.rgcx_pct, 0.0);
            assert_eq!(rep.mean_clusters_per_pair, 0.0);
            for tr in &rep.trial_records {
                assert_eq!(tr.rgcx_calls, 0);
                assert_eq!(tr.rgcx_s, 0.0);
            }
        }
    }

    #[cfg(feature = "torus-cert")]
    #[test]
    fn kw_seed_never_regresses_below_kw_best_cut_across_all_four_kernels() {
        let find_non_certified_torus = |length: usize| -> (Graph, u64, i64, Vec<u64>) {
            for seed in 1u64..=64 {
                let (n, edges) = generate_torus_edges(TorusDim::D2, length, seed).unwrap();
                let g = Graph::from_edges(n, edges).unwrap();
                if let Some((dec, repair)) = certify_torus_graph(&g, 1, seed, true).unwrap() {
                    if !dec.has_direct_witness {
                        let kw = solve_kw_from_repair(&g, &repair, 1).unwrap();
                        if !kw.certified_optimal {
                            return (g, seed, kw.best_cut, kw.best_bits);
                        }
                    }
                }
            }
            panic!(
                "failed to find non-certified L={} torus with kw_windows=1",
                length
            );
        };

        let (g_even, seed_even, kw_cut_even, kw_bits_even) = find_non_certified_torus(12);
        let vc_even = VertexColoring::compute(&g_even);
        let prof_even = GraphProfile::analyze(&g_even, &vc_even);

        for (kernel, replicas, expected_exec) in [
            (KernelKind::S1, 16usize, "s1"),
            (KernelKind::S3, 8usize, "s3-f32-projective"),
            (KernelKind::MetropolisMsc, 64usize, "metropolis-msc"),
        ] {
            let mut cfg = SolveConfig::auto_for(&prof_even, true);
            cfg.kernel = kernel;
            cfg.replicas = replicas;
            cfg.sweeps = 8;
            cfg.warmup_sweeps = 8;
            cfg.interval = 8;
            cfg.alpha_deg = 60.0;
            cfg.temperature = 25.0;
            cfg.temp_final = None;
            cfg.quench = false;
            cfg.no_rgcx = true;
            cfg.warm_start_mwpm = false;
            cfg.kw_windows = 1;

            let rep = run_solve_batch(
                g_even.clone(),
                vc_even.clone(),
                prof_even.clone(),
                cfg.clone(),
                BatchRunOptions {
                    trials: 1,
                    seed: seed_even,
                    cores: 1,
                    parallel_mode: ParallelMode::Inside,
                    target_cut: None,
                    stop_on_target: false,
                    emit_spins: false,
                },
            )
            .unwrap();
            let cert = rep.certification.as_ref().unwrap();
            assert!(!cert.certified_direct);
            assert!(!cert.kw_certified);
            assert_eq!(rep.executed_kernel, expected_exec);
            assert_eq!(cert.kw_best_cut, Some(kw_cut_even));
            assert!(
                rep.best_cut >= kw_cut_even,
                "kernel {} returned best_cut {} < kw_best_cut {}",
                expected_exec,
                rep.best_cut,
                kw_cut_even
            );

            let prep = PreparedSolver::build(
                g_even.clone(),
                vc_even.clone(),
                prof_even.clone(),
                kernel,
                None,
            )
            .unwrap()
            .with_kw_seed(Some(kw_bits_even.clone()));
            let seq = run_single_trial(&prep, &cfg, 0, seed_even, None, false, false).unwrap();
            let par = run_single_trial(&prep, &cfg, 0, seed_even, None, false, true).unwrap();
            assert_eq!(seq.best_cut, par.best_cut);
            assert_eq!(seq.best_bits, par.best_bits);
            assert_eq!(seq.state_fingerprint, par.state_fingerprint);
            assert!(seq.best_cut >= kw_cut_even);
        }

        let (g_odd, seed_odd, kw_cut_odd, kw_bits_odd) = find_non_certified_torus(9);
        let vc_odd = VertexColoring::compute(&g_odd);
        let prof_odd = GraphProfile::analyze(&g_odd, &vc_odd);
        let mut cfg_sa = SolveConfig::auto_for(&prof_odd, true);
        cfg_sa.kernel = KernelKind::MetropolisMsc;
        cfg_sa.replicas = 64;
        cfg_sa.sweeps = 8;
        cfg_sa.warmup_sweeps = 8;
        cfg_sa.interval = 8;
        cfg_sa.temperature = 25.0;
        cfg_sa.temp_final = Some(10.0);
        cfg_sa.quench = false;
        cfg_sa.no_rgcx = true;
        cfg_sa.warm_start_mwpm = false;
        cfg_sa.kw_windows = 1;

        let rep_sa = run_solve_batch(
            g_odd.clone(),
            vc_odd.clone(),
            prof_odd.clone(),
            cfg_sa.clone(),
            BatchRunOptions {
                trials: 1,
                seed: seed_odd,
                cores: 1,
                parallel_mode: ParallelMode::Inside,
                target_cut: None,
                stop_on_target: false,
                emit_spins: false,
            },
        )
        .unwrap();
        let cert_sa = rep_sa.certification.as_ref().unwrap();
        assert!(!cert_sa.certified_direct);
        assert!(!cert_sa.kw_certified);
        assert_eq!(rep_sa.executed_kernel, "sa-csr-scalar");
        assert_eq!(cert_sa.kw_best_cut, Some(kw_cut_odd));
        assert!(
            rep_sa.best_cut >= kw_cut_odd,
            "kernel sa-csr-scalar returned best_cut {} < kw_best_cut {}",
            rep_sa.best_cut,
            kw_cut_odd
        );

        let prep_sa = PreparedSolver::build(
            g_odd,
            vc_odd,
            prof_odd,
            KernelKind::MetropolisMsc,
            None,
        )
        .unwrap()
        .with_kw_seed(Some(kw_bits_odd));
        let seq_sa = run_single_trial(&prep_sa, &cfg_sa, 0, seed_odd, None, false, false).unwrap();
        let par_sa = run_single_trial(&prep_sa, &cfg_sa, 0, seed_odd, None, false, true).unwrap();
        assert_eq!(seq_sa.best_cut, par_sa.best_cut);
        assert_eq!(seq_sa.best_bits, par_sa.best_bits);
        assert_eq!(seq_sa.state_fingerprint, par_sa.state_fingerprint);
        assert!(seq_sa.best_cut >= kw_cut_odd);
    }

    #[test]
    fn sa_quench_defers_until_final_checkpoint_with_rgcx() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 8, 71).unwrap();
        let g_torus = Graph::from_edges(n, edges.clone()).unwrap();
        let fields: Vec<i32> = (0..n).map(|i| ((i as i32 % 5) - 2) * 2).collect();
        let g_field = Graph::from_edges_and_fields(n, edges, fields).unwrap();

        for (g, expected_exec) in [
            (g_torus, "sa-msc-64way"),
            (g_field, "sa-csr-scalar"),
        ] {
            let vc = VertexColoring::compute(&g);
            let prof = GraphProfile::analyze(&g, &vc);
            let prep = PreparedSolver::build(
                g.clone(),
                vc,
                prof,
                KernelKind::MetropolisMsc,
                None,
            )
            .unwrap();
            let base_cfg = SolveConfig {
                kernel: KernelKind::MetropolisMsc,
                s3_dynamics: S3Dynamics::Auto,
                replicas: 64,
                sweeps: 128,
                warmup_sweeps: 32,
                interval: 32,
                alpha_deg: 1.5,
                temperature: 6.0,
                temp_final: Some(0.3),
                quench: false,
                no_rgcx: false,
                s3_random_cuts: 4,
                pair_schedule: PairSchedule::Butterfly2,
                certify_torus: false,
                certify_attempts: 1,
                warm_start_mwpm: false,
                warm_start_jitter_deg: 15.0,
                warm_start_random_frac: 0.5,
                kw_windows: 0,
                enable_rcm_reorder: false,
            };
            assert_eq!(prep.executed_kernel_name(&base_cfg), expected_exec);
            let mut quench_cfg = base_cfg.clone();
            quench_cfg.quench = true;

            let r_no_q = run_single_trial(&prep, &base_cfg, 0, 19, None, false, false).unwrap();
            let r_q = run_single_trial(&prep, &quench_cfg, 0, 19, None, false, false).unwrap();
            assert_eq!(r_no_q.checkpoints.len(), 4);
            assert_eq!(r_q.checkpoints.len(), 4);
            for c in 0..3 {
                assert_eq!(r_no_q.checkpoints[c].sweep, r_q.checkpoints[c].sweep);
                assert_eq!(
                    r_no_q.checkpoints[c].best_cut_post_dynamics,
                    r_q.checkpoints[c].best_cut_post_dynamics
                );
                assert_eq!(
                    r_no_q.checkpoints[c].best_cut_post_rgcx,
                    r_q.checkpoints[c].best_cut_post_rgcx
                );
            }
            assert!(r_q.best_cut >= r_no_q.best_cut);
            let base_e = g.ising_energy_from_objective(g.calculate_cut_bits(&r_q.best_bits));
            let mut trial = r_q.best_bits.clone();
            for u in 0..g.num_nodes() {
                trial[u >> 6] ^= 1u64 << (u & 63);
                let flipped_e = g.ising_energy_from_objective(g.calculate_cut_bits(&trial));
                assert!(flipped_e >= base_e);
                trial[u >> 6] ^= 1u64 << (u & 63);
            }
        }
    }

    #[test]
    fn s3_r16_uses_f32_w8_projective_improves_cut_and_matches_exact_bits() {
        let (n, raw_edges) = generate_torus_edges(TorusDim::D2, 8, 91).unwrap();
        let weighted_edges: Vec<(u32, u32, i32)> = raw_edges
            .iter()
            .enumerate()
            .map(|(k, &(u, v, w))| (u, v, w * if k % 3 == 0 { 2 } else { 1 }))
            .collect();
        let g_weighted = Graph::from_edges(n, weighted_edges).unwrap();
        let g_torus = Graph::from_edges(n, raw_edges).unwrap();

        for g in [g_weighted, g_torus] {
            let vc = VertexColoring::compute(&g);
            let prof = GraphProfile::analyze(&g, &vc);
            let mut cfg = SolveConfig::auto_for(&prof, false);
            cfg.kernel = KernelKind::S3;
            cfg.replicas = 16;
            cfg.sweeps = 128;
            cfg.warmup_sweeps = 32;
            cfg.interval = 32;
            cfg.alpha_deg = 2.0;
            cfg.enable_rcm_reorder = false;

            let prep = PreparedSolver::build_with_rcm(
                g.clone(),
                vc.clone(),
                prof.clone(),
                KernelKind::S3,
                None,
                false,
            )
            .unwrap();
            let seq = run_single_trial(&prep, &cfg, 0, 13, None, false, false).unwrap();
            let par = run_single_trial(&prep, &cfg, 0, 13, None, false, true).unwrap();
            assert_eq!(seq.best_cut, par.best_cut);
            assert_eq!(seq.best_bits, par.best_bits);
            assert_eq!(seq.state_fingerprint, par.state_fingerprint);
            assert_eq!(seq.best_cut, g.calculate_cut_bits(&seq.best_bits));
            let zero_cut = g.calculate_cut_bits(&vec![0u64; g.num_words()]);
            assert!(seq.best_cut > zero_cut);
            assert!(
                seq.checkpoints.last().unwrap().best_cut_post_rgcx
                    >= seq.checkpoints[0].best_cut_post_dynamics
            );

            let mut cfg_no_rgcx = cfg.clone();
            cfg_no_rgcx.no_rgcx = true;
            cfg_no_rgcx.sweeps = 32;
            let trial_proj = run_single_trial(&prep, &cfg_no_rgcx, 0, 13, None, false, false).unwrap();
            let direct_proj = crate::s3::solve_s3_f32_w8(
                &g,
                &vc,
                &crate::s3::S3FastConfig {
                    replicas: 16,
                    sweeps: 32,
                    warmup_sweeps: 32,
                    interval: 32,
                    alpha_deg: 2.0,
                    retraction: S3RetractionMode::Projective,
                    no_rgcx: true,
                    pair_schedule: PairSchedule::Butterfly2,
                    s3_random_cuts: cfg.s3_random_cuts,
                    seed: 13,
                    cores: 1,
                },
            )
            .unwrap();
            assert_eq!(trial_proj.best_cut, direct_proj.best_cut);
            assert_eq!(trial_proj.best_bits, direct_proj.best_bits);

            let batch = run_solve_batch(
                g.clone(),
                vc.clone(),
                prof.clone(),
                cfg.clone(),
                BatchRunOptions {
                    trials: 1,
                    seed: 13,
                    cores: 2,
                    parallel_mode: ParallelMode::Inside,
                    target_cut: None,
                    stop_on_target: false,
                    emit_spins: false,
                },
            )
            .unwrap();
            assert_eq!(batch.executed_kernel, "s3-f32-projective");
            assert_eq!(batch.resolved_s3_dynamics, Some(S3Dynamics::F32Projective));
            assert_eq!(batch.best_cut, seq.best_cut);

            let mut cfg_r4 = cfg;
            cfg_r4.replicas = 4;
            let res_r4 = run_single_trial(&prep, &cfg_r4, 0, 13, None, false, false).unwrap();
            assert_eq!(res_r4.best_cut, g.calculate_cut_bits(&res_r4.best_bits));
            assert!(res_r4.best_cut > zero_cut);
        }
    }

    #[test]
    fn finalize_certification_rejects_above_upper_bound_and_requires_exact_match() {
        let make_summary = || CertificationSummary {
            supported_torus: true,
            width: Some(8),
            height: Some(8),
            odd_faces: Some(4),
            upper_bound: Some(32),
            attempts_requested: 1,
            attempts_run: 1,
            certify_time_s: 0.0,
            certified_direct: false,
            certified_optimal: false,
            outcome: CertificationOutcome::NotCertified,
            optimality_gap: None,
            first_feasible_try: None,
            winding: Some([true, false]),
            warm_start_used: false,
            warm_start_replicas: 0,
            kw_windows_requested: 0,
            kw_windows_run: 0,
            kw_time_s: 0.0,
            kw_init_cut: None,
            kw_best_cut: None,
            kw_certified: false,
        };

        let mut cs_over = make_summary();
        let err = finalize_certification_from_best_cut(&mut cs_over, 33).unwrap_err();
        assert!(err.contains("invariant violation"), "unexpected err: {}", err);

        let mut cs_eq = make_summary();
        finalize_certification_from_best_cut(&mut cs_eq, 32).unwrap();
        assert!(cs_eq.certified_optimal);
        assert_eq!(cs_eq.optimality_gap, Some(0));
        assert_eq!(cs_eq.outcome, CertificationOutcome::CertifiedByHeuristic);

        let mut cs_under = make_summary();
        finalize_certification_from_best_cut(&mut cs_under, 30).unwrap();
        assert!(!cs_under.certified_optimal);
        assert_eq!(cs_under.optimality_gap, Some(2));
        assert_eq!(cs_under.outcome, CertificationOutcome::NotCertified);
    }

    #[cfg(feature = "torus-cert")]
    #[test]
    fn small_3x3_nondirect_torus_evaluates_seam_without_kw_dim_error() {
        for seed in 1u64..=64 {
            let (n, edges) = generate_torus_edges(TorusDim::D2, 3, seed).unwrap();
            let g = Graph::from_edges(n, edges).unwrap();
            if let Some((dec, _)) = certify_torus_graph(&g, 1, seed, true).unwrap() {
                if !dec.has_direct_witness {
                    let vc = VertexColoring::compute(&g);
                    let prof = GraphProfile::analyze(&g, &vc);
                    let mut cfg = SolveConfig::auto_for(&prof, true);
                    cfg.replicas = 16;
                    cfg.sweeps = 8;
                    cfg.warmup_sweeps = 8;
                    cfg.interval = 8;
                    cfg.kw_windows = 2;
                    let rep = run_solve_batch(
                        g,
                        vc,
                        prof,
                        cfg,
                        BatchRunOptions {
                            trials: 1,
                            seed,
                            cores: 1,
                            parallel_mode: ParallelMode::Inside,
                            target_cut: None,
                            stop_on_target: false,
                            emit_spins: false,
                        },
                    )
                    .unwrap();
                    let cert = rep.certification.as_ref().unwrap();
                    assert_eq!(cert.kw_windows_run, 0);
                    assert!(cert.kw_init_cut.is_some());
                    assert!(cert.kw_best_cut.is_some());
                    if cert.kw_best_cut == cert.upper_bound {
                        assert_eq!(rep.executed_kernel, "cert-seam");
                        assert_eq!(cert.outcome, CertificationOutcome::CertifiedSeam);
                        assert!(cert.certified_optimal);
                        assert_eq!(rep.trials, 0);
                        assert!(rep.hit_statistics.is_none());
                    }
                    return;
                }
            }
        }
        panic!("failed to find non-direct 3x3 torus");
    }

    #[cfg(feature = "torus-cert")]
    #[test]
    fn general_metropolis_warm_start_and_kw_seed_cut_cache_parity() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 7, 17).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        let (dec, repair) = certify_torus_graph(&g, 1, 17, true).unwrap().unwrap();
        let vc = VertexColoring::compute(&g);
        let prof = GraphProfile::analyze(&g, &vc);
        let kw_bits = project_mwpm_seam_spins(&repair, 2, 3);
        let kw_cut = g.calculate_cut_bits(&kw_bits);

        let eager_init_ref = |prepared: &PreparedSolver,
                              cfg: &SolveConfig,
                              seed: u64|
         -> Vec<RgcxReplica<()>> {
            let graph = &prepared.graph;
            let r = cfg.replicas;
            let num_words = graph.num_words();
            let last_mask = graph.last_word_mask();
            let mut replicas: Vec<RgcxReplica<()>> = (0..r)
                .map(|idx| {
                    let mut rng = FastXoshiro256Pp::seed_from_u64(seed.wrapping_add(idx as u64));
                    let mut bits = vec![0u64; num_words];
                    for w in &mut bits {
                        *w = rng.next_u64();
                    }
                    if let Some(last) = bits.last_mut() {
                        *last &= last_mask;
                    }
                    let cut = graph.calculate_cut_bits(&bits);
                    RgcxReplica::new(bits, cut, ())
                })
                .collect();
            if cfg.warm_start_mwpm {
                if let Some(rep) = prepared.torus_repair.as_ref() {
                    let rand_frac = cfg.warm_start_random_frac.clamp(0.0, 1.0);
                    let n_warm = (((1.0 - rand_frac) * (r as f64)).round() as usize).min(r);
                    for (idx, replica) in replicas[..n_warm].iter_mut().enumerate() {
                        let (sx, sy) = warm_start_seam_coords(
                            rep.width(),
                            rep.height(),
                            rep.winding(),
                            idx,
                            n_warm,
                        );
                        let raw_bits = project_mwpm_seam_spins(rep, sx, sy);
                        let bits = prepared.permute_old_bits_to_internal(&raw_bits);
                        let cut = graph.calculate_cut_bits(&bits);
                        replica.set_bits_and_cut(bits, cut);
                    }
                }
            }
            if let Some(kb) = prepared.kw_seed_bits() {
                let mut bits = kb.to_vec();
                if let Some(last) = bits.last_mut() {
                    *last &= last_mask;
                }
                let cut = graph.calculate_cut_bits(&bits);
                replicas[0].set_bits_and_cut(bits, cut);
            }
            replicas
        };

        let run_ref_trial = |prepared: &PreparedSolver,
                             cfg: &SolveConfig,
                             seed: u64|
         -> (i64, Vec<u64>, String) {
            let graph = &prepared.graph;
            let coloring = prepared.coloring().unwrap();
            let metro_graph = prepared.general_metro_graph().unwrap();
            let n = graph.num_nodes();
            let r = cfg.replicas;
            let num_words = graph.num_words();
            let mut replicas = eager_init_ref(prepared, cfg, seed);
            let mut rngs: Vec<FastXoshiro256Pp> = (0..r)
                .map(|idx| {
                    FastXoshiro256Pp::seed_from_u64(
                        seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            .wrapping_add(((idx as u64) + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                            ^ 0xD1B5_4A32_D192_ED03,
                    )
                })
                .collect();
            let mut best_cut = if let Some(kb) = prepared.kw_seed_bits() {
                let mut bits = kb.to_vec();
                if let Some(last) = bits.last_mut() {
                    *last &= graph.last_word_mask();
                }
                graph.calculate_cut_bits(&bits)
            } else {
                i64::MIN
            };
            let mut best_bits = if let Some(kb) = prepared.kw_seed_bits() {
                let mut bits = kb.to_vec();
                if let Some(last) = bits.last_mut() {
                    *last &= graph.last_word_mask();
                }
                bits
            } else {
                vec![0u64; num_words]
            };
            let mut engine: Option<RgcxEngine<()>> = None;
            let mut h_effs: Vec<Vec<i64>> = (0..r).map(|_| vec![0i64; n]).collect();
            let mut dirty = vec![true; r];
            let mut sweep = 0usize;
            let mut first_chunk = true;
            while sweep < cfg.sweeps {
                let step_len = if first_chunk {
                    first_chunk = false;
                    cfg.warmup_sweeps.max(cfg.interval).min(cfg.sweeps - sweep)
                } else {
                    cfg.interval.min(cfg.sweeps - sweep)
                };
                sweep += step_len;
                for idx in 0..r {
                    if dirty[idx] {
                        metro_graph.init_local_fields_with_graph(
                            graph,
                            replicas[idx].bits(),
                            &mut h_effs[idx],
                        );
                        dirty[idx] = false;
                    }
                    let delta = metro_graph.run_sweeps_with_fields_and_graph(
                        graph,
                        coloring,
                        replicas[idx].bits_mut(),
                        &mut h_effs[idx],
                        &mut rngs[idx],
                        cfg.temperature,
                        step_len,
                    );
                    replicas[idx].add_cut_delta(delta);
                }
                let (d_best, d_idx) = best_cut_and_idx(&replicas);
                if d_best > best_cut {
                    best_cut = d_best;
                    best_bits.clear();
                    best_bits.extend_from_slice(replicas[d_idx].bits());
                }
                let eng = engine.get_or_insert_with(|| RgcxEngine::new(graph, r, false));
                let (_ps, effects) = eng.run_pass(graph, &mut replicas, false, cfg.pair_schedule);
                for (idx, &effect) in effects.iter().enumerate() {
                    if effect.is_modified() {
                        dirty[idx] = true;
                    }
                }
                let (r_best, r_idx) = best_cut_and_idx(&replicas);
                if r_best > best_cut {
                    best_cut = r_best;
                    best_bits.clear();
                    best_bits.extend_from_slice(replicas[r_idx].bits());
                }
            }
            let best_orig = prepared.into_unpermuted_old_bits(best_bits);
            let cuts: Vec<i64> = replicas.iter().map(|rep| rep.cut()).collect();
            let fp = compute_state_fingerprint(best_cut, &cuts, &best_orig);
            (best_cut, best_orig, fp)
        };

        let prep_no_cut = PreparedSolver::build_with_rcm(
            g.clone(),
            vc.clone(),
            prof.clone(),
            KernelKind::MetropolisMsc,
            Some(repair.clone()),
            false,
        )
        .unwrap()
        .with_kw_seed(Some(kw_bits.clone()));
        let prep_with_cut = PreparedSolver::build_with_rcm(
            g.clone(),
            vc.clone(),
            prof.clone(),
            KernelKind::MetropolisMsc,
            Some(repair.clone()),
            false,
        )
        .unwrap()
        .with_kw_seed_and_cut(Some(kw_bits), Some(kw_cut));
        let prep_warm_no_kw = PreparedSolver::build_with_rcm(
            g.clone(),
            vc.clone(),
            prof.clone(),
            KernelKind::MetropolisMsc,
            Some(repair),
            false,
        )
        .unwrap();
        let prep_cold = PreparedSolver::build_with_rcm(
            g.clone(),
            vc,
            prof.clone(),
            KernelKind::MetropolisMsc,
            None,
            false,
        )
        .unwrap();

        for prep in [&prep_no_cut, &prep_with_cut, &prep_warm_no_kw, &prep_cold] {
            assert!(prep.general_metro_graph().is_some());
            assert!(prep.msc_graph().is_none());
        }
        assert_eq!(prep_no_cut.kw_seed_cut(), Some(kw_cut));
        assert_eq!(prep_with_cut.kw_seed_cut(), Some(kw_cut));
        assert_eq!(prep_warm_no_kw.kw_seed_cut(), None);
        assert_eq!(prep_cold.kw_seed_cut(), None);

        let mut base_cfg = SolveConfig::auto_for(&prof, false);
        base_cfg.kernel = KernelKind::MetropolisMsc;
        base_cfg.replicas = 8;
        base_cfg.sweeps = 16;
        base_cfg.interval = 4;
        base_cfg.warmup_sweeps = 4;
        base_cfg.temperature = 0.8;
        base_cfg.certify_torus = false;

        for &rand_frac in &[0.5_f64, 0.0_f64] {
            let mut cfg = base_cfg.clone();
            cfg.warm_start_mwpm = true;
            cfg.warm_start_random_frac = rand_frac;

            let (ref_kw_cut, ref_kw_bits, ref_kw_fp) = run_ref_trial(&prep_no_cut, &cfg, 99);
            let r_no_cut_seq = run_single_trial(&prep_no_cut, &cfg, 0, 99, None, false, false).unwrap();
            let r_no_cut_par = run_single_trial(&prep_no_cut, &cfg, 0, 99, None, false, true).unwrap();
            let r_with_cut_seq = run_single_trial(&prep_with_cut, &cfg, 0, 99, None, false, false).unwrap();
            let r_with_cut_par = run_single_trial(&prep_with_cut, &cfg, 0, 99, None, false, true).unwrap();
            for res in [&r_no_cut_seq, &r_no_cut_par, &r_with_cut_seq, &r_with_cut_par] {
                assert_eq!(res.best_cut, ref_kw_cut);
                assert_eq!(res.best_bits, ref_kw_bits);
                assert_eq!(res.state_fingerprint, ref_kw_fp);
                assert!(res.best_cut >= kw_cut);
                assert!(res.best_cut <= dec.upper_bound);
                assert_eq!(res.best_cut, g.calculate_cut_bits(&res.best_bits));
            }

            let (ref_w_cut, ref_w_bits, ref_w_fp) = run_ref_trial(&prep_warm_no_kw, &cfg, 99);
            let r_w_seq = run_single_trial(&prep_warm_no_kw, &cfg, 0, 99, None, false, false).unwrap();
            let r_w_par = run_single_trial(&prep_warm_no_kw, &cfg, 0, 99, None, false, true).unwrap();
            for res in [&r_w_seq, &r_w_par] {
                assert_eq!(res.best_cut, ref_w_cut);
                assert_eq!(res.best_bits, ref_w_bits);
                assert_eq!(res.state_fingerprint, ref_w_fp);
                assert_eq!(res.best_cut, g.calculate_cut_bits(&res.best_bits));
            }
        }

        let mut cfg_cold = base_cfg;
        cfg_cold.warm_start_mwpm = false;
        let (ref_c_cut, ref_c_bits, ref_c_fp) = run_ref_trial(&prep_cold, &cfg_cold, 99);
        let r_cold_seq = run_single_trial(&prep_cold, &cfg_cold, 0, 99, None, false, false).unwrap();
        let r_cold_par = run_single_trial(&prep_cold, &cfg_cold, 0, 99, None, false, true).unwrap();
        for res in [&r_cold_seq, &r_cold_par] {
            assert_eq!(res.best_cut, ref_c_cut);
            assert_eq!(res.best_bits, ref_c_bits);
            assert_eq!(res.state_fingerprint, ref_c_fp);
            assert_eq!(res.best_cut, g.calculate_cut_bits(&res.best_bits));
        }
    }

    #[cfg(not(feature = "torus-cert"))]
    #[test]
    fn run_solve_batch_skips_certification_when_torus_cert_feature_disabled() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 8, 17).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        let vc = VertexColoring::compute(&g);
        let prof = GraphProfile::analyze(&g, &vc);
        let mut cfg = SolveConfig::auto_for(&prof, true);
        cfg.replicas = 8;
        cfg.sweeps = 16;
        cfg.warmup_sweeps = 8;
        cfg.interval = 8;
        cfg.certify_torus = true;
        cfg.warm_start_mwpm = true;
        cfg.kw_windows = 4;
        let rep = run_solve_batch(
            g,
            vc,
            prof,
            cfg,
            BatchRunOptions {
                trials: 1,
                seed: 17,
                cores: 1,
                parallel_mode: ParallelMode::Inside,
                target_cut: None,
                stop_on_target: false,
                emit_spins: false,
            },
        )
        .unwrap();
        assert!(rep.certification.is_none());
        assert!(!rep.config.certify_torus);
        assert!(!rep.config.warm_start_mwpm);
        assert_eq!(rep.config.kw_windows, 0);
    }

use super::profile::*;
    use crate::graph::{Graph, VertexColoring};
    use crate::graph::{generate_torus_edges, TorusDim};

    #[test]
    fn auto_router_selects_expected_configs() {
        let (n2, e2) = generate_torus_edges(TorusDim::D2, 40, 1).unwrap();
        let g2 = Graph::from_edges(n2, e2).unwrap();
        let vc2 = VertexColoring::compute(&g2);
        let p2 = GraphProfile::analyze(&g2, &vc2);
        assert!(matches!(
            p2.topology,
            TopologyClass::SignedTorus2D {
                width: 40,
                height: 40
            }
        ));
        let c2 = SolveConfig::auto_for(&p2, true);
        assert_eq!(c2.kernel, KernelKind::S1);
        assert_eq!(c2.replicas, 64);
        assert_eq!(c2.interval, 64);
        assert_eq!(c2.warmup_sweeps, 64);
        assert_eq!(c2.alpha_deg, 3.5);
        assert!(c2.certify_torus);
        assert!(c2.warm_start_mwpm);
        assert_eq!(c2.warm_start_jitter_deg, 5.0);
        assert_eq!(c2.warm_start_random_frac, 0.50);

        let c2_nc = SolveConfig::auto_for(&p2, false);
        assert_eq!(c2_nc.warmup_sweeps, 256);
        assert_eq!(c2_nc.alpha_deg, 1.5);
        assert!(!c2_nc.certify_torus);
        assert!(!c2_nc.warm_start_mwpm);
        assert_eq!(c2_nc.warm_start_jitter_deg, 5.0);

        let (n3, e3) = generate_torus_edges(TorusDim::D3, 6, 1).unwrap();
        let g3 = Graph::from_edges(n3, e3).unwrap();
        let vc3 = VertexColoring::compute(&g3);
        let p3 = GraphProfile::analyze(&g3, &vc3);
        assert_eq!(p3.topology, TopologyClass::Bipartite3D);
        let c3 = SolveConfig::auto_for(&p3, true);
        assert_eq!(c3.kernel, KernelKind::S1);
        assert_eq!(c3.replicas, 64);
        assert_eq!(c3.interval, 128);
        assert_eq!(c3.warmup_sweeps, 256);
        assert_eq!(c3.alpha_deg, 7.0);
        assert_eq!(c3.warm_start_jitter_deg, 5.0);

        let weighted = Graph::from_edges(4, vec![(0, 1, 2), (1, 2, -1), (2, 3, -2), (3, 0, 1)]).unwrap();
        let vcw = VertexColoring::compute(&weighted);
        let pw = GraphProfile::analyze(&weighted, &vcw);
        assert_eq!(pw.topology, TopologyClass::WeightedBimodal2D);
        let cw = SolveConfig::auto_for(&pw, true);
        assert_eq!(cw.kernel, KernelKind::S3);
        assert_eq!(cw.replicas, 48);
        assert_eq!(cw.interval, 128);
        assert_eq!(cw.warmup_sweeps, 256);
        assert_eq!(cw.alpha_deg, 0.5);
        assert_eq!(cw.warm_start_jitter_deg, 5.0);

        let (nf, ef) = generate_torus_edges(TorusDim::D2, 8, 7).unwrap();
        let mut fields = vec![0i32; nf];
        fields[0] = 1;
        fields[3] = -1;
        let gf = Graph::from_edges_and_fields(nf, ef, fields).unwrap();
        let vcf = VertexColoring::compute(&gf);
        let pf = GraphProfile::analyze(&gf, &vcf);
        assert!(pf.has_fields);
        assert_eq!(pf.nonzero_fields, 2);
        assert_eq!(pf.field_min, -1);
        assert_eq!(pf.field_max, 1);
        assert_eq!(pf.topology, TopologyClass::FieldIsing);
        let cf = SolveConfig::auto_for(&pf, true);
        assert!(!cf.certify_torus);
        assert!(!cf.warm_start_mwpm);
        assert_eq!(cf.kernel, KernelKind::S1);
        assert_eq!(cf.warm_start_jitter_deg, 5.0);
        let pf_json = serde_json::to_string(&pf).unwrap();
        assert!(pf_json.contains("\"has_fields\":true"));
        assert!(pf_json.contains("\"field_ising\""));

        let gf_scaled = Graph::from_edges_and_fields(
            4,
            vec![(0, 1, 1000), (1, 2, -1000), (2, 3, 1000), (3, 0, -1000)],
            vec![200, -200, 0, 500],
        )
        .unwrap();
        let vcs = VertexColoring::compute(&gf_scaled);
        let ps = GraphProfile::analyze(&gf_scaled, &vcs);
        assert_eq!(ps.topology, TopologyClass::FieldIsing);
        let cs = SolveConfig::auto_for(&ps, true);
        assert!(!cs.certify_torus);
        assert!(!cs.warm_start_mwpm);
        assert_eq!(cs.kernel, KernelKind::S3);
        assert!((cs.alpha_deg - 0.002).abs() < 1e-12);
        assert_eq!(cs.warm_start_jitter_deg, 5.0);
    }

    #[test]
    fn auto_temperature_scales_linearly_with_graph_weight_scale() {
        let base_edges = [(0, 1, 1), (1, 2, -1), (2, 3, 1), (3, 0, -1)];
        let base_fields = [1, -1, 0, 1];

        let mut temps = Vec::new();
        for scale in [1i32, 10i32, 10_000i32] {
            let edges: Vec<(u32, u32, i32)> = base_edges
                .iter()
                .map(|&(u, v, w)| (u, v, w * scale))
                .collect();
            let fields: Vec<i32> = base_fields.iter().map(|&h| h * scale).collect();
            let g = Graph::from_edges_and_fields(4, edges, fields).unwrap();
            let vc = VertexColoring::compute(&g);
            let prof = GraphProfile::analyze(&g, &vc);
            assert!((prof.mean_abs_weight - (scale as f64)).abs() < 1e-12);
            let cfg = SolveConfig::auto_for(&prof, false);
            assert!((cfg.temperature - 0.46 * (scale as f64)).abs() < 1e-9);
            assert!(cfg.validate().is_ok());
            temps.push(cfg.temperature);
        }
        assert!((temps[1] / temps[0] - 10.0).abs() < 1e-12);
        assert!((temps[2] / temps[0] - 10_000.0).abs() < 1e-12);

        let (nt, et) = generate_torus_edges(TorusDim::D2, 8, 3).unwrap();
        let gt = Graph::from_edges(nt, et).unwrap();
        let vct = VertexColoring::compute(&gt);
        let pt = GraphProfile::analyze(&gt, &vct);
        let ct = SolveConfig::auto_for(&pt, true);
        assert!((pt.mean_abs_weight - 1.0).abs() < 1e-12);
        assert!((ct.temperature - 0.46).abs() < 1e-12);
    }

    #[test]
    fn auto_alpha_scales_for_general_sparse_and_high_degree_field_ising() {
        let mut edges_pm1 = Vec::new();
        for i in 0..12u32 {
            for j in (i + 1)..12u32 {
                edges_pm1.push((i, j, if (i + j) % 2 == 0 { 1 } else { -1 }));
            }
        }
        let g_pm1 = Graph::from_edges(12, edges_pm1).unwrap();
        let vc_pm1 = VertexColoring::compute(&g_pm1);
        let p_pm1 = GraphProfile::analyze(&g_pm1, &vc_pm1);
        assert_eq!(p_pm1.topology, TopologyClass::GeneralSparse);
        let c_pm1 = SolveConfig::auto_for(&p_pm1, false);
        assert_eq!(c_pm1.kernel, KernelKind::S1);
        assert!((c_pm1.alpha_deg - 1.5).abs() < 1e-12);
        assert_eq!(c_pm1.warm_start_jitter_deg, 5.0);

        let mut edges_heavy = Vec::new();
        for i in 0..12u32 {
            for j in (i + 1)..12u32 {
                let w = if i == 0 && j == 1 {
                    200_000
                } else if (i + j) % 2 == 0 {
                    1_000
                } else {
                    -1_000
                };
                edges_heavy.push((i, j, w));
            }
        }
        let g_heavy = Graph::from_edges(12, edges_heavy).unwrap();
        let vc_heavy = VertexColoring::compute(&g_heavy);
        let p_heavy = GraphProfile::analyze(&g_heavy, &vc_heavy);
        assert_eq!(p_heavy.topology, TopologyClass::GeneralSparse);
        let c_heavy = SolveConfig::auto_for(&p_heavy, false);
        assert_eq!(c_heavy.kernel, KernelKind::S1);
        assert!((c_heavy.alpha_deg - (4.0 / 200_000.0)).abs() < 1e-12);

        let mut edges_velox = Vec::new();
        for i in 0..16u32 {
            for j in (i + 1)..16u32 {
                let w = if (i + j) % 3 == 0 {
                    250_000
                } else if (i + j) % 3 == 1 {
                    -125_000
                } else {
                    62_500
                };
                edges_velox.push((i, j, w));
            }
        }
        let fields_velox: Vec<i32> = (0..16)
            .map(|i| if i % 2 == 0 { 2_250_000 } else { -2_250_000 })
            .collect();
        let g_velox = Graph::from_edges_and_fields(16, edges_velox, fields_velox).unwrap();
        let vc_velox = VertexColoring::compute(&g_velox);
        let p_velox = GraphProfile::analyze(&g_velox, &vc_velox);
        assert_eq!(p_velox.topology, TopologyClass::FieldIsing);
        assert!(p_velox.mean_degree >= 10.0);
        let c_velox = SolveConfig::auto_for(&p_velox, false);
        assert_eq!(c_velox.kernel, KernelKind::S1);
        assert_eq!(c_velox.replicas, 64);
        assert_eq!(c_velox.sweeps, 2048);
        let expected_velox_alpha = (1.5 / p_velox.mean_abs_weight)
            .min(4.0 / 250_000.0)
            .min(30.0 / 2_250_000.0);
        assert!((c_velox.alpha_deg - expected_velox_alpha).abs() < 1e-12);
        assert_eq!(c_velox.warm_start_jitter_deg, 5.0);
    }

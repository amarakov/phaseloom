use super::render::format_alpha_deg;
use phaseloom::graph::{generate_torus_edges, Graph, TorusDim, VertexColoring};
use phaseloom::profile::{GraphProfile, KernelKind, SolveConfig};

    #[test]
    fn format_alpha_deg_uses_scientific_below_one_hundredth() {
        assert_eq!(format_alpha_deg(1.5), "1.50deg");
        assert_eq!(format_alpha_deg(0.01), "0.01deg");
        assert_eq!(format_alpha_deg(1.2e-5), "1.200e-5deg");
        assert_eq!(format_alpha_deg(0.002), "2.000e-3deg");
    }

    #[test]
    fn auto_for_respects_torus_cert_feature_gate_on_2d_torus() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 40, 7).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        let vc = VertexColoring::compute(&g);
        let prof = GraphProfile::analyze(&g, &vc);
        let cfg = SolveConfig::auto_for(&prof, cfg!(feature = "torus-cert"));
        assert_eq!(cfg.kernel, KernelKind::S1);
        if cfg!(feature = "torus-cert") {
            assert!(cfg.certify_torus);
            assert!(cfg.warm_start_mwpm);
            assert_eq!(cfg.alpha_deg, 3.5);
            assert_eq!(cfg.warmup_sweeps, 64);
        } else {
            assert!(!cfg.certify_torus);
            assert!(!cfg.warm_start_mwpm);
            assert_eq!(cfg.alpha_deg, 1.5);
            assert_eq!(cfg.warmup_sweeps, 256);
        }
    }

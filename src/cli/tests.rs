use super::render::format_alpha_deg;

    #[test]
    fn format_alpha_deg_uses_scientific_below_one_hundredth() {
        assert_eq!(format_alpha_deg(1.5), "1.50deg");
        assert_eq!(format_alpha_deg(0.01), "0.01deg");
        assert_eq!(format_alpha_deg(1.2e-5), "1.200e-5deg");
        assert_eq!(format_alpha_deg(0.002), "2.000e-3deg");
    }

mod bundle;
mod certify;
pub(crate) mod matching;
pub(crate) mod packed;
mod windows;

pub use bundle::{write_cert_bundle, BitTorusCertResult, CertBundleManifest, CertBundleSha256};
pub use certify::{
    certify_torus_graph, certify_torus_graph_with_dims, certify_torus_graph_with_options,
};
pub use crate::graph::detect_signed_torus_dimensions;
pub use matching::{
    project_mwpm_seam_spins, warm_start_seam_coords, AttemptResult, DecodeResult,
    TorusMatchingRepair,
};
pub use packed::{
    cut_bits_packed, BitPackedTorus, BIT_TORUS_GENERATOR, CERT_BUNDLE_SCHEMA, DUAL_CERT_MAGIC,
};
pub use windows::{
    kw_window_anchor, solve_kw_certified_torus, solve_kw_from_repair,
    solve_kw_from_repair_with_warm, solve_planar_window, KwSolveResult, KwWindowRecord,
    TorusWindowGrid, WindowSolveResult,
};

pub mod bit_torus {
    pub use super::bundle::{
        write_cert_bundle, BitTorusCertResult, CertBundleManifest, CertBundleSha256,
    };
    pub(crate) use super::packed::project_seam_spins_packed;
    pub use super::packed::{
        cut_bits_packed, BitPackedTorus, BIT_TORUS_GENERATOR, CERT_BUNDLE_SCHEMA, DUAL_CERT_MAGIC,
    };
}

pub mod kw_window {
    pub use super::windows::{
        kw_window_anchor, solve_kw_certified_torus, solve_kw_from_repair,
        solve_kw_from_repair_with_warm, solve_planar_window, KwSolveResult, KwWindowRecord,
        TorusWindowGrid, WindowSolveResult,
    };
}

pub mod torus_cert {
    pub use super::certify::{
        certify_torus_graph, certify_torus_graph_with_dims, certify_torus_graph_with_options,
    };
    pub use super::matching::{
        project_mwpm_seam_spins, warm_start_seam_coords, AttemptResult, DecodeResult,
        TorusMatchingRepair,
    };
    pub use crate::graph::detect_signed_torus_dimensions;
}

#[cfg(test)]
mod tests_certify;
#[cfg(test)]
mod tests_packed;
#[cfg(test)]
mod tests_windows;

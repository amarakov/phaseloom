#[cfg(feature = "torus-cert")]
use phaseloom::bit_torus::CertBundleSha256;
use phaseloom::factorized::{FactorizedKernel, FactorizedRgcxStats};
#[cfg(feature = "torus-cert")]
use phaseloom::kw_window::KwWindowRecord;
use phaseloom::profile::{GraphProfile, SolveConfig};
use phaseloom::rgcx::PairSchedule;
#[cfg(feature = "torus-cert")]
use phaseloom::solver::CertificationOutcome;
use serde::Serialize;
use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::Path;

pub(super) fn ensure_parent_dir(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                format!("failed to create dir '{}': {}", parent.display(), e)
            })?;
        }
    }
    Ok(())
}

pub(super) fn write_json_pretty_file<T: Serialize>(
    path: &Path,
    value: &T,
    label: &str,
) -> Result<(), String> {
    ensure_parent_dir(path)?;
    let file = fs::File::create(path)
        .map_err(|e| format!("failed to write '{}': {}", path.display(), e))?;
    let mut writer = BufWriter::new(file);
    serde_json::to_writer_pretty(&mut writer, value)
        .map_err(|e| format!("failed to serialize {}: {}", label, e))?;
    writer
        .write_all(b"\n")
        .map_err(|e| format!("failed to write '{}': {}", path.display(), e))?;
    writer
        .flush()
        .map_err(|e| format!("failed to flush '{}': {}", path.display(), e))?;
    Ok(())
}

pub(super) fn write_json_pretty_stdout<T: Serialize>(value: &T, label: &str) -> Result<(), String> {
    let stdout = io::stdout();
    let mut writer = BufWriter::new(stdout.lock());
    serde_json::to_writer_pretty(&mut writer, value)
        .map_err(|e| format!("failed to serialize {}: {}", label, e))?;
    writer
        .write_all(b"\n")
        .map_err(|e| format!("failed to write stdout: {}", e))?;
    writer
        .flush()
        .map_err(|e| format!("failed to flush stdout: {}", e))?;
    Ok(())
}

#[derive(Serialize)]
pub(super) struct ProfileOutput {
    pub(super) profile: GraphProfile,
    pub(super) auto_config: SolveConfig,
}

#[derive(Serialize)]

#[cfg(feature = "torus-cert")]
pub(super) struct CertifyOutput {
    pub(super) supported_torus: bool,
    pub(super) certify_time_s: f64,
    pub(super) width: Option<usize>,
    pub(super) height: Option<usize>,
    pub(super) odd_faces: Option<usize>,
    pub(super) upper_bound: Option<i64>,
    pub(super) attempts_run: usize,
    pub(super) first_feasible_try: Option<usize>,
    pub(super) certified_direct: bool,
    pub(super) winding: Option<[bool; 2]>,
    pub(super) kw_windows_requested: usize,
    pub(super) kw_windows_run: usize,
    pub(super) kw_time_s: f64,
    pub(super) kw_init_cut: Option<i64>,
    pub(super) kw_best_cut: Option<i64>,
    pub(super) certified_optimal: bool,
    pub(super) outcome: CertificationOutcome,
    pub(super) kw_certified: bool,
    pub(super) optimality_gap: Option<i64>,
    pub(super) kw_window_records: Vec<KwWindowRecord>,
}

#[derive(Serialize)]

#[cfg(feature = "torus-cert")]
pub(super) struct TorusCertOutput {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) seed: u64,
    pub(super) cores: usize,
    pub(super) positive_edges_p: i64,
    pub(super) odd_faces: usize,
    pub(super) matching_cost: u64,
    pub(super) upper_bound_u: i64,
    pub(super) winding: [bool; 2],
    pub(super) init_cut: i64,
    pub(super) witness_cut: i64,
    pub(super) certified_direct: bool,
    pub(super) certified_optimal: bool,
    pub(super) optimality_gap: i64,
    pub(super) kw_windows_requested: usize,
    pub(super) windows_used: usize,
    pub(super) cert_s: f64,
    pub(super) kw_s: f64,
    pub(super) total_s: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) bundle_dir: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) sha256: Option<CertBundleSha256>,
}

#[derive(Serialize)]

pub(super) struct FactorizedCliOutput {
    pub(super) kernel: FactorizedKernel,
    pub(super) replicas: usize,
    pub(super) sweeps_executed: usize,
    pub(super) rgcx_enabled: bool,
    pub(super) pair_schedule: PairSchedule,
    pub(super) quench: bool,
    pub(super) seed: u64,
    pub(super) cores: usize,
    pub(super) alpha_deg_used: f64,
    pub(super) f32_simd_used: bool,
    pub(super) temp_init_used: f64,
    pub(super) temp_final_used: f64,
    pub(super) num_vars: usize,
    pub(super) num_meas: usize,
    pub(super) nnz_a: usize,
    pub(super) num_reg_edges: usize,
    pub(super) best_energy: f64,
    pub(super) best_data_energy: f64,
    pub(super) best_reg_energy: f64,
    pub(super) best_linear_energy: f64,
    pub(super) best_rel_residual: f64,
    pub(super) load_s: f64,
    pub(super) wall_s: f64,
    pub(super) dynamics_s: f64,
    pub(super) rgcx_s: f64,
    pub(super) quench_s: f64,
    pub(super) rgcx_passes: usize,
    pub(super) rgcx_stats: FactorizedRgcxStats,
    pub(super) quench_flips: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) best_spins: Option<String>,
}

pub(super) fn format_alpha_deg(alpha_deg: f64) -> String {
    if alpha_deg.abs() >= 0.01 {
        format!("{:.2}deg", alpha_deg)
    } else {
        format!("{:.3e}deg", alpha_deg)
    }
}


use clap::{Parser, Subcommand};
use phaseloom::bit_torus::{write_cert_bundle, BitPackedTorus, CertBundleSha256};
use phaseloom::factorized::{
    format_binary_spins, solve_factorized, FactorizedIsing, FactorizedKernel, FactorizedRgcxStats,
    FactorizedSolveConfig,
};
use phaseloom::graph::{load_gset_file, write_torus_gset, TorusDim, VertexColoring};
use phaseloom::kw_window::{solve_kw_from_repair_with_warm, KwWindowRecord};
use phaseloom::profile::{GraphProfile, KernelKind, ParallelMode, SolveConfig};
use phaseloom::rgcx::PairSchedule;
use phaseloom::s3::{
    solve_s3_f32_w8_in_current_pool_with_ref_and_target, solve_s3_f32_w8_with_ref_and_target,
    S3ColorGraph, S3FastConfig, S3FastResult, S3RetractionMode,
};
use phaseloom::solver::{
    check_batch_ram_budget, estimate_s3_f32_working_set_bytes, run_solve_batch_with_ram_policy,
    BatchRunOptions, CertificationOutcome, TRIAL_RAM_BUDGET_BYTES,
};
use phaseloom::torus_cert::certify_torus_graph_with_options;
use rayon::prelude::*;
use serde::Serialize;
use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Mutex;
use std::time::Instant;

fn ensure_parent_dir(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                format!("failed to create dir '{}': {}", parent.display(), e)
            })?;
        }
    }
    Ok(())
}

fn write_json_pretty_file<T: Serialize>(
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

fn write_json_pretty_stdout<T: Serialize>(value: &T, label: &str) -> Result<(), String> {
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

struct IndentWriter<'a, W: Write> {
    inner: &'a mut W,
    indent: &'static [u8],
}

impl<W: Write> Write for IndentWriter<'_, W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let mut start = 0usize;
        for (i, &b) in buf.iter().enumerate() {
            if b == b'\n' {
                self.inner.write_all(&buf[start..=i])?;
                self.inner.write_all(self.indent)?;
                start = i + 1;
            }
        }
        if start < buf.len() {
            self.inner.write_all(&buf[start..])?;
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

fn write_json_spin_bits<W: Write>(
    writer: &mut W,
    bits: &[u64],
    num_nodes: usize,
) -> io::Result<()> {
    assert!(
        bits.len() >= num_nodes.div_ceil(64),
        "bits length {} < required words {}",
        bits.len(),
        num_nodes.div_ceil(64)
    );
    writer.write_all(b"\"")?;
    let mut buf = [0u8; 4096];
    let mut filled = 0usize;
    for u in 0..num_nodes {
        let bit = (bits[u >> 6] >> (u & 63)) & 1;
        buf[filled] = if bit != 0 { b'1' } else { b'0' };
        filled += 1;
        if filled == buf.len() {
            writer.write_all(&buf)?;
            filled = 0;
        }
    }
    if filled > 0 {
        writer.write_all(&buf[..filled])?;
    }
    writer.write_all(b"\"")
}

#[allow(clippy::too_many_arguments)]
fn write_s3_f32_report_json(
    path: &Path,
    executed_kernel: &str,
    replicas: usize,
    sweeps: usize,
    best_cut: i64,
    best_ising_energy: i64,
    mean_cut: f64,
    min_cut: i64,
    hits: usize,
    mean_trial_wall_s: f64,
    batch_wall_s: f64,
    spin_bits: Option<(&[u64], usize)>,
    trial_results: &[S3FastResult],
) -> Result<(), String> {
    ensure_parent_dir(path)?;
    let file = fs::File::create(path)
        .map_err(|e| format!("failed to write '{}': {}", path.display(), e))?;
    let mut writer = BufWriter::new(file);
    let ser_err = |e: serde_json::Error| format!("failed to serialize s3-f32 report: {}", e);
    let io_err = |e: io::Error| format!("failed to write '{}': {}", path.display(), e);

    writer.write_all(b"{\n  \"batch_wall_s\": ").map_err(io_err)?;
    serde_json::to_writer(&mut writer, &batch_wall_s).map_err(ser_err)?;
    writer.write_all(b",\n  \"best_cut\": ").map_err(io_err)?;
    serde_json::to_writer(&mut writer, &best_cut).map_err(ser_err)?;
    writer.write_all(b",\n  \"best_ising_energy\": ").map_err(io_err)?;
    serde_json::to_writer(&mut writer, &best_ising_energy).map_err(ser_err)?;
    writer.write_all(b",\n  \"best_spins\": ").map_err(io_err)?;
    if let Some((bits, num_nodes)) = spin_bits {
        write_json_spin_bits(&mut writer, bits, num_nodes).map_err(io_err)?;
    } else {
        writer.write_all(b"null").map_err(io_err)?;
    }
    writer.write_all(b",\n  \"executed_kernel\": ").map_err(io_err)?;
    serde_json::to_writer(&mut writer, executed_kernel).map_err(ser_err)?;
    writer.write_all(b",\n  \"hits\": ").map_err(io_err)?;
    serde_json::to_writer(&mut writer, &hits).map_err(ser_err)?;
    writer.write_all(b",\n  \"mean_cut\": ").map_err(io_err)?;
    serde_json::to_writer(&mut writer, &mean_cut).map_err(ser_err)?;
    writer.write_all(b",\n  \"mean_trial_wall_s\": ").map_err(io_err)?;
    serde_json::to_writer(&mut writer, &mean_trial_wall_s).map_err(ser_err)?;
    writer.write_all(b",\n  \"min_cut\": ").map_err(io_err)?;
    serde_json::to_writer(&mut writer, &min_cut).map_err(ser_err)?;
    writer.write_all(b",\n  \"replicas\": ").map_err(io_err)?;
    serde_json::to_writer(&mut writer, &replicas).map_err(ser_err)?;
    writer.write_all(b",\n  \"sweeps\": ").map_err(io_err)?;
    serde_json::to_writer(&mut writer, &sweeps).map_err(ser_err)?;
    writer.write_all(b",\n  \"trial_results\": ").map_err(io_err)?;
    {
        let mut indented = IndentWriter {
            inner: &mut writer,
            indent: b"  ",
        };
        serde_json::to_writer_pretty(&mut indented, trial_results).map_err(ser_err)?;
    }
    writer.write_all(b",\n  \"trials\": ").map_err(io_err)?;
    serde_json::to_writer(&mut writer, &trial_results.len()).map_err(ser_err)?;
    writer.write_all(b"\n}\n").map_err(io_err)?;
    writer
        .flush()
        .map_err(|e| format!("failed to flush '{}': {}", path.display(), e))?;
    Ok(())
}

#[derive(Parser)]
#[command(name = "phaseloom", version, about = "SCS-free continuous-phase S1/S3 + Butterfly2 RGCX + 64-way MSC Metropolis + MWPM 2D torus MaxCut solver")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(clap::Args)]
struct SolveArgs {
    #[arg(help = "Path to GSET graph file")]
    path: PathBuf,
    #[arg(long, default_value = "auto", help = "Kernel: auto, s1, s3, s3-f32, metropolis, or metropolis-msc")]
    kernel: String,
    #[arg(long, default_value = "cayley", help = "S3 f32 retraction mode: cayley or projective")]
    s3_retraction: String,
    #[arg(long, default_value_t = false, help = "Disable 2D torus warpblossom certification")]
    no_certify: bool,
    #[arg(long, default_value_t = false, help = "Disable 50/50 shifted-seam MWPM warm-start")]
    no_warm_start: bool,
    #[arg(long, help = "MWPM warm-start phase jitter in degrees (default: 5.0)")]
    warm_start_jitter_deg: Option<f64>,
    #[arg(short = 'R', long, help = "Replica count R")]
    replicas: Option<usize>,
    #[arg(short = 'k', long, help = "Sweeps between RGCX passes")]
    interval: Option<usize>,
    #[arg(short = 's', long, help = "Total sweeps per replica")]
    sweeps: Option<usize>,
    #[arg(long, help = "Warmup sweeps s0 before first RGCX pass")]
    warmup: Option<usize>,
    #[arg(long, help = "Fixed step angle alpha in degrees")]
    alpha: Option<f64>,
    #[arg(short = 'T', long, help = "Physical Ising temperature T for Metropolis/SA")]
    temperature: Option<f64>,
    #[arg(long, help = "Final physical Ising temperature for geometric SA cooling (requires < T)")]
    temp_final: Option<f64>,
    #[arg(long, default_value_t = false, help = "Run greedy T=0 single-spin-flip quench to local minimum on Metropolis/SA")]
    quench: bool,
    #[arg(long, default_value_t = false, help = "Disable color-contiguous RCM vertex reordering")]
    no_rcm_reorder: bool,
    #[arg(long, default_value_t = false, help = "Disable RGCX crossover passes")]
    no_rgcx: bool,
    #[arg(long, default_value = "butterfly2", help = "RGCX pair schedule: butterfly2 or all")]
    pair_schedule: String,
    #[arg(long, default_value_t = 1, help = "Number of independent trials")]
    trials: usize,
    #[arg(long, default_value_t = 1, help = "Base random seed")]
    seed: u64,
    #[arg(long, help = "CPU worker threads (default: logical cores)")]
    cores: Option<usize>,
    #[arg(long, default_value = "inside", help = "Parallel mode: inside or trials")]
    parallel_mode: String,
    #[arg(long, allow_hyphen_values = true, help = "Known target cut for hit tracking and optional early stop")]
    target: Option<i64>,
    #[arg(long, default_value_t = false, help = "Stop a trial immediately upon reaching target")]
    stop_on_target: bool,
    #[arg(long, help = "Certifier tie-break attempts on 2D signed torus")]
    certify_attempts: Option<usize>,
    #[arg(long, help = "Khoshbakht-Weigel (W-2)x(H-2) planar MWPM windows after torus certifier")]
    kw_windows: Option<usize>,
    #[arg(long, default_value_t = false, help = "Include per-trial best spin vector (0/1 string of length N) in JSON output")]
    emit_spins: bool,
    #[arg(long, default_value_t = false, help = "Allow a single trial whose estimated working set exceeds the 4.0 GiB RAM guard")]
    allow_oversized_trial: bool,
    #[arg(long, help = "Write full JSON solve report to PATH")]
    json_out: Option<PathBuf>,
}

#[derive(clap::Args)]
struct FactorizedArgs {
    #[arg(help = "Path to PLF binary factorized instance file")]
    path: PathBuf,
    #[arg(long, default_value = "s1", help = "Kernel: s1, s3, or sa")]
    kernel: String,
    #[arg(short = 'R', long, default_value_t = 16, help = "Replica count R")]
    replicas: usize,
    #[arg(short = 's', long, default_value_t = 128, help = "Total sweeps per replica")]
    sweeps: usize,
    #[arg(long, default_value_t = 32, help = "Warmup sweeps before first Butterfly2 pass")]
    warmup: usize,
    #[arg(short = 'k', long, default_value_t = 32, help = "Sweeps between Butterfly2 passes")]
    interval: usize,
    #[arg(long, help = "Fixed step angle alpha in degrees for S1/S3")]
    alpha: Option<f64>,
    #[arg(long, default_value_t = false, help = "Use scalar f64 trig dynamics instead of f32 W8 NEON projective retraction")]
    exact_f64: bool,
    #[arg(short = 'T', long, help = "Initial temperature T for SA")]
    temperature: Option<f64>,
    #[arg(long, help = "Final temperature for geometric SA cooling")]
    temp_final: Option<f64>,
    #[arg(long, default_value_t = false, help = "Run exact 0-T greedy quench at end of solve")]
    quench: bool,
    #[arg(long, default_value_t = false, help = "Disable Butterfly2 cluster recombination")]
    no_rgcx: bool,
    #[arg(long, default_value = "butterfly2", help = "Pair schedule: butterfly2 or all")]
    pair_schedule: String,
    #[arg(long, help = "Optional wall-clock time limit in seconds")]
    time_limit: Option<f64>,
    #[arg(long, default_value_t = 1, help = "Base random seed")]
    seed: u64,
    #[arg(long, help = "CPU worker threads (default: logical cores)")]
    cores: Option<usize>,
    #[arg(long, default_value_t = false, help = "Include best binary vector (0/1 string of length N) in JSON output")]
    emit_spins: bool,
    #[arg(long, help = "Write full JSON solve report to PATH")]
    json_out: Option<PathBuf>,
}

#[derive(Subcommand)]
enum Commands {
    #[command(about = "Solve a GSET MaxCut instance using auto-routed or explicit kernel settings")]
    Solve(Box<SolveArgs>),
    #[command(about = "Solve a matrix-free factorized binary inverse problem (0.5*||mu*A*x - b||^2 + reg + linear)")]
    Factorized(Box<FactorizedArgs>),
    #[command(about = "Inspect graph topology and print auto-selected SolveConfig")]
    Profile {
        #[arg(help = "Path to GSET graph file")]
        path: PathBuf,
        #[arg(long, default_value_t = false, help = "Profile with certification disabled")]
        no_certify: bool,
        #[arg(long, default_value_t = false, help = "Emit machine-readable JSON")]
        json: bool,
    },
    #[command(about = "Run standalone warpblossom dual MWPM certification on a 2D signed torus")]
    Certify {
        #[arg(help = "Path to GSET graph file")]
        path: PathBuf,
        #[arg(long, default_value_t = 1, help = "Number of matching attempts")]
        attempts: usize,
        #[arg(long, default_value_t = 0, help = "Random seed for attempts > 0")]
        seed: u64,
        #[arg(long, default_value_t = 0, help = "Khoshbakht-Weigel (W-2)x(H-2) planar MWPM windows after torus certifier")]
        kw_windows: usize,
        #[arg(long, help = "CPU worker threads (default: logical cores)")]
        cores: Option<usize>,
        #[arg(long, default_value_t = false, help = "Emit machine-readable JSON")]
        json: bool,
    },
    #[command(about = "Certify a bit-packed +-1 2D torus via warpblossom m2+m3 and optionally emit a zero-trust certificate bundle")]
    TorusCert {
        #[arg(long, help = "Torus width W (>= 3)")]
        width: u32,
        #[arg(long, help = "Torus height H (>= 3)")]
        height: u32,
        #[arg(long, default_value_t = 1, help = "Deterministic ChaCha8Rng seed")]
        seed: u64,
        #[arg(long, default_value_t = 6, help = "Maximum Khoshbakht-Weigel shifted planar windows")]
        kw_windows: usize,
        #[arg(long, help = "CPU worker threads (default: logical cores)")]
        cores: Option<usize>,
        #[arg(long, help = "Write zero-trust certificate bundle (spins.bin, dual_cert.bin, manifest.json) to DIR")]
        emit_cert_bundle: Option<PathBuf>,
        #[arg(long, help = "Write JSON summary report to PATH")]
        json_out: Option<PathBuf>,
    },
    #[command(about = "Generate a deterministic periodic +-1 2D or 3D torus in GSET format")]
    GenerateTorus {
        #[arg(long, help = "Torus dimension: 2 or 3")]
        dim: u8,
        #[arg(long, help = "Side length L (>= 3)")]
        length: usize,
        #[arg(long, default_value_t = 1, help = "Deterministic ChaCha8Rng seed")]
        seed: u64,
        #[arg(long, help = "Output GSET file path")]
        out: PathBuf,
    },
}

#[derive(Serialize)]
struct ProfileOutput {
    profile: GraphProfile,
    auto_config: SolveConfig,
}

#[derive(Serialize)]
struct CertifyOutput {
    supported_torus: bool,
    certify_time_s: f64,
    width: Option<usize>,
    height: Option<usize>,
    odd_faces: Option<usize>,
    upper_bound: Option<i64>,
    attempts_run: usize,
    first_feasible_try: Option<usize>,
    certified_direct: bool,
    winding: Option<[bool; 2]>,
    kw_windows_requested: usize,
    kw_windows_run: usize,
    kw_time_s: f64,
    kw_init_cut: Option<i64>,
    kw_best_cut: Option<i64>,
    certified_optimal: bool,
    outcome: CertificationOutcome,
    kw_certified: bool,
    optimality_gap: Option<i64>,
    kw_window_records: Vec<KwWindowRecord>,
}

#[derive(Serialize)]
struct TorusCertOutput {
    width: u32,
    height: u32,
    seed: u64,
    cores: usize,
    positive_edges_p: i64,
    odd_faces: usize,
    matching_cost: u64,
    upper_bound_u: i64,
    winding: [bool; 2],
    init_cut: i64,
    witness_cut: i64,
    certified_direct: bool,
    certified_optimal: bool,
    optimality_gap: i64,
    kw_windows_requested: usize,
    windows_used: usize,
    cert_s: f64,
    kw_s: f64,
    total_s: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    bundle_dir: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sha256: Option<CertBundleSha256>,
}

#[derive(Serialize)]
struct FactorizedCliOutput {
    kernel: FactorizedKernel,
    replicas: usize,
    sweeps_executed: usize,
    rgcx_enabled: bool,
    pair_schedule: PairSchedule,
    quench: bool,
    seed: u64,
    cores: usize,
    alpha_deg_used: f64,
    f32_simd_used: bool,
    temp_init_used: f64,
    temp_final_used: f64,
    num_vars: usize,
    num_meas: usize,
    nnz_a: usize,
    num_reg_edges: usize,
    best_energy: f64,
    best_data_energy: f64,
    best_reg_energy: f64,
    best_linear_energy: f64,
    best_rel_residual: f64,
    load_s: f64,
    wall_s: f64,
    dynamics_s: f64,
    rgcx_s: f64,
    quench_s: f64,
    rgcx_passes: usize,
    rgcx_stats: FactorizedRgcxStats,
    quench_flips: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    best_spins: Option<String>,
}

fn format_alpha_deg(alpha_deg: f64) -> String {
    if alpha_deg.abs() >= 0.01 {
        format!("{:.2}deg", alpha_deg)
    } else {
        format!("{:.3e}deg", alpha_deg)
    }
}

fn run() -> Result<(), String> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Solve(args) => {
            let SolveArgs {
                path,
                kernel,
                s3_retraction,
                no_certify,
                no_warm_start,
                warm_start_jitter_deg,
                replicas,
                interval,
                sweeps,
                warmup,
                alpha,
                temperature,
                temp_final,
                quench,
                no_rcm_reorder,
                no_rgcx,
                pair_schedule,
                trials,
                seed,
                cores,
                parallel_mode,
                target,
                stop_on_target,
                certify_attempts,
                kw_windows,
                emit_spins,
                allow_oversized_trial,
                json_out,
            } = *args;
            let graph = load_gset_file(&path)?;
            let coloring = VertexColoring::compute(&graph);
            let profile = GraphProfile::analyze(&graph, &coloring);
            let mut cfg = SolveConfig::auto_for(&profile, !no_certify);

            let retraction = S3RetractionMode::parse(&s3_retraction)?;
            let ps = PairSchedule::parse(&pair_schedule)?;
            let pmode = ParallelMode::parse(&parallel_mode)?;
            let n_cores = cores.unwrap_or_else(num_cpus::get).max(1);

            let lower_kernel = kernel.to_ascii_lowercase();
            if matches!(lower_kernel.as_str(), "s3-f32" | "s3-cayley" | "s3-fast") {
                if trials == 0 {
                    return Err("trials must be >= 1".to_string());
                }
                if quench {
                    return Err(
                        "--quench is only supported with Metropolis/SA kernels, not kernel 's3-f32'"
                            .to_string(),
                    );
                }
                if temp_final.is_some() {
                    return Err(
                        "--temp-final is only supported with Metropolis/SA kernels, not kernel 's3-f32'"
                            .to_string(),
                    );
                }
                let r_eff = replicas.unwrap_or(48);
                let s_eff = sweeps.unwrap_or(cfg.sweeps);
                let s0_eff = warmup.unwrap_or(cfg.warmup_sweeps);
                let k_eff = match interval {
                    Some(0) | None => cfg.interval,
                    Some(v) => v,
                };
                let no_rgcx_eff = no_rgcx || interval == Some(0);
                let alpha_eff = alpha.unwrap_or(cfg.alpha_deg);
                if r_eff == 0 {
                    return Err("replicas must be >= 1".to_string());
                }
                if s_eff == 0 {
                    return Err("sweeps must be >= 1".to_string());
                }
                if !alpha_eff.is_finite() || alpha_eff <= 0.0 {
                    return Err(format!(
                        "alpha_deg must be finite and > 0, got {}",
                        alpha_eff
                    ));
                }

                let s3_graph = S3ColorGraph::from_graph_ref(&graph, &coloring);
                let trial_seeds: Vec<u64> = (0..trials)
                    .map(|t| seed.wrapping_add((t as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)))
                    .collect();
                let keep_spins = emit_spins && json_out.is_some();
                let retained_output_bytes = if keep_spins {
                    graph.num_nodes().div_ceil(64).saturating_mul(8)
                } else {
                    0
                };
                let best_winner: Mutex<(i64, usize, Vec<u64>)> =
                    Mutex::new((i64::MIN, usize::MAX, Vec::new()));
                let run_one = |t_idx: usize,
                               t_seed: u64,
                               trial_cores: usize,
                               use_current_pool: bool|
                 -> Result<S3FastResult, String> {
                    let fcfg = S3FastConfig {
                        replicas: r_eff,
                        sweeps: s_eff,
                        warmup_sweeps: s0_eff,
                        interval: k_eff,
                        alpha_deg: alpha_eff,
                        retraction,
                        no_rgcx: no_rgcx_eff,
                        pair_schedule: ps,
                        s3_random_cuts: cfg.s3_random_cuts,
                        seed: t_seed,
                        cores: trial_cores,
                    };
                    let mut res = if use_current_pool {
                        solve_s3_f32_w8_in_current_pool_with_ref_and_target(
                            &graph,
                            &coloring,
                            &s3_graph,
                            &fcfg,
                            target,
                            stop_on_target,
                        )?
                    } else {
                        solve_s3_f32_w8_with_ref_and_target(
                            &graph,
                            &coloring,
                            &s3_graph,
                            &fcfg,
                            target,
                            stop_on_target,
                        )?
                    };
                    if keep_spins {
                        let mut guard = best_winner.lock().unwrap_or_else(|e| e.into_inner());
                        if res.best_cut > guard.0 || (res.best_cut == guard.0 && t_idx < guard.1) {
                            guard.0 = res.best_cut;
                            guard.1 = t_idx;
                            guard.2 = std::mem::take(&mut res.best_bits);
                        }
                    }
                    res.best_bits = Vec::new();
                    Ok(res)
                };

                let t_batch = Instant::now();
                let trial_outputs: Vec<S3FastResult> = if pmode == ParallelMode::Trials {
                    let per_trial = estimate_s3_f32_working_set_bytes(
                        graph.num_nodes(),
                        graph.has_fields(),
                        r_eff,
                        no_rgcx_eff,
                        cfg.s3_random_cuts,
                        1,
                    );
                    let max_concurrent = check_batch_ram_budget(
                        per_trial,
                        retained_output_bytes,
                        TRIAL_RAM_BUDGET_BYTES,
                        allow_oversized_trial,
                    )?;
                    if per_trial.saturating_add(retained_output_bytes) > TRIAL_RAM_BUDGET_BYTES {
                        eprintln!(
                            "Warning: single trial (~{:.1} MiB) plus retained output (~{:.1} MiB) exceeds 4.0 GiB RAM guard; proceeding because --allow-oversized-trial is set.",
                            (per_trial as f64) / (1024.0 * 1024.0),
                            (retained_output_bytes as f64) / (1024.0 * 1024.0),
                        );
                    }
                    let wanted = n_cores.min(trials).max(1);
                    let eff_workers = if wanted > max_concurrent {
                        eprintln!(
                            "Note: capping --parallel-mode trials concurrency from {} to {} workers (~{:.1} MiB/trial, ~{:.1} MiB retained, 4.0 GiB RAM guard).",
                            wanted,
                            max_concurrent,
                            (per_trial as f64) / (1024.0 * 1024.0),
                            (retained_output_bytes as f64) / (1024.0 * 1024.0),
                        );
                        max_concurrent
                    } else {
                        wanted
                    };
                    if eff_workers <= 1 {
                        trial_seeds
                            .iter()
                            .enumerate()
                            .map(|(t_idx, &t_seed)| run_one(t_idx, t_seed, 1, false))
                            .collect::<Result<Vec<_>, String>>()?
                    } else {
                        let pool = rayon::ThreadPoolBuilder::new()
                            .num_threads(eff_workers)
                            .build()
                            .map_err(|e| format!("failed to build rayon thread pool: {}", e))?;
                        pool.install(|| {
                            trial_seeds
                                .par_iter()
                                .enumerate()
                                .map(|(t_idx, &t_seed)| run_one(t_idx, t_seed, 1, false))
                                .collect::<Result<Vec<_>, String>>()
                        })?
                    }
                } else {
                    let max_work = if no_rgcx_eff || r_eff < 2 {
                        r_eff.max(graph.num_nodes().div_ceil(4096)).max(1)
                    } else {
                        r_eff.max(1)
                    };
                    let wanted = n_cores.min(max_work).max(1);
                    let mut eff_inside = wanted;
                    while eff_inside > 1
                        && estimate_s3_f32_working_set_bytes(
                            graph.num_nodes(),
                            graph.has_fields(),
                            r_eff,
                            no_rgcx_eff,
                            cfg.s3_random_cuts,
                            eff_inside,
                        )
                        .saturating_add(retained_output_bytes)
                            > TRIAL_RAM_BUDGET_BYTES
                    {
                        eff_inside -= 1;
                    }
                    let min_ws = estimate_s3_f32_working_set_bytes(
                        graph.num_nodes(),
                        graph.has_fields(),
                        r_eff,
                        no_rgcx_eff,
                        cfg.s3_random_cuts,
                        eff_inside,
                    );
                    check_batch_ram_budget(
                        min_ws,
                        retained_output_bytes,
                        TRIAL_RAM_BUDGET_BYTES,
                        allow_oversized_trial,
                    )?;
                    if min_ws.saturating_add(retained_output_bytes) > TRIAL_RAM_BUDGET_BYTES {
                        eprintln!(
                            "Warning: single trial (~{:.1} MiB) plus retained output (~{:.1} MiB) exceeds 4.0 GiB RAM guard; proceeding because --allow-oversized-trial is set.",
                            (min_ws as f64) / (1024.0 * 1024.0),
                            (retained_output_bytes as f64) / (1024.0 * 1024.0),
                        );
                    }
                    if eff_inside < wanted {
                        let per_trial = estimate_s3_f32_working_set_bytes(
                            graph.num_nodes(),
                            graph.has_fields(),
                            r_eff,
                            no_rgcx_eff,
                            cfg.s3_random_cuts,
                            wanted,
                        );
                        eprintln!(
                            "Note: capping --parallel-mode inside concurrency from {} to {} workers (~{:.1} MiB at {} workers, ~{:.1} MiB retained, 4.0 GiB RAM guard).",
                            wanted,
                            eff_inside,
                            (per_trial as f64) / (1024.0 * 1024.0),
                            wanted,
                            (retained_output_bytes as f64) / (1024.0 * 1024.0),
                        );
                    }
                    if eff_inside <= 1 {
                        trial_seeds
                            .iter()
                            .enumerate()
                            .map(|(t_idx, &t_seed)| run_one(t_idx, t_seed, 1, false))
                            .collect::<Result<Vec<_>, String>>()?
                    } else {
                        let pool = rayon::ThreadPoolBuilder::new()
                            .num_threads(eff_inside)
                            .build()
                            .map_err(|e| format!("failed to build rayon thread pool: {}", e))?;
                        pool.install(|| {
                            trial_seeds
                                .iter()
                                .enumerate()
                                .map(|(t_idx, &t_seed)| run_one(t_idx, t_seed, eff_inside, true))
                                .collect::<Result<Vec<_>, String>>()
                        })?
                    }
                };

                let mut best_cut = i64::MIN;
                let mut best_ising = i64::MAX;
                let mut sum_cut = 0i128;
                let mut min_cut = i64::MAX;
                for res in &trial_outputs {
                    if res.best_cut > best_cut {
                        best_cut = res.best_cut;
                        best_ising = res.best_ising_energy;
                    }
                    if res.best_cut < min_cut {
                        min_cut = res.best_cut;
                    }
                    sum_cut += i128::from(res.best_cut);
                }
                let hits = if let Some(tgt) = target {
                    trial_outputs.iter().filter(|r| r.best_cut >= tgt).count()
                } else {
                    trial_outputs.iter().filter(|r| r.best_cut == best_cut).count()
                };
                let best_bits = best_winner
                    .into_inner()
                    .unwrap_or_else(|e| e.into_inner())
                    .2;
                let batch_s = t_batch.elapsed().as_secs_f64();
                let mean_cut = (sum_cut as f64) / (trial_outputs.len() as f64);
                let mean_trial_s = trial_outputs.iter().map(|r| r.wall_s).sum::<f64>()
                    / (trial_outputs.len() as f64);
                let sched_label = if no_rgcx_eff { "none" } else { ps.as_str() };
                println!(
                    "graph={} N={} M={} colors={} kernel=s3-f32({}) R={} k={} s0={} alpha={} sched={}",
                    path.display(),
                    profile.num_nodes,
                    profile.num_edges,
                    profile.vertex_colors,
                    retraction.as_str(),
                    r_eff,
                    k_eff,
                    s0_eff,
                    format_alpha_deg(alpha_eff),
                    sched_label,
                );
                println!(
                    "hits={}/{} best={} ising_E={} mean={:.2} min={} mean_trial_s={:.4} batch_s={:.4}",
                    hits,
                    trial_outputs.len(),
                    best_cut,
                    best_ising,
                    mean_cut,
                    min_cut,
                    mean_trial_s,
                    batch_s,
                );
                if let Some(out_path) = json_out {
                    let spin_bits = if emit_spins && !trial_outputs.is_empty() {
                        Some((best_bits.as_slice(), graph.num_nodes()))
                    } else {
                        None
                    };
                    let executed_kernel = format!("s3-f32-{}", retraction.as_str());
                    write_s3_f32_report_json(
                        &out_path,
                        &executed_kernel,
                        r_eff,
                        s_eff,
                        best_cut,
                        best_ising,
                        mean_cut,
                        min_cut,
                        hits,
                        mean_trial_s,
                        batch_s,
                        spin_bits,
                        &trial_outputs,
                    )?;
                }
                return Ok(());
            }

            if let Some(explicit_k) = KernelKind::parse_explicit(&kernel)? {
                cfg.kernel = explicit_k;
                if explicit_k == KernelKind::MetropolisMsc {
                    if replicas.is_none() {
                        let w = explicit_k.lane_width();
                        cfg.replicas = cfg.replicas.div_ceil(w) * w;
                    }
                    if sweeps.is_none() {
                        cfg.sweeps = cfg.sweeps.max(8192);
                    }
                }
            }
            if cfg.kernel != KernelKind::MetropolisMsc {
                if quench {
                    return Err(format!(
                        "--quench is only supported with Metropolis/SA kernels, not kernel '{}'",
                        cfg.kernel.as_str()
                    ));
                }
                if temp_final.is_some() {
                    return Err(format!(
                        "--temp-final is only supported with Metropolis/SA kernels, not kernel '{}'",
                        cfg.kernel.as_str()
                    ));
                }
            }
            if no_certify {
                cfg.certify_torus = false;
                cfg.warm_start_mwpm = false;
                cfg.kw_windows = 0;
            }
            if no_warm_start {
                cfg.warm_start_mwpm = false;
            }
            if let Some(j) = warm_start_jitter_deg {
                cfg.warm_start_jitter_deg = j;
            }
            if let Some(r) = replicas {
                cfg.replicas = r;
            }
            if let Some(k) = interval {
                if k == 0 {
                    cfg.no_rgcx = true;
                } else {
                    cfg.interval = k;
                }
            }
            if no_rgcx {
                cfg.no_rgcx = true;
            }
            if no_rcm_reorder {
                cfg.enable_rcm_reorder = false;
            }
            if let Some(s) = sweeps {
                cfg.sweeps = s;
            }
            if let Some(s0) = warmup {
                cfg.warmup_sweeps = s0;
            }
            if let Some(a) = alpha {
                cfg.alpha_deg = a;
            }
            if let Some(t) = temperature {
                cfg.temperature = t;
            }
            if let Some(tf) = temp_final {
                cfg.temp_final = Some(tf);
            }
            if quench {
                cfg.quench = true;
            }
            if let Some(att) = certify_attempts {
                cfg.certify_attempts = att;
            }
            if let Some(kw) = kw_windows {
                cfg.kw_windows = kw;
            }
            if profile.has_fields || !cfg.certify_torus {
                cfg.kw_windows = 0;
            }
            cfg.pair_schedule = ps;

            let report = run_solve_batch_with_ram_policy(
                graph,
                coloring,
                profile,
                cfg,
                BatchRunOptions {
                    trials,
                    seed,
                    cores: n_cores,
                    parallel_mode: pmode,
                    target_cut: target,
                    stop_on_target,
                    emit_spins,
                },
                allow_oversized_trial,
            )?;

            let dyn_param = if report.config.kernel == KernelKind::MetropolisMsc {
                let q = if report.config.quench { "+quench" } else { "" };
                if let Some(tf) = report.config.temp_final {
                    format!("T={:.3}->{:.3}{}", report.config.temperature, tf, q)
                } else {
                    format!("T={:.3}{}", report.config.temperature, q)
                }
            } else {
                format!("alpha={}", format_alpha_deg(report.config.alpha_deg))
            };
            let sched_label = if report.config.no_rgcx {
                "none"
            } else {
                report.config.pair_schedule.as_str()
            };
            if let Some(cert) = &report.certification {
                let hits_str = match &report.hit_statistics {
                    Some(hs) => format!("{}/{}", hs.hits, hs.trials),
                    None => "n/a".to_string(),
                };
                println!(
                    "graph={} N={} M={} colors={} kernel={} R={} k={} s0={} {} sched={}",
                    path.display(),
                    report.profile.num_nodes,
                    report.profile.num_edges,
                    report.profile.vertex_colors,
                    report.executed_kernel,
                    report.config.replicas,
                    report.config.interval,
                    report.config.warmup_sweeps,
                    dyn_param,
                    sched_label,
                );
                println!(
                    "cert=U:{} direct={} kw={}/{} kw_s={:.4} optimal={} outcome={} gap={:?} cert_s={:.4} ws={} ws_reps={} hits={} best={} ising_E={} mean={:.2} mean_trial_s={:.4} batch_s={:.4}",
                    cert.upper_bound.unwrap_or(0),
                    cert.certified_direct,
                    cert.kw_windows_run,
                    cert.kw_windows_requested,
                    cert.kw_time_s,
                    cert.certified_optimal,
                    cert.outcome.as_str(),
                    cert.optimality_gap,
                    cert.certify_time_s,
                    cert.warm_start_used,
                    cert.warm_start_replicas,
                    hits_str,
                    report.best_cut,
                    report.best_ising_energy,
                    report.mean_cut,
                    report.mean_trial_wall_s,
                    report.batch_wall_s,
                );
            } else {
                println!(
                    "graph={} N={} M={} colors={} kernel={} R={} k={} s0={} {} sched={}",
                    path.display(),
                    report.profile.num_nodes,
                    report.profile.num_edges,
                    report.profile.vertex_colors,
                    report.executed_kernel,
                    report.config.replicas,
                    report.config.interval,
                    report.config.warmup_sweeps,
                    dyn_param,
                    sched_label,
                );
                println!(
                    "hits={}/{} best={} ising_E={} mean={:.2} min={} mean_trial_s={:.4} batch_s={:.4} split=dyn:{:.1}%/align:{:.1}%/rgcx:{:.1}%",
                    report.hits,
                    report.trials,
                    report.best_cut,
                    report.best_ising_energy,
                    report.mean_cut,
                    report.min_cut,
                    report.mean_trial_wall_s,
                    report.batch_wall_s,
                    report.dynamics_pct,
                    report.align_pct,
                    report.rgcx_pct,
                );
            }

            if let Some(out_path) = json_out {
                write_json_pretty_file(&out_path, &report, "report")?;
            }
            Ok(())
        }
        Commands::Profile {
            path,
            no_certify,
            json,
        } => {
            let graph = load_gset_file(&path)?;
            let coloring = VertexColoring::compute(&graph);
            let profile = GraphProfile::analyze(&graph, &coloring);
            let auto_config = SolveConfig::auto_for(&profile, !no_certify);
            let out = ProfileOutput {
                profile,
                auto_config,
            };
            if json {
                write_json_pretty_stdout(&out, "profile")?;
            } else {
                println!(
                    "N={} M={} deg=[{},{}] bipartite={} colors={} weights=[{},{}] fields=[{},{}]({}) topology={:?}",
                    out.profile.num_nodes,
                    out.profile.num_edges,
                    out.profile.min_degree,
                    out.profile.max_degree,
                    out.profile.is_bipartite,
                    out.profile.vertex_colors,
                    out.profile.weight_min,
                    out.profile.weight_max,
                    out.profile.field_min,
                    out.profile.field_max,
                    out.profile.nonzero_fields,
                    out.profile.topology,
                );
                println!(
                    "auto: kernel={} R={} k={} s0={} sweeps={} alpha={}deg sched={} certify={} ws={}",
                    out.auto_config.kernel.as_str(),
                    out.auto_config.replicas,
                    out.auto_config.interval,
                    out.auto_config.warmup_sweeps,
                    out.auto_config.sweeps,
                    out.auto_config.alpha_deg,
                    out.auto_config.pair_schedule.as_str(),
                    out.auto_config.certify_torus,
                    out.auto_config.warm_start_mwpm,
                );
            }
            Ok(())
        }
        Commands::Certify {
            path,
            attempts,
            seed,
            kw_windows,
            cores,
            json,
        } => {
            let graph = load_gset_file(&path)?;
            let n_cores = cores.unwrap_or_else(num_cpus::get).max(1);
            let t0 = Instant::now();
            let res = certify_torus_graph_with_options(
                &graph,
                attempts,
                seed,
                true,
                n_cores,
                kw_windows > 0,
            )?;
            let dt = t0.elapsed().as_secs_f64();
            let out = match res {
                Some((dec, repair, torus_warm)) => {
                    let direct = dec.has_direct_witness;
                    let u = dec.upper_bound;
                    if !direct {
                        let effective_kw_windows = if dec.width >= 4 && dec.height >= 4 {
                            kw_windows
                        } else {
                            0
                        };
                        let kw = solve_kw_from_repair_with_warm(
                            &graph,
                            &repair,
                            torus_warm,
                            effective_kw_windows,
                            n_cores,
                        )?;
                        let kw_certified = kw.certified_optimal && kw.windows_run > 0;
                        let outcome = if kw.certified_optimal {
                            if kw.windows_run == 0 {
                                CertificationOutcome::CertifiedSeam
                            } else {
                                CertificationOutcome::CertifiedKw
                            }
                        } else {
                            CertificationOutcome::NotCertified
                        };
                        CertifyOutput {
                            supported_torus: true,
                            certify_time_s: dt,
                            width: Some(dec.width),
                            height: Some(dec.height),
                            odd_faces: Some(dec.odd_faces),
                            upper_bound: Some(u),
                            attempts_run: dec.attempts.len(),
                            first_feasible_try: dec.first_feasible_try,
                            certified_direct: false,
                            winding: Some(repair.winding()),
                            kw_windows_requested: kw_windows,
                            kw_windows_run: kw.windows_run,
                            kw_time_s: kw.elapsed_s,
                            kw_init_cut: Some(kw.init_cut),
                            kw_best_cut: Some(kw.best_cut),
                            certified_optimal: kw.certified_optimal,
                            outcome,
                            kw_certified,
                            optimality_gap: Some(u - kw.best_cut),
                            kw_window_records: kw.window_records,
                        }
                    } else {
                        CertifyOutput {
                            supported_torus: true,
                            certify_time_s: dt,
                            width: Some(dec.width),
                            height: Some(dec.height),
                            odd_faces: Some(dec.odd_faces),
                            upper_bound: Some(u),
                            attempts_run: dec.attempts.len(),
                            first_feasible_try: dec.first_feasible_try,
                            certified_direct: true,
                            winding: Some(repair.winding()),
                            kw_windows_requested: kw_windows,
                            kw_windows_run: 0,
                            kw_time_s: 0.0,
                            kw_init_cut: Some(u),
                            kw_best_cut: Some(u),
                            certified_optimal: true,
                            outcome: CertificationOutcome::CertifiedDirect,
                            kw_certified: false,
                            optimality_gap: Some(0),
                            kw_window_records: Vec::new(),
                        }
                    }
                }
                None => CertifyOutput {
                    supported_torus: false,
                    certify_time_s: dt,
                    width: None,
                    height: None,
                    odd_faces: None,
                    upper_bound: None,
                    attempts_run: 0,
                    first_feasible_try: None,
                    certified_direct: false,
                    winding: None,
                    kw_windows_requested: kw_windows,
                    kw_windows_run: 0,
                    kw_time_s: 0.0,
                    kw_init_cut: None,
                    kw_best_cut: None,
                    certified_optimal: false,
                    outcome: CertificationOutcome::NotCertified,
                    kw_certified: false,
                    optimality_gap: None,
                    kw_window_records: Vec::new(),
                },
            };
            if json {
                write_json_pretty_stdout(&out, "certify output")?;
            } else if out.supported_torus {
                println!(
                    "torus={}x{} odd_faces={} upper_bound={} direct={} winding={:?} attempts={} cert_s={:.4} kw={}/{} kw_init={:?} kw_best={:?} optimal={} outcome={} gap={:?} kw_s={:.4} total_s={:.4}",
                    out.width.unwrap_or(0),
                    out.height.unwrap_or(0),
                    out.odd_faces.unwrap_or(0),
                    out.upper_bound.unwrap_or(0),
                    out.certified_direct,
                    out.winding.unwrap_or([false, false]),
                    out.attempts_run,
                    out.certify_time_s,
                    out.kw_windows_run,
                    out.kw_windows_requested,
                    out.kw_init_cut,
                    out.kw_best_cut,
                    out.certified_optimal,
                    out.outcome.as_str(),
                    out.optimality_gap,
                    out.kw_time_s,
                    out.certify_time_s + out.kw_time_s,
                );
            } else {
                println!(
                    "supported_torus=false outcome={} time_s={:.4}",
                    out.outcome.as_str(),
                    out.certify_time_s
                );
            }
            Ok(())
        }
        Commands::TorusCert {
            width,
            height,
            seed,
            kw_windows,
            cores,
            emit_cert_bundle,
            json_out,
        } => {
            let n_cores = cores.unwrap_or_else(num_cpus::get).max(1);
            let torus = BitPackedTorus::generate_pm1(width, height, seed)?;
            let keep_dual = emit_cert_bundle.is_some();
            let res = torus.certify_kw(kw_windows, n_cores, keep_dual)?;
            let (bundle_dir_str, sha256_opt) = if let Some(dir) = emit_cert_bundle {
                let manifest = write_cert_bundle(&dir, &torus, seed, &res)?;
                (Some(dir.display().to_string()), Some(manifest.sha256))
            } else {
                (None, None)
            };
            let out = TorusCertOutput {
                width: res.width,
                height: res.height,
                seed,
                cores: n_cores,
                positive_edges_p: res.positive_edges_p,
                odd_faces: res.odd_faces,
                matching_cost: res.matching_cost,
                upper_bound_u: res.upper_bound_u,
                winding: res.winding,
                init_cut: res.init_cut,
                witness_cut: res.witness_cut,
                certified_direct: res.certified_direct,
                certified_optimal: res.certified_optimal,
                optimality_gap: res.upper_bound_u - res.witness_cut,
                kw_windows_requested: kw_windows,
                windows_used: res.windows_used,
                cert_s: res.cert_s,
                kw_s: res.kw_s,
                total_s: res.total_s,
                bundle_dir: bundle_dir_str,
                sha256: sha256_opt,
            };
            println!(
                "torus={}x{} seed={} cores={} P={} odd_faces={} matching_cost={} U={} witness_cut={} gap={} optimal={} direct={} winding={:?} windows={}/{} cert_s={:.4} kw_s={:.4} total_s={:.4}",
                out.width,
                out.height,
                out.seed,
                out.cores,
                out.positive_edges_p,
                out.odd_faces,
                out.matching_cost,
                out.upper_bound_u,
                out.witness_cut,
                out.optimality_gap,
                out.certified_optimal,
                out.certified_direct,
                out.winding,
                out.windows_used,
                out.kw_windows_requested,
                out.cert_s,
                out.kw_s,
                out.total_s,
            );
            if let Some(out_path) = json_out {
                write_json_pretty_file(&out_path, &out, "torus-cert output")?;
            }
            Ok(())
        }
        Commands::Factorized(args) => {
            let FactorizedArgs {
                path,
                kernel,
                replicas,
                sweeps,
                warmup,
                interval,
                alpha,
                exact_f64,
                temperature,
                temp_final,
                quench,
                no_rgcx,
                pair_schedule,
                time_limit,
                seed,
                cores,
                emit_spins,
                json_out,
            } = *args;
            let k = FactorizedKernel::parse(&kernel)?;
            let ps = PairSchedule::parse(&pair_schedule)?;
            let n_cores = cores.unwrap_or_else(num_cpus::get).max(1);
            let t_load = Instant::now();
            let model = FactorizedIsing::load_plf_file(&path)?;
            let load_s = t_load.elapsed().as_secs_f64();

            let cfg = FactorizedSolveConfig {
                kernel: k,
                replicas,
                sweeps,
                warmup,
                interval: if interval == 0 { 1 } else { interval },
                alpha_deg: alpha,
                temperature,
                temp_final,
                quench,
                no_rgcx: no_rgcx || interval == 0,
                pair_schedule: ps,
                time_limit_s: time_limit,
                seed,
                cores: n_cores,
                exact_f64,
            };
            let res = solve_factorized(&model, &cfg)?;
            let spins = if emit_spins {
                Some(format_binary_spins(&res.best_x))
            } else {
                None
            };
            println!(
                "factorized={} N={} M={} nnz={} reg_edges={} R={} sweeps={} rgcx={} quench={} best_E={:.6} data_E={:.6} reg_E={:.6} rel_res={:.5} wall_s={:.4} (dyn={:.4} rgcx={:.4} q={:.4}) exchanged={}/{}",
                res.kernel.as_str(),
                res.num_vars,
                res.num_meas,
                res.nnz_a,
                res.num_reg_edges,
                res.replicas,
                res.sweeps_executed,
                res.rgcx_enabled,
                res.quench,
                res.best_energy,
                res.best_data_energy,
                res.best_reg_energy,
                res.best_rel_residual,
                res.wall_s,
                res.dynamics_s,
                res.rgcx_s,
                res.quench_s,
                res.rgcx_stats.exchanged_clusters,
                res.rgcx_stats.total_clusters,
            );
            if let Some(out_path) = json_out {
                let out = FactorizedCliOutput {
                    kernel: res.kernel,
                    replicas: res.replicas,
                    sweeps_executed: res.sweeps_executed,
                    rgcx_enabled: res.rgcx_enabled,
                    pair_schedule: res.pair_schedule,
                    quench: res.quench,
                    seed: res.seed,
                    cores: res.cores,
                    alpha_deg_used: res.alpha_deg_used,
                    f32_simd_used: res.f32_simd_used,
                    temp_init_used: res.temp_init_used,
                    temp_final_used: res.temp_final_used,
                    num_vars: res.num_vars,
                    num_meas: res.num_meas,
                    nnz_a: res.nnz_a,
                    num_reg_edges: res.num_reg_edges,
                    best_energy: res.best_energy,
                    best_data_energy: res.best_data_energy,
                    best_reg_energy: res.best_reg_energy,
                    best_linear_energy: res.best_linear_energy,
                    best_rel_residual: res.best_rel_residual,
                    load_s,
                    wall_s: res.wall_s,
                    dynamics_s: res.dynamics_s,
                    rgcx_s: res.rgcx_s,
                    quench_s: res.quench_s,
                    rgcx_passes: res.rgcx_passes,
                    rgcx_stats: res.rgcx_stats,
                    quench_flips: res.quench_flips,
                    best_spins: spins,
                };
                write_json_pretty_file(&out_path, &out, "factorized output")?;
            }
            Ok(())
        }
        Commands::GenerateTorus {
            dim,
            length,
            seed,
            out,
        } => {
            let tdim = match dim {
                2 => TorusDim::D2,
                3 => TorusDim::D3,
                other => return Err(format!("invalid --dim {}: expected 2 or 3", other)),
            };
            let (n, m) = write_torus_gset(&out, tdim, length, seed)?;
            println!(
                "generated dim={}D L={} N={} M={} seed={} out={}",
                dim,
                length,
                n,
                m,
                seed,
                out.display()
            );
            Ok(())
        }
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {}", e);
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::format_alpha_deg;

    #[test]
    fn format_alpha_deg_uses_scientific_below_one_hundredth() {
        assert_eq!(format_alpha_deg(1.5), "1.50deg");
        assert_eq!(format_alpha_deg(0.01), "0.01deg");
        assert_eq!(format_alpha_deg(1.2e-5), "1.200e-5deg");
        assert_eq!(format_alpha_deg(0.002), "2.000e-3deg");
    }
}

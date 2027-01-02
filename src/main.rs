use clap::{Parser, Subcommand};
use phaseloom::bit_torus::{BitPackedTorus, CertBundleSha256};
use phaseloom::factorized::{
    format_binary_spins, solve_factorized, FactorizedIsing, FactorizedKernel, FactorizedRgcxStats,
    FactorizedSolveConfig,
};
use phaseloom::graph::{load_gset_file, write_torus_gset, TorusDim, VertexColoring};
use phaseloom::kw_window::{solve_kw_from_repair_with_warm, KwWindowRecord};
use phaseloom::profile::{GraphProfile, KernelKind, ParallelMode, S3Dynamics, SolveConfig};
use phaseloom::rgcx::PairSchedule;
use phaseloom::s3::S3RetractionMode;
use phaseloom::solver::{
    run_solve_batch_with_ram_policy, BatchRunOptions, CertificationOutcome,
};
use phaseloom::torus_cert::certify_torus_graph_with_options;
use serde::Serialize;
use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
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
    #[arg(long, alias = "retraction", help = "S3 f32 retraction mode: cayley or projective")]
    s3_retraction: Option<String>,
    #[arg(long, help = "S3 dynamics: auto, f64-exp, f32-cayley, or f32-projective")]
    s3_dynamics: Option<String>,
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
    #[arg(long, allow_hyphen_values = true, help = "Known target objective (edge cut without fields, or 2*cut - sum(h_i*s_i) with fields) for hit tracking and optional early stop")]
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
                s3_dynamics,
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
            let auto_cfg = SolveConfig::auto_for(&profile, !no_certify);
            let cert_eligible = auto_cfg.certify_torus;
            let mut cfg = auto_cfg;

            let parsed_retraction = match s3_retraction.as_deref() {
                Some(s) => Some(S3RetractionMode::parse(s)?),
                None => None,
            };
            let parsed_s3_dynamics = match s3_dynamics.as_deref() {
                Some(s) => Some(S3Dynamics::parse(s)?),
                None => None,
            };
            let ps = PairSchedule::parse(&pair_schedule)?;
            let pmode = ParallelMode::parse(&parallel_mode)?;
            let n_cores = cores.unwrap_or_else(num_cpus::get).max(1);

            let lower_kernel = kernel.to_ascii_lowercase();
            let kernel_s3_f32 = matches!(lower_kernel.as_str(), "s3-f32" | "s3-cayley" | "s3-fast");
            let explicit_k = if kernel_s3_f32 {
                Some(KernelKind::S3)
            } else {
                KernelKind::parse_explicit(&kernel)?
            };

            if let Some(ek) = explicit_k {
                if ek == KernelKind::S3 {
                    cfg = SolveConfig::auto_for_s3(&profile);
                    if kernel_s3_f32 {
                        cfg.replicas = 48;
                        cfg.certify_torus = false;
                        cfg.kw_windows = 0;
                    } else {
                        cfg.certify_torus = cert_eligible;
                    }
                    cfg.warm_start_mwpm = false;
                } else {
                    cfg.kernel = ek;
                    if ek == KernelKind::MetropolisMsc {
                        if replicas.is_none() {
                            let w = ek.lane_width();
                            cfg.replicas = cfg.replicas.div_ceil(w) * w;
                        }
                        if sweeps.is_none() {
                            cfg.sweeps = cfg.sweeps.max(8192);
                        }
                    }
                }
            }

            if cfg.kernel != KernelKind::S3 {
                if parsed_retraction.is_some() {
                    return Err(format!(
                        "--s3-retraction is only supported with S3 kernels, not kernel '{}'",
                        cfg.kernel.as_str()
                    ));
                }
                if parsed_s3_dynamics.is_some() {
                    return Err(format!(
                        "--s3-dynamics is only supported with S3 kernels, not kernel '{}'",
                        cfg.kernel.as_str()
                    ));
                }
            } else if kernel_s3_f32 {
                if parsed_s3_dynamics == Some(S3Dynamics::F64Exp) {
                    return Err(format!(
                        "--s3-dynamics f64-exp conflicts with --kernel {}",
                        lower_kernel
                    ));
                }
                if let (Some(d), Some(r)) = (parsed_s3_dynamics, parsed_retraction) {
                    if let Some(dm) = d.retraction_mode() {
                        if dm != r {
                            return Err(format!(
                                "--s3-dynamics '{}' conflicts with --s3-retraction '{}'",
                                d.as_str(),
                                r.as_str()
                            ));
                        }
                    }
                }
                let effective_dyn = match (parsed_s3_dynamics, parsed_retraction) {
                    (Some(S3Dynamics::F32Cayley), _) => S3Dynamics::F32Cayley,
                    (Some(S3Dynamics::F32Projective), _) => S3Dynamics::F32Projective,
                    (Some(S3Dynamics::Auto) | None, Some(r)) => S3Dynamics::from_retraction(r),
                    (Some(S3Dynamics::Auto) | None, None) => S3Dynamics::F32Cayley,
                    (Some(S3Dynamics::F64Exp), _) => unreachable!(),
                };
                if lower_kernel == "s3-cayley" && effective_dyn != S3Dynamics::F32Cayley {
                    return Err(format!(
                        "--kernel s3-cayley conflicts with '{}'",
                        effective_dyn.as_str()
                    ));
                }
                cfg.s3_dynamics = effective_dyn;
            } else {
                match (parsed_s3_dynamics, parsed_retraction) {
                    (Some(S3Dynamics::F64Exp), Some(_)) => {
                        return Err(
                            "--s3-retraction is not supported with --s3-dynamics f64-exp"
                                .to_string(),
                        );
                    }
                    (Some(d), Some(r)) => {
                        if let Some(dm) = d.retraction_mode() {
                            if dm != r {
                                return Err(format!(
                                    "--s3-dynamics '{}' conflicts with --s3-retraction '{}'",
                                    d.as_str(),
                                    r.as_str()
                                ));
                            }
                        }
                        cfg.s3_dynamics = S3Dynamics::from_retraction(r);
                    }
                    (Some(d), None) => {
                        cfg.s3_dynamics = d;
                    }
                    (None, Some(r)) => {
                        cfg.s3_dynamics = S3Dynamics::from_retraction(r);
                    }
                    (None, None) => {
                        cfg.s3_dynamics = S3Dynamics::Auto;
                    }
                }
            }

            if cfg.kernel != KernelKind::MetropolisMsc {
                if quench {
                    return Err(format!(
                        "--quench is only supported with Metropolis/SA kernels, not kernel '{}'",
                        if kernel_s3_f32 {
                            "s3-f32"
                        } else {
                            cfg.kernel.as_str()
                        }
                    ));
                }
                if temp_final.is_some() {
                    return Err(format!(
                        "--temp-final is only supported with Metropolis/SA kernels, not kernel '{}'",
                        if kernel_s3_f32 {
                            "s3-f32"
                        } else {
                            cfg.kernel.as_str()
                        }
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
                    emit_spins: emit_spins && json_out.is_some(),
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
            let score_label = if report.profile.has_fields {
                let cut_str = report
                    .best_edge_cut
                    .map(|c| c.raw().to_string())
                    .unwrap_or_else(|| "n/a".to_string());
                format!("best_obj={} cut={}", report.best_objective.raw(), cut_str)
            } else {
                format!("best={}", report.best_edge_cut.map_or(report.best_cut, |c| c.raw()))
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
                    "cert=U:{} direct={} kw={}/{} kw_s={:.4} optimal={} outcome={} gap={:?} cert_s={:.4} ws={} ws_reps={} hits={} {} ising_E={} mean={:.2} mean_trial_s={:.4} batch_s={:.4}",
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
                    score_label,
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
                    "hits={}/{} {} ising_E={} mean={:.2} min={} mean_trial_s={:.4} batch_s={:.4} split=dyn:{:.1}%/align:{:.1}%/rgcx:{:.1}%",
                    report.hits,
                    report.trials,
                    score_label,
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
            let (res, bundle_dir_str, sha256_opt) = if let Some(dir) = emit_cert_bundle {
                let (res, manifest) =
                    torus.certify_kw_streaming_bundle(kw_windows, n_cores, &dir, seed)?;
                (res, Some(dir.display().to_string()), Some(manifest.sha256))
            } else {
                let res = torus.certify_kw(kw_windows, n_cores, false)?;
                (res, None, None)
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

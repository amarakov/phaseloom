use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "phaseloom", version, about = "SCS-free continuous-phase S1/S3 + Butterfly2 RGCX + 64-way MSC Metropolis + MWPM 2D torus MaxCut solver")]
pub(super) struct Cli {
    #[command(subcommand)]
    pub(super) command: Commands,
}

#[derive(clap::Args)]
pub(super) struct SolveArgs {
    #[arg(help = "Path to GSET graph file")]
    pub(super) path: PathBuf,
    #[arg(long, default_value = "auto", help = "Kernel: auto, s1, s3, s3-f32, metropolis, or metropolis-msc")]
    pub(super) kernel: String,
    #[arg(long, alias = "retraction", help = "S3 f32 retraction mode: cayley or projective")]
    pub(super) s3_retraction: Option<String>,
    #[arg(long, help = "S3 dynamics: auto, f64-exp, f32-cayley, or f32-projective")]
    pub(super) s3_dynamics: Option<String>,
    #[arg(long, default_value_t = false, help = "Disable 2D torus warpblossom certification")]
    pub(super) no_certify: bool,
    #[arg(long, default_value_t = false, help = "Disable 50/50 shifted-seam MWPM warm-start")]
    pub(super) no_warm_start: bool,
    #[arg(long, help = "MWPM warm-start phase jitter in degrees (default: 5.0)")]
    pub(super) warm_start_jitter_deg: Option<f64>,
    #[arg(short = 'R', long, help = "Replica count R")]
    pub(super) replicas: Option<usize>,
    #[arg(short = 'k', long, help = "Sweeps between RGCX passes")]
    pub(super) interval: Option<usize>,
    #[arg(short = 's', long, help = "Total sweeps per replica")]
    pub(super) sweeps: Option<usize>,
    #[arg(long, help = "Warmup sweeps s0 before first RGCX pass")]
    pub(super) warmup: Option<usize>,
    #[arg(long, help = "Fixed step angle alpha in degrees")]
    pub(super) alpha: Option<f64>,
    #[arg(short = 'T', long, help = "Physical Ising temperature T for Metropolis/SA")]
    pub(super) temperature: Option<f64>,
    #[arg(long, help = "Final physical Ising temperature for geometric SA cooling (requires < T)")]
    pub(super) temp_final: Option<f64>,
    #[arg(long, default_value_t = false, help = "Run greedy T=0 single-spin-flip quench to local minimum on Metropolis/SA")]
    pub(super) quench: bool,
    #[arg(long, default_value_t = false, help = "Disable color-contiguous RCM vertex reordering")]
    pub(super) no_rcm_reorder: bool,
    #[arg(long, default_value_t = false, help = "Disable RGCX crossover passes")]
    pub(super) no_rgcx: bool,
    #[arg(long, default_value = "butterfly2", help = "RGCX pair schedule: butterfly2 or all")]
    pub(super) pair_schedule: String,
    #[arg(long, default_value_t = 1, help = "Number of independent trials")]
    pub(super) trials: usize,
    #[arg(long, default_value_t = 1, help = "Base random seed")]
    pub(super) seed: u64,
    #[arg(long, help = "CPU worker threads (default: logical cores)")]
    pub(super) cores: Option<usize>,
    #[arg(long, default_value = "inside", help = "Parallel mode: inside or trials")]
    pub(super) parallel_mode: String,
    #[arg(long, allow_hyphen_values = true, help = "Known target objective (edge cut without fields, or 2*cut - sum(h_i*s_i) with fields) for hit tracking and optional early stop")]
    pub(super) target: Option<i64>,
    #[arg(long, default_value_t = false, help = "Stop a trial immediately upon reaching target")]
    pub(super) stop_on_target: bool,
    #[arg(long, help = "Certifier tie-break attempts on 2D signed torus")]
    pub(super) certify_attempts: Option<usize>,
    #[arg(long, help = "Khoshbakht-Weigel (W-2)x(H-2) planar MWPM windows after torus certifier")]
    pub(super) kw_windows: Option<usize>,
    #[arg(long, default_value_t = false, help = "Include per-trial best spin vector (0/1 string of length N) in JSON output")]
    pub(super) emit_spins: bool,
    #[arg(long, default_value_t = false, help = "Allow a single trial whose estimated working set exceeds the 4.0 GiB RAM guard")]
    pub(super) allow_oversized_trial: bool,
    #[arg(long, help = "Write full JSON solve report to PATH")]
    pub(super) json_out: Option<PathBuf>,
}

#[derive(clap::Args)]
pub(super) struct FactorizedArgs {
    #[arg(help = "Path to PLF binary factorized instance file")]
    pub(super) path: PathBuf,
    #[arg(long, default_value = "s1", help = "Kernel: s1, s3, or sa")]
    pub(super) kernel: String,
    #[arg(short = 'R', long, default_value_t = 16, help = "Replica count R")]
    pub(super) replicas: usize,
    #[arg(short = 's', long, default_value_t = 128, help = "Total sweeps per replica")]
    pub(super) sweeps: usize,
    #[arg(long, default_value_t = 32, help = "Warmup sweeps before first Butterfly2 pass")]
    pub(super) warmup: usize,
    #[arg(short = 'k', long, default_value_t = 32, help = "Sweeps between Butterfly2 passes")]
    pub(super) interval: usize,
    #[arg(long, help = "Fixed step angle alpha in degrees for S1/S3")]
    pub(super) alpha: Option<f64>,
    #[arg(long, default_value_t = false, help = "Use scalar f64 trig dynamics instead of f32 W8 NEON projective retraction")]
    pub(super) exact_f64: bool,
    #[arg(short = 'T', long, help = "Initial temperature T for SA")]
    pub(super) temperature: Option<f64>,
    #[arg(long, help = "Final temperature for geometric SA cooling")]
    pub(super) temp_final: Option<f64>,
    #[arg(long, default_value_t = false, help = "Run exact 0-T greedy quench at end of solve")]
    pub(super) quench: bool,
    #[arg(long, default_value_t = false, help = "Disable Butterfly2 cluster recombination")]
    pub(super) no_rgcx: bool,
    #[arg(long, default_value = "butterfly2", help = "Pair schedule: butterfly2 or all")]
    pub(super) pair_schedule: String,
    #[arg(long, help = "Optional wall-clock time limit in seconds")]
    pub(super) time_limit: Option<f64>,
    #[arg(long, default_value_t = 1, help = "Base random seed")]
    pub(super) seed: u64,
    #[arg(long, help = "CPU worker threads (default: logical cores)")]
    pub(super) cores: Option<usize>,
    #[arg(long, default_value_t = false, help = "Include best binary vector (0/1 string of length N) in JSON output")]
    pub(super) emit_spins: bool,
    #[arg(long, help = "Write full JSON solve report to PATH")]
    pub(super) json_out: Option<PathBuf>,
}

#[derive(Subcommand)]
pub(super) enum Commands {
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
    #[cfg(feature = "torus-cert")]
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
    #[cfg(feature = "torus-cert")]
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


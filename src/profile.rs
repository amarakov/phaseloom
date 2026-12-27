use crate::graph::{Graph, VertexColoring};
use crate::rgcx::PairSchedule;
use crate::torus_cert::detect_signed_torus_dimensions;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TopologyClass {
    SignedTorus2D { width: usize, height: usize },
    WeightedBimodal2D,
    Bipartite3D,
    GeneralSparse,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GraphProfile {
    pub num_nodes: usize,
    pub num_edges: usize,
    pub min_degree: usize,
    pub max_degree: usize,
    pub mean_degree: f64,
    pub is_bipartite: bool,
    pub vertex_colors: usize,
    pub weight_min: i8,
    pub weight_max: i8,
    pub unit_weights: bool,
    pub topology: TopologyClass,
}

impl GraphProfile {
    pub fn analyze(graph: &Graph, coloring: &VertexColoring) -> Self {
        let n = graph.num_nodes();
        let m = graph.num_edges();
        let mean_degree = if n > 0 {
            (2.0 * m as f64) / (n as f64)
        } else {
            0.0
        };
        let has_non_unit_weight = !graph.unit_weights()
            && (graph.weight_min().unsigned_abs() > 1 || graph.weight_max().unsigned_abs() > 1);

        let topology = if let Some((width, height)) = detect_signed_torus_dimensions(graph) {
            TopologyClass::SignedTorus2D { width, height }
        } else if has_non_unit_weight && graph.max_degree() <= 8 {
            TopologyClass::WeightedBimodal2D
        } else if coloring.is_bipartite()
            && graph.unit_weights()
            && graph.min_degree() == 6
            && graph.max_degree() == 6
        {
            TopologyClass::Bipartite3D
        } else {
            TopologyClass::GeneralSparse
        };

        Self {
            num_nodes: n,
            num_edges: m,
            min_degree: graph.min_degree(),
            max_degree: graph.max_degree(),
            mean_degree,
            is_bipartite: coloring.is_bipartite(),
            vertex_colors: coloring.num_colors(),
            weight_min: graph.weight_min(),
            weight_max: graph.weight_max(),
            unit_weights: graph.unit_weights(),
            topology,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum KernelKind {
    S1,
    S3,
    MetropolisMsc,
}

impl KernelKind {
    pub fn parse_explicit(s: &str) -> Result<Option<Self>, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(None),
            "s1" => Ok(Some(Self::S1)),
            "s3" => Ok(Some(Self::S3)),
            "metropolis-msc" | "msc" => Ok(Some(Self::MetropolisMsc)),
            other => Err(format!(
                "invalid kernel '{}': expected auto, s1, s3, or metropolis-msc",
                other
            )),
        }
    }

    pub const fn lane_width(self) -> usize {
        match self {
            Self::S1 => 8,
            Self::S3 => 2,
            Self::MetropolisMsc => 64,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::S1 => "s1",
            Self::S3 => "s3",
            Self::MetropolisMsc => "metropolis-msc",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ParallelMode {
    #[default]
    Inside,
    Trials,
}

impl ParallelMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "inside" => Ok(Self::Inside),
            "trials" => Ok(Self::Trials),
            other => Err(format!(
                "invalid parallel mode '{}': expected inside or trials",
                other
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Inside => "inside",
            Self::Trials => "trials",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolveConfig {
    pub kernel: KernelKind,
    pub replicas: usize,
    pub sweeps: usize,
    pub warmup_sweeps: usize,
    pub interval: usize,
    pub alpha_deg: f64,
    pub temperature: f64,
    pub s3_random_cuts: usize,
    pub pair_schedule: PairSchedule,
    pub certify_torus: bool,
    pub certify_attempts: usize,
    pub warm_start_mwpm: bool,
    pub warm_start_jitter_deg: f64,
    pub warm_start_random_frac: f64,
    #[serde(default)]
    pub kw_windows: usize,
}

impl SolveConfig {
    pub fn auto_for(profile: &GraphProfile, certify_enabled: bool) -> Self {
        match profile.topology {
            TopologyClass::SignedTorus2D { .. } => {
                let n = profile.num_nodes;
                let replicas = if n <= 1_500 {
                    32
                } else if n < 150_000 {
                    64
                } else {
                    128
                };
                let sweeps = if n >= 150_000 { 8192 } else { 4096 };
                if certify_enabled {
                    Self {
                        kernel: KernelKind::S1,
                        replicas,
                        sweeps,
                        warmup_sweeps: 64,
                        interval: 64,
                        alpha_deg: 3.5,
                        temperature: 0.23,
                        s3_random_cuts: 4,
                        pair_schedule: PairSchedule::Butterfly2,
                        certify_torus: true,
                        certify_attempts: 1,
                        warm_start_mwpm: true,
                        warm_start_jitter_deg: 15.0,
                        warm_start_random_frac: 0.50,
                        kw_windows: 0,
                    }
                } else {
                    Self {
                        kernel: KernelKind::S1,
                        replicas,
                        sweeps,
                        warmup_sweeps: if n <= 1_500 { 64 } else { 256 },
                        interval: 64,
                        alpha_deg: 1.5,
                        temperature: 0.23,
                        s3_random_cuts: 4,
                        pair_schedule: PairSchedule::Butterfly2,
                        certify_torus: false,
                        certify_attempts: 1,
                        warm_start_mwpm: false,
                        warm_start_jitter_deg: 15.0,
                        warm_start_random_frac: 0.50,
                        kw_windows: 0,
                    }
                }
            }
            TopologyClass::WeightedBimodal2D => Self {
                kernel: KernelKind::S3,
                replicas: 48,
                sweeps: 4096,
                warmup_sweeps: 256,
                interval: 128,
                alpha_deg: 0.5,
                temperature: 0.23,
                s3_random_cuts: 4,
                pair_schedule: PairSchedule::Butterfly2,
                certify_torus: false,
                certify_attempts: 1,
                warm_start_mwpm: false,
                warm_start_jitter_deg: 15.0,
                warm_start_random_frac: 0.50,
                kw_windows: 0,
            },
            TopologyClass::Bipartite3D => Self {
                kernel: KernelKind::S1,
                replicas: 64,
                sweeps: 4096,
                warmup_sweeps: 256,
                interval: 128,
                alpha_deg: 7.0,
                temperature: 0.23,
                s3_random_cuts: 4,
                pair_schedule: PairSchedule::Butterfly2,
                certify_torus: false,
                certify_attempts: 1,
                warm_start_mwpm: false,
                warm_start_jitter_deg: 15.0,
                warm_start_random_frac: 0.50,
                kw_windows: 0,
            },
            TopologyClass::GeneralSparse => Self {
                kernel: KernelKind::S1,
                replicas: 64,
                sweeps: 2048,
                warmup_sweeps: 256,
                interval: 64,
                alpha_deg: 1.5,
                temperature: 0.23,
                s3_random_cuts: 4,
                pair_schedule: PairSchedule::Butterfly2,
                certify_torus: false,
                certify_attempts: 1,
                warm_start_mwpm: false,
                warm_start_jitter_deg: 15.0,
                warm_start_random_frac: 0.50,
                kw_windows: 0,
            },
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        let w = self.kernel.lane_width();
        if self.replicas < w || self.replicas % w != 0 {
            return Err(format!(
                "replicas ({}) must be a positive multiple of lane width {} for kernel {}",
                self.replicas,
                w,
                self.kernel.as_str()
            ));
        }
        if self.interval == 0 {
            return Err("interval must be >= 1".to_string());
        }
        if !self.alpha_deg.is_finite() || self.alpha_deg <= 0.0 {
            return Err(format!("alpha_deg must be finite and > 0, got {}", self.alpha_deg));
        }
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(format!(
                "temperature must be finite and >= 0, got {}",
                self.temperature
            ));
        }
        if !self.warm_start_jitter_deg.is_finite() || self.warm_start_jitter_deg < 0.0 {
            return Err(format!(
                "warm_start_jitter_deg must be finite and >= 0, got {}",
                self.warm_start_jitter_deg
            ));
        }
        if !self.warm_start_random_frac.is_finite()
            || !(0.0..=1.0).contains(&self.warm_start_random_frac)
        {
            return Err(format!(
                "warm_start_random_frac must be in [0, 1], got {}",
                self.warm_start_random_frac
            ));
        }
        if self.certify_torus && self.certify_attempts == 0 {
            return Err("certify_attempts must be >= 1".to_string());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
        assert_eq!(c2.warm_start_jitter_deg, 15.0);
        assert_eq!(c2.warm_start_random_frac, 0.50);

        let c2_nc = SolveConfig::auto_for(&p2, false);
        assert_eq!(c2_nc.warmup_sweeps, 256);
        assert_eq!(c2_nc.alpha_deg, 1.5);
        assert!(!c2_nc.certify_torus);
        assert!(!c2_nc.warm_start_mwpm);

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
    }
}

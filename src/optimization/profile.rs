use crate::graph::{detect_signed_torus_dimensions, Graph, VertexColoring, RCM_MIN_NODES};
use crate::exchange::PairSchedule;
use crate::kernels::s3::S3RetractionMode;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TopologyClass {
    SignedTorus2D { width: usize, height: usize },
    WeightedBimodal2D,
    Bipartite3D,
    FieldIsing,
    GeneralSparse,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RecognizedTopology {
    SignedTorus2D { width: usize, height: usize },
    None,
}

impl RecognizedTopology {
    pub fn recognize(graph: &Graph) -> Self {
        match detect_signed_torus_dimensions(graph) {
            Some((width, height)) => Self::SignedTorus2D { width, height },
            None => Self::None,
        }
    }

    #[inline]
    pub const fn signed_torus_2d(self) -> Option<(usize, usize)> {
        match self {
            Self::SignedTorus2D { width, height } => Some((width, height)),
            Self::None => None,
        }
    }

    #[inline]
    pub const fn is_validated_periodic(self) -> bool {
        matches!(self, Self::SignedTorus2D { .. })
    }
}

fn default_mean_abs_weight() -> f64 {
    1.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GraphFacts {
    pub num_nodes: usize,
    pub num_edges: usize,
    pub min_degree: usize,
    pub max_degree: usize,
    pub mean_degree: f64,
    pub is_bipartite: bool,
    pub vertex_colors: usize,
    pub weight_min: i32,
    pub weight_max: i32,
    #[serde(default = "default_mean_abs_weight")]
    pub mean_abs_weight: f64,
    pub unit_weights: bool,
    pub has_fields: bool,
    pub nonzero_fields: usize,
    pub field_min: i32,
    pub field_max: i32,
}

impl GraphFacts {
    pub fn measure(graph: &Graph, coloring: &VertexColoring) -> Self {
        assert_eq!(
            coloring.graph_id(),
            graph.graph_id(),
            "coloring graph_id {} does not match graph graph_id {}",
            coloring.graph_id(),
            graph.graph_id()
        );
        let n = graph.num_nodes();
        let m = graph.num_edges();
        let mean_degree = if n > 0 {
            (2.0 * m as f64) / (n as f64)
        } else {
            0.0
        };
        let mean_abs_weight = if m > 0 {
            if graph.unit_weights() {
                1.0
            } else {
                let sum_abs: u128 = graph
                    .edges()
                    .iter()
                    .map(|&(_, _, w)| u128::from(w.unsigned_abs()))
                    .sum();
                let avg = (sum_abs as f64) / (m as f64);
                if avg > 0.0 {
                    avg
                } else {
                    1.0
                }
            }
        } else if graph.nonzero_fields() > 0 {
            let sum_abs: u128 = graph
                .fields()
                .iter()
                .filter(|&&h| h != 0)
                .map(|&h| u128::from(h.unsigned_abs()))
                .sum();
            (sum_abs as f64) / (graph.nonzero_fields() as f64)
        } else {
            1.0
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
            mean_abs_weight,
            unit_weights: graph.unit_weights(),
            has_fields: graph.has_fields(),
            nonzero_fields: graph.nonzero_fields(),
            field_min: graph.field_min(),
            field_max: graph.field_max(),
        }
    }

    #[inline]
    pub fn has_non_unit_weights(&self) -> bool {
        !self.unit_weights
            && (self.weight_min.unsigned_abs() > 1 || self.weight_max.unsigned_abs() > 1)
    }

    #[inline]
    pub fn is_4_regular_unit_field_free(&self) -> bool {
        !self.has_fields
            && self.num_nodes > 0
            && self.unit_weights
            && self.min_degree == 4
            && self.max_degree == 4
    }

    #[inline]
    pub fn is_bipartite_4_regular_unit_field_free(&self) -> bool {
        self.is_bipartite && self.is_4_regular_unit_field_free()
    }

    #[inline]
    pub fn matches_signed_torus_2d(&self, width: usize, height: usize) -> bool {
        self.is_4_regular_unit_field_free()
            && width >= 3
            && height >= 3
            && width.checked_mul(height) == Some(self.num_nodes)
            && self.num_nodes.checked_mul(2) == Some(self.num_edges)
    }

    #[inline]
    pub fn max_abs_weight(&self) -> u32 {
        self.weight_min
            .unsigned_abs()
            .max(self.weight_max.unsigned_abs())
    }

    #[inline]
    pub fn max_abs_field(&self) -> u32 {
        self.field_min
            .unsigned_abs()
            .max(self.field_max.unsigned_abs())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendCapabilities {
    pub torus_certification_eligible: bool,
    pub packed_msc_eligible: bool,
    pub unit_deg4_fast_path: bool,
}

impl BackendCapabilities {
    pub fn mathematical(facts: &GraphFacts, recognized: RecognizedTopology) -> Self {
        Self {
            torus_certification_eligible: matches!(
                recognized,
                RecognizedTopology::SignedTorus2D { width, height }
                    if facts.matches_signed_torus_2d(width, height)
            ),
            packed_msc_eligible: facts.is_bipartite_4_regular_unit_field_free(),
            unit_deg4_fast_path: false,
        }
    }

    pub fn from_graph(
        graph: &Graph,
        facts: &GraphFacts,
        recognized: RecognizedTopology,
    ) -> Self {
        let mut caps = Self::mathematical(facts, recognized);
        caps.unit_deg4_fast_path = graph.uses_unit_deg4_storage();
        caps
    }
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
    pub weight_min: i32,
    pub weight_max: i32,
    #[serde(default = "default_mean_abs_weight")]
    pub mean_abs_weight: f64,
    pub unit_weights: bool,
    pub has_fields: bool,
    pub nonzero_fields: usize,
    pub field_min: i32,
    pub field_max: i32,
    pub topology: TopologyClass,
}

impl GraphProfile {
    pub fn analyze(graph: &Graph, coloring: &VertexColoring) -> Self {
        let facts = GraphFacts::measure(graph, coloring);
        let recognized = RecognizedTopology::recognize(graph);
        let topology = RoutingPolicy::classify(&facts, recognized);
        Self::from_facts_and_topology(facts, topology)
    }

    pub fn from_facts_and_topology(facts: GraphFacts, topology: TopologyClass) -> Self {
        Self {
            num_nodes: facts.num_nodes,
            num_edges: facts.num_edges,
            min_degree: facts.min_degree,
            max_degree: facts.max_degree,
            mean_degree: facts.mean_degree,
            is_bipartite: facts.is_bipartite,
            vertex_colors: facts.vertex_colors,
            weight_min: facts.weight_min,
            weight_max: facts.weight_max,
            mean_abs_weight: facts.mean_abs_weight,
            unit_weights: facts.unit_weights,
            has_fields: facts.has_fields,
            nonzero_fields: facts.nonzero_fields,
            field_min: facts.field_min,
            field_max: facts.field_max,
            topology,
        }
    }

    pub fn facts(&self) -> GraphFacts {
        GraphFacts {
            num_nodes: self.num_nodes,
            num_edges: self.num_edges,
            min_degree: self.min_degree,
            max_degree: self.max_degree,
            mean_degree: self.mean_degree,
            is_bipartite: self.is_bipartite,
            vertex_colors: self.vertex_colors,
            weight_min: self.weight_min,
            weight_max: self.weight_max,
            mean_abs_weight: self.mean_abs_weight,
            unit_weights: self.unit_weights,
            has_fields: self.has_fields,
            nonzero_fields: self.nonzero_fields,
            field_min: self.field_min,
            field_max: self.field_max,
        }
    }

    pub fn recognized_topology(&self) -> RecognizedTopology {
        match self.topology {
            TopologyClass::SignedTorus2D { width, height }
                if self.facts().matches_signed_torus_2d(width, height) =>
            {
                RecognizedTopology::SignedTorus2D { width, height }
            }
            _ => RecognizedTopology::None,
        }
    }

    pub fn mathematical_capabilities(&self) -> BackendCapabilities {
        let facts = self.facts();
        let recognized = self.recognized_topology();
        BackendCapabilities::mathematical(&facts, recognized)
    }

    pub fn capabilities(&self, graph: &Graph) -> BackendCapabilities {
        assert_eq!(
            self.num_nodes,
            graph.num_nodes(),
            "profile num_nodes {} does not match graph num_nodes {}",
            self.num_nodes,
            graph.num_nodes()
        );
        assert_eq!(
            self.num_edges,
            graph.num_edges(),
            "profile num_edges {} does not match graph num_edges {}",
            self.num_edges,
            graph.num_edges()
        );
        assert_eq!(self.min_degree, graph.min_degree());
        assert_eq!(self.max_degree, graph.max_degree());
        assert_eq!(self.unit_weights, graph.unit_weights());
        assert_eq!(self.has_fields, graph.has_fields());
        let facts = self.facts();
        let recognized = self.recognized_topology();
        BackendCapabilities::from_graph(graph, &facts, recognized)
    }
}

pub struct RoutingPolicy;

impl RoutingPolicy {
    pub fn classify(facts: &GraphFacts, recognized: RecognizedTopology) -> TopologyClass {
        if facts.has_fields {
            TopologyClass::FieldIsing
        } else if let RecognizedTopology::SignedTorus2D { width, height } = recognized {
            TopologyClass::SignedTorus2D { width, height }
        } else if facts.has_non_unit_weights()
            && facts.num_nodes >= 4
            && facts.min_degree >= 2
            && facts.max_degree <= 8
        {
            TopologyClass::WeightedBimodal2D
        } else if facts.is_bipartite
            && facts.unit_weights
            && facts.min_degree == 6
            && facts.max_degree == 6
            && facts.num_nodes >= 12
        {
            TopologyClass::Bipartite3D
        } else {
            TopologyClass::GeneralSparse
        }
    }

    pub fn route_for_s3(
        facts: &GraphFacts,
        recognized: RecognizedTopology,
        capabilities: &BackendCapabilities,
    ) -> SolveConfig {
        let mut cfg = Self::route(facts, recognized, capabilities, false);
        cfg.kernel = KernelKind::S3;
        cfg
    }

    pub fn route(
        facts: &GraphFacts,
        recognized: RecognizedTopology,
        capabilities: &BackendCapabilities,
        certify_enabled: bool,
    ) -> SolveConfig {
        let topology = Self::classify(facts, recognized);
        Self::route_for_class(facts, topology, capabilities, certify_enabled)
    }

    fn route_for_class(
        facts: &GraphFacts,
        topology: TopologyClass,
        capabilities: &BackendCapabilities,
        certify_enabled: bool,
    ) -> SolveConfig {
        let char_scale = if facts.mean_abs_weight.is_finite() && facts.mean_abs_weight > 0.0 {
            facts.mean_abs_weight
        } else {
            1.0
        };
        let auto_temp = 0.46 * char_scale;
        let enable_rcm_reorder = facts.num_nodes >= RCM_MIN_NODES;
        match topology {
            TopologyClass::SignedTorus2D { .. } => {
                let n = facts.num_nodes;
                let replicas = if n <= 1_500 {
                    32
                } else if n < 150_000 {
                    64
                } else {
                    128
                };
                let sweeps = if n >= 150_000 { 8192 } else { 4096 };
                let certify_torus = certify_enabled && capabilities.torus_certification_eligible;
                if certify_torus {
                    SolveConfig {
                        kernel: KernelKind::S1,
                        s3_dynamics: S3Dynamics::Auto,
                        replicas,
                        sweeps,
                        warmup_sweeps: 64,
                        interval: 64,
                        alpha_deg: 3.5,
                        temperature: auto_temp,
                        temp_final: None,
                        quench: false,
                        no_rgcx: false,
                        s3_random_cuts: 4,
                        pair_schedule: PairSchedule::Butterfly2,
                        certify_torus: true,
                        certify_attempts: 1,
                        warm_start_mwpm: true,
                        warm_start_jitter_deg: 5.0,
                        warm_start_random_frac: 0.50,
                        kw_windows: 0,
                        enable_rcm_reorder,
                    }
                } else {
                    SolveConfig {
                        kernel: KernelKind::S1,
                        s3_dynamics: S3Dynamics::Auto,
                        replicas,
                        sweeps,
                        warmup_sweeps: if n <= 1_500 { 64 } else { 256 },
                        interval: 64,
                        alpha_deg: 1.5,
                        temperature: auto_temp,
                        temp_final: None,
                        quench: false,
                        no_rgcx: false,
                        s3_random_cuts: 4,
                        pair_schedule: PairSchedule::Butterfly2,
                        certify_torus: false,
                        certify_attempts: 1,
                        warm_start_mwpm: false,
                        warm_start_jitter_deg: 5.0,
                        warm_start_random_frac: 0.50,
                        kw_windows: 0,
                        enable_rcm_reorder,
                    }
                }
            }
            TopologyClass::WeightedBimodal2D => {
                let max_w = facts.max_abs_weight();
                let alpha_deg = if max_w <= 4 {
                    0.5
                } else {
                    2.0 / (max_w as f64)
                };
                SolveConfig {
                    kernel: KernelKind::S3,
                    s3_dynamics: S3Dynamics::Auto,
                    replicas: 48,
                    sweeps: 4096,
                    warmup_sweeps: 256,
                    interval: 128,
                    alpha_deg,
                    temperature: auto_temp,
                    temp_final: None,
                    quench: false,
                    no_rgcx: false,
                    s3_random_cuts: 4,
                    pair_schedule: PairSchedule::Butterfly2,
                    certify_torus: false,
                    certify_attempts: 1,
                    warm_start_mwpm: false,
                    warm_start_jitter_deg: 5.0,
                    warm_start_random_frac: 0.50,
                    kw_windows: 0,
                    enable_rcm_reorder,
                }
            }
            TopologyClass::Bipartite3D => SolveConfig {
                kernel: KernelKind::S1,
                s3_dynamics: S3Dynamics::Auto,
                replicas: 64,
                sweeps: 4096,
                warmup_sweeps: 256,
                interval: 128,
                alpha_deg: 7.0,
                temperature: auto_temp,
                temp_final: None,
                quench: false,
                no_rgcx: false,
                s3_random_cuts: 4,
                pair_schedule: PairSchedule::Butterfly2,
                certify_torus: false,
                certify_attempts: 1,
                warm_start_mwpm: false,
                warm_start_jitter_deg: 5.0,
                warm_start_random_frac: 0.50,
                kw_windows: 0,
                enable_rcm_reorder,
            },
            TopologyClass::FieldIsing => {
                let max_w = facts.max_abs_weight();
                let max_h = facts.max_abs_field();
                let max_coeff = max_w.max(max_h).max(1);
                if facts.unit_weights && max_coeff <= 4 {
                    SolveConfig {
                        kernel: KernelKind::S1,
                        s3_dynamics: S3Dynamics::Auto,
                        replicas: 64,
                        sweeps: 4096,
                        warmup_sweeps: 256,
                        interval: 64,
                        alpha_deg: 2.0,
                        temperature: auto_temp,
                        temp_final: None,
                        quench: false,
                        no_rgcx: false,
                        s3_random_cuts: 4,
                        pair_schedule: PairSchedule::Butterfly2,
                        certify_torus: false,
                        certify_attempts: 1,
                        warm_start_mwpm: false,
                        warm_start_jitter_deg: 5.0,
                        warm_start_random_frac: 0.50,
                        kw_windows: 0,
                        enable_rcm_reorder,
                    }
                } else if facts.mean_degree >= 10.0 || facts.vertex_colors >= 8 {
                    let mut alpha_deg = 1.5 / char_scale;
                    if max_w > 0 {
                        alpha_deg = alpha_deg.min(4.0 / (max_w as f64));
                    }
                    if max_h > 0 {
                        alpha_deg = alpha_deg.min(30.0 / (max_h as f64));
                    }
                    SolveConfig {
                        kernel: KernelKind::S1,
                        s3_dynamics: S3Dynamics::Auto,
                        replicas: 64,
                        sweeps: 2048,
                        warmup_sweeps: 256,
                        interval: 64,
                        alpha_deg,
                        temperature: auto_temp,
                        temp_final: None,
                        quench: false,
                        no_rgcx: false,
                        s3_random_cuts: 4,
                        pair_schedule: PairSchedule::Butterfly2,
                        certify_torus: false,
                        certify_attempts: 1,
                        warm_start_mwpm: false,
                        warm_start_jitter_deg: 5.0,
                        warm_start_random_frac: 0.50,
                        kw_windows: 0,
                        enable_rcm_reorder,
                    }
                } else {
                    let alpha_deg = if max_coeff <= 4 {
                        0.5
                    } else {
                        let mut a = 2.0 / char_scale;
                        if max_w > 0 {
                            a = a.min(4.0 / (max_w as f64));
                        }
                        if max_h > 0 {
                            a = a.min(30.0 / (max_h as f64));
                        }
                        a
                    };
                    SolveConfig {
                        kernel: KernelKind::S3,
                        s3_dynamics: S3Dynamics::Auto,
                        replicas: 48,
                        sweeps: 4096,
                        warmup_sweeps: 256,
                        interval: 128,
                        alpha_deg,
                        temperature: auto_temp,
                        temp_final: None,
                        quench: false,
                        no_rgcx: false,
                        s3_random_cuts: 4,
                        pair_schedule: PairSchedule::Butterfly2,
                        certify_torus: false,
                        certify_attempts: 1,
                        warm_start_mwpm: false,
                        warm_start_jitter_deg: 5.0,
                        warm_start_random_frac: 0.50,
                        kw_windows: 0,
                        enable_rcm_reorder,
                    }
                }
            }
            TopologyClass::GeneralSparse => {
                let max_w = facts.max_abs_weight();
                let mut alpha_deg = 1.5 / char_scale;
                if max_w > 0 {
                    alpha_deg = alpha_deg.min(4.0 / (max_w as f64));
                }
                SolveConfig {
                    kernel: KernelKind::S1,
                    s3_dynamics: S3Dynamics::Auto,
                    replicas: 64,
                    sweeps: 2048,
                    warmup_sweeps: 256,
                    interval: 64,
                    alpha_deg,
                    temperature: auto_temp,
                    temp_final: None,
                    quench: false,
                    no_rgcx: false,
                    s3_random_cuts: 4,
                    pair_schedule: PairSchedule::Butterfly2,
                    certify_torus: false,
                    certify_attempts: 1,
                    warm_start_mwpm: false,
                    warm_start_jitter_deg: 5.0,
                    warm_start_random_frac: 0.50,
                    kw_windows: 0,
                    enable_rcm_reorder,
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum S3Dynamics {
    #[default]
    Auto,
    F64Exp,
    F32Cayley,
    F32Projective,
}

impl S3Dynamics {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "f64-exp" | "f64" => Ok(Self::F64Exp),
            "f32-cayley" | "cayley" => Ok(Self::F32Cayley),
            "f32-projective" | "projective" | "proj" => Ok(Self::F32Projective),
            other => Err(format!(
                "invalid S3 dynamics '{}': expected auto, f64-exp, f32-cayley, or f32-projective",
                other
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::F64Exp => "f64-exp",
            Self::F32Cayley => "f32-cayley",
            Self::F32Projective => "f32-projective",
        }
    }

    pub const fn executed_kernel_str(self) -> &'static str {
        match self {
            Self::Auto => "s3",
            Self::F64Exp => "s3-f64-exp",
            Self::F32Cayley => "s3-f32-cayley",
            Self::F32Projective => "s3-f32-projective",
        }
    }

    pub const fn resolve(self, replicas: usize) -> Self {
        match self {
            Self::Auto => {
                if replicas >= 8 && replicas % 8 == 0 {
                    Self::F32Projective
                } else {
                    Self::F64Exp
                }
            }
            explicit => explicit,
        }
    }

    pub const fn is_f32(self) -> bool {
        matches!(self, Self::F32Cayley | Self::F32Projective)
    }

    pub const fn retraction_mode(self) -> Option<S3RetractionMode> {
        match self {
            Self::F32Cayley => Some(S3RetractionMode::Cayley),
            Self::F32Projective => Some(S3RetractionMode::Projective),
            Self::Auto | Self::F64Exp => None,
        }
    }

    pub const fn from_retraction(mode: S3RetractionMode) -> Self {
        match mode {
            S3RetractionMode::Cayley => Self::F32Cayley,
            S3RetractionMode::Projective => Self::F32Projective,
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
            "metropolis-msc" | "msc" | "metropolis" => Ok(Some(Self::MetropolisMsc)),
            other => Err(format!(
                "invalid kernel '{}': expected auto, s1, s3, s3-f32, metropolis, or metropolis-msc",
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

    pub const fn lane_width_for_s3_dynamics(self, s3_dynamics: S3Dynamics) -> usize {
        match self {
            Self::S1 => 8,
            Self::S3 => {
                if s3_dynamics.is_f32() {
                    1
                } else {
                    2
                }
            }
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

fn default_enable_rcm_reorder() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolveConfig {
    pub kernel: KernelKind,
    #[serde(default)]
    pub s3_dynamics: S3Dynamics,
    pub replicas: usize,
    pub sweeps: usize,
    pub warmup_sweeps: usize,
    pub interval: usize,
    pub alpha_deg: f64,
    pub temperature: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temp_final: Option<f64>,
    #[serde(default)]
    pub quench: bool,
    #[serde(default)]
    pub no_rgcx: bool,
    pub s3_random_cuts: usize,
    pub pair_schedule: PairSchedule,
    pub certify_torus: bool,
    pub certify_attempts: usize,
    pub warm_start_mwpm: bool,
    pub warm_start_jitter_deg: f64,
    pub warm_start_random_frac: f64,
    #[serde(default)]
    pub kw_windows: usize,
    #[serde(default = "default_enable_rcm_reorder")]
    pub enable_rcm_reorder: bool,
}

impl SolveConfig {
    pub fn is_sa_cooling(&self) -> bool {
        matches!(self.temp_final, Some(tf) if tf > 0.0 && tf < self.temperature)
    }

    pub fn auto_for(profile: &GraphProfile, certify_enabled: bool) -> Self {
        let facts = profile.facts();
        let capabilities = profile.mathematical_capabilities();
        RoutingPolicy::route_for_class(&facts, profile.topology, &capabilities, certify_enabled)
    }

    pub fn auto_for_s3(profile: &GraphProfile) -> Self {
        let facts = profile.facts();
        let capabilities = profile.mathematical_capabilities();
        let mut cfg =
            RoutingPolicy::route_for_class(&facts, profile.topology, &capabilities, false);
        cfg.kernel = KernelKind::S3;
        cfg
    }

    pub fn pre_prepare_lane_width(&self) -> usize {
        match self.kernel {
            KernelKind::MetropolisMsc => 1,
            KernelKind::S3 => {
                if self.s3_dynamics.resolve(self.replicas).is_f32() {
                    1
                } else {
                    2
                }
            }
            KernelKind::S1 => self.kernel.lane_width(),
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        self.validate_with_lane_width(self.kernel.lane_width_for_s3_dynamics(self.s3_dynamics))
    }

    pub fn validate_with_lane_width(&self, lane_width: usize) -> Result<(), String> {
        let w = lane_width.max(1);
        if self.replicas < w || self.replicas % w != 0 {
            return Err(format!(
                "replicas ({}) must be a positive multiple of lane width {} for kernel {}",
                self.replicas,
                w,
                self.kernel.as_str()
            ));
        }
        if self.sweeps == 0 {
            return Err("sweeps must be >= 1".to_string());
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
        if let Some(tf) = self.temp_final {
            if !tf.is_finite() || tf <= 0.0 {
                return Err(format!("temp_final must be finite and > 0, got {}", tf));
            }
            if tf > self.temperature {
                return Err(format!(
                    "temp_final ({}) must be <= temperature ({})",
                    tf, self.temperature
                ));
            }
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


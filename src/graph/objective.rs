use serde::{Deserialize, Serialize};

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[repr(transparent)]
#[serde(transparent)]
pub struct CutValue(pub i64);

impl CutValue {
    #[inline]
    pub const fn raw(self) -> i64 {
        self.0
    }
}

impl std::fmt::Display for CutValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[repr(transparent)]
#[serde(transparent)]
pub struct GraphObjective(pub i64);

impl GraphObjective {
    #[inline]
    pub const fn raw(self) -> i64 {
        self.0
    }
}

impl std::fmt::Display for GraphObjective {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[repr(transparent)]
#[serde(transparent)]
pub struct IsingEnergy(pub i64);

impl IsingEnergy {
    #[inline]
    pub const fn raw(self) -> i64 {
        self.0
    }
}

impl std::fmt::Display for IsingEnergy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ObjectiveConvention {
    EdgeCut,
    FieldIsing2x,
}

impl ObjectiveConvention {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            ObjectiveConvention::EdgeCut => "edge-cut",
            ObjectiveConvention::FieldIsing2x => "field-ising2x",
        }
    }

    #[inline]
    pub const fn scale_pair_delta(self, raw_pair_delta: i64) -> i64 {
        match self {
            ObjectiveConvention::EdgeCut => raw_pair_delta,
            ObjectiveConvention::FieldIsing2x => raw_pair_delta << 1,
        }
    }

    #[inline]
    pub const fn ising_energy_from_objective(
        self,
        total_edge_weight: i64,
        obj: GraphObjective,
    ) -> IsingEnergy {
        match self {
            ObjectiveConvention::EdgeCut => IsingEnergy(total_edge_weight - 2 * obj.0),
            ObjectiveConvention::FieldIsing2x => IsingEnergy(total_edge_weight - obj.0),
        }
    }

    #[inline]
    pub const fn cut_value_from_objective(self, obj: GraphObjective) -> Option<CutValue> {
        match self {
            ObjectiveConvention::EdgeCut => Some(CutValue(obj.0)),
            ObjectiveConvention::FieldIsing2x => None,
        }
    }
}

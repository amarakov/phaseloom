use super::exchange::ButterflyWorkspace;
use super::model::FactorizedIsing;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Default, Serialize, Deserialize)]
#[repr(transparent)]
#[serde(transparent)]
pub struct FactorizedEnergy(pub f64);

impl FactorizedEnergy {
    #[inline]
    pub const fn raw(self) -> f64 {
        self.0
    }
}

impl std::fmt::Display for FactorizedEnergy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FactorizedEnergyBreakdown {
    pub total: f64,
    pub data: f64,
    pub reg: f64,
    pub linear: f64,
    pub rel_residual: f64,
}

impl FactorizedEnergyBreakdown {
    #[inline]
    pub fn total_energy(&self) -> FactorizedEnergy {
        FactorizedEnergy(self.total)
    }
}

#[derive(Debug, Clone)]
pub struct BinaryCandidate<'a> {
    pub(super) model: &'a FactorizedIsing,
    pub(super) x: Vec<u8>,
    pub(super) res: Vec<f64>,
    pub(super) energy: f64,
}

impl<'a> BinaryCandidate<'a> {
    pub fn new(model: &'a FactorizedIsing, mut x: Vec<u8>) -> Result<Self, String> {
        if x.len() != model.num_vars {
            return Err(format!(
                "candidate x len {} != model num_vars {}",
                x.len(),
                model.num_vars
            ));
        }
        for bit in &mut x {
            *bit = u8::from(*bit != 0);
        }
        let res = model.compute_scalar_residual(&x);
        let energy = model.eval_binary_from_residual_raw(&x, &res).total;
        Ok(Self {
            model,
            x,
            res,
            energy,
        })
    }

    pub fn from_parts_checked(
        model: &'a FactorizedIsing,
        x: Vec<u8>,
        res: Vec<f64>,
        energy: f64,
    ) -> Result<Self, String> {
        if x.len() != model.num_vars {
            return Err(format!(
                "candidate x len {} != model num_vars {}",
                x.len(),
                model.num_vars
            ));
        }
        if res.len() != model.num_meas {
            return Err(format!(
                "candidate residual len {} != model num_meas {}",
                res.len(),
                model.num_meas
            ));
        }
        if x.iter().any(|&v| v > 1) {
            return Err("candidate x entries must be 0 or 1".to_string());
        }
        let expected_res = model.compute_scalar_residual(&x);
        let expected_energy = model.eval_binary_from_residual_raw(&x, &expected_res).total;
        if !expected_energy.is_finite() {
            return Err("expected energy is non-finite".to_string());
        }
        for (m, (&got, &exp)) in res.iter().zip(expected_res.iter()).enumerate() {
            if !exp.is_finite() {
                return Err(format!("expected residual at m={} is non-finite", m));
            }
            let res_tol = 1e-9 * exp.abs().max(model.b_norm).max(1.0);
            let res_diff = (got - exp).abs();
            if !got.is_finite() || !res_tol.is_finite() || !res_diff.is_finite() || res_diff > res_tol {
                return Err(format!(
                    "stale residual at m={}: got {} expected {}",
                    m, got, exp
                ));
            }
        }
        let energy_tol = 1e-9 * expected_energy.abs().max(model.energy_scale).max(1.0);
        let energy_diff = (energy - expected_energy).abs();
        if !energy.is_finite()
            || !energy_tol.is_finite()
            || !energy_diff.is_finite()
            || energy_diff > energy_tol
        {
            return Err(format!(
                "stale energy: got {} expected {}",
                energy, expected_energy
            ));
        }
        Ok(Self {
            model,
            x,
            res,
            energy,
        })
    }

    #[inline]
    pub fn model(&self) -> &'a FactorizedIsing {
        self.model
    }

    #[inline]
    pub fn model_id(&self) -> u64 {
        self.model.model_id()
    }

    #[inline]
    pub fn x(&self) -> &[u8] {
        &self.x
    }

    #[inline]
    pub fn residual(&self) -> &[f64] {
        &self.res
    }

    #[inline]
    pub fn energy(&self) -> f64 {
        self.energy
    }

    #[inline]
    pub fn typed_energy(&self) -> FactorizedEnergy {
        FactorizedEnergy(self.energy)
    }

    #[inline]
    pub fn into_parts(self) -> (Vec<u8>, Vec<f64>, f64) {
        (self.x, self.res, self.energy)
    }

    #[inline]
    pub fn refresh(&mut self) {
        self.model
            .refresh_scalar_residual_raw(&self.x, &mut self.res);
        self.energy = self
            .model
            .eval_binary_from_residual_raw(&self.x, &self.res)
            .total;
    }

    #[inline]
    pub fn eval_breakdown(&self) -> FactorizedEnergyBreakdown {
        self.model
            .eval_binary_from_residual_raw(&self.x, &self.res)
    }

    #[inline]
    pub fn single_flip_delta(&self, i: usize) -> f64 {
        self.model.single_flip_delta_raw(&self.x, &self.res, i)
    }

    #[inline]
    pub fn apply_single_flip(&mut self, i: usize) -> f64 {
        let de = self.model.single_flip_delta_raw(&self.x, &self.res, i);
        self.model
            .apply_single_flip_raw(&mut self.x, &mut self.res, i);
        self.energy += de;
        de
    }

    #[inline]
    pub fn pair_flip_delta(&self, i: usize, j: usize) -> f64 {
        self.model.pair_flip_delta_raw(&self.x, &self.res, i, j)
    }

    #[inline]
    pub fn apply_pair_flip(&mut self, i: usize, j: usize) -> f64 {
        let de = self.model.pair_flip_delta_raw(&self.x, &self.res, i, j);
        self.model
            .apply_pair_flip_raw(&mut self.x, &mut self.res, i, j);
        self.energy += de;
        de
    }

    #[inline]
    pub fn quench(&mut self, max_passes: usize) -> usize {
        let (energy, flips) =
            self.model
                .quench_binary_raw(&mut self.x, &mut self.res, max_passes);
        self.energy = energy;
        flips
    }

    #[inline]
    pub fn eval_cluster_delta(&self, cluster: &[u32], ws: &mut ButterflyWorkspace) -> f64 {
        self.model
            .eval_cluster_delta_raw(&self.x, &self.res, cluster, ws)
    }

    #[inline]
    pub fn assert_same_model(&self, model: &FactorizedIsing) {
        assert_eq!(
            self.model_id(),
            model.model_id(),
            "BinaryCandidate model_id {} does not match FactorizedIsing model_id {}",
            self.model_id(),
            model.model_id()
        );
    }
}

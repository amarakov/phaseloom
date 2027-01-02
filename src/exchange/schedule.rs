use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PairSchedule {
    #[default]
    Butterfly2,
    All,
}

impl PairSchedule {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "butterfly2" | "bfly2" => Ok(Self::Butterfly2),
            "all" | "full" => Ok(Self::All),
            other => Err(format!(
                "invalid pair schedule '{}': expected butterfly2 or all",
                other
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Butterfly2 => "butterfly2",
            Self::All => "all",
        }
    }
}

pub fn build_butterfly_rounds(r: usize, coarse_to_fine: bool) -> Vec<Vec<(usize, usize)>> {
    if r < 2 {
        return Vec::new();
    }
    let p2 = r.next_power_of_two();
    let mut strides = Vec::new();
    let mut s = p2 / 2;
    while s >= 1 {
        strides.push(s);
        s >>= 1;
    }
    if !coarse_to_fine {
        strides.reverse();
    }
    let mut rounds = Vec::with_capacity(strides.len());
    for stride in strides {
        let mut round = Vec::with_capacity(r / 2);
        for i in 0..r {
            let j = i ^ stride;
            if i < j && j < r {
                round.push((i, j));
            }
        }
        if !round.is_empty() {
            rounds.push(round);
        }
    }
    rounds
}

pub(crate) fn fill_all_pairs_round(r: usize, diag: usize, round: &mut Vec<(usize, usize)>) {
    round.clear();
    let p_min = diag.saturating_sub(r - 1);
    let p_max = ((diag - 1) / 2).min(r - 2);
    debug_assert!(p_min <= p_max);
    for p in p_min..=p_max {
        round.push((p, diag - p));
    }
}

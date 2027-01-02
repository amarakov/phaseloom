pub(crate) const MSC_PAR_CHUNKS: usize = 32;
pub(super) const MSC_RARE_P_CUTOFF: f64 = 0.02;

#[derive(Debug, Clone)]
pub struct FastXoshiro256Pp {
    s: [u64; 4],
}

impl FastXoshiro256Pp {
    pub fn seed_from_u64(mut x: u64) -> Self {
        let mut next_sm = || {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        Self {
            s: [next_sm(), next_sm(), next_sm(), next_sm()],
        }
    }

    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        let res = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        res
    }
}

pub(crate) fn geometric_schedule_temp(
    t_init: f64,
    t_final: f64,
    sweep_idx: usize,
    total_sweeps: usize,
) -> f64 {
    if total_sweeps <= 1 {
        return t_final;
    }
    let denom = (total_sweeps - 1) as f64;
    let frac = (sweep_idx.min(total_sweeps - 1) as f64) / denom;
    t_init * (t_final / t_init).powf(frac)
}

#[inline(always)]
pub(super) fn msc_deg4_accept_masks(d0: u64, d1: u64, d2: u64, d3: u64) -> (u64, u64, u64) {
    let s01 = d0 ^ d1;
    let c01 = d0 & d1;
    let s23 = d2 ^ d3;
    let c23 = d2 & d3;
    let is_neg4 = c01 & c23;
    let is_neg2 = (c01 & s23) | (c23 & s01);
    let always_acc = !(is_neg2 | is_neg4);
    (always_acc, is_neg2, is_neg4)
}

#[inline(always)]
pub(super) fn msc_deg4_strict_improve_mask(d0: u64, d1: u64, d2: u64, d3: u64) -> u64 {
    let s01 = d0 ^ d1;
    let c01 = d0 & d1;
    let s23 = d2 ^ d3;
    let c23 = d2 & d3;
    !(c01 | c23 | (s01 & s23))
}

#[derive(Debug, Clone, Copy)]
pub(super) struct MscBernoulliParam {
    pub(super) thresh: u64,
    leading_zeros: u32,
    trailing_zeros: u32,
    use_rare: bool,
    any_thresh: u64,
    k1_thresh: u64,
    cdf: [u64; 64],
}

impl MscBernoulliParam {
    pub(super) fn from_prob(p: f64) -> Self {
        if !(p.is_finite() && p > 0.0) {
            return Self {
                thresh: 0,
                leading_zeros: 64,
                trailing_zeros: 64,
                use_rare: false,
                any_thresh: 0,
                k1_thresh: 0,
                cdf: [0u64; 64],
            };
        }
        let scale = (u64::MAX as f64) + 1.0;
        let thresh = if p >= 1.0 {
            u64::MAX
        } else {
            (p * scale) as u64
        };
        if thresh == 0 {
            return Self {
                thresh: 0,
                leading_zeros: 64,
                trailing_zeros: 64,
                use_rare: false,
                any_thresh: 0,
                k1_thresh: 0,
                cdf: [0u64; 64],
            };
        }

        let mut cdf = [0u64; 64];
        let mut use_rare = false;
        let mut any_thresh = 0u64;
        let mut k1_thresh = 0u64;

        if p < MSC_RARE_P_CUTOFF {
            let prob_0 = (64.0 * (-p).ln_1p()).exp();
            let ratio = p / (1.0 - p);
            let mut pk = prob_0;
            let mut cum = 0.0_f64;
            for (idx, slot) in cdf.iter_mut().enumerate() {
                let k = (idx + 1) as f64;
                pk *= ((65.0 - k) / k) * ratio;
                cum += pk;
                let scaled = cum * scale;
                *slot = if scaled >= (u64::MAX as f64) {
                    u64::MAX
                } else {
                    scaled as u64
                };
            }
            any_thresh = cdf[63];
            k1_thresh = cdf[0];
            use_rare = any_thresh > 0;
        }

        Self {
            thresh,
            leading_zeros: thresh.leading_zeros(),
            trailing_zeros: thresh.trailing_zeros(),
            use_rare,
            any_thresh,
            k1_thresh,
            cdf,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MscAcceptParams {
    pub(super) p2: MscBernoulliParam,
    pub(super) p4: MscBernoulliParam,
}

impl MscAcceptParams {
    pub fn new(temp: f64) -> Self {
        let reject_cutoff = if temp > 0.0 { -20.0 * temp } else { 0.0 };
        let calc = |abs_delta_e: f64| -> MscBernoulliParam {
            let neg_delta_e = -abs_delta_e;
            if temp <= 0.0 || neg_delta_e < reject_cutoff {
                MscBernoulliParam::from_prob(0.0)
            } else {
                MscBernoulliParam::from_prob((neg_delta_e / temp).exp())
            }
        };
        Self {
            p2: calc(4.0),
            p4: calc(8.0),
        }
    }
}

#[inline(always)]
pub(super) fn sample_bernoulli64(
    rng_a: &mut FastXoshiro256Pp,
    rng_b: &mut FastXoshiro256Pp,
    mask: u64,
    param: &MscBernoulliParam,
) -> u64 {
    if mask == 0 || param.thresh == 0 {
        return 0;
    }
    if param.use_rare {
        let u = rng_a.next_u64();
        if u >= param.any_thresh {
            return 0;
        }
        if u < param.k1_thresh {
            return mask & (1u64 << (rng_b.next_u64() & 63));
        }
        let mut k = 2u32;
        while (k as usize) < 64 && u >= param.cdf[(k as usize) - 1] {
            k += 1;
        }
        if k == 64 {
            return mask;
        }
        let mut out = 0u64;
        loop {
            let mut r = rng_b.next_u64();
            for _ in 0..10 {
                out |= 1u64 << (r & 63);
                r >>= 6;
                if out.count_ones() == k {
                    return mask & out;
                }
            }
        }
    }

    let mut undecided = mask;
    let mut rem_lz = param.leading_zeros;
    while rem_lz >= 2 {
        let r0 = rng_a.next_u64();
        let r1 = rng_b.next_u64();
        undecided &= r0 & r1;
        if undecided == 0 {
            return 0;
        }
        rem_lz -= 2;
    }
    if rem_lz == 1 {
        undecided &= rng_a.next_u64();
        if undecided == 0 {
            return 0;
        }
    }
    let mut accepted = 0u64;
    let mut bit = 63 - param.leading_zeros;
    loop {
        let r = rng_a.next_u64();
        if ((param.thresh >> bit) & 1) != 0 {
            accepted |= undecided & !r;
            undecided &= r;
        } else {
            undecided &= !r;
        }
        if undecided == 0 || bit == param.trailing_zeros {
            break;
        }
        bit -= 1;
    }
    accepted
}


#[inline(always)]
pub(super) fn metropolis_accept(
    neg_delta_e: i64,
    temp: f64,
    inv_temp: f64,
    reject_cutoff: f64,
    rng: &mut FastXoshiro256Pp,
) -> bool {
    const U53_SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
    if neg_delta_e >= 0 {
        true
    } else if temp > 0.0 && (neg_delta_e as f64) >= reject_cutoff {
        let p = ((neg_delta_e as f64) * inv_temp).exp();
        let u_f64 = ((rng.next_u64() >> 11) as f64) * U53_SCALE;
        u_f64 < p
    } else {
        false
    }
}

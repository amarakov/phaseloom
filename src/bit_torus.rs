use crate::graph::Graph;
use crate::kw_window::kw_window_anchor;
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;
use warpblossom::{
    BlossomDualEntry, BoundaryMode, MatchingSolution, NodeId, SolverConfig, Topology, WarmState,
    WarpBlossomSolver, WeightMode, WindowPlacement,
};

pub const DUAL_CERT_MAGIC: &[u8; 8] = b"PLDC0001";
pub const CERT_BUNDLE_SCHEMA: &str = "phaseloom-torus-cert-v1";
pub const BIT_TORUS_GENERATOR: &str = "chacha8_u64_words_jh_then_jv";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitPackedTorus {
    width: u32,
    height: u32,
    j_h: Vec<u64>,
    j_v: Vec<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CertBundleSha256 {
    pub bonds_jh_jv: String,
    pub spins_bin: String,
    pub dual_cert_bin: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CertBundleManifest {
    pub schema: String,
    pub width: u32,
    pub height: u32,
    pub generator: String,
    pub seed: u64,
    pub positive_edges_p: i64,
    pub odd_faces: usize,
    pub matching_cost: u64,
    pub upper_bound_u: i64,
    pub witness_cut: i64,
    pub certified_optimal: bool,
    pub windows_used: usize,
    pub cert_s: f64,
    pub kw_s: f64,
    pub total_s: f64,
    pub sha256: CertBundleSha256,
}

#[derive(Debug, Clone)]
pub struct BitTorusCertResult {
    pub width: u32,
    pub height: u32,
    pub positive_edges_p: i64,
    pub odd_faces: usize,
    pub matching_cost: u64,
    pub upper_bound_u: i64,
    pub winding: [bool; 2],
    pub init_cut: i64,
    pub witness_cut: i64,
    pub certified_direct: bool,
    pub certified_optimal: bool,
    pub windows_used: usize,
    pub cert_s: f64,
    pub kw_s: f64,
    pub total_s: f64,
    pub spins: Vec<u64>,
    pub dual_cert_bytes: Option<Vec<u8>>,
}

#[inline]
pub(crate) fn last_word_mask(n: usize) -> u64 {
    let rem = n & 63;
    if n == 0 {
        0
    } else if rem == 0 {
        u64::MAX
    } else {
        (1u64 << rem) - 1
    }
}

#[inline]
pub(crate) fn get_bit(words: &[u64], idx: usize) -> bool {
    ((words[idx >> 6] >> (idx & 63)) & 1) != 0
}

#[inline]
pub(crate) fn set_bit(words: &mut [u64], idx: usize, val: bool) {
    let slot = &mut words[idx >> 6];
    let shift = idx & 63;
    *slot = (*slot & !(1u64 << shift)) | (u64::from(val) << shift);
}

#[inline]
pub(crate) fn toggle_bit(words: &mut [u64], idx: usize) {
    words[idx >> 6] ^= 1u64 << (idx & 63);
}

pub fn cut_bits_packed(w: usize, h: usize, j_h: &[u64], j_v: &[u64], spins: &[u64]) -> i64 {
    let n = w.checked_mul(h).expect("torus dimensions overflow usize");
    if n == 0 {
        return 0;
    }
    let n_words = n.div_ceil(64);
    assert!(j_h.len() >= n_words);
    assert!(j_v.len() >= n_words);
    assert!(spins.len() >= n_words);

    let last_mask = last_word_mask(n);
    let mut total_cut = 0u64;
    let mut pos_cut = 0u64;

    if n_words > 1 {
        let s_lo = &spins[..n_words - 1];
        let s_hi = &spins[1..n_words];
        let jh_lo = &j_h[..n_words - 1];
        for k in 0..(n_words - 1) {
            let s_cur = s_lo[k];
            let s_next = s_hi[k];
            let s_shr1 = (s_cur >> 1) | (s_next << 63);
            let diff = s_cur ^ s_shr1;
            total_cut += u64::from(diff.count_ones());
            pos_cut += u64::from((diff & jh_lo[k]).count_ones());
        }
    }
    {
        let last_idx = n_words - 1;
        let s_cur = spins[last_idx] & last_mask;
        let diff = s_cur ^ (s_cur >> 1);
        total_cut += u64::from(diff.count_ones());
        pos_cut += u64::from((diff & j_h[last_idx]).count_ones());
    }

    let n_inner = n - w;
    let full_words = n_inner >> 6;
    let word_shift = w >> 6;
    let bit_shift = w & 63;

    if full_words > 0 {
        let s_cur = &spins[..full_words];
        let s_shift = &spins[word_shift..word_shift + full_words];
        let jv = &j_v[..full_words];
        if bit_shift == 0 {
            for k in 0..full_words {
                let diff = s_cur[k] ^ s_shift[k];
                total_cut += u64::from(diff.count_ones());
                pos_cut += u64::from((diff & jv[k]).count_ones());
            }
        } else {
            let inv_shift = 64 - bit_shift;
            let s_shift_next = &spins[word_shift + 1..word_shift + 1 + full_words];
            for k in 0..full_words {
                let s_down = (s_shift[k] >> bit_shift) | (s_shift_next[k] << inv_shift);
                let diff = s_cur[k] ^ s_down;
                total_cut += u64::from(diff.count_ones());
                pos_cut += u64::from((diff & jv[k]).count_ones());
            }
        }
    }

    let mut cut = 2 * (pos_cut as i64) - (total_cut as i64);

    let mut row = 0usize;
    for _ in 0..(h - 1) {
        let next_row = row + w;
        let u_end = next_row - 1;
        let s_row = get_bit(spins, row);
        let s_next_row = get_bit(spins, next_row);
        if s_row != s_next_row {
            let s_end = get_bit(spins, u_end);
            let w_edge = if get_bit(j_h, u_end) { 1i64 } else { -1i64 };
            if s_end != s_row {
                cut += w_edge;
            } else {
                cut -= w_edge;
            }
        }
        row = next_row;
    }
    {
        let u_end = n - 1;
        let s_row = get_bit(spins, row);
        if s_row {
            let s_end = get_bit(spins, u_end);
            let w_edge = if get_bit(j_h, u_end) { 1i64 } else { -1i64 };
            if !s_end {
                cut += w_edge;
            } else {
                cut -= w_edge;
            }
        }
    }

    for u in (full_words << 6)..n_inner {
        if get_bit(spins, u) != get_bit(spins, u + w) {
            cut += if get_bit(j_v, u) { 1 } else { -1 };
        }
    }
    for x in 0..w {
        let u = n_inner + x;
        if get_bit(spins, u) != get_bit(spins, x) {
            cut += if get_bit(j_v, u) { 1 } else { -1 };
        }
    }

    cut
}

#[inline]
fn for_each_face_parity_word<FH, FV, F>(
    w: usize,
    h: usize,
    mut ch_word: FH,
    mut cv_word: FV,
    mut visit: F,
) -> bool
where
    FH: FnMut(usize) -> u64,
    FV: FnMut(usize) -> u64,
    F: FnMut(usize, u64) -> bool,
{
    let n = w.checked_mul(h).expect("torus dimensions overflow usize");
    if n == 0 {
        return true;
    }
    let n_words = n.div_ceil(64);
    let last_mask = last_word_mask(n);
    let n_inner = n - w;
    let full_words = n_inner >> 6;
    let word_shift = w >> 6;
    let bit_shift = w & 63;
    let inv_shift = 64 - bit_shift;

    let mut next_wrap = w - 1;

    for k in 0..n_words {
        let is_last = k + 1 == n_words;
        let word_start = k << 6;
        let word_end = if is_last { n } else { word_start + 64 };

        let mut ch_k = ch_word(k);
        let mut cv_k = cv_word(k);
        let cv_shr1_k = if is_last {
            ch_k &= last_mask;
            cv_k &= last_mask;
            cv_k >> 1
        } else {
            let cv_next = cv_word(k + 1);
            (cv_k >> 1) | (cv_next << 63)
        };

        let ch_down_k = if k < full_words {
            if bit_shift == 0 {
                ch_word(k + word_shift)
            } else {
                let base = k + word_shift;
                (ch_word(base) >> bit_shift) | (ch_word(base + 1) << inv_shift)
            }
        } else {
            let mut down_word = 0u64;
            for u in word_start..word_end {
                let d = if u < n_inner { u + w } else { u - n_inner };
                let bit = (ch_word(d >> 6) >> (d & 63)) & 1;
                down_word |= bit << (u - word_start);
            }
            down_word
        };

        let mut odd_k = ch_k ^ ch_down_k ^ cv_k ^ cv_shr1_k;
        if is_last {
            odd_k &= last_mask;
        }

        while next_wrap < word_end {
            let row_start = next_wrap + 1 - w;
            let wrong_cv = if next_wrap + 1 < n {
                ((cv_word((next_wrap + 1) >> 6) >> ((next_wrap + 1) & 63)) & 1) != 0
            } else {
                false
            };
            let true_cv = ((cv_word(row_start >> 6) >> (row_start & 63)) & 1) != 0;
            if wrong_cv != true_cv {
                odd_k ^= 1u64 << (next_wrap - word_start);
            }
            next_wrap += w;
        }

        if !visit(k, odd_k) {
            return false;
        }
    }
    true
}

pub(crate) fn odd_face_defects_packed(
    w: usize,
    h: usize,
    j_h: &[u64],
    j_v: &[u64],
) -> Vec<NodeId> {
    let mut count = 0usize;
    for_each_face_parity_word(
        w,
        h,
        |k| j_h[k],
        |k| j_v[k],
        |_k, odd_k| {
            count += odd_k.count_ones() as usize;
            true
        },
    );
    let mut defects = Vec::with_capacity(count);
    for_each_face_parity_word(
        w,
        h,
        |k| j_h[k],
        |k| j_v[k],
        |k, mut rem| {
            let base = k << 6;
            while rem != 0 {
                let tz = rem.trailing_zeros() as usize;
                defects.push(NodeId((base + tz) as u32));
                rem &= rem - 1;
            }
            true
        },
    );
    debug_assert_eq!(defects.len(), count);
    defects
}

pub(crate) fn check_zero_face_parity_xor(
    w: usize,
    h: usize,
    j_h: &[u64],
    rep_h: &[u64],
    j_v: &[u64],
    rep_v: &[u64],
) -> bool {
    for_each_face_parity_word(
        w,
        h,
        |k| j_h[k] ^ rep_h[k],
        |k| j_v[k] ^ rep_v[k],
        |_k, odd_k| odd_k == 0,
    )
}

pub(crate) fn verify_spins_match_cut_xor(
    w: usize,
    h: usize,
    j_h: &[u64],
    rep_h: &[u64],
    j_v: &[u64],
    rep_v: &[u64],
    spins: &[u64],
) -> bool {
    let n = w.checked_mul(h).expect("torus dimensions overflow usize");
    if n == 0 {
        return true;
    }
    let n_words = n.div_ceil(64);
    let last_mask = last_word_mask(n);
    let mut next_wrap = w - 1;

    for k in 0..n_words {
        let is_last = k + 1 == n_words;
        let word_start = k << 6;
        let word_end = if is_last { n } else { word_start + 64 };
        let mask = if is_last { last_mask } else { u64::MAX };

        let s_cur = spins[k] & mask;
        let s_shr1 = if is_last {
            s_cur >> 1
        } else {
            (s_cur >> 1) | (spins[k + 1] << 63)
        };
        let mut diff_h = s_cur ^ s_shr1;

        while next_wrap < word_end {
            let row_start = next_wrap + 1 - w;
            let wrong_s = if next_wrap + 1 < n {
                get_bit(spins, next_wrap + 1)
            } else {
                false
            };
            let true_s = get_bit(spins, row_start);
            if wrong_s != true_s {
                diff_h ^= 1u64 << (next_wrap - word_start);
            }
            next_wrap += w;
        }

        if diff_h != ((j_h[k] ^ rep_h[k]) & mask) {
            return false;
        }
    }

    let n_inner = n - w;
    let full_words = n_inner >> 6;
    let word_shift = w >> 6;
    let bit_shift = w & 63;

    if full_words > 0 {
        let s_cur = &spins[..full_words];
        let s_shift = &spins[word_shift..word_shift + full_words];
        let jv = &j_v[..full_words];
        let rv = &rep_v[..full_words];
        if bit_shift == 0 {
            for k in 0..full_words {
                let diff_v = s_cur[k] ^ s_shift[k];
                if diff_v != (jv[k] ^ rv[k]) {
                    return false;
                }
            }
        } else {
            let inv_shift = 64 - bit_shift;
            let s_shift_next = &spins[word_shift + 1..word_shift + 1 + full_words];
            for k in 0..full_words {
                let s_down = (s_shift[k] >> bit_shift) | (s_shift_next[k] << inv_shift);
                let diff_v = s_cur[k] ^ s_down;
                if diff_v != (jv[k] ^ rv[k]) {
                    return false;
                }
            }
        }
    }

    for u in (full_words << 6)..n_inner {
        if (get_bit(spins, u) ^ get_bit(spins, u + w)) != (get_bit(j_v, u) ^ get_bit(rep_v, u)) {
            return false;
        }
    }
    for x in 0..w {
        let u = n_inner + x;
        if (get_bit(spins, u) ^ get_bit(spins, x)) != (get_bit(j_v, u) ^ get_bit(rep_v, u)) {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn project_seam_spins_packed(
    w: usize,
    h: usize,
    j_h: &[u64],
    j_v: &[u64],
    repaired_h: &[u64],
    repaired_v: &[u64],
    seam_x: usize,
    seam_y: usize,
    normalize_spin0: bool,
) -> Vec<u64> {
    let n = w.checked_mul(h).expect("torus dimensions overflow usize");
    if n == 0 {
        return Vec::new();
    }
    let n_words = n.div_ceil(64);
    assert!(j_h.len() >= n_words);
    assert!(j_v.len() >= n_words);
    assert!(repaired_h.len() >= n_words);
    assert!(repaired_v.len() >= n_words);

    let mut spins = vec![0u64; n_words];

    let sx = seam_x % w;
    let sy = seam_y % h;
    let x_start = if sx + 1 == w { 0 } else { sx + 1 };
    let y_start = if sy + 1 == h { 0 } else { sy + 1 };

    let mut cur_col = false;
    let mut y_prev = y_start;
    for _ in 1..h {
        let u_prev = y_prev * w + x_start;
        let edge_cut = get_bit(j_v, u_prev) ^ get_bit(repaired_v, u_prev);
        cur_col ^= edge_cut;
        let y_cur = if y_prev + 1 == h { 0 } else { y_prev + 1 };
        set_bit(&mut spins, y_cur * w + x_start, cur_col);
        y_prev = y_cur;
    }

    for y in 0..h {
        let row = y * w;
        let mut cur = get_bit(&spins, row + x_start);
        for x_prev in x_start..(w - 1) {
            let u_prev = row + x_prev;
            cur ^= get_bit(j_h, u_prev) ^ get_bit(repaired_h, u_prev);
            set_bit(&mut spins, u_prev + 1, cur);
        }
        if x_start > 0 {
            let u_last = row + w - 1;
            cur ^= get_bit(j_h, u_last) ^ get_bit(repaired_h, u_last);
            set_bit(&mut spins, row, cur);
            for x_prev in 0..(x_start - 1) {
                let u_prev = row + x_prev;
                cur ^= get_bit(j_h, u_prev) ^ get_bit(repaired_h, u_prev);
                set_bit(&mut spins, u_prev + 1, cur);
            }
        }
    }

    if normalize_spin0 && (spins[0] & 1) != 0 {
        for word in &mut spins {
            *word = !*word;
        }
    }
    if let Some(last) = spins.last_mut() {
        *last &= last_word_mask(n);
    }
    spins
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_kw_window_defects_packed(
    w: usize,
    h: usize,
    j_h: &[u64],
    j_v: &[u64],
    spins: &[u64],
    ax: usize,
    ay: usize,
    prefer_cut_eff_h: &mut [u64],
    face_odd: &mut [u64],
) -> Vec<NodeId> {
    let iw = w - 2;
    let ih = h - 2;
    let dw = iw + 1;
    let dh = ih + 1;
    debug_assert_eq!(prefer_cut_eff_h.len(), (dw * ih).div_ceil(64));
    debug_assert_eq!(face_odd.len(), (dw * dh).div_ceil(64));
    prefer_cut_eff_h.fill(0);
    face_odd.fill(0);

    let tx_left_start = if ax + 1 == w { 0 } else { ax + 1 };
    let tx_int_start = {
        let t = ax + 2;
        if t >= w {
            t - w
        } else {
            t
        }
    };
    let mut ty = {
        let t = ay + 2;
        if t >= h {
            t - h
        } else {
            t
        }
    };

    for iy in 0..ih {
        let row_base = ty * w;
        let row_h = iy * dw;
        let next_row_h = row_h + dw;

        let u0 = row_base + tx_left_start;
        if get_bit(j_h, u0) ^ get_bit(spins, u0) {
            set_bit(prefer_cut_eff_h, row_h, true);
            toggle_bit(face_odd, row_h);
            toggle_bit(face_odd, next_row_h);
        }

        let mut tx = tx_int_start;
        for gx in 1..iw {
            let u_left = row_base + tx;
            if get_bit(j_h, u_left) {
                set_bit(prefer_cut_eff_h, row_h + gx, true);
                toggle_bit(face_odd, row_h + gx);
                toggle_bit(face_odd, next_row_h + gx);
            }
            tx += 1;
            if tx == w {
                tx = 0;
            }
        }

        let u_last = row_base + tx;
        if get_bit(j_h, u_last) ^ get_bit(spins, row_base + ax) {
            set_bit(prefer_cut_eff_h, row_h + iw, true);
            toggle_bit(face_odd, row_h + iw);
            toggle_bit(face_odd, next_row_h + iw);
        }

        ty += 1;
        if ty == h {
            ty = 0;
        }
    }

    let mut ty_top = if ay + 1 == h { 0 } else { ay + 1 };
    {
        let top_base = ty_top * w;
        let mut tx = tx_int_start;
        for ix in 0..iw {
            let u_top = top_base + tx;
            if get_bit(j_v, u_top) ^ get_bit(spins, u_top) {
                toggle_bit(face_odd, ix);
                toggle_bit(face_odd, ix + 1);
            }
            tx += 1;
            if tx == w {
                tx = 0;
            }
        }
        ty_top += 1;
        if ty_top == h {
            ty_top = 0;
        }
    }
    for gy in 1..ih {
        let top_base = ty_top * w;
        let face_row = gy * dw;
        let mut tx = tx_int_start;
        for ix in 0..iw {
            let u_top = top_base + tx;
            if get_bit(j_v, u_top) {
                toggle_bit(face_odd, face_row + ix);
                toggle_bit(face_odd, face_row + ix + 1);
            }
            tx += 1;
            if tx == w {
                tx = 0;
            }
        }
        ty_top += 1;
        if ty_top == h {
            ty_top = 0;
        }
    }
    {
        let top_base = ty_top * w;
        let bot_base = ay * w;
        let face_row = ih * dw;
        let mut tx = tx_int_start;
        for ix in 0..iw {
            let u_top = top_base + tx;
            if get_bit(j_v, u_top) ^ get_bit(spins, bot_base + tx) {
                toggle_bit(face_odd, face_row + ix);
                toggle_bit(face_odd, face_row + ix + 1);
            }
            tx += 1;
            if tx == w {
                tx = 0;
            }
        }
    }

    let num_faces = dw * dh;
    if let Some(last) = face_odd.last_mut() {
        *last &= last_word_mask(num_faces);
    }
    let defect_count: usize = face_odd.iter().map(|w| w.count_ones() as usize).sum();
    let mut defects = Vec::with_capacity(defect_count);
    for (wi, &word) in face_odd.iter().enumerate() {
        let mut rem = word;
        let base = wi << 6;
        while rem != 0 {
            let tz = rem.trailing_zeros() as usize;
            let f = base + tz;
            defects.push(NodeId(f as u32));
            rem &= rem - 1;
        }
    }
    debug_assert_eq!(defects.len(), defect_count);
    assert_eq!(defects.len() % 2, 0);
    defects
}

pub(crate) fn write_kw_window_spins_packed(
    w: usize,
    h: usize,
    ax: usize,
    ay: usize,
    prefer_cut_eff_h: &[u64],
    spins: &mut [u64],
) {
    let iw = w - 2;
    let ih = h - 2;
    let dw = iw + 1;
    let tx_start = {
        let t = ax + 2;
        if t >= w {
            t - w
        } else {
            t
        }
    };
    let mut ty = {
        let t = ay + 2;
        if t >= h {
            t - h
        } else {
            t
        }
    };
    for iy in 0..ih {
        let row_base = ty * w;
        let row_h = iy * dw;
        let mut tx = tx_start;
        let mut cur = get_bit(prefer_cut_eff_h, row_h);
        set_bit(spins, row_base + tx, cur);
        for ix in 1..iw {
            tx += 1;
            if tx == w {
                tx = 0;
            }
            cur ^= get_bit(prefer_cut_eff_h, row_h + ix);
            set_bit(spins, row_base + tx, cur);
        }
        ty += 1;
        if ty == h {
            ty = 0;
        }
    }
    let n = w.checked_mul(h).expect("torus dimensions overflow usize");
    if n > 0 {
        let n_words = n.div_ceil(64);
        spins[n_words - 1] &= last_word_mask(n);
    }
}

pub(crate) fn apply_torus_matching_pairs(
    w: usize,
    h: usize,
    shift: (usize, usize),
    sol: &MatchingSolution,
) -> Result<(Vec<u64>, Vec<u64>, u64), String> {
    let n = w
        .checked_mul(h)
        .ok_or_else(|| "torus dimensions overflow usize".to_string())?;
    let n_words = n.div_ceil(64);
    let sx = shift.0 % w;
    let sy = shift.1 % h;
    let mut repaired_h = vec![0u64; n_words];
    let mut repaired_v = vec![0u64; n_words];
    for pair in &sol.pairs {
        let u_s = pair.u.index();
        let v_s = pair
            .v
            .ok_or_else(|| "unexpected virtual matching on closed torus".to_string())?
            .index();
        let y1_s = u_s / w;
        let x1_s = u_s - y1_s * w;
        let y2_s = v_s / w;
        let x2_s = v_s - y2_s * w;
        let mut x = if sx == 0 {
            x1_s
        } else if x1_s >= sx {
            x1_s - sx
        } else {
            x1_s + w - sx
        };
        let mut y = if sy == 0 {
            y1_s
        } else if y1_s >= sy {
            y1_s - sy
        } else {
            y1_s + h - sy
        };
        let x2 = if sx == 0 {
            x2_s
        } else if x2_s >= sx {
            x2_s - sx
        } else {
            x2_s + w - sx
        };
        let y2 = if sy == 0 {
            y2_s
        } else if y2_s >= sy {
            y2_s - sy
        } else {
            y2_s + h - sy
        };

        let dx_fwd = if x2 >= x { x2 - x } else { x2 + w - x };
        let row = y * w;
        if dx_fwd <= w - dx_fwd {
            for _ in 0..dx_fwd {
                x += 1;
                if x == w {
                    x = 0;
                }
                toggle_bit(&mut repaired_v, row + x);
            }
        } else {
            for _ in 0..(w - dx_fwd) {
                toggle_bit(&mut repaired_v, row + x);
                if x == 0 {
                    x = w - 1;
                } else {
                    x -= 1;
                }
            }
        }

        let dy_fwd = if y2 >= y { y2 - y } else { y2 + h - y };
        if dy_fwd <= h - dy_fwd {
            for _ in 0..dy_fwd {
                y += 1;
                if y == h {
                    y = 0;
                }
                toggle_bit(&mut repaired_h, y * w + x);
            }
        } else {
            for _ in 0..(h - dy_fwd) {
                toggle_bit(&mut repaired_h, y * w + x);
                if y == 0 {
                    y = h - 1;
                } else {
                    y -= 1;
                }
            }
        }
    }

    let mut repair_cost = 0u64;
    for &word in &repaired_h {
        repair_cost += u64::from(word.count_ones());
    }
    for &word in &repaired_v {
        repair_cost += u64::from(word.count_ones());
    }
    let expected_dual = i64::try_from(repair_cost)
        .ok()
        .and_then(|len| len.checked_mul(2))
        .ok_or_else(|| "matching repair size overflow".to_string())?;
    if repair_cost != sol.total_weight || sol.dual_objective_2x != expected_dual {
        return Err("matching cost differs from the solver dual bound".into());
    }
    Ok((repaired_h, repaired_v, repair_cost))
}

pub(crate) fn torus_winding_xor(
    w: usize,
    h: usize,
    j_h: &[u64],
    repaired_h: &[u64],
    j_v: &[u64],
    repaired_v: &[u64],
) -> [bool; 2] {
    let mut wind_h = false;
    for x in 0..w {
        wind_h ^= get_bit(j_h, x) ^ get_bit(repaired_h, x);
    }
    let mut wind_v = false;
    for y in 0..h {
        let u = y * w;
        wind_v ^= get_bit(j_v, u) ^ get_bit(repaired_v, u);
    }
    [wind_h, wind_v]
}

pub(crate) fn apply_kw_window_matching(
    dw: usize,
    sol: &MatchingSolution,
    prefer_cut_eff_h: &mut [u64],
) -> Result<usize, String> {
    let mut path_len = 0u64;
    for pair in &sol.pairs {
        let f1 = pair.u.index();
        let f2 = pair
            .v
            .ok_or_else(|| "unexpected virtual matching on open planar window".to_string())?
            .index();
        let y1 = f1 / dw;
        let x1 = f1 - y1 * dw;
        let y2 = f2 / dw;
        let x2 = f2 - y2 * dw;
        path_len += (x1.abs_diff(x2) + y1.abs_diff(y2)) as u64;
        let (y_lo, y_hi) = if y1 <= y2 { (y1, y2) } else { (y2, y1) };
        let mut idx = y_lo * dw + x2;
        for _ in y_lo..y_hi {
            toggle_bit(prefer_cut_eff_h, idx);
            idx += dw;
        }
    }
    let repair_cost =
        usize::try_from(path_len).map_err(|_| "window repair size overflow".to_string())?;
    let expected_dual = i64::try_from(path_len)
        .ok()
        .and_then(|c| c.checked_mul(2))
        .ok_or_else(|| "window repair size overflow".to_string())?;
    if path_len != sol.total_weight || sol.dual_objective_2x != expected_dual {
        return Err(format!(
            "planar window matching mismatch: path_len={}, sol_total_weight={}, expected_dual_2x={}, sol_dual_objective_2x={}",
            path_len, sol.total_weight, expected_dual, sol.dual_objective_2x
        ));
    }
    Ok(repair_cost)
}

#[cfg(test)]
#[inline]
fn push_varint_u32(out: &mut Vec<u8>, mut v: u32) {
    loop {
        let mut byte = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if v == 0 {
            break;
        }
    }
}

#[inline]
fn varint_u32_len(mut v: u32) -> usize {
    let mut len = 1usize;
    while v >= 0x80 {
        v >>= 7;
        len += 1;
    }
    len
}

struct HashingWriter<W: Write> {
    inner: W,
    hasher: Sha256,
}

impl<W: Write> HashingWriter<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
        }
    }

    fn finish_sha256(mut self) -> Result<String, String> {
        self.inner
            .flush()
            .map_err(|e| format!("failed flushing dual certificate writer: {}", e))?;
        Ok(format!("{:x}", self.hasher.finalize()))
    }
}

impl<W: Write> Write for HashingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.hasher.update(&buf[..n]);
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

struct ChunkedDualWriter<'a, W: Write> {
    out: &'a mut W,
    buf: [u8; 8192],
    pos: usize,
}

impl<'a, W: Write> ChunkedDualWriter<'a, W> {
    fn new(out: &'a mut W) -> Self {
        Self {
            out,
            buf: [0u8; 8192],
            pos: 0,
        }
    }

    #[inline]
    fn flush_buf(&mut self) -> Result<(), String> {
        if self.pos > 0 {
            self.out
                .write_all(&self.buf[..self.pos])
                .map_err(|e| format!("failed writing dual certificate stream: {}", e))?;
            self.pos = 0;
        }
        Ok(())
    }

    #[inline]
    fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        if bytes.len() > self.buf.len() - self.pos {
            self.flush_buf()?;
            if bytes.len() >= self.buf.len() {
                return self
                    .out
                    .write_all(bytes)
                    .map_err(|e| format!("failed writing dual certificate stream: {}", e));
            }
        }
        let end = self.pos + bytes.len();
        self.buf[self.pos..end].copy_from_slice(bytes);
        self.pos = end;
        Ok(())
    }

    #[inline]
    fn write_varint_u32(&mut self, mut v: u32) -> Result<(), String> {
        if self.buf.len() - self.pos < 5 {
            self.flush_buf()?;
        }
        loop {
            let mut byte = (v & 0x7F) as u8;
            v >>= 7;
            if v != 0 {
                byte |= 0x80;
            }
            self.buf[self.pos] = byte;
            self.pos += 1;
            if v == 0 {
                break;
            }
        }
        Ok(())
    }
}

fn write_dual_cert_stream<W: Write>(
    writer: &mut W,
    width: u32,
    height: u32,
    num_defects: u32,
    dual_objective_2x: u64,
    node_duals_2x: &[i32],
    blossom_duals: &[BlossomDualEntry],
) -> Result<(), String> {
    let n = (width as usize) * (height as usize);
    if node_duals_2x.len() != n {
        return Err(format!(
            "node_duals_2x length {} does not match N = {}",
            node_duals_2x.len(),
            n
        ));
    }
    let n_blossoms = u32::try_from(blossom_duals.len())
        .map_err(|_| "blossom count exceeds u32".to_string())?;

    let mut cw = ChunkedDualWriter::new(writer);
    cw.write_bytes(DUAL_CERT_MAGIC)?;
    cw.write_bytes(&width.to_le_bytes())?;
    cw.write_bytes(&height.to_le_bytes())?;
    cw.write_bytes(&num_defects.to_le_bytes())?;
    cw.write_bytes(&dual_objective_2x.to_le_bytes())?;

    for &y in node_duals_2x {
        if y < 0 {
            return Err(format!("negative node dual {} in certificate", y));
        }
        cw.write_varint_u32(y as u32)?;
    }

    cw.write_bytes(&n_blossoms.to_le_bytes())?;

    let mut id_map: HashMap<u32, u32> = HashMap::with_capacity(blossom_duals.len());
    for (idx, b) in blossom_duals.iter().enumerate() {
        id_map.insert(b.blossom_id.0, idx as u32);
    }

    for b in blossom_duals {
        let member_count = u32::try_from(b.member_nodes.len())
            .map_err(|_| "blossom member count exceeds u32".to_string())?;
        let parent_dense = if b.parent.is_none() {
            u32::MAX
        } else {
            *id_map
                .get(&b.parent.0)
                .ok_or_else(|| format!("missing parent blossom id {}", b.parent.0))?
        };
        cw.write_bytes(&parent_dense.to_le_bytes())?;
        cw.write_bytes(&b.z_2x.to_le_bytes())?;
        cw.write_bytes(&member_count.to_le_bytes())?;
        for &node in &b.member_nodes {
            cw.write_bytes(&node.0.to_le_bytes())?;
        }
    }

    cw.flush_buf()?;
    Ok(())
}

fn stream_dual_cert_to_file(
    dual_path: &Path,
    width: u32,
    height: u32,
    num_defects: u32,
    dual_objective_2x: u64,
    node_duals_2x: &[i32],
    blossom_duals: &[BlossomDualEntry],
) -> Result<String, String> {
    let file = File::create(dual_path)
        .map_err(|e| format!("failed to create '{}': {}", dual_path.display(), e))?;
    let buf_writer = BufWriter::with_capacity(256 * 1024, file);
    let mut hashing_writer = HashingWriter::new(buf_writer);
    let res = write_dual_cert_stream(
        &mut hashing_writer,
        width,
        height,
        num_defects,
        dual_objective_2x,
        node_duals_2x,
        blossom_duals,
    );
    if let Err(err) = res {
        drop(hashing_writer);
        let _ = fs::remove_file(dual_path);
        return Err(err);
    }
    match hashing_writer.finish_sha256() {
        Ok(hex) => Ok(hex),
        Err(err) => {
            let _ = fs::remove_file(dual_path);
            Err(err)
        }
    }
}

fn encode_dual_cert_bytes(
    width: u32,
    height: u32,
    num_defects: u32,
    dual_objective_2x: u64,
    node_duals_2x: &[i32],
    blossom_duals: &[BlossomDualEntry],
) -> Result<Vec<u8>, String> {
    let n = (width as usize) * (height as usize);
    if node_duals_2x.len() != n {
        return Err(format!(
            "node_duals_2x length {} does not match N = {}",
            node_duals_2x.len(),
            n
        ));
    }
    let mut total_bytes = 32usize;
    for &y in node_duals_2x {
        if y < 0 {
            return Err(format!("negative node dual {} in certificate", y));
        }
        total_bytes = total_bytes
            .checked_add(varint_u32_len(y as u32))
            .ok_or_else(|| "dual certificate size overflow".to_string())?;
    }
    for b in blossom_duals {
        let member_count = u32::try_from(b.member_nodes.len())
            .map_err(|_| "blossom member count exceeds u32".to_string())?;
        let entry_bytes = (member_count as usize)
            .checked_mul(4)
            .and_then(|m| m.checked_add(12))
            .ok_or_else(|| "dual certificate size overflow".to_string())?;
        total_bytes = total_bytes
            .checked_add(entry_bytes)
            .ok_or_else(|| "dual certificate size overflow".to_string())?;
    }

    let mut out = Vec::with_capacity(total_bytes);
    write_dual_cert_stream(
        &mut out,
        width,
        height,
        num_defects,
        dual_objective_2x,
        node_duals_2x,
        blossom_duals,
    )?;
    debug_assert_eq!(out.len(), total_bytes);
    Ok(out)
}

impl BitPackedTorus {
    pub fn from_packed_bonds(
        width: u32,
        height: u32,
        j_h: Vec<u64>,
        j_v: Vec<u64>,
    ) -> Result<Self, String> {
        if width < 3 || height < 3 {
            return Err(format!(
                "torus dimensions must be >= 3x3, got {}x{}",
                width, height
            ));
        }
        let n_u64 = u64::from(width) * u64::from(height);
        if n_u64 > (u32::MAX as u64) / 4 {
            return Err(format!(
                "torus vertex count {} exceeds warpblossom index limit",
                n_u64
            ));
        }
        let n = n_u64 as usize;
        let n_words = n.div_ceil(64);
        if j_h.len() != n_words || j_v.len() != n_words {
            return Err(format!(
                "bond buffer lengths ({}, {}) do not match expected {} words for {}x{} torus",
                j_h.len(),
                j_v.len(),
                n_words,
                width,
                height
            ));
        }
        let mask = last_word_mask(n);
        if n_words > 0 && ((j_h[n_words - 1] & !mask) != 0 || (j_v[n_words - 1] & !mask) != 0) {
            return Err("bond buffers contain nonzero unused padding bits".to_string());
        }
        Ok(Self {
            width,
            height,
            j_h,
            j_v,
        })
    }

    #[inline]
    pub fn width(&self) -> u32 {
        self.width
    }

    #[inline]
    pub fn height(&self) -> u32 {
        self.height
    }

    #[inline]
    pub fn j_h(&self) -> &[u64] {
        &self.j_h
    }

    #[inline]
    pub fn j_v(&self) -> &[u64] {
        &self.j_v
    }

    pub fn generate_pm1(width: u32, height: u32, seed: u64) -> Result<Self, String> {
        if width < 3 || height < 3 {
            return Err(format!(
                "torus dimensions must be >= 3x3, got {}x{}",
                width, height
            ));
        }
        let n_u64 = u64::from(width) * u64::from(height);
        if n_u64 > (u32::MAX as u64) / 4 {
            return Err(format!(
                "torus vertex count {} exceeds warpblossom index limit",
                n_u64
            ));
        }
        let n = n_u64 as usize;
        let n_words = n.div_ceil(64);
        let mask = last_word_mask(n);
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut j_h = vec![0u64; n_words];
        let mut j_v = vec![0u64; n_words];
        for w in &mut j_h {
            *w = rng.next_u64();
        }
        if let Some(last) = j_h.last_mut() {
            *last &= mask;
        }
        for w in &mut j_v {
            *w = rng.next_u64();
        }
        if let Some(last) = j_v.last_mut() {
            *last &= mask;
        }
        Ok(Self {
            width,
            height,
            j_h,
            j_v,
        })
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        (self.width as usize) * (self.height as usize)
    }

    #[inline]
    pub fn num_words(&self) -> usize {
        self.num_nodes().div_ceil(64)
    }

    pub fn positive_edges_p(&self) -> i64 {
        let n = self.num_nodes();
        let n_words = n.div_ceil(64);
        let mask = last_word_mask(n);
        let mut p = 0i64;
        for (idx, &w) in self.j_h.iter().take(n_words).enumerate() {
            let word = if idx + 1 == n_words { w & mask } else { w };
            p += i64::from(word.count_ones());
        }
        for (idx, &w) in self.j_v.iter().take(n_words).enumerate() {
            let word = if idx + 1 == n_words { w & mask } else { w };
            p += i64::from(word.count_ones());
        }
        p
    }

    pub fn bonds_sha256_hex(&self) -> String {
        let n = self.num_nodes();
        let n_words = n.div_ceil(64);
        let mask = last_word_mask(n);
        let mut hasher = Sha256::new();
        for (idx, &w) in self.j_h.iter().take(n_words).enumerate() {
            let word = if idx + 1 == n_words { w & mask } else { w };
            hasher.update(word.to_le_bytes());
        }
        for (idx, &w) in self.j_v.iter().take(n_words).enumerate() {
            let word = if idx + 1 == n_words { w & mask } else { w };
            hasher.update(word.to_le_bytes());
        }
        format!("{:x}", hasher.finalize())
    }

    pub fn cut_bits(&self, spins: &[u64]) -> i64 {
        cut_bits_packed(
            self.width as usize,
            self.height as usize,
            &self.j_h,
            &self.j_v,
            spins,
        )
    }

    pub fn odd_face_defects(&self) -> Vec<NodeId> {
        odd_face_defects_packed(self.width as usize, self.height as usize, &self.j_h, &self.j_v)
    }

    pub fn to_graph(&self) -> Result<Graph, String> {
        let w = self.width as usize;
        let h = self.height as usize;
        let n = w * h;
        let mut edges = Vec::with_capacity(2 * n);
        for y in 0..h {
            let row = y * w;
            let next_row = if y + 1 == h { 0 } else { row + w };
            for x in 0..w {
                let nx = if x + 1 == w { 0 } else { x + 1 };
                let u = row + x;
                let r = row + nx;
                let d = next_row + x;
                let wh = if get_bit(&self.j_h, u) { 1i32 } else { -1i32 };
                let wv = if get_bit(&self.j_v, u) { 1i32 } else { -1i32 };
                let (ah, bh) = if u < r {
                    (u as u32, r as u32)
                } else {
                    (r as u32, u as u32)
                };
                edges.push((ah, bh, wh));
                let (av, bv) = if u < d {
                    (u as u32, d as u32)
                } else {
                    (d as u32, u as u32)
                };
                edges.push((av, bv, wv));
            }
        }
        Graph::from_edges(n, edges)
    }

    fn project_seam_spins_compact(
        &self,
        repaired_h: &[u64],
        repaired_v: &[u64],
        seam_x: usize,
        seam_y: usize,
    ) -> Vec<u64> {
        project_seam_spins_packed(
            self.width as usize,
            self.height as usize,
            &self.j_h,
            &self.j_v,
            repaired_h,
            repaired_v,
            seam_x,
            seam_y,
            false,
        )
    }

    fn build_kw_window_defects_into(
        &self,
        spins: &[u64],
        ax: usize,
        ay: usize,
        prefer_cut_eff_h: &mut [u64],
        face_odd: &mut [u64],
    ) -> Vec<NodeId> {
        build_kw_window_defects_packed(
            self.width as usize,
            self.height as usize,
            &self.j_h,
            &self.j_v,
            spins,
            ax,
            ay,
            prefer_cut_eff_h,
            face_odd,
        )
    }

    pub fn certify_kw(
        &self,
        kw_windows: usize,
        threads: usize,
        keep_dual_cert: bool,
    ) -> Result<BitTorusCertResult, String> {
        let (res, _manifest) = self.certify_kw_inner(kw_windows, threads, keep_dual_cert, None)?;
        Ok(res)
    }

    pub fn certify_kw_streaming_bundle(
        &self,
        kw_windows: usize,
        threads: usize,
        bundle_dir: &Path,
        seed: u64,
    ) -> Result<(BitTorusCertResult, CertBundleManifest), String> {
        let (res, manifest_opt) =
            self.certify_kw_inner(kw_windows, threads, false, Some((bundle_dir, seed)))?;
        let manifest = manifest_opt.expect("streaming bundle manifest generated");
        Ok((res, manifest))
    }

    fn certify_kw_inner(
        &self,
        kw_windows: usize,
        threads: usize,
        keep_dual_cert: bool,
        stream_bundle: Option<(&Path, u64)>,
    ) -> Result<(BitTorusCertResult, Option<CertBundleManifest>), String> {
        let t_total = Instant::now();
        let t_cert = Instant::now();
        if self.width < 3 || self.height < 3 {
            return Err(format!(
                "torus dimensions must be >= 3x3, got {}x{}",
                self.width, self.height
            ));
        }
        let n_u64 = u64::from(self.width) * u64::from(self.height);
        if n_u64 > (u32::MAX as u64) / 4 {
            return Err(format!(
                "torus vertex count {} exceeds warpblossom index limit",
                n_u64
            ));
        }
        let w = self.width as usize;
        let h = self.height as usize;
        let n = w
            .checked_mul(h)
            .ok_or_else(|| "torus vertex count overflow".to_string())?;
        let n_words = n.div_ceil(64);
        if self.j_h.len() != n_words || self.j_v.len() != n_words {
            return Err(format!(
                "bond buffer lengths ({}, {}) do not match expected {} words for {}x{} torus",
                self.j_h.len(),
                self.j_v.len(),
                n_words,
                self.width,
                self.height
            ));
        }
        let mask = last_word_mask(n);
        if n_words > 0 && ((self.j_h[n_words - 1] & !mask) != 0 || (self.j_v[n_words - 1] & !mask) != 0) {
            return Err("bond buffers contain nonzero unused padding bits".to_string());
        }
        let p = self.positive_edges_p();
        let defects = self.odd_face_defects();
        let odd_faces = defects.len();
        if (odd_faces & 1) != 0 {
            return Err(format!("odd number of frustrated faces ({})", odd_faces));
        }

        let want_dual = keep_dual_cert || stream_bundle.is_some();
        let torus_topo = Topology::TorusGrid2D {
            width: self.width,
            height: self.height,
        };
        let cfg = SolverConfig {
            parallel_threads: threads.max(1),
            enable_dist1_prematch: true,
            verify_certificate_debug: cfg!(debug_assertions),
            ..SolverConfig::default()
        };

        let (sol, mut torus_warm, dual_cert) = {
            let mut solver = WarpBlossomSolver::new(torus_topo, WeightMode::UnitWeight, cfg)
                .map_err(|e| format!("warpblossom torus init failed: {}", e))?;
            if kw_windows > 0 && self.width >= 4 && self.height >= 4 {
                let (sol, warm) = solver
                    .solve_with_warm_state(&defects, None)
                    .map_err(|e| format!("warpblossom torus solve failed: {}", e))?;
                drop(solver);
                (sol, Some(warm), None)
            } else if want_dual {
                let (sol, cert) = solver
                    .solve_with_certificate(&defects, None)
                    .map_err(|e| format!("warpblossom torus cert solve failed: {}", e))?;
                drop(solver);
                (sol, None, Some(cert))
            } else {
                let sol = solver
                    .solve(&defects, None)
                    .map_err(|e| format!("warpblossom torus solve failed: {}", e))?;
                drop(solver);
                (sol, None, None)
            }
        };
        drop(defects);

        let sol_dual_objective_2x = sol.dual_objective_2x;
        let (repaired_h, repaired_v, matching_cost) =
            apply_torus_matching_pairs(w, h, (0, 0), &sol)?;
        drop(sol);

        let winding = torus_winding_xor(w, h, &self.j_h, &repaired_h, &self.j_v, &repaired_v);
        let direct = !winding[0] && !winding[1];
        let upper_bound_u = p - (matching_cost as i64);

        let mut spins = self.project_seam_spins_compact(&repaired_h, &repaired_v, w / 2, h / 2);
        drop(repaired_h);
        drop(repaired_v);

        let init_cut = self.cut_bits(&spins);
        if init_cut > upper_bound_u {
            return Err(format!(
                "projected cut {} exceeds dual upper bound {}",
                init_cut, upper_bound_u
            ));
        }
        if direct && init_cut != upper_bound_u {
            return Err(format!(
                "direct zero-winding projection cut {} != upper bound {}",
                init_cut, upper_bound_u
            ));
        }

        let (streamed_dual_path_and_sha, dual_cert_bytes) =
            if let Some((bundle_dir, _seed)) = stream_bundle {
                fs::create_dir_all(bundle_dir).map_err(|e| {
                    format!(
                        "failed to create cert bundle directory '{}': {}",
                        bundle_dir.display(),
                        e
                    )
                })?;
                let dual_path = bundle_dir.join("dual_cert.bin");
                let dual_sha = if let Some(cert) = dual_cert {
                    let sha = stream_dual_cert_to_file(
                        &dual_path,
                        self.width,
                        self.height,
                        odd_faces as u32,
                        cert.dual_objective_2x as u64,
                        &cert.node_duals_2x,
                        &cert.blossom_duals,
                    )?;
                    drop(cert);
                    sha
                } else if let Some(ref warm) = torus_warm {
                    stream_dual_cert_to_file(
                        &dual_path,
                        self.width,
                        self.height,
                        odd_faces as u32,
                        sol_dual_objective_2x as u64,
                        warm.node_duals_2x(),
                        warm.blossom_duals(),
                    )?
                } else {
                    return Err("missing dual certificate data for streaming bundle".to_string());
                };
                (Some((dual_path, dual_sha)), None)
            } else if keep_dual_cert {
                let bytes = if let Some(cert) = dual_cert {
                    let dc = encode_dual_cert_bytes(
                        self.width,
                        self.height,
                        odd_faces as u32,
                        cert.dual_objective_2x as u64,
                        &cert.node_duals_2x,
                        &cert.blossom_duals,
                    )?;
                    drop(cert);
                    Some(dc)
                } else if let Some(ref warm) = torus_warm {
                    Some(encode_dual_cert_bytes(
                        self.width,
                        self.height,
                        odd_faces as u32,
                        sol_dual_objective_2x as u64,
                        warm.node_duals_2x(),
                        warm.blossom_duals(),
                    )?)
                } else {
                    None
                };
                (None, bytes)
            } else {
                drop(dual_cert);
                (None, None)
            };
        let cert_s = t_cert.elapsed().as_secs_f64();

        if direct || init_cut == upper_bound_u || kw_windows == 0 || self.width < 4 || self.height < 4 {
            drop(torus_warm);
            let res = BitTorusCertResult {
                width: self.width,
                height: self.height,
                positive_edges_p: p,
                odd_faces,
                matching_cost,
                upper_bound_u,
                winding,
                init_cut,
                witness_cut: init_cut,
                certified_direct: direct,
                certified_optimal: init_cut == upper_bound_u,
                windows_used: 0,
                cert_s,
                kw_s: 0.0,
                total_s: t_total.elapsed().as_secs_f64(),
                spins,
                dual_cert_bytes,
            };
            let manifest_opt = if let (Some((bundle_dir, seed)), Some((dual_path, dual_sha))) =
                (stream_bundle, streamed_dual_path_and_sha)
            {
                match write_spins_and_manifest(bundle_dir, self, seed, &res, dual_sha) {
                    Ok(m) => Some(m),
                    Err(e) => {
                        let _ = fs::remove_file(&dual_path);
                        return Err(e);
                    }
                }
            } else {
                None
            };
            return Ok((res, manifest_opt));
        }

        let t_kw = Instant::now();
        let kw_topo = Topology::PlanarGrid2D {
            width: self.width - 1,
            height: self.height - 1,
            boundary_mode: BoundaryMode::Free,
        };
        let kw_res: Result<(i64, usize), String> = (|| {
            let mut kw_solver = WarpBlossomSolver::new(kw_topo, WeightMode::UnitWeight, cfg)
                .map_err(|e| format!("warpblossom kw init failed: {}", e))?;

            let iw = w - 2;
            let ih = h - 2;
            let dw = iw + 1;
            let dh = ih + 1;
            let mut cur_warm: WarmState = torus_warm
                .take()
                .ok_or_else(|| "missing torus warm state for kw window".to_string())?;
            let mut prefer_cut_eff_h = vec![0u64; (dw * ih).div_ceil(64)];
            let mut face_odd = vec![0u64; (dw * dh).div_ceil(64)];
            let mut cur_cut = init_cut;
            let mut windows_used = 0usize;

            for win_idx in 0..kw_windows {
                let (ax, ay) = kw_window_anchor(w, h, win_idx);
                let win_defects = self.build_kw_window_defects_into(
                    &spins,
                    ax,
                    ay,
                    &mut prefer_cut_eff_h,
                    &mut face_odd,
                );
                let placement = WindowPlacement::from_kw_anchor(
                    self.width,
                    self.height,
                    ax as u32,
                    ay as u32,
                );
                let (win_sol, next_warm) = kw_solver
                    .re_solve_window(&cur_warm, placement, &win_defects, None)
                    .map_err(|e| format!("warpblossom kw window {} failed: {}", win_idx, e))?;
                drop(win_defects);
                cur_warm = next_warm;

                let _repair_cost =
                    apply_kw_window_matching(dw, &win_sol, &mut prefer_cut_eff_h)?;
                drop(win_sol);

                write_kw_window_spins_packed(w, h, ax, ay, &prefer_cut_eff_h, &mut spins);

                let new_cut = self.cut_bits(&spins);
                if new_cut < cur_cut {
                    return Err(format!(
                        "kw window {} decreased cut from {} to {}",
                        win_idx, cur_cut, new_cut
                    ));
                }
                if new_cut > upper_bound_u {
                    return Err(format!(
                        "kw window {} cut {} exceeded upper bound {}",
                        win_idx, new_cut, upper_bound_u
                    ));
                }
                cur_cut = new_cut;
                windows_used += 1;
                if cur_cut == upper_bound_u {
                    break;
                }
            }
            drop(cur_warm);
            drop(kw_solver);
            drop(prefer_cut_eff_h);
            drop(face_odd);
            Ok((cur_cut, windows_used))
        })();
        let (cur_cut, windows_used) = match kw_res {
            Ok(v) => v,
            Err(e) => {
                if let Some((dual_path, _)) = streamed_dual_path_and_sha {
                    let _ = fs::remove_file(&dual_path);
                }
                return Err(e);
            }
        };
        let kw_s = t_kw.elapsed().as_secs_f64();

        let res = BitTorusCertResult {
            width: self.width,
            height: self.height,
            positive_edges_p: p,
            odd_faces,
            matching_cost,
            upper_bound_u,
            winding,
            init_cut,
            witness_cut: cur_cut,
            certified_direct: false,
            certified_optimal: cur_cut == upper_bound_u,
            windows_used,
            cert_s,
            kw_s,
            total_s: t_total.elapsed().as_secs_f64(),
            spins,
            dual_cert_bytes,
        };
        let manifest_opt = if let (Some((bundle_dir, seed)), Some((dual_path, dual_sha))) =
            (stream_bundle, streamed_dual_path_and_sha)
        {
            match write_spins_and_manifest(bundle_dir, self, seed, &res, dual_sha) {
                Ok(m) => Some(m),
                Err(e) => {
                    let _ = fs::remove_file(&dual_path);
                    return Err(e);
                }
            }
        } else {
            None
        };
        Ok((res, manifest_opt))
    }
}

fn write_spins_and_manifest(
    bundle_dir: &Path,
    torus: &BitPackedTorus,
    seed: u64,
    res: &BitTorusCertResult,
    dual_sha256: String,
) -> Result<CertBundleManifest, String> {
    let n = torus.num_nodes();
    let n_words = n.div_ceil(64);
    if res.spins.len() < n_words {
        return Err(format!(
            "spin buffer length {} < expected {} words",
            res.spins.len(),
            n_words
        ));
    }
    if n_words > 0 && (res.spins[n_words - 1] & !last_word_mask(n)) != 0 {
        return Err("spins contain nonzero unused padding bits".to_string());
    }
    fs::create_dir_all(bundle_dir).map_err(|e| {
        format!(
            "failed to create cert bundle directory '{}': {}",
            bundle_dir.display(),
            e
        )
    })?;

    let spin_bytes_len = n.div_ceil(8);
    let spins_path = bundle_dir.join("spins.bin");
    let write_res: Result<CertBundleManifest, String> = (|| {
        let spins_sha256 = {
            let file = File::create(&spins_path)
                .map_err(|e| format!("failed to create '{}': {}", spins_path.display(), e))?;
            let mut writer = BufWriter::with_capacity(256 * 1024, file);
            let mut hasher = Sha256::new();
            let mut written = 0usize;
            for &word in &res.spins {
                if written >= spin_bytes_len {
                    break;
                }
                let le = word.to_le_bytes();
                let take = (spin_bytes_len - written).min(8);
                writer
                    .write_all(&le[..take])
                    .map_err(|e| format!("failed writing '{}': {}", spins_path.display(), e))?;
                hasher.update(&le[..take]);
                written += take;
            }
            writer
                .flush()
                .map_err(|e| format!("failed flushing '{}': {}", spins_path.display(), e))?;
            format!("{:x}", hasher.finalize())
        };

        let manifest = CertBundleManifest {
            schema: CERT_BUNDLE_SCHEMA.to_string(),
            width: torus.width,
            height: torus.height,
            generator: BIT_TORUS_GENERATOR.to_string(),
            seed,
            positive_edges_p: res.positive_edges_p,
            odd_faces: res.odd_faces,
            matching_cost: res.matching_cost,
            upper_bound_u: res.upper_bound_u,
            witness_cut: res.witness_cut,
            certified_optimal: res.certified_optimal,
            windows_used: res.windows_used,
            cert_s: res.cert_s,
            kw_s: res.kw_s,
            total_s: res.total_s,
            sha256: CertBundleSha256 {
                bonds_jh_jv: torus.bonds_sha256_hex(),
                spins_bin: spins_sha256,
                dual_cert_bin: dual_sha256,
            },
        };

        let manifest_path = bundle_dir.join("manifest.json");
        let body = serde_json::to_string_pretty(&manifest)
            .map_err(|e| format!("failed serializing manifest: {}", e))?;
        fs::write(&manifest_path, body)
            .map_err(|e| format!("failed writing '{}': {}", manifest_path.display(), e))?;

        Ok(manifest)
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&spins_path);
        return Err(err);
    }
    write_res
}

pub fn write_cert_bundle(
    bundle_dir: &Path,
    torus: &BitPackedTorus,
    seed: u64,
    res: &BitTorusCertResult,
) -> Result<CertBundleManifest, String> {
    let dual_bytes = res
        .dual_cert_bytes
        .as_deref()
        .ok_or_else(|| "cannot write cert bundle without dual certificate bytes".to_string())?;
    let n = torus.num_nodes();
    let n_words = n.div_ceil(64);
    if res.spins.len() < n_words {
        return Err(format!(
            "spin buffer length {} < expected {} words",
            res.spins.len(),
            n_words
        ));
    }
    if n_words > 0 && (res.spins[n_words - 1] & !last_word_mask(n)) != 0 {
        return Err("spins contain nonzero unused padding bits".to_string());
    }
    fs::create_dir_all(bundle_dir).map_err(|e| {
        format!(
            "failed to create cert bundle directory '{}': {}",
            bundle_dir.display(),
            e
        )
    })?;

    let dual_path = bundle_dir.join("dual_cert.bin");
    let dual_sha256 = {
        let mut hasher = Sha256::new();
        hasher.update(dual_bytes);
        fs::write(&dual_path, dual_bytes)
            .map_err(|e| format!("failed writing '{}': {}", dual_path.display(), e))?;
        format!("{:x}", hasher.finalize())
    };

    write_spins_and_manifest(bundle_dir, torus, seed, res, dual_sha256)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::torus_cert::certify_torus_graph;

    #[test]
    fn bit_packed_torus_cut_matches_graph_calculate_cut_bits() {
        for &(w, h, seed) in &[(16u32, 16u32, 11u64), (32u32, 32u32, 29u64), (17u32, 19u32, 7u64)] {
            let torus = BitPackedTorus::generate_pm1(w, h, seed).unwrap();
            let graph = torus.to_graph().unwrap();
            let mut rng = ChaCha8Rng::seed_from_u64(seed + 1000);
            let n = torus.num_nodes();
            let n_words = torus.num_words();
            let mask = last_word_mask(n);
            for _ in 0..8 {
                let mut spins = vec![0u64; n_words];
                for word in &mut spins {
                    *word = rng.next_u64();
                }
                if let Some(last) = spins.last_mut() {
                    *last &= mask;
                }
                assert_eq!(torus.cut_bits(&spins), graph.calculate_cut_bits(&spins));
            }
            let (dec, _repair) = certify_torus_graph(&graph, 1, seed, true).unwrap().unwrap();
            let res = torus.certify_kw(6, 2, true).unwrap();
            assert_eq!(res.odd_faces, dec.odd_faces);
            assert_eq!(res.upper_bound_u, dec.upper_bound);
            assert_eq!(res.witness_cut, graph.calculate_cut_bits(&res.spins));
            assert!(res.witness_cut <= res.upper_bound_u);
        }
    }

    #[test]
    fn bit_packed_torus_m1_m2_parity_on_rect_40x20_and_square_tori() {
        for &(w, h, seed) in &[
            (40u32, 20u32, 11u64),
            (16u32, 16u32, 3u64),
            (32u32, 32u32, 5u64),
            (64u32, 64u32, 7u64),
        ] {
            let torus = BitPackedTorus::generate_pm1(w, h, seed).unwrap();
            let r1 = torus.certify_kw(4, 1, false).unwrap();
            let r4 = torus.certify_kw(4, 4, true).unwrap();
            assert_eq!(r1.positive_edges_p, r4.positive_edges_p);
            assert_eq!(r1.odd_faces, r4.odd_faces);
            assert_eq!(r1.matching_cost, r4.matching_cost);
            assert_eq!(r1.upper_bound_u, r4.upper_bound_u);
            assert!(r1.witness_cut <= r1.upper_bound_u);
            assert!(r4.witness_cut <= r4.upper_bound_u);
            assert_eq!(r1.witness_cut, torus.cut_bits(&r1.spins));
            assert_eq!(r4.witness_cut, torus.cut_bits(&r4.spins));
        }
    }

    #[test]
    fn bit_torus_certify_kw_parity_threads_keep_dual_and_exact_capacities() {
        let mut saw_direct = false;
        let mut saw_multi_window = false;
        for &(w, h, seed) in &[
            (32u32, 32u32, 1u64),
            (32u32, 32u32, 3u64),
            (32u32, 32u32, 5u64),
            (32u32, 32u32, 6u64),
            (40u32, 20u32, 11u64),
        ] {
            let torus = BitPackedTorus::generate_pm1(w, h, seed).unwrap();
            let defects = torus.odd_face_defects();
            assert_eq!(
                defects.capacity(),
                Vec::<NodeId>::with_capacity(defects.len()).capacity()
            );

            let r1_dual = torus.certify_kw(6, 1, true).unwrap();
            let r1_nodual = torus.certify_kw(6, 1, false).unwrap();
            let r1_kw0_dual = torus.certify_kw(0, 1, true).unwrap();
            let r2_dual = torus.certify_kw(6, 2, true).unwrap();
            let r4_nodual = torus.certify_kw(6, 4, false).unwrap();

            assert!(r1_nodual.dual_cert_bytes.is_none());
            assert!(r4_nodual.dual_cert_bytes.is_none());

            let dc1 = r1_dual.dual_cert_bytes.as_ref().unwrap();
            let dc0 = r1_kw0_dual.dual_cert_bytes.as_ref().unwrap();
            let dc2 = r2_dual.dual_cert_bytes.as_ref().unwrap();
            assert_eq!(
                dc1.capacity(),
                Vec::<u8>::with_capacity(dc1.len()).capacity()
            );
            assert_eq!(
                dc0.capacity(),
                Vec::<u8>::with_capacity(dc0.len()).capacity()
            );
            assert_eq!(
                dc2.capacity(),
                Vec::<u8>::with_capacity(dc2.len()).capacity()
            );
            assert_eq!(dc1, dc0);

            assert_eq!(r1_dual.spins, r1_nodual.spins);
            assert_eq!(r1_dual.witness_cut, r1_nodual.witness_cut);
            assert_eq!(r1_dual.windows_used, r1_nodual.windows_used);

            for r in [&r1_dual, &r1_nodual, &r1_kw0_dual, &r2_dual, &r4_nodual] {
                assert_eq!(r.positive_edges_p, r1_dual.positive_edges_p);
                assert_eq!(r.odd_faces, defects.len());
                assert_eq!(r.matching_cost, r1_dual.matching_cost);
                assert_eq!(r.upper_bound_u, r1_dual.upper_bound_u);
                assert_eq!(r.witness_cut, torus.cut_bits(&r.spins));
                assert!(r.witness_cut >= r.init_cut);
                assert!(r.witness_cut <= r.upper_bound_u);
                assert_eq!(r.certified_optimal, r.witness_cut == r.upper_bound_u);
            }
            assert_eq!(r1_kw0_dual.windows_used, 0);

            if r1_dual.certified_direct {
                saw_direct = true;
            }
            if r1_dual.windows_used >= 2 {
                saw_multi_window = true;
            }
        }
        assert!(saw_direct);
        assert!(saw_multi_window);
    }

    #[test]
    fn bit_torus_zero_defect_and_dual_cert_varint_edge_cases() {
        let all_pos = BitPackedTorus {
            width: 4,
            height: 4,
            j_h: vec![0xFFFFu64],
            j_v: vec![0xFFFFu64],
        };
        let empty_defects = all_pos.odd_face_defects();
        assert!(empty_defects.is_empty());
        assert_eq!(
            empty_defects.capacity(),
            Vec::<NodeId>::with_capacity(0).capacity()
        );
        let r_kw = all_pos.certify_kw(6, 1, true).unwrap();
        let r_kw0 = all_pos.certify_kw(0, 1, true).unwrap();
        assert_eq!(r_kw.odd_faces, 0);
        assert_eq!(r_kw.matching_cost, 0);
        assert_eq!(r_kw.positive_edges_p, 32);
        assert_eq!(r_kw.upper_bound_u, 32);
        assert_eq!(r_kw.witness_cut, 32);
        assert!(r_kw.certified_direct);
        assert!(r_kw.certified_optimal);
        assert_eq!(r_kw.windows_used, 0);
        let dc_kw = r_kw.dual_cert_bytes.as_ref().unwrap();
        let dc_kw0 = r_kw0.dual_cert_bytes.as_ref().unwrap();
        assert_eq!(dc_kw, dc_kw0);
        assert_eq!(dc_kw.len(), 32 + 16);

        let nonzero_wind_zero_defect = BitPackedTorus {
            width: 4,
            height: 4,
            j_h: vec![(1u64 << 0) | (1u64 << 4) | (1u64 << 8) | (1u64 << 12)],
            j_v: vec![0u64],
        };
        assert!(nonzero_wind_zero_defect.odd_face_defects().is_empty());
        let r_wind = nonzero_wind_zero_defect.certify_kw(4, 1, true).unwrap();
        assert_eq!(r_wind.odd_faces, 0);
        assert_eq!(r_wind.matching_cost, 0);
        assert_eq!(r_wind.upper_bound_u, 4);
        assert_eq!(r_wind.winding, [true, false]);
        assert!(!r_wind.certified_direct);
        assert_eq!(r_wind.witness_cut, nonzero_wind_zero_defect.cut_bits(&r_wind.spins));
        assert!(r_wind.witness_cut <= r_wind.upper_bound_u);
        assert!(r_wind.dual_cert_bytes.is_some());

        for &v in &[
            0u32,
            1,
            127,
            128,
            16383,
            16384,
            (1u32 << 21) - 1,
            1u32 << 21,
            (1u32 << 28) - 1,
            1u32 << 28,
            u32::MAX,
        ] {
            let mut buf = Vec::new();
            push_varint_u32(&mut buf, v);
            assert_eq!(buf.len(), varint_u32_len(v));
        }

        let err_len = encode_dual_cert_bytes(4, 4, 0, 0, &[0i32; 15], &[]);
        assert!(err_len.is_err());

        let mut neg_duals = vec![0i32; 16];
        neg_duals[7] = -2;
        let err_neg = encode_dual_cert_bytes(4, 4, 0, 0, &neg_duals, &[]);
        assert!(err_neg.is_err());

        let bad_blossom = BlossomDualEntry {
            blossom_id: warpblossom::BlossomId(10),
            z_2x: 2,
            parent: warpblossom::BlossomId(99),
            member_nodes: vec![NodeId(0), NodeId(1), NodeId(2)],
        };
        let err_parent = encode_dual_cert_bytes(4, 4, 0, 0, &[0i32; 16], &[bad_blossom]);
        assert!(err_parent.is_err());

        let small_torus = BitPackedTorus {
            width: 2,
            height: 4,
            j_h: vec![0u64],
            j_v: vec![0u64],
        };
        assert!(small_torus.certify_kw(0, 1, false).is_err());

        let short_bonds = BitPackedTorus {
            width: 9,
            height: 9,
            j_h: vec![0u64; 1],
            j_v: vec![0u64; 2],
        };
        assert!(short_bonds.certify_kw(0, 1, false).is_err());
    }

    #[test]
    fn packed_kernels_match_scalar_across_word_boundaries_and_dirty_bits() {
        let widths = [1usize, 2, 3, 4, 17, 63, 64, 65, 128, 129];
        let heights = [1usize, 2, 3, 4, 63, 64, 65];

        for (wi, &w) in widths.iter().enumerate() {
            for (hi, &h) in heights.iter().enumerate() {
                let n = w * h;
                let n_words = n.div_ceil(64);
                let seed = ((wi as u64 + 1) << 20) ^ ((hi as u64 + 1) << 10) ^ 0x5A3C;
                let mut rng = ChaCha8Rng::seed_from_u64(seed);
                let mut j_h = vec![0u64; n_words];
                let mut j_v = vec![0u64; n_words];
                let mut spins = vec![0u64; n_words];
                for k in 0..n_words {
                    j_h[k] = rng.next_u64();
                    j_v[k] = rng.next_u64();
                    spins[k] = rng.next_u64();
                }

                let rem = n & 63;
                let dirty_mask = if rem == 0 { 0u64 } else { !((1u64 << rem) - 1) };
                j_h[n_words - 1] |= dirty_mask;
                j_v[n_words - 1] |= dirty_mask;
                spins[n_words - 1] |= dirty_mask;

                let mut scalar_cut = 0i64;
                let mut scalar_defects = Vec::new();
                for y in 0..h {
                    let row = y * w;
                    let next_row = if y + 1 == h { 0 } else { row + w };
                    for x in 0..w {
                        let nx = if x + 1 == w { 0 } else { x + 1 };
                        let u = row + x;
                        let right = row + nx;
                        let down = next_row + x;
                        let su = get_bit(&spins, u);
                        if su != get_bit(&spins, right) {
                            scalar_cut += if get_bit(&j_h, u) { 1 } else { -1 };
                        }
                        if su != get_bit(&spins, down) {
                            scalar_cut += if get_bit(&j_v, u) { 1 } else { -1 };
                        }
                        let odd = get_bit(&j_h, u)
                            ^ get_bit(&j_h, down)
                            ^ get_bit(&j_v, u)
                            ^ get_bit(&j_v, right);
                        if odd {
                            scalar_defects.push(NodeId(u as u32));
                        }
                    }
                }

                assert_eq!(
                    cut_bits_packed(w, h, &j_h, &j_v, &spins),
                    scalar_cut,
                    "cut_bits_packed mismatch on {}x{}",
                    w,
                    h
                );
                assert_eq!(
                    odd_face_defects_packed(w, h, &j_h, &j_v),
                    scalar_defects,
                    "odd_face_defects_packed mismatch on {}x{}",
                    w,
                    h
                );

                let mut rep_h = vec![0u64; n_words];
                let mut rep_v = vec![0u64; n_words];
                for y in 0..h {
                    let row = y * w;
                    let next_row = if y + 1 == h { 0 } else { row + w };
                    for x in 0..w {
                        let nx = if x + 1 == w { 0 } else { x + 1 };
                        let u = row + x;
                        let ch = get_bit(&spins, u) ^ get_bit(&spins, row + nx);
                        let cv = get_bit(&spins, u) ^ get_bit(&spins, next_row + x);
                        set_bit(&mut rep_h, u, get_bit(&j_h, u) ^ ch);
                        set_bit(&mut rep_v, u, get_bit(&j_v, u) ^ cv);
                    }
                }
                rep_h[n_words - 1] |= dirty_mask;
                rep_v[n_words - 1] |= dirty_mask;

                assert!(
                    check_zero_face_parity_xor(w, h, &j_h, &rep_h, &j_v, &rep_v),
                    "check_zero_face_parity_xor failed on {}x{}",
                    w,
                    h
                );
                assert!(
                    verify_spins_match_cut_xor(w, h, &j_h, &rep_h, &j_v, &rep_v, &spins),
                    "verify_spins_match_cut_xor failed on {}x{}",
                    w,
                    h
                );

                for &flip_u in &[0usize, w - 1, n - w, n - 1] {
                    toggle_bit(&mut rep_h, flip_u);
                    assert!(
                        !verify_spins_match_cut_xor(w, h, &j_h, &rep_h, &j_v, &rep_v, &spins),
                        "missed horizontal mismatch at {} on {}x{}",
                        flip_u,
                        w,
                        h
                    );
                    if h >= 2 {
                        assert!(
                            !check_zero_face_parity_xor(w, h, &j_h, &rep_h, &j_v, &rep_v),
                            "missed horizontal face parity at {} on {}x{}",
                            flip_u,
                            w,
                            h
                        );
                    }
                    toggle_bit(&mut rep_h, flip_u);

                    toggle_bit(&mut rep_v, flip_u);
                    assert!(
                        !verify_spins_match_cut_xor(w, h, &j_h, &rep_h, &j_v, &rep_v, &spins),
                        "missed vertical mismatch at {} on {}x{}",
                        flip_u,
                        w,
                        h
                    );
                    if w >= 2 {
                        assert!(
                            !check_zero_face_parity_xor(w, h, &j_h, &rep_h, &j_v, &rep_v),
                            "missed vertical face parity at {} on {}x{}",
                            flip_u,
                            w,
                            h
                        );
                    }
                    toggle_bit(&mut rep_v, flip_u);
                }
            }
        }

        let mut oversized_spins = vec![u64::MAX; 3];
        let eff_h = vec![0u64; 1];
        write_kw_window_spins_packed(4, 4, 0, 0, &eff_h, &mut oversized_spins);
        assert_eq!(oversized_spins[0] & !0xFFFFu64, 0);
    }

    #[test]
    fn project_seam_spins_packed_matches_bfs_across_windings_and_boundary_seams() {
        let shapes = [(4usize, 4usize), (5, 7), (17, 19), (64, 65)];
        for &(w, h) in &shapes {
            let n = w * h;
            let n_words = n.div_ceil(64);
            let mut rng = ChaCha8Rng::seed_from_u64((w as u64) * 1009 + (h as u64) * 9176);
            let mut j_h = vec![0u64; n_words];
            let mut j_v = vec![0u64; n_words];
            let mut base_spins = vec![0u64; n_words];
            for k in 0..n_words {
                j_h[k] = rng.next_u64();
                j_v[k] = rng.next_u64();
                base_spins[k] = rng.next_u64();
            }

            let mut base_cut_h = vec![0u64; n_words];
            let mut base_cut_v = vec![0u64; n_words];
            for y in 0..h {
                let row = y * w;
                let next_row = if y + 1 == h { 0 } else { row + w };
                for x in 0..w {
                    let nx = if x + 1 == w { 0 } else { x + 1 };
                    let u = row + x;
                    set_bit(
                        &mut base_cut_h,
                        u,
                        get_bit(&base_spins, u) ^ get_bit(&base_spins, row + nx),
                    );
                    set_bit(
                        &mut base_cut_v,
                        u,
                        get_bit(&base_spins, u) ^ get_bit(&base_spins, next_row + x),
                    );
                }
            }

            for &(wx, wy) in &[
                (false, false),
                (true, false),
                (false, true),
                (true, true),
            ] {
                let mut cut_h = base_cut_h.clone();
                let mut cut_v = base_cut_v.clone();
                if wx {
                    for y in 0..h {
                        toggle_bit(&mut cut_h, y * w + (w - 1));
                    }
                }
                if wy {
                    for x in 0..w {
                        toggle_bit(&mut cut_v, (h - 1) * w + x);
                    }
                }
                let mut rep_h = vec![0u64; n_words];
                let mut rep_v = vec![0u64; n_words];
                for k in 0..n_words {
                    rep_h[k] = j_h[k] ^ cut_h[k];
                    rep_v[k] = j_v[k] ^ cut_v[k];
                }
                assert!(check_zero_face_parity_xor(w, h, &j_h, &rep_h, &j_v, &rep_v));

                for &sx in &[0usize, 1, w - 2, w - 1] {
                    for &sy in &[0usize, 1, h - 2, h - 1] {
                        let mut visited = vec![false; n];
                        let mut bfs_spin = vec![0u8; n];
                        let mut queue = Vec::with_capacity(n);
                        visited[0] = true;
                        queue.push(0usize);
                        let mut head = 0usize;
                        while head < queue.len() {
                            let u = queue[head];
                            head += 1;
                            let y = u / w;
                            let x = u % w;
                            let su = bfs_spin[u];
                            if !(wx && x == sx) {
                                let v = y * w + (x + 1) % w;
                                let p = (get_bit(&j_h, u) ^ get_bit(&rep_h, u)) as u8;
                                if !visited[v] {
                                    visited[v] = true;
                                    bfs_spin[v] = su ^ p;
                                    queue.push(v);
                                } else {
                                    assert_eq!(bfs_spin[v], su ^ p);
                                }
                            }
                            let lx = (x + w - 1) % w;
                            if !(wx && lx == sx) {
                                let v = y * w + lx;
                                let p = (get_bit(&j_h, v) ^ get_bit(&rep_h, v)) as u8;
                                if !visited[v] {
                                    visited[v] = true;
                                    bfs_spin[v] = su ^ p;
                                    queue.push(v);
                                } else {
                                    assert_eq!(bfs_spin[v], su ^ p);
                                }
                            }
                            if !(wy && y == sy) {
                                let v = ((y + 1) % h) * w + x;
                                let p = (get_bit(&j_v, u) ^ get_bit(&rep_v, u)) as u8;
                                if !visited[v] {
                                    visited[v] = true;
                                    bfs_spin[v] = su ^ p;
                                    queue.push(v);
                                } else {
                                    assert_eq!(bfs_spin[v], su ^ p);
                                }
                            }
                            let uy = (y + h - 1) % h;
                            if !(wy && uy == sy) {
                                let v = uy * w + x;
                                let p = (get_bit(&j_v, v) ^ get_bit(&rep_v, v)) as u8;
                                if !visited[v] {
                                    visited[v] = true;
                                    bfs_spin[v] = su ^ p;
                                    queue.push(v);
                                } else {
                                    assert_eq!(bfs_spin[v], su ^ p);
                                }
                            }
                        }
                        assert_eq!(queue.len(), n);
                        let mut bfs_bits = vec![0u64; n_words];
                        for (u, &s) in bfs_spin.iter().enumerate() {
                            if s != 0 {
                                bfs_bits[u >> 6] |= 1u64 << (u & 63);
                            }
                        }

                        let norm = project_seam_spins_packed(
                            w, h, &j_h, &j_v, &rep_h, &rep_v, sx, sy, true,
                        );
                        assert_eq!(norm, bfs_bits);

                        let unnorm = project_seam_spins_packed(
                            w, h, &j_h, &j_v, &rep_h, &rep_v, sx, sy, false,
                        );
                        let start_u = ((sy + 1) % h) * w + ((sx + 1) % w);
                        assert!(!get_bit(&unnorm, start_u));
                        let mut expected_unnorm = bfs_bits;
                        if get_bit(&expected_unnorm, start_u) {
                            for word in &mut expected_unnorm {
                                *word = !*word;
                            }
                            expected_unnorm[n_words - 1] &= last_word_mask(n);
                        }
                        assert_eq!(unnorm, expected_unnorm);
                    }
                }
            }
        }
    }

    #[test]
    fn dirty_padding_bit63_masked_in_p_and_hash_and_rejected_in_certify_kw() {
        let clean = BitPackedTorus {
            width: 4,
            height: 4,
            j_h: vec![0xFFFFu64],
            j_v: vec![0xFFFFu64],
        };
        let dirty = BitPackedTorus {
            width: 4,
            height: 4,
            j_h: vec![0xFFFFu64 | (1u64 << 63)],
            j_v: vec![0xFFFFu64 | (1u64 << 63)],
        };
        assert_eq!(clean.positive_edges_p(), 32);
        assert_eq!(dirty.positive_edges_p(), clean.positive_edges_p());
        assert_eq!(dirty.bonds_sha256_hex(), clean.bonds_sha256_hex());
        assert!(clean.certify_kw(0, 1, false).is_ok());
        assert!(dirty.certify_kw(0, 1, false).is_err());
        assert!(BitPackedTorus::from_packed_bonds(4, 4, vec![0xFFFFu64], vec![0xFFFFu64]).is_ok());
        assert!(
            BitPackedTorus::from_packed_bonds(4, 4, vec![0xFFFFu64 | (1u64 << 63)], vec![0xFFFFu64])
                .is_err()
        );
        assert!(BitPackedTorus::from_packed_bonds(2, 4, vec![0u64], vec![0u64]).is_err());
        assert!(BitPackedTorus::from_packed_bonds(9, 9, vec![0u64; 1], vec![0u64; 2]).is_err());
    }

    #[test]
    fn certify_kw_streaming_bundle_matches_in_memory_bytes_and_hashes() {
        let base_dir = std::env::temp_dir().join(format!(
            "phaseloom_issue52_stream_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base_dir);
        for &(w, h, seed, kw_windows) in &[
            (16u32, 16u32, 1u64, 0usize),
            (32u32, 32u32, 5u64, 6usize),
            (19u32, 17u32, 13u64, 4usize),
        ] {
            let torus = BitPackedTorus::generate_pm1(w, h, seed).unwrap();
            let dir_mem = base_dir.join(format!("mem_{}x{}_s{}", w, h, seed));
            let dir_stream = base_dir.join(format!("stream_{}x{}_s{}", w, h, seed));

            let res_mem = torus.certify_kw(kw_windows, 1, true).unwrap();
            let man_mem = write_cert_bundle(&dir_mem, &torus, seed, &res_mem).unwrap();

            let (res_stream, man_stream) = torus
                .certify_kw_streaming_bundle(kw_windows, 1, &dir_stream, seed)
                .unwrap();
            assert!(res_stream.dual_cert_bytes.is_none());
            assert_eq!(res_stream.spins, res_mem.spins);
            assert_eq!(res_stream.witness_cut, res_mem.witness_cut);
            assert_eq!(res_stream.upper_bound_u, res_mem.upper_bound_u);
            assert_eq!(res_stream.matching_cost, res_mem.matching_cost);
            assert_eq!(res_stream.windows_used, res_mem.windows_used);
            assert_eq!(res_stream.certified_direct, res_mem.certified_direct);
            assert_eq!(res_stream.certified_optimal, res_mem.certified_optimal);

            assert_eq!(man_stream.sha256.bonds_jh_jv, man_mem.sha256.bonds_jh_jv);
            assert_eq!(man_stream.sha256.spins_bin, man_mem.sha256.spins_bin);
            assert_eq!(
                man_stream.sha256.dual_cert_bin,
                man_mem.sha256.dual_cert_bin
            );
            assert_eq!(
                fs::read(dir_stream.join("dual_cert.bin")).unwrap(),
                fs::read(dir_mem.join("dual_cert.bin")).unwrap()
            );
            assert_eq!(
                fs::read(dir_stream.join("spins.bin")).unwrap(),
                fs::read(dir_mem.join("spins.bin")).unwrap()
            );
        }
        let _ = fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn shared_torus_repair_and_winding_match_graph_certifier() {
        use crate::torus_cert::{certify_torus_graph, project_mwpm_seam_spins};

        for &(w, h, seed) in &[(16u32, 16u32, 7u64), (17u32, 19u32, 11u64), (20u32, 12u32, 3u64)] {
            let torus = BitPackedTorus::generate_pm1(w, h, seed).unwrap();
            let graph = torus.to_graph().unwrap();
            let (dec, repair) = certify_torus_graph(&graph, 1, seed, true).unwrap().unwrap();
            let bt = torus.certify_kw(0, 1, false).unwrap();

            assert_eq!(bt.odd_faces, dec.odd_faces);
            assert_eq!(bt.upper_bound_u, dec.upper_bound);
            assert_eq!(bt.matching_cost as usize, dec.attempts[0].matching_cost);
            assert_eq!(bt.winding, repair.winding());
            assert_eq!(bt.certified_direct, dec.has_direct_witness);
            assert_eq!(
                torus_winding_xor(
                    w as usize,
                    h as usize,
                    torus.j_h(),
                    repair.repaired_h(),
                    torus.j_v(),
                    repair.repaired_v(),
                ),
                repair.winding()
            );
            let proj_graph = project_mwpm_seam_spins(&repair, w as usize / 2, h as usize / 2);
            let proj_packed = torus.project_seam_spins_compact(
                repair.repaired_h(),
                repair.repaired_v(),
                w as usize / 2,
                h as usize / 2,
            );
            let mut proj_packed_norm = proj_packed;
            if (proj_packed_norm[0] & 1) != 0 {
                for word in &mut proj_packed_norm {
                    *word = !*word;
                }
                if let Some(last) = proj_packed_norm.last_mut() {
                    *last &= last_word_mask(torus.num_nodes());
                }
            }
            assert_eq!(proj_graph, proj_packed_norm);
            assert_eq!(torus.cut_bits(&proj_graph), graph.calculate_cut_bits(&proj_graph));
        }
    }
}

use warpblossom::{MatchingSolution, NodeId};

pub const DUAL_CERT_MAGIC: &[u8; 8] = b"PLDC0001";
pub const CERT_BUNDLE_SCHEMA: &str = "phaseloom-torus-cert-v1";
pub const BIT_TORUS_GENERATOR: &str = "chacha8_u64_words_jh_then_jv";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitPackedTorus {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) j_h: Vec<u64>,
    pub(super) j_v: Vec<u64>,
}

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
pub(super) fn for_each_face_parity_word<FH, FV, F>(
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

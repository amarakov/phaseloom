use super::layout::random_unit_4d;
use crate::exchange::{RgcxReplica, S3ReplicaF32, S3ReplicaF64};
use crate::graph::Graph;
use crate::kernels::phase::U16_HALF_TURN;
use rand_chacha::ChaCha8Rng;

#[derive(Default)]
pub struct S3AlignScratch {
    pub(super) k_flip: Vec<u8>,
    pub(super) tmp_bits: Vec<u64>,
    pub(super) plane_cand_u16: Vec<u16>,
    pub(super) cand_u64: Vec<u64>,
    pub(super) rand_normals: Vec<[f64; 4]>,
}

pub(super) fn jacobi_eigen_4x4(mut a: [[f64; 4]; 4]) -> ([f64; 4], [[f64; 4]; 4]) {
    let mut v = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];

    for _ in 0..16 {
        let mut max_off = 0.0_f64;
        for p in 0..4 {
            for q in (p + 1)..4 {
                let apq = a[p][q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq < 1e-15 {
                    continue;
                }
                let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                let app = a[p][p] - t * apq;
                let aqq = a[q][q] + t * apq;
                a[p][p] = app;
                a[q][q] = aqq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;

                for r in 0..4 {
                    if r != p && r != q {
                        let arp = a[r][p];
                        let arq = a[r][q];
                        let nrp = c * arp - s * arq;
                        let nrq = s * arp + c * arq;
                        a[r][p] = nrp;
                        a[p][r] = nrp;
                        a[r][q] = nrq;
                        a[q][r] = nrq;
                    }
                }
                for row in &mut v {
                    let vp = row[p];
                    let vq = row[q];
                    row[p] = c * vp - s * vq;
                    row[q] = s * vp + c * vq;
                }
            }
        }
        if max_off < 1e-14 {
            break;
        }
    }

    let mut pairs: [(f64, usize); 4] = [(a[0][0], 0), (a[1][1], 1), (a[2][2], 2), (a[3][3], 3)];
    pairs.sort_by(|x, y| y.0.total_cmp(&x.0));

    let mut evals = [0.0; 4];
    let mut evecs = [[0.0; 4]; 4];
    for (rank, &(ev, col)) in pairs.iter().enumerate() {
        evals[rank] = ev;
        for (row, v_row) in v.iter().enumerate() {
            evecs[rank][row] = v_row[col];
        }
    }
    (evals, evecs)
}

#[derive(Clone, Copy)]
pub(super) enum HouseholderOp {
    Identity,
    Negate,
    Reflect { w: [f64; 4], inv_half_w2: f64 },
}

#[inline]
pub(super) fn prepare_householder_op(n: [f64; 4]) -> HouseholderOp {
    let norm = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2] + n[3] * n[3]).sqrt();
    if !(norm >= 1e-15 && norm.is_finite()) {
        return HouseholderOp::Identity;
    }
    let mut m = [n[0] / norm, n[1] / norm, n[2] / norm, n[3] / norm];
    if m[0].abs() > 1.0 - 1e-13 {
        return if m[0] < 0.0 {
            HouseholderOp::Negate
        } else {
            HouseholderOp::Identity
        };
    }
    if m[0] > 0.0 {
        m = [-m[0], -m[1], -m[2], -m[3]];
    }
    let w = [m[0] - 1.0, m[1], m[2], m[3]];
    let inv_half_w2 = 2.0 / (w[0] * w[0] + w[1] * w[1] + w[2] * w[2] + w[3] * w[3]);
    HouseholderOp::Reflect { w, inv_half_w2 }
}

pub fn householder_align_to_e0_f64(vecs: &mut [[f64; 4]], n: [f64; 4]) {
    match prepare_householder_op(n) {
        HouseholderOp::Identity => {}
        HouseholderOp::Negate => {
            for v in vecs.iter_mut() {
                v[0] = -v[0];
                v[1] = -v[1];
                v[2] = -v[2];
                v[3] = -v[3];
            }
        }
        HouseholderOp::Reflect { w, inv_half_w2 } => {
            for v in vecs.iter_mut() {
                let dot = w[0] * v[0] + w[1] * v[1] + w[2] * v[2] + w[3] * v[3];
                let scale = dot * inv_half_w2;
                v[0] -= scale * w[0];
                v[1] -= scale * w[1];
                v[2] -= scale * w[2];
                v[3] -= scale * w[3];
            }
        }
    }
}

pub fn householder_align_to_e0_f32(vecs: &mut [[f32; 4]], n: [f64; 4]) {
    match prepare_householder_op(n) {
        HouseholderOp::Identity => {}
        HouseholderOp::Negate => {
            for v in vecs.iter_mut() {
                v[0] = -v[0];
                v[1] = -v[1];
                v[2] = -v[2];
                v[3] = -v[3];
            }
        }
        HouseholderOp::Reflect { w, inv_half_w2 } => {
            for v in vecs.iter_mut() {
                let v0 = f64::from(v[0]);
                let v1 = f64::from(v[1]);
                let v2 = f64::from(v[2]);
                let v3 = f64::from(v[3]);
                let dot = w[0] * v0 + w[1] * v1 + w[2] * v2 + w[3] * v3;
                let scale = dot * inv_half_w2;
                v[0] = (v0 - scale * w[0]) as f32;
                v[1] = (v1 - scale * w[1]) as f32;
                v[2] = (v2 - scale * w[2]) as f32;
                v[3] = (v3 - scale * w[3]) as f32;
            }
        }
    }
}

trait S3VecRead {
    fn len(&self) -> usize;
    fn get_f64(&self, idx: usize) -> [f64; 4];
}

impl S3VecRead for [[f64; 4]] {
    #[inline(always)]
    fn len(&self) -> usize {
        <[[f64; 4]]>::len(self)
    }

    #[inline(always)]
    fn get_f64(&self, idx: usize) -> [f64; 4] {
        self[idx]
    }
}

impl S3VecRead for [[f32; 4]] {
    #[inline(always)]
    fn len(&self) -> usize {
        <[[f32; 4]]>::len(self)
    }

    #[inline(always)]
    fn get_f64(&self, idx: usize) -> [f64; 4] {
        let v = self[idx];
        [
            f64::from(v[0]),
            f64::from(v[1]),
            f64::from(v[2]),
            f64::from(v[3]),
        ]
    }
}

pub(super) struct S3AlignSelection {
    pub(super) e0_cut: i64,
    pub(super) best_cut: i64,
    pub(super) best_normal: [f64; 4],
    pub(super) need_householder: bool,
}

#[inline(always)]
pub(super) fn encode_plane_entry(p: [f64; 4], v1: [f64; 4], v2: [f64; 4]) -> u8 {
    const K: usize = 64;
    const RAD_TO_U16_F64: f64 = 65536.0 / (2.0 * std::f64::consts::PI);
    let x = p[0] * v1[0] + p[1] * v1[1] + p[2] * v1[2] + p[3] * v1[3];
    let y = p[0] * v2[0] + p[1] * v2[1] + p[2] * v2[2] + p[3] * v2[3];
    if x == 0.0 && y == 0.0 {
        return 0x80u8 | (K as u8);
    }
    let ang = y.atan2(x);
    let ang_pos = if ang < 0.0 {
        ang + 2.0 * std::f64::consts::PI
    } else {
        ang
    };
    let p_u16 = (ang_pos * RAD_TO_U16_F64) as u32 as u16;
    let s_bit = if p_u16 < U16_HALF_TURN { 0x80u8 } else { 0u8 };
    let q = p_u16 & 0x7FFF;
    s_bit | (((q >> 9) + 1) as u8)
}

#[inline]
pub(super) fn plane_normal_from_diff(diff: &[i64; 65], v1: [f64; 4], v2: [f64; 4]) -> [f64; 4] {
    const K: usize = 64;
    let mut cur = 0i64;
    let mut best = i64::MIN;
    let mut best_k = 0usize;
    for (k, &d) in diff.iter().take(K).enumerate() {
        cur += d;
        if cur > best {
            best = cur;
            best_k = k;
        }
    }
    let theta = (best_k as f64) * (std::f64::consts::PI / (K as f64));
    let (st, ct) = theta.sin_cos();
    [
        -st * v1[0] + ct * v2[0],
        -st * v1[1] + ct * v2[1],
        -st * v1[2] + ct * v2[2],
        -st * v1[3] + ct * v2[3],
    ]
}

#[inline]
pub(super) fn normalize_plane_eval_normal(plane_normal: [f64; 4]) -> Option<[f64; 4]> {
    let pnorm = (plane_normal[0] * plane_normal[0]
        + plane_normal[1] * plane_normal[1]
        + plane_normal[2] * plane_normal[2]
        + plane_normal[3] * plane_normal[3])
    .sqrt();
    if !(pnorm >= 1e-15 && pnorm.is_finite()) {
        return None;
    }
    let m = [
        plane_normal[0] / pnorm,
        plane_normal[1] / pnorm,
        plane_normal[2] / pnorm,
        plane_normal[3] / pnorm,
    ];
    Some(if m[0] > 0.0 && m[0] <= 1.0 - 1e-13 {
        [-m[0], -m[1], -m[2], -m[3]]
    } else {
        m
    })
}

#[inline]
pub(super) fn eval_fused_edges_u16(
    graph: &Graph,
    packed: &[u16],
    v1: [f64; 4],
    v2: [f64; 4],
) -> ([i64; 64], [f64; 4]) {
    const K: usize = 64;
    let mut diff = [0i64; K + 1];
    let mut cand_cuts = [0i64; 64];
    for &(u, v, w) in graph.edges() {
        let pu = packed[u as usize];
        let pv = packed[v as usize];
        let w64 = i64::from(w);
        let x = pu ^ pv;

        for (k, slot) in cand_cuts[..8].iter_mut().enumerate() {
            *slot += w64 & -(((x >> k) & 1) as i64);
        }

        let ku = ((pu >> 8) & 0x7F) as usize;
        let kv = ((pv >> 8) & 0x7F) as usize;
        let ka = ku.min(kv);
        let kb = ku.max(kv);
        let s = ((x as i16) >> 15) as i64;
        diff[0] += w64 & s;
        let delta = (w64 ^ s).wrapping_sub(s);
        diff[ka] += delta;
        diff[kb] -= delta;
    }
    let plane_normal = plane_normal_from_diff(&diff, v1, v2);
    (cand_cuts, plane_normal)
}

#[inline]
pub(super) fn eval_fused_edges_u64(
    graph: &Graph,
    cand_slice: &[u64],
    plane_slice: &[u8],
    v1: [f64; 4],
    v2: [f64; 4],
) -> ([i64; 64], [f64; 4]) {
    const K: usize = 64;
    let mut diff = [0i64; K + 1];
    let mut cand_cuts = [0i64; 64];
    for &(u, v, w) in graph.edges() {
        let ui = u as usize;
        let vi = v as usize;
        let w64 = i64::from(w);

        let mut rem = cand_slice[ui] ^ cand_slice[vi];
        while rem != 0 {
            let tz = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            cand_cuts[tz] += w64;
        }

        let eu = plane_slice[ui];
        let ev = plane_slice[vi];
        let ku = (eu & 0x7F) as usize;
        let kv = (ev & 0x7F) as usize;
        let ka = ku.min(kv);
        let kb = ku.max(kv);
        let s = (((eu ^ ev) as i8) >> 7) as i64;
        diff[0] += w64 & s;
        let delta = (w64 ^ s).wrapping_sub(s);
        diff[ka] += delta;
        diff[kb] -= delta;
    }
    let plane_normal = plane_normal_from_diff(&diff, v1, v2);
    (cand_cuts, plane_normal)
}

fn align_select_s3_emergent_plane<S: S3VecRead + ?Sized>(
    graph: &Graph,
    vecs: &S,
    bits: &mut [u64],
    num_random_cuts: usize,
    rng: &mut ChaCha8Rng,
    scratch: &mut S3AlignScratch,
) -> S3AlignSelection {
    let n = graph.num_nodes();
    let num_words = graph.num_words();
    assert_eq!(vecs.len(), n);
    assert!(bits.len() >= num_words);

    if graph.has_fields() {
        for (w, word_slot) in bits.iter_mut().take(num_words).enumerate() {
            let base = w << 6;
            let end = (base + 64).min(n);
            let mut word = 0u64;
            for i in base..end {
                if vecs.get_f64(i)[0] >= 0.0 {
                    word |= 1u64 << (i - base);
                }
            }
            *word_slot = word;
        }
        if bits.len() > num_words {
            bits[num_words..].fill(0);
        }
        let cut = graph.calculate_cut_bits(bits);
        return S3AlignSelection {
            e0_cut: cut,
            best_cut: cut,
            best_normal: [1.0, 0.0, 0.0, 0.0],
            need_householder: false,
        };
    }

    scratch.rand_normals.clear();
    scratch.rand_normals.reserve(num_random_cuts);
    for _ in 0..num_random_cuts {
        scratch.rand_normals.push(random_unit_4d(rng));
    }

    let mut c00 = 0.0_f64;
    let mut c01 = 0.0_f64;
    let mut c02 = 0.0_f64;
    let mut c03 = 0.0_f64;
    let mut c11 = 0.0_f64;
    let mut c12 = 0.0_f64;
    let mut c13 = 0.0_f64;
    let mut c22 = 0.0_f64;
    let mut c23 = 0.0_f64;
    let mut c33 = 0.0_f64;

    let (e0_cut, plane_normal, k_fast, cand_cuts_fast) = if num_random_cuts <= 7 {
        if scratch.plane_cand_u16.len() < n {
            scratch.plane_cand_u16.resize(n, 0);
        }
        {
            let rand_normals = scratch.rand_normals.as_slice();
            let packed = &mut scratch.plane_cand_u16[..n];
            for (w, word_slot) in bits.iter_mut().take(num_words).enumerate() {
                let base = w << 6;
                let end = (base + 64).min(n);
                let mut e0_word = 0u64;
                for (offset, slot) in packed[base..end].iter_mut().enumerate() {
                    let v = vecs.get_f64(base + offset);
                    c00 += v[0] * v[0];
                    c01 += v[0] * v[1];
                    c02 += v[0] * v[2];
                    c03 += v[0] * v[3];
                    c11 += v[1] * v[1];
                    c12 += v[1] * v[2];
                    c13 += v[1] * v[3];
                    c22 += v[2] * v[2];
                    c23 += v[2] * v[3];
                    c33 += v[3] * v[3];

                    let b0 = u8::from(v[0] >= 0.0);
                    e0_word |= u64::from(b0) << offset;
                    let mut mask = b0;
                    for (k, nr) in rand_normals.iter().enumerate() {
                        let dot = v[0] * nr[0] + v[1] * nr[1] + v[2] * nr[2] + v[3] * nr[3];
                        if dot >= 0.0 {
                            mask |= 1u8 << (k + 1);
                        }
                    }
                    *slot = u16::from(mask);
                }
                *word_slot = e0_word;
            }
        }
        if bits.len() > num_words {
            bits[num_words..].fill(0);
        }

        let cov = [
            [c00, c01, c02, c03],
            [c01, c11, c12, c13],
            [c02, c12, c22, c23],
            [c03, c13, c23, c33],
        ];
        let (_evals, evecs) = jacobi_eigen_4x4(cov);
        let v1 = evecs[0];
        let v2 = evecs[1];
        for (i, slot) in scratch.plane_cand_u16.iter_mut().take(n).enumerate() {
            let entry = encode_plane_entry(vecs.get_f64(i), v1, v2);
            *slot |= u16::from(entry) << 8;
        }

        let (cand_cuts, plane_normal) =
            eval_fused_edges_u16(graph, &scratch.plane_cand_u16[..n], v1, v2);
        (cand_cuts[0], plane_normal, num_random_cuts, cand_cuts)
    } else {
        let k_fast = num_random_cuts.min(63);
        if scratch.cand_u64.len() < n {
            scratch.cand_u64.resize(n, 0);
        }
        if scratch.k_flip.len() < n {
            scratch.k_flip.resize(n, 0);
        }
        {
            let rand_normals = &scratch.rand_normals[..k_fast];
            let cand_u64 = &mut scratch.cand_u64[..n];
            for (w, word_slot) in bits.iter_mut().take(num_words).enumerate() {
                let base = w << 6;
                let end = (base + 64).min(n);
                let mut e0_word = 0u64;
                for (offset, slot) in cand_u64[base..end].iter_mut().enumerate() {
                    let v = vecs.get_f64(base + offset);
                    c00 += v[0] * v[0];
                    c01 += v[0] * v[1];
                    c02 += v[0] * v[2];
                    c03 += v[0] * v[3];
                    c11 += v[1] * v[1];
                    c12 += v[1] * v[2];
                    c13 += v[1] * v[3];
                    c22 += v[2] * v[2];
                    c23 += v[2] * v[3];
                    c33 += v[3] * v[3];

                    let b0 = u64::from(v[0] >= 0.0);
                    e0_word |= b0 << offset;
                    let mut mask = b0;
                    for (k, nr) in rand_normals.iter().enumerate() {
                        let dot = v[0] * nr[0] + v[1] * nr[1] + v[2] * nr[2] + v[3] * nr[3];
                        if dot >= 0.0 {
                            mask |= 1u64 << (k + 1);
                        }
                    }
                    *slot = mask;
                }
                *word_slot = e0_word;
            }
        }
        if bits.len() > num_words {
            bits[num_words..].fill(0);
        }

        let cov = [
            [c00, c01, c02, c03],
            [c01, c11, c12, c13],
            [c02, c12, c22, c23],
            [c03, c13, c23, c33],
        ];
        let (_evals, evecs) = jacobi_eigen_4x4(cov);
        let v1 = evecs[0];
        let v2 = evecs[1];
        for (i, slot) in scratch.k_flip.iter_mut().take(n).enumerate() {
            *slot = encode_plane_entry(vecs.get_f64(i), v1, v2);
        }

        let (cand_cuts, plane_normal) =
            eval_fused_edges_u64(graph, &scratch.cand_u64[..n], &scratch.k_flip[..n], v1, v2);
        (cand_cuts[0], plane_normal, k_fast, cand_cuts)
    };

    let mut best_cut = e0_cut;
    let mut best_normal = [1.0_f64, 0.0, 0.0, 0.0];
    let mut need_householder = false;

    if let Some(eval_n) = normalize_plane_eval_normal(plane_normal) {
        if scratch.tmp_bits.len() < num_words {
            scratch.tmp_bits.resize(num_words, 0);
        }
        for (w, word_slot) in scratch.tmp_bits.iter_mut().take(num_words).enumerate() {
            let base = w << 6;
            let end = (base + 64).min(n);
            let mut word = 0u64;
            for i in base..end {
                let v = vecs.get_f64(i);
                let dot =
                    v[0] * eval_n[0] + v[1] * eval_n[1] + v[2] * eval_n[2] + v[3] * eval_n[3];
                if dot >= 0.0 {
                    word |= 1u64 << (i - base);
                }
            }
            *word_slot = word;
        }
        let exact_plane_cut = graph.calculate_cut_bits(&scratch.tmp_bits[..num_words]);
        if exact_plane_cut > best_cut {
            best_cut = exact_plane_cut;
            best_normal = eval_n;
            need_householder = true;
        }
    }

    for (k, &nr) in scratch.rand_normals[..k_fast].iter().enumerate() {
        let c = cand_cuts_fast[k + 1];
        if c > best_cut {
            best_cut = c;
            best_normal = nr;
            need_householder = true;
        }
    }

    if num_random_cuts > k_fast {
        let rand_normals = scratch.rand_normals.as_slice();
        let cand_u64 = &mut scratch.cand_u64[..n];
        for chunk in rand_normals[k_fast..].chunks(64) {
            for (i, slot) in cand_u64.iter_mut().enumerate() {
                let v = vecs.get_f64(i);
                let mut mask = 0u64;
                for (k, nr) in chunk.iter().enumerate() {
                    let dot = v[0] * nr[0] + v[1] * nr[1] + v[2] * nr[2] + v[3] * nr[3];
                    if dot >= 0.0 {
                        mask |= 1u64 << k;
                    }
                }
                *slot = mask;
            }
            let mut chunk_cuts = [0i64; 64];
            for &(u, v, w) in graph.edges() {
                let mut rem = cand_u64[u as usize] ^ cand_u64[v as usize];
                if rem == 0 {
                    continue;
                }
                let w64 = i64::from(w);
                while rem != 0 {
                    let tz = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    chunk_cuts[tz] += w64;
                }
            }
            for (k, &nr) in chunk.iter().enumerate() {
                let c = chunk_cuts[k];
                if c > best_cut {
                    best_cut = c;
                    best_normal = nr;
                    need_householder = true;
                }
            }
        }
    }

    S3AlignSelection {
        e0_cut,
        best_cut,
        best_normal,
        need_householder,
    }
}

pub fn align_and_binarize_s3_emergent_plane(
    graph: &Graph,
    rep: &mut RgcxReplica<S3ReplicaF64>,
    num_random_cuts: usize,
    rng: &mut ChaCha8Rng,
    scratch: &mut S3AlignScratch,
) {
    let (bits, cont) = rep.bits_and_state_mut();
    let sel = align_select_s3_emergent_plane(
        graph,
        cont.0.as_slice(),
        bits,
        num_random_cuts,
        rng,
        scratch,
    );
    let new_cut = if sel.need_householder {
        let n = graph.num_nodes();
        let num_words = graph.num_words();
        match prepare_householder_op(sel.best_normal) {
            HouseholderOp::Identity => sel.e0_cut,
            HouseholderOp::Negate => {
                let vecs = &mut cont.0;
                for (w, word_slot) in bits.iter_mut().take(num_words).enumerate() {
                    let base = w << 6;
                    let end = (base + 64).min(n);
                    let mut word = 0u64;
                    for (offset, v) in vecs[base..end].iter_mut().enumerate() {
                        v[0] = -v[0];
                        v[1] = -v[1];
                        v[2] = -v[2];
                        v[3] = -v[3];
                        if v[0] >= 0.0 {
                            word |= 1u64 << offset;
                        }
                    }
                    *word_slot = word;
                }
                graph.calculate_cut_bits(bits)
            }
            HouseholderOp::Reflect { w, inv_half_w2 } => {
                let vecs = &mut cont.0;
                for (word_idx, word_slot) in bits.iter_mut().take(num_words).enumerate() {
                    let base = word_idx << 6;
                    let end = (base + 64).min(n);
                    let mut word = 0u64;
                    for (offset, v) in vecs[base..end].iter_mut().enumerate() {
                        let dot = w[0] * v[0] + w[1] * v[1] + w[2] * v[2] + w[3] * v[3];
                        let scale = dot * inv_half_w2;
                        v[0] -= scale * w[0];
                        v[1] -= scale * w[1];
                        v[2] -= scale * w[2];
                        v[3] -= scale * w[3];
                        if v[0] >= 0.0 {
                            word |= 1u64 << offset;
                        }
                    }
                    *word_slot = word;
                }
                graph.calculate_cut_bits(bits)
            }
        }
    } else {
        sel.best_cut
    };
    *rep.bits_cut_mut().1 = new_cut;
    rep.clear_lazy_flip();
}

pub fn align_and_binarize_s3_emergent_plane_f32(
    graph: &Graph,
    rep: &mut RgcxReplica<S3ReplicaF32>,
    num_random_cuts: usize,
    rng: &mut ChaCha8Rng,
    scratch: &mut S3AlignScratch,
) {
    let (bits, cont) = rep.bits_and_state_mut();
    let sel = align_select_s3_emergent_plane(
        graph,
        cont.0.as_slice(),
        bits,
        num_random_cuts,
        rng,
        scratch,
    );
    let new_cut = if sel.need_householder {
        let n = graph.num_nodes();
        let num_words = graph.num_words();
        match prepare_householder_op(sel.best_normal) {
            HouseholderOp::Identity => sel.e0_cut,
            HouseholderOp::Negate => {
                let vecs = &mut cont.0;
                for (w, word_slot) in bits.iter_mut().take(num_words).enumerate() {
                    let base = w << 6;
                    let end = (base + 64).min(n);
                    let mut word = 0u64;
                    for (offset, v) in vecs[base..end].iter_mut().enumerate() {
                        v[0] = -v[0];
                        v[1] = -v[1];
                        v[2] = -v[2];
                        v[3] = -v[3];
                        if v[0] >= 0.0_f32 {
                            word |= 1u64 << offset;
                        }
                    }
                    *word_slot = word;
                }
                graph.calculate_cut_bits(bits)
            }
            HouseholderOp::Reflect { w, inv_half_w2 } => {
                let vecs = &mut cont.0;
                for (word_idx, word_slot) in bits.iter_mut().take(num_words).enumerate() {
                    let base = word_idx << 6;
                    let end = (base + 64).min(n);
                    let mut word = 0u64;
                    for (offset, v) in vecs[base..end].iter_mut().enumerate() {
                        let v0 = f64::from(v[0]);
                        let v1 = f64::from(v[1]);
                        let v2 = f64::from(v[2]);
                        let v3 = f64::from(v[3]);
                        let dot = w[0] * v0 + w[1] * v1 + w[2] * v2 + w[3] * v3;
                        let scale = dot * inv_half_w2;
                        let r0 = (v0 - scale * w[0]) as f32;
                        v[0] = r0;
                        v[1] = (v1 - scale * w[1]) as f32;
                        v[2] = (v2 - scale * w[2]) as f32;
                        v[3] = (v3 - scale * w[3]) as f32;
                        if r0 >= 0.0_f32 {
                            word |= 1u64 << offset;
                        }
                    }
                    *word_slot = word;
                }
                graph.calculate_cut_bits(bits)
            }
        }
    } else {
        sel.best_cut
    };
    *rep.bits_cut_mut().1 = new_cut;
    rep.clear_lazy_flip();
}

use super::{Adjacency, Graph, INDEX_MASK_U32};
#[cfg(feature = "torus-cert")]
use super::SIGN_BIT_U32;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

pub fn load_gset_file(path: &Path) -> Result<Graph, String> {
    let file = File::open(path)
        .map_err(|e| format!("failed to open GSET file '{}': {}", path.display(), e))?;
    let max_initial_edges = file.metadata().ok().and_then(|meta| {
        if meta.is_file() {
            Some(usize::try_from(meta.len() / 6).unwrap_or(usize::MAX))
        } else {
            None
        }
    });
    let reader = BufReader::with_capacity(64 * 1024, file);
    load_gset_reader_with_cap(reader, &path.display().to_string(), max_initial_edges)
}

pub fn load_gset_reader<R: BufRead>(reader: R, label: &str) -> Result<Graph, String> {
    load_gset_reader_with_cap(reader, label, None)
}

pub(super) fn load_gset_reader_with_cap<R: BufRead>(
    mut reader: R,
    label: &str,
    max_initial_edges: Option<usize>,
) -> Result<Graph, String> {
    let mut line = String::with_capacity(128);
    let mut line_no = 0usize;
    let mut header: Option<(usize, usize)> = None;

    loop {
        line.clear();
        let n_read = reader
            .read_line(&mut line)
            .map_err(|e| format!("I/O error reading '{}': {}", label, e))?;
        if n_read == 0 {
            break;
        }
        line_no += 1;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let n_tok = parts
            .next()
            .ok_or_else(|| format!("missing N in header of '{}' line {}", label, line_no))?;
        let m_tok = parts
            .next()
            .ok_or_else(|| format!("missing M in header of '{}' line {}", label, line_no))?;
        if parts.next().is_some() {
            return Err(format!(
                "extra tokens in header of '{}' line {}",
                label, line_no
            ));
        }
        let n_i64: i64 = n_tok.parse().map_err(|e| {
            format!(
                "invalid node count '{}' in '{}' line {}: {}",
                n_tok, label, line_no, e
            )
        })?;
        let m_i64: i64 = m_tok.parse().map_err(|e| {
            format!(
                "invalid edge count '{}' in '{}' line {}: {}",
                m_tok, label, line_no, e
            )
        })?;
        if n_i64 < 0 || m_i64 < 0 {
            return Err(format!(
                "negative header (N={}, M={}) in '{}' line {}",
                n_i64, m_i64, label, line_no
            ));
        }
        header = Some((n_i64 as usize, m_i64 as usize));
        break;
    }

    let (num_nodes, declared_edges) =
        header.ok_or_else(|| format!("empty GSET input '{}'", label))?;
    if num_nodes > INDEX_MASK_U32 as usize {
        return Err(format!(
            "node count {} exceeds 31-bit index limit in '{}'",
            num_nodes, label
        ));
    }

    let n_u64 = num_nodes as u64;
    let max_valid_edges = (n_u64.saturating_mul(n_u64.saturating_sub(1)) / 2)
        .min(u64::from(u32::MAX / 2))
        .min(((isize::MAX as usize) / std::mem::size_of::<(u32, u32, i32)>()) as u64)
        as usize;
    let stream_cap = max_initial_edges.unwrap_or(1 << 24);
    let initial_cap = declared_edges.min(stream_cap).min(max_valid_edges);
    let mut edges: Vec<(u32, u32, i32)> = Vec::new();
    edges.try_reserve_exact(initial_cap).map_err(|e| {
        format!(
            "failed to allocate edge buffer ({} entries) for '{}': {}",
            initial_cap, label, e
        )
    })?;
    let mut fields: Vec<i32> = Vec::new();
    let mut field_entries = 0usize;
    loop {
        line.clear();
        let n_read = reader
            .read_line(&mut line)
            .map_err(|e| format!("I/O error reading '{}' line {}: {}", label, line_no + 1, e))?;
        if n_read == 0 {
            break;
        }
        line_no += 1;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let u_tok = parts
            .next()
            .ok_or_else(|| format!("missing u in '{}' line {}", label, line_no))?;
        let v_tok = parts
            .next()
            .ok_or_else(|| format!("missing v in '{}' line {}", label, line_no))?;
        let w_tok = parts
            .next()
            .ok_or_else(|| format!("missing w in '{}' line {}", label, line_no))?;
        if parts.next().is_some() {
            return Err(format!(
                "extra tokens on edge line {} in '{}'",
                line_no, label
            ));
        }
        let u_raw: i64 = u_tok.parse().map_err(|e| {
            format!(
                "invalid u '{}' in '{}' line {}: {}",
                u_tok, label, line_no, e
            )
        })?;
        let v_raw: i64 = v_tok.parse().map_err(|e| {
            format!(
                "invalid v '{}' in '{}' line {}: {}",
                v_tok, label, line_no, e
            )
        })?;
        let w_raw: i32 = w_tok.parse().map_err(|e| {
            format!(
                "invalid weight '{}' in '{}' line {}: {}",
                w_tok, label, line_no, e
            )
        })?;
        if u_raw < 1 || u_raw > num_nodes as i64 || v_raw < 1 || v_raw > num_nodes as i64 {
            return Err(format!(
                "vertex out of range 1..={} on line {} of '{}': ({}, {})",
                num_nodes, line_no, label, u_raw, v_raw
            ));
        }
        let u = (u_raw - 1) as u32;
        let v = (v_raw - 1) as u32;
        if u == v {
            if fields.is_empty() {
                fields.resize(num_nodes, 0);
            }
            let ui = u as usize;
            fields[ui] = fields[ui].checked_add(w_raw).ok_or_else(|| {
                format!(
                    "linear field overflow on vertex {} line {} of '{}'",
                    u_raw, line_no, label
                )
            })?;
            field_entries += 1;
        } else if u < v {
            edges.push((u, v, w_raw));
        } else {
            edges.push((v, u, w_raw));
        }
    }

    let total_entries = edges.len() + field_entries;
    if total_entries != declared_edges {
        return Err(format!(
            "entry count mismatch in '{}': header declared {}, parsed {} ({} edges + {} fields)",
            label,
            declared_edges,
            total_entries,
            edges.len(),
            field_entries
        ));
    }

    if edges.capacity() > edges.len()
        && (edges.len() <= (1 << 24) || edges.capacity() - edges.len() >= edges.len() / 2)
    {
        edges.shrink_to_fit();
    }

    Graph::from_edges_and_fields(num_nodes, edges, fields)
}


#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TorusDim {
    D2,
    D3,
}

pub type EdgeList = Vec<(u32, u32, i32)>;

fn torus_dimensions(dim: TorusDim, length: usize) -> Result<(usize, usize), String> {
    if length < 3 {
        return Err(format!("torus side length must be >= 3, got {}", length));
    }
    match dim {
        TorusDim::D2 => {
            let n = length
                .checked_mul(length)
                .ok_or_else(|| "2D torus node count overflow".to_string())?;
            let m = n
                .checked_mul(2)
                .ok_or_else(|| "2D torus edge count overflow".to_string())?;
            if n > INDEX_MASK_U32 as usize {
                return Err(format!("2D torus node count {} exceeds index limit", n));
            }
            Ok((n, m))
        }
        TorusDim::D3 => {
            let l2 = length
                .checked_mul(length)
                .ok_or_else(|| "3D torus slice overflow".to_string())?;
            let n = l2
                .checked_mul(length)
                .ok_or_else(|| "3D torus node count overflow".to_string())?;
            let m = n
                .checked_mul(3)
                .ok_or_else(|| "3D torus edge count overflow".to_string())?;
            if n > INDEX_MASK_U32 as usize {
                return Err(format!("3D torus node count {} exceeds index limit", n));
            }
            Ok((n, m))
        }
    }
}

fn for_each_torus_edge<E, F>(
    dim: TorusDim,
    length: usize,
    seed: u64,
    mut emit: F,
) -> Result<(), E>
where
    F: FnMut(u32, u32, i32) -> Result<(), E>,
{
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    match dim {
        TorusDim::D2 => {
            for y in 0..length {
                let ny = (y + 1) % length;
                for x in 0..length {
                    let nx = (x + 1) % length;
                    let u = (y * length + x) as u32;
                    let vx = (y * length + nx) as u32;
                    let vy = (ny * length + x) as u32;
                    let wx = if rng.random::<bool>() { 1i32 } else { -1i32 };
                    let wy = if rng.random::<bool>() { 1i32 } else { -1i32 };
                    if u < vx {
                        emit(u, vx, wx)?;
                    } else {
                        emit(vx, u, wx)?;
                    }
                    if u < vy {
                        emit(u, vy, wy)?;
                    } else {
                        emit(vy, u, wy)?;
                    }
                }
            }
        }
        TorusDim::D3 => {
            let l2 = length * length;
            for z in 0..length {
                let nz = (z + 1) % length;
                for y in 0..length {
                    let ny = (y + 1) % length;
                    for x in 0..length {
                        let nx = (x + 1) % length;
                        let u = (z * l2 + y * length + x) as u32;
                        let vx = (z * l2 + y * length + nx) as u32;
                        let vy = (z * l2 + ny * length + x) as u32;
                        let vz = (nz * l2 + y * length + x) as u32;
                        for v in [vx, vy, vz] {
                            let w = if rng.random::<bool>() { 1i32 } else { -1i32 };
                            if u < v {
                                emit(u, v, w)?;
                            } else {
                                emit(v, u, w)?;
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

pub fn generate_torus_edges(
    dim: TorusDim,
    length: usize,
    seed: u64,
) -> Result<(usize, EdgeList), String> {
    let (n, m) = torus_dimensions(dim, length)?;
    let mut edges = Vec::with_capacity(m);
    let _ = for_each_torus_edge(dim, length, seed, |u, v, w| {
        edges.push((u, v, w));
        Ok::<(), ()>(())
    });
    Ok((n, edges))
}

pub fn write_torus_gset(
    path: &Path,
    dim: TorusDim,
    length: usize,
    seed: u64,
) -> Result<(usize, usize), String> {
    let (n, m) = torus_dimensions(dim, length)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "failed to create parent directory '{}': {}",
                    parent.display(),
                    e
                )
            })?;
        }
    }
    let file = File::create(path)
        .map_err(|e| format!("failed to create '{}': {}", path.display(), e))?;
    let mut writer = BufWriter::with_capacity(64 * 1024, file);
    writeln!(writer, "{} {}", n, m)
        .map_err(|e| format!("failed writing header to '{}': {}", path.display(), e))?;
    for_each_torus_edge(dim, length, seed, |u, v, w| {
        writeln!(writer, "{} {} {}", u + 1, v + 1, w)
            .map_err(|e| format!("failed writing edge to '{}': {}", path.display(), e))
    })?;
    writer
        .flush()
        .map_err(|e| format!("failed flushing '{}': {}", path.display(), e))?;
    Ok((n, m))
}

pub(super) fn validate_weight_bounds(
    sum_abs_w: i128,
    sum_abs_h: i128,
    total_edge_weight: i128,
) -> Result<(), String> {
    if sum_abs_w < 0 || sum_abs_h < 0 {
        return Err("weight/field magnitude sums must be non-negative".to_string());
    }
    let max_abs_obj = sum_abs_w
        .checked_mul(2)
        .and_then(|v| v.checked_add(sum_abs_h))
        .ok_or_else(|| "objective weight bound overflow".to_string())?;
    if max_abs_obj > i128::from(i64::MAX) {
        return Err(format!(
            "weight/field magnitude bound {} exceeds i64::MAX",
            max_abs_obj
        ));
    }
    let max_abs_delta = sum_abs_w
        .checked_add(sum_abs_h)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| "objective delta bound overflow".to_string())?;
    if max_abs_delta > i128::from(i64::MAX) {
        return Err(format!(
            "objective delta magnitude bound {} exceeds i64::MAX",
            max_abs_delta
        ));
    }
    let min_e = total_edge_weight.checked_sub(max_abs_obj);
    let max_e = total_edge_weight.checked_add(max_abs_obj);
    match (min_e, max_e) {
        (Some(lo), Some(hi)) if lo >= i128::from(i64::MIN) && hi <= i128::from(i64::MAX) => Ok(()),
        _ => Err("ising energy range exceeds i64 bounds".to_string()),
    }
}


#[cfg(feature = "torus-cert")]
#[inline]
fn get_bit_local(words: &[u64], idx: usize) -> bool {
    ((words[idx >> 6] >> (idx & 63)) & 1) != 0
}

#[cfg(feature = "torus-cert")]
#[inline]
pub(crate) fn lookup_prefer_cut(row: &[u32; 4], target: usize) -> Option<bool> {
    let t = target as u32;
    for &entry in row {
        if (entry & INDEX_MASK_U32) == t {
            return Some((entry & SIGN_BIT_U32) == 0);
        }
    }
    None
}

#[inline]
pub(crate) fn validate_csr_deg4_buffers(offsets: &[u32], nbr_idx: &[u32], nbr_w: &[i32], n: usize) -> bool {
    let Some(half_edges) = n.checked_mul(2) else {
        return false;
    };
    let Some(expected_edges) = half_edges.checked_mul(2) else {
        return false;
    };
    offsets.len() == n + 1
        && nbr_idx.len() == expected_edges
        && nbr_w.len() == expected_edges
        && offsets[n] as usize == expected_edges
}

#[cfg(feature = "torus-cert")]
#[inline]
pub(crate) fn lookup_prefer_cut_csr(
    offsets: &[u32],
    nbr_idx: &[u32],
    nbr_w: &[i32],
    u: usize,
    target: usize,
) -> Option<bool> {
    let lo = offsets[u] as usize;
    let hi = offsets[u + 1] as usize;
    if hi - lo != 4 {
        return None;
    }
    let t = target as u32;
    for e in lo..hi {
        if nbr_idx[e] == t {
            return match nbr_w[e] {
                1 => Some(true),
                -1 => Some(false),
                _ => None,
            };
        }
    }
    None
}

#[cfg(feature = "torus-cert")]
#[inline]
pub(crate) fn verify_torus_bonds<F>(
    width: usize,
    height: usize,
    prefer_cut_h: &[u64],
    prefer_cut_v: &[u64],
    mut lookup: F,
) -> bool
where
    F: FnMut(usize, usize) -> Option<bool>,
{
    for y in 0..height {
        let row = y * width;
        let next_row = if y + 1 == height { 0 } else { row + width };
        for x in 0..width {
            let u = row + x;
            let right = row + if x + 1 == width { 0 } else { x + 1 };
            let down = next_row + x;
            if lookup(u, right) != Some(get_bit_local(prefer_cut_h, u))
                || lookup(u, down) != Some(get_bit_local(prefer_cut_v, u))
            {
                return false;
            }
        }
    }
    true
}

#[inline]
fn verify_torus_topology<F>(n: usize, mut candidates: [u32; 4], mut has_edge: F) -> Option<(usize, usize)>
where
    F: FnMut(usize, u32) -> bool,
{
    candidates.sort_unstable();
    for width_u32 in candidates {
        let width = width_u32 as usize;
        if width < 3 || n % width != 0 {
            continue;
        }
        let height = n / width;
        if height < 3 {
            continue;
        }
        let w_minus_1 = (width - 1) as u32;
        if !candidates.contains(&w_minus_1) {
            continue;
        }
        let mut matches = true;
        for y in 0..height {
            let row_base = y * width;
            let next_row = if y + 1 == height { 0 } else { row_base + width };
            for x in 0..width {
                let u = row_base + x;
                let right = (row_base + if x + 1 == width { 0 } else { x + 1 }) as u32;
                let down = (next_row + x) as u32;
                if !(has_edge(u, right) && has_edge(u, down)) {
                    matches = false;
                    break;
                }
            }
            if !matches {
                break;
            }
        }
        if matches {
            return Some((width, height));
        }
    }
    None
}

#[cfg(feature = "torus-cert")]
#[inline]
fn fill_prefer_cuts<F>(width: usize, height: usize, mut lookup: F) -> Option<(Vec<u64>, Vec<u64>, i64)>
where
    F: FnMut(usize, usize) -> Option<bool>,
{
    let n = width * height;
    let n_words = n.div_ceil(64);
    let mut prefer_cut_h = vec![0u64; n_words];
    let mut prefer_cut_v = vec![0u64; n_words];
    let mut positive = 0i64;
    for y in 0..height {
        let row = y * width;
        let next_row = if y + 1 == height { 0 } else { row + width };
        for x in 0..width {
            let u = row + x;
            let right = row + if x + 1 == width { 0 } else { x + 1 };
            let down = next_row + x;
            let h_pos = lookup(u, right)?;
            let v_pos = lookup(u, down)?;
            let word_idx = u >> 6;
            let shift = u & 63;
            prefer_cut_h[word_idx] |= u64::from(h_pos) << shift;
            prefer_cut_v[word_idx] |= u64::from(v_pos) << shift;
            positive += i64::from(h_pos) + i64::from(v_pos);
        }
    }
    Some((prefer_cut_h, prefer_cut_v, positive))
}

pub fn detect_signed_torus_dimensions(graph: &Graph) -> Option<(usize, usize)> {
    let n = graph.num_nodes();
    if n < 9 || n > u32::MAX as usize || !graph.is_unit_weight_4_regular() {
        return None;
    }
    if n.checked_mul(2) != Some(graph.num_edges()) {
        return None;
    }
    match graph.adj() {
        Adjacency::UnitDeg4(adj4) => {
            if adj4.len() != n {
                return None;
            }
            let mut candidates = [0u32; 4];
            for (dst, &src) in candidates.iter_mut().zip(adj4[0].iter()) {
                *dst = src & INDEX_MASK_U32;
            }
            verify_torus_topology(n, candidates, |u, target| {
                adj4[u].iter().any(|&e| (e & INDEX_MASK_U32) == target)
            })
        }
        Adjacency::Csr {
            offsets,
            nbr_idx,
            nbr_w,
        } => {
            if !validate_csr_deg4_buffers(offsets, nbr_idx, nbr_w, n) {
                return None;
            }
            let lo0 = offsets[0] as usize;
            let hi0 = offsets[1] as usize;
            if hi0 - lo0 != 4 {
                return None;
            }
            let mut candidates = [0u32; 4];
            candidates.copy_from_slice(&nbr_idx[lo0..hi0]);
            verify_torus_topology(n, candidates, |u, target| {
                let lo = offsets[u] as usize;
                let hi = offsets[u + 1] as usize;
                hi - lo == 4 && nbr_idx[lo..hi].contains(&target)
            })
        }
    }
}

#[cfg(feature = "torus-cert")]
pub(crate) fn extract_torus_prefer_cuts(
    graph: &Graph,
    width: usize,
    height: usize,
) -> Option<(Vec<u64>, Vec<u64>, i64)> {
    let n = width.checked_mul(height)?;
    if n != graph.num_nodes() {
        return None;
    }
    match graph.adj() {
        Adjacency::UnitDeg4(adj4) => {
            if adj4.len() != n {
                return None;
            }
            fill_prefer_cuts(width, height, |u, target| {
                lookup_prefer_cut(&adj4[u], target)
            })
        }
        Adjacency::Csr {
            offsets,
            nbr_idx,
            nbr_w,
        } => {
            if !validate_csr_deg4_buffers(offsets, nbr_idx, nbr_w, n) {
                return None;
            }
            fill_prefer_cuts(width, height, |u, target| {
                lookup_prefer_cut_csr(offsets, nbr_idx, nbr_w, u, target)
            })
        }
    }
}


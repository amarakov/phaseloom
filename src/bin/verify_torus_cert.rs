use rand_chacha::rand_core::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::env;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

const DUAL_CERT_MAGIC: &[u8; 8] = b"PLDC0001";
const EXPECTED_SCHEMA: &str = "phaseloom-torus-cert-v1";
const EXPECTED_GENERATOR: &str = "chacha8_u64_words_jh_then_jv";
const NONE_U32: u32 = u32::MAX;

#[derive(Deserialize)]
struct ManifestSha256 {
    bonds_jh_jv: String,
    spins_bin: String,
    dual_cert_bin: String,
}

#[derive(Deserialize)]
struct Manifest {
    schema: String,
    width: u32,
    height: u32,
    generator: String,
    seed: u64,
    positive_edges_p: i64,
    odd_faces: usize,
    matching_cost: u64,
    upper_bound_u: i64,
    witness_cut: i64,
    certified_optimal: bool,
    sha256: ManifestSha256,
}

struct ParsedBlossom {
    parent: u32,
    z_2x: u32,
    members: Vec<u32>,
}

struct ParsedDualCert {
    width: u32,
    height: u32,
    num_defects: u32,
    dual_objective_2x: u64,
    y_2x: Vec<u32>,
    blossoms: Vec<ParsedBlossom>,
}

#[inline]
fn last_word_mask(n: usize) -> u64 {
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
fn get_word_bit(words: &[u64], idx: usize) -> bool {
    ((words[idx >> 6] >> (idx & 63)) & 1) != 0
}

#[inline]
fn get_byte_bit(bytes: &[u8], idx: usize) -> bool {
    ((bytes[idx >> 3] >> (idx & 7)) & 1) != 0
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

fn read_u32_le(data: &[u8], pos: &mut usize) -> Result<u32, String> {
    if *pos + 4 > data.len() {
        return Err("unexpected EOF reading u32 in dual_cert.bin".to_string());
    }
    let arr: [u8; 4] = data[*pos..*pos + 4]
        .try_into()
        .map_err(|_| "failed slice conversion for u32".to_string())?;
    *pos += 4;
    Ok(u32::from_le_bytes(arr))
}

fn read_u64_le(data: &[u8], pos: &mut usize) -> Result<u64, String> {
    if *pos + 8 > data.len() {
        return Err("unexpected EOF reading u64 in dual_cert.bin".to_string());
    }
    let arr: [u8; 8] = data[*pos..*pos + 8]
        .try_into()
        .map_err(|_| "failed slice conversion for u64".to_string())?;
    *pos += 8;
    Ok(u64::from_le_bytes(arr))
}

fn read_varint_u32(data: &[u8], pos: &mut usize) -> Result<u32, String> {
    let mut val = 0u32;
    let mut shift = 0u32;
    for _ in 0..5 {
        if *pos >= data.len() {
            return Err("unexpected EOF reading varint in dual_cert.bin".to_string());
        }
        let b = data[*pos];
        *pos += 1;
        let low = u32::from(b & 0x7F);
        if shift == 28 && low > 0x0F {
            return Err("varint u32 overflow in dual_cert.bin".to_string());
        }
        val |= low << shift;
        if (b & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
    }
    Err("overlong varint in dual_cert.bin".to_string())
}

fn parse_dual_cert(data: &[u8]) -> Result<ParsedDualCert, String> {
    if data.len() < 28 {
        return Err("dual_cert.bin shorter than 28-byte header".to_string());
    }
    if &data[0..8] != DUAL_CERT_MAGIC {
        return Err("dual_cert.bin magic mismatch".to_string());
    }
    let mut pos = 8usize;
    let width = read_u32_le(data, &mut pos)?;
    let height = read_u32_le(data, &mut pos)?;
    let num_defects = read_u32_le(data, &mut pos)?;
    let dual_objective_2x = read_u64_le(data, &mut pos)?;

    let n_u64 = u64::from(width) * u64::from(height);
    if width < 3 || height < 3 || n_u64 > (u32::MAX as u64) / 4 {
        return Err("invalid dimensions in dual_cert.bin".to_string());
    }
    let n = n_u64 as usize;
    let rem_for_y = data.len() - pos;
    if n.saturating_add(4) > rem_for_y {
        return Err(format!(
            "dual_cert.bin too short for {} node duals ({} bytes remaining)",
            n, rem_for_y
        ));
    }

    let mut y_2x = Vec::with_capacity(n);
    for _ in 0..n {
        let y = read_varint_u32(data, &mut pos)?;
        if y > i32::MAX as u32 {
            return Err("node dual exceeds i32::MAX".to_string());
        }
        y_2x.push(y);
    }

    let num_blossoms = read_u32_le(data, &mut pos)? as usize;
    let rem_blossom_bytes = data.len() - pos;
    if num_blossoms > rem_blossom_bytes / 24 {
        return Err(format!(
            "blossom count {} exceeds remaining byte capacity ({} bytes)",
            num_blossoms, rem_blossom_bytes
        ));
    }
    let mut blossoms = Vec::with_capacity(num_blossoms);
    for _ in 0..num_blossoms {
        let parent = read_u32_le(data, &mut pos)?;
        let z_2x = read_u32_le(data, &mut pos)?;
        let member_count = read_u32_le(data, &mut pos)? as usize;
        if z_2x == 0 || z_2x > i32::MAX as u32 {
            return Err("blossom z_2x out of valid positive range".to_string());
        }
        if member_count < 3 || (member_count & 1) == 0 {
            return Err(format!(
                "blossom has invalid member count {} (must be odd >= 3)",
                member_count
            ));
        }
        let rem_member_bytes = data.len() - pos;
        if member_count > rem_member_bytes / 4 {
            return Err(format!(
                "blossom member count {} exceeds remaining byte capacity ({} bytes)",
                member_count, rem_member_bytes
            ));
        }
        let mut members = Vec::with_capacity(member_count);
        for _ in 0..member_count {
            members.push(read_u32_le(data, &mut pos)?);
        }
        blossoms.push(ParsedBlossom {
            parent,
            z_2x,
            members,
        });
    }

    if pos != data.len() {
        return Err(format!(
            "trailing bytes in dual_cert.bin: parsed {} of {}",
            pos,
            data.len()
        ));
    }

    Ok(ParsedDualCert {
        width,
        height,
        num_defects,
        dual_objective_2x,
        y_2x,
        blossoms,
    })
}

#[inline]
fn torus_neighbors_4(width: u32, height: u32, u: u32) -> [u32; 4] {
    let x = u % width;
    let y = u / width;
    let lx = if x == 0 { width - 1 } else { x - 1 };
    let rx = if x + 1 == width { 0 } else { x + 1 };
    let uy = if y == 0 { height - 1 } else { y - 1 };
    let dy = if y + 1 == height { 0 } else { y + 1 };
    [y * width + lx, y * width + rx, uy * width + x, dy * width + x]
}

#[allow(clippy::too_many_arguments)]
fn propagate_region(
    width: u32,
    height: u32,
    r: u32,
    seeds: &[(u32, i32)],
    reg_owner: &mut [u32],
    reg_excess: &mut [i32],
    reg_head: &mut [u32],
    vert_next: &mut [u32],
    bfs_buckets: &mut Vec<Vec<u32>>,
) -> Result<(), String> {
    if seeds.is_empty() {
        return Ok(());
    }
    let max_allowed_ex = (i64::from(width) + i64::from(height)) * 2;
    let mut max_ex = 0i32;
    for &(_, ex) in seeds {
        if ex < 0 {
            return Err(format!("negative moat excess {} in region {}", ex, r));
        }
        if i64::from(ex) > max_allowed_ex {
            return Err(format!(
                "moat excess {} exceeds upper bound {} in region {}",
                ex, max_allowed_ex, r
            ));
        }
        if ex > max_ex {
            max_ex = ex;
        }
    }
    let needed = (max_ex as usize) + 1;
    if bfs_buckets.len() < needed {
        bfs_buckets.resize_with(needed, Vec::new);
    }
    let mut queued = 0usize;
    for &(v, ex) in seeds {
        bfs_buckets[ex as usize].push(v);
        queued += 1;
    }

    let mut cur_ex = max_ex;
    while cur_ex >= 0 && queued > 0 {
        while let Some(u) = bfs_buckets[cur_ex as usize].pop() {
            queued -= 1;
            let ui = u as usize;
            if reg_owner[ui] != r || reg_excess[ui] != cur_ex {
                continue;
            }
            for v in torus_neighbors_4(width, height, u) {
                let vi = v as usize;
                let ov = reg_owner[vi];
                if ov == r {
                    let cand = cur_ex - 2;
                    if cand > reg_excess[vi] {
                        reg_excess[vi] = cand;
                        bfs_buckets[cand as usize].push(v);
                        queued += 1;
                    }
                } else if ov != NONE_U32 {
                    if i64::from(cur_ex) + i64::from(reg_excess[vi]) > 2 {
                        return Err(format!(
                            "dual moat overlap between regions {} and {} on edge ({}, {})",
                            r, ov, u, v
                        ));
                    }
                } else if cur_ex >= 2 {
                    let cand = cur_ex - 2;
                    reg_owner[vi] = r;
                    reg_excess[vi] = cand;
                    vert_next[vi] = reg_head[r as usize];
                    reg_head[r as usize] = v;
                    if cand > 0 {
                        bfs_buckets[cand as usize].push(v);
                        queued += 1;
                    }
                }
            }
        }
        cur_ex -= 1;
    }
    Ok(())
}

fn verify_edmonds_dual(
    width: u32,
    height: u32,
    defects: &[u32],
    defect_idx: &[u32],
    cert: &ParsedDualCert,
) -> Result<u64, String> {
    let n = (width as usize) * (height as usize);
    let n_def = defects.len();
    let n_blossoms = cert.blossoms.len();
    if n_def.saturating_add(n_blossoms) >= NONE_U32 as usize {
        return Err(format!(
            "total dual regions ({} + {}) exceeds u32 region index limit",
            n_def, n_blossoms
        ));
    }

    for (v, &d_idx) in defect_idx.iter().enumerate() {
        if d_idx == NONE_U32 && cert.y_2x[v] != 0 {
            return Err(format!(
                "non-defect dual face {} has nonzero y_2x = {}",
                v, cert.y_2x[v]
            ));
        }
    }

    let mut b_parent = vec![NONE_U32; n_blossoms];
    for (bi, b) in cert.blossoms.iter().enumerate() {
        if b.parent != NONE_U32 {
            let pidx = b.parent as usize;
            if pidx >= n_blossoms || pidx == bi {
                return Err(format!("invalid parent {} for blossom {}", b.parent, bi));
            }
            b_parent[bi] = b.parent;
        }
    }

    let mut b_depth = vec![0u32; n_blossoms];
    for i in 0..n_blossoms {
        let mut cur = i;
        let mut steps = 0usize;
        while b_depth[cur] == 0 {
            steps += 1;
            if steps > n_blossoms {
                return Err("cycle detected in blossom parent hierarchy".to_string());
            }
            let p = b_parent[cur];
            if p == NONE_U32 {
                b_depth[cur] = 1;
                break;
            }
            cur = p as usize;
        }
        let mut chain = Vec::new();
        let mut walk = i;
        while b_depth[walk] == 0 {
            chain.push(walk);
            walk = b_parent[walk] as usize;
        }
        let mut d = b_depth[walk];
        while let Some(node) = chain.pop() {
            d += 1;
            b_depth[node] = d;
        }
    }

    let mut deepest_blossom = vec![NONE_U32; n_def];
    let mut membership_count = vec![0u32; n_def];
    let mut seen_epoch = vec![0u32; n_def];

    for (bi, b) in cert.blossoms.iter().enumerate() {
        let epoch = (bi + 1) as u32;
        let bd = b_depth[bi];
        for &node in &b.members {
            let ni = node as usize;
            if ni >= n || defect_idx[ni] == NONE_U32 {
                return Err(format!(
                    "blossom {} contains non-defect or out-of-range face {}",
                    bi, node
                ));
            }
            let di = defect_idx[ni] as usize;
            if seen_epoch[di] == epoch {
                return Err(format!(
                    "blossom {} contains duplicate defect face {}",
                    bi, node
                ));
            }
            seen_epoch[di] = epoch;
            membership_count[di] += 1;
            let cur_deep = deepest_blossom[di];
            if cur_deep == NONE_U32 || bd > b_depth[cur_deep as usize] {
                deepest_blossom[di] = bi as u32;
            }
        }
    }

    for di in 0..n_def {
        let deep = deepest_blossom[di];
        let expected_cnt = if deep == NONE_U32 {
            0
        } else {
            b_depth[deep as usize]
        };
        if membership_count[di] != expected_cnt {
            return Err(format!(
                "non-laminar blossom membership for defect index {}",
                di
            ));
        }
    }

    let mut b_children: Vec<Vec<usize>> = vec![Vec::new(); n_blossoms];
    let mut b_roots: Vec<usize> = Vec::new();
    for (i, &p) in b_parent.iter().enumerate() {
        if p == NONE_U32 {
            b_roots.push(i);
        } else {
            b_children[p as usize].push(i);
        }
    }

    let mut tin = vec![0u32; n_blossoms];
    let mut tout = vec![0u32; n_blossoms];
    let mut timer = 0u32;
    let mut euler_stack: Vec<(usize, bool)> = Vec::with_capacity(n_blossoms * 2);
    for &root in &b_roots {
        euler_stack.push((root, false));
        while let Some((node, exiting)) = euler_stack.pop() {
            if exiting {
                tout[node] = timer;
            } else {
                timer += 1;
                tin[node] = timer;
                euler_stack.push((node, true));
                for &child in &b_children[node] {
                    euler_stack.push((child, false));
                }
            }
        }
    }

    for (bi, b) in cert.blossoms.iter().enumerate() {
        let bi_in = tin[bi];
        let bi_out = tout[bi];
        for &node in &b.members {
            let di = defect_idx[node as usize] as usize;
            let deep = deepest_blossom[di];
            if deep == NONE_U32 {
                return Err("missing deepest blossom for member defect".to_string());
            }
            let d_in = tin[deep as usize];
            let d_out = tout[deep as usize];
            if !(bi_in <= d_in && d_out <= bi_out) {
                return Err(format!(
                    "blossom {} violates strict laminarity for defect {}",
                    bi, node
                ));
            }
        }
    }

    let mut dual_sum_2x = 0u64;
    for &d in defects {
        dual_sum_2x = dual_sum_2x
            .checked_add(u64::from(cert.y_2x[d as usize]))
            .ok_or_else(|| "dual objective overflow".to_string())?;
    }
    for b in &cert.blossoms {
        dual_sum_2x = dual_sum_2x
            .checked_add(u64::from(b.z_2x))
            .ok_or_else(|| "dual objective overflow".to_string())?;
    }
    if dual_sum_2x != cert.dual_objective_2x {
        return Err(format!(
            "computed dual_sum_2x ({}) != header dual_objective_2x ({})",
            dual_sum_2x, cert.dual_objective_2x
        ));
    }
    if (dual_sum_2x & 1) != 0 {
        return Err(format!("dual_sum_2x ({}) is odd", dual_sum_2x));
    }

    let total_regions = n_def + n_blossoms;
    let mut reg_owner = vec![NONE_U32; n];
    let mut reg_excess = vec![0i32; n];
    let mut reg_head = vec![NONE_U32; total_regions];
    let mut vert_next = vec![NONE_U32; n];

    let mut children_of: Vec<Vec<u32>> = vec![Vec::new(); n_blossoms];
    for (di, &d) in defects.iter().enumerate() {
        let r = di as u32;
        let vi = d as usize;
        reg_owner[vi] = r;
        reg_excess[vi] = cert.y_2x[vi] as i32;
        reg_head[di] = d;
        let db = deepest_blossom[di];
        if db != NONE_U32 {
            children_of[db as usize].push(r);
        }
    }
    for (bi, &p) in b_parent.iter().enumerate() {
        if p != NONE_U32 {
            children_of[p as usize].push((n_def + bi) as u32);
        }
    }

    let mut bfs_buckets: Vec<Vec<u32>> = Vec::new();
    for (di, &d) in defects.iter().enumerate() {
        let r = di as u32;
        let ex = reg_excess[d as usize];
        propagate_region(
            width,
            height,
            r,
            &[(d, ex)],
            &mut reg_owner,
            &mut reg_excess,
            &mut reg_head,
            &mut vert_next,
            &mut bfs_buckets,
        )?;
    }

    let mut b_order: Vec<usize> = (0..n_blossoms).collect();
    b_order.sort_by(|&a, &b| b_depth[b].cmp(&b_depth[a]));

    let mut seeds: Vec<(u32, i32)> = Vec::new();
    for bi in b_order {
        let r = (n_def + bi) as u32;
        let z = cert.blossoms[bi].z_2x as i32;
        seeds.clear();
        for &child in &children_of[bi] {
            let mut v = reg_head[child as usize];
            while v != NONE_U32 {
                let vi = v as usize;
                let next = vert_next[vi];
                reg_owner[vi] = r;
                reg_excess[vi] = reg_excess[vi]
                    .checked_add(z)
                    .ok_or_else(|| "moat excess overflow".to_string())?;
                vert_next[vi] = reg_head[r as usize];
                reg_head[r as usize] = v;
                v = next;
            }
            reg_head[child as usize] = NONE_U32;
        }
        let mut v = reg_head[r as usize];
        while v != NONE_U32 {
            let vi = v as usize;
            let mut is_frontier = false;
            for nbr in torus_neighbors_4(width, height, v) {
                if reg_owner[nbr as usize] != r {
                    is_frontier = true;
                    break;
                }
            }
            if is_frontier {
                seeds.push((v, reg_excess[vi]));
            }
            v = vert_next[vi];
        }
        propagate_region(
            width,
            height,
            r,
            &seeds,
            &mut reg_owner,
            &mut reg_excess,
            &mut reg_head,
            &mut vert_next,
            &mut bfs_buckets,
        )?;
    }

    let w = width as usize;
    let h = height as usize;
    for y in 0..h {
        let row = y * w;
        let next_row = if y + 1 == h { 0 } else { row + w };
        for x in 0..w {
            let u = row + x;
            let ou = reg_owner[u];
            let ex_u = if ou == NONE_U32 { 0 } else { reg_excess[u] };

            let right = row + if x + 1 == w { 0 } else { x + 1 };
            let or = reg_owner[right];
            if ou != or {
                let ex_r = if or == NONE_U32 { 0 } else { reg_excess[right] };
                if i64::from(ex_u) + i64::from(ex_r) > 2 {
                    return Err(format!(
                        "dual edge feasibility violated on horizontal dual edge ({}, {})",
                        u, right
                    ));
                }
            }

            let down = next_row + x;
            let od = reg_owner[down];
            if ou != od {
                let ex_d = if od == NONE_U32 { 0 } else { reg_excess[down] };
                if i64::from(ex_u) + i64::from(ex_d) > 2 {
                    return Err(format!(
                        "dual edge feasibility violated on vertical dual edge ({}, {})",
                        u, down
                    ));
                }
            }
        }
    }

    Ok(dual_sum_2x / 2)
}

fn verify_bundle(bundle_dir: &Path) -> Result<i64, String> {
    let manifest_path = bundle_dir.join("manifest.json");
    let manifest_raw = fs::read_to_string(&manifest_path)
        .map_err(|e| format!("failed to read '{}': {}", manifest_path.display(), e))?;
    let manifest: Manifest = serde_json::from_str(&manifest_raw)
        .map_err(|e| format!("failed to parse '{}': {}", manifest_path.display(), e))?;

    if manifest.schema != EXPECTED_SCHEMA {
        return Err(format!(
            "unexpected manifest schema '{}', expected '{}'",
            manifest.schema, EXPECTED_SCHEMA
        ));
    }
    if manifest.generator != EXPECTED_GENERATOR {
        return Err(format!(
            "unexpected generator '{}', expected '{}'",
            manifest.generator, EXPECTED_GENERATOR
        ));
    }
    let w = manifest.width;
    let h = manifest.height;
    let n_u64 = u64::from(w) * u64::from(h);
    if w < 3 || h < 3 || n_u64 > (u32::MAX as u64) / 4 {
        return Err(format!("invalid torus dimensions {}x{}", w, h));
    }
    let n = n_u64 as usize;
    let n_words = n.div_ceil(64);
    let mask = last_word_mask(n);

    let mut rng = ChaCha8Rng::seed_from_u64(manifest.seed);
    let mut j_h = vec![0u64; n_words];
    let mut j_v = vec![0u64; n_words];
    for word in &mut j_h {
        *word = rng.next_u64();
    }
    if let Some(last) = j_h.last_mut() {
        *last &= mask;
    }
    for word in &mut j_v {
        *word = rng.next_u64();
    }
    if let Some(last) = j_v.last_mut() {
        *last &= mask;
    }

    let bonds_hash = {
        let mut hasher = Sha256::new();
        for &word in &j_h {
            hasher.update(word.to_le_bytes());
        }
        for &word in &j_v {
            hasher.update(word.to_le_bytes());
        }
        format!("{:x}", hasher.finalize())
    };
    if bonds_hash != manifest.sha256.bonds_jh_jv {
        return Err(format!(
            "bonds SHA-256 mismatch: computed {} != manifest {}",
            bonds_hash, manifest.sha256.bonds_jh_jv
        ));
    }

    let mut positive_p = 0i64;
    for &word in &j_h {
        positive_p += i64::from(word.count_ones());
    }
    for &word in &j_v {
        positive_p += i64::from(word.count_ones());
    }
    if positive_p != manifest.positive_edges_p {
        return Err(format!(
            "positive edge count P mismatch: computed {} != manifest {}",
            positive_p, manifest.positive_edges_p
        ));
    }

    let wu = w as usize;
    let hu = h as usize;
    let mut defects: Vec<u32> = Vec::with_capacity(n / 2 + 16);
    let mut defect_idx = vec![NONE_U32; n];
    for y in 0..hu {
        let row = y * wu;
        let next_row = if y + 1 == hu { 0 } else { row + wu };
        for x in 0..wu {
            let nx = if x + 1 == wu { 0 } else { x + 1 };
            let u = row + x;
            let parity = get_word_bit(&j_h, u)
                ^ get_word_bit(&j_h, next_row + x)
                ^ get_word_bit(&j_v, u)
                ^ get_word_bit(&j_v, row + nx);
            if parity {
                defect_idx[u] = defects.len() as u32;
                defects.push(u as u32);
            }
        }
    }
    if defects.len() != manifest.odd_faces || (defects.len() & 1) != 0 {
        return Err(format!(
            "odd dual face count mismatch: computed {} != manifest {}",
            defects.len(),
            manifest.odd_faces
        ));
    }

    let spins_path = bundle_dir.join("spins.bin");
    let spins_bytes = fs::read(&spins_path)
        .map_err(|e| format!("failed to read '{}': {}", spins_path.display(), e))?;
    let expected_spin_bytes = n.div_ceil(8);
    if spins_bytes.len() != expected_spin_bytes {
        return Err(format!(
            "spins.bin length {} != expected {}",
            spins_bytes.len(),
            expected_spin_bytes
        ));
    }
    let rem_bits = n & 7;
    if rem_bits != 0 {
        let high_mask = !((1u8 << rem_bits) - 1);
        if (spins_bytes[expected_spin_bytes - 1] & high_mask) != 0 {
            return Err("spins.bin has nonzero unused padding bits".to_string());
        }
    }
    let spins_hash = sha256_hex(&spins_bytes);
    if spins_hash != manifest.sha256.spins_bin {
        return Err(format!(
            "spins.bin SHA-256 mismatch: computed {} != manifest {}",
            spins_hash, manifest.sha256.spins_bin
        ));
    }

    let mut primal_cut = 0i64;
    for y in 0..hu {
        let row = y * wu;
        let next_row = if y + 1 == hu { 0 } else { row + wu };
        for x in 0..wu {
            let u = row + x;
            let right = row + if x + 1 == wu { 0 } else { x + 1 };
            let down = next_row + x;
            let su = get_byte_bit(&spins_bytes, u);
            if su != get_byte_bit(&spins_bytes, right) {
                primal_cut += if get_word_bit(&j_h, u) { 1 } else { -1 };
            }
            if su != get_byte_bit(&spins_bytes, down) {
                primal_cut += if get_word_bit(&j_v, u) { 1 } else { -1 };
            }
        }
    }
    drop(j_h);
    drop(j_v);
    drop(spins_bytes);

    if primal_cut != manifest.witness_cut {
        return Err(format!(
            "primal Cut(s) mismatch: computed {} != manifest {}",
            primal_cut, manifest.witness_cut
        ));
    }

    let dual_path = bundle_dir.join("dual_cert.bin");
    let dual_bytes = fs::read(&dual_path)
        .map_err(|e| format!("failed to read '{}': {}", dual_path.display(), e))?;
    let dual_hash = sha256_hex(&dual_bytes);
    if dual_hash != manifest.sha256.dual_cert_bin {
        return Err(format!(
            "dual_cert.bin SHA-256 mismatch: computed {} != manifest {}",
            dual_hash, manifest.sha256.dual_cert_bin
        ));
    }

    let cert = parse_dual_cert(&dual_bytes)?;
    drop(dual_bytes);

    if cert.width != w || cert.height != h {
        return Err(format!(
            "dual_cert.bin dimensions {}x{} != manifest {}x{}",
            cert.width, cert.height, w, h
        ));
    }
    if cert.num_defects as usize != defects.len() {
        return Err(format!(
            "dual_cert.bin num_defects {} != computed {}",
            cert.num_defects,
            defects.len()
        ));
    }

    let dual_lb = verify_edmonds_dual(w, h, &defects, &defect_idx, &cert)?;
    if dual_lb != manifest.matching_cost {
        return Err(format!(
            "verified dual lower bound {} != manifest matching_cost {}",
            dual_lb, manifest.matching_cost
        ));
    }

    let upper_bound_u = positive_p - (dual_lb as i64);
    if upper_bound_u != manifest.upper_bound_u {
        return Err(format!(
            "verified upper bound {} != manifest upper_bound_u {}",
            upper_bound_u, manifest.upper_bound_u
        ));
    }
    if primal_cut > upper_bound_u {
        return Err(format!(
            "impossible primal_cut {} > verified dual upper_bound {}",
            primal_cut, upper_bound_u
        ));
    }
    if primal_cut != upper_bound_u || !manifest.certified_optimal {
        return Err(format!(
            "not certified optimal: Cut(s) = {}, U = {} (gap = {})",
            primal_cut,
            upper_bound_u,
            upper_bound_u - primal_cut
        ));
    }

    Ok(upper_bound_u)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() != 2 {
        eprintln!("usage: verify_torus_cert <bundle_dir>");
        return ExitCode::FAILURE;
    }
    match verify_bundle(Path::new(&args[1])) {
        Ok(u) => {
            println!("VERIFIED OPTIMAL: Cut(s) == U == {} (gap = 0)", u);
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("VERIFICATION FAILED: {}", e);
            ExitCode::FAILURE
        }
    }
}

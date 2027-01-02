use rand_chacha::rand_core::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::env;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::process::ExitCode;

const DUAL_CERT_MAGIC: &[u8; 8] = b"PLDC0001";
const EXPECTED_SCHEMA: &str = "phaseloom-torus-cert-v1";
const EXPECTED_GENERATOR: &str = "chacha8_u64_words_jh_then_jv";
const NONE_U32: u32 = u32::MAX;
const STREAM_BUF_CAP: usize = 64 * 1024;
const MAX_MANIFEST_BYTES: u64 = 1024 * 1024;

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

struct ParsedDualCert {
    dual_objective_2x: u64,
    defect_y_2x: Vec<u32>,
    b_parent: Vec<u32>,
    b_z_2x: Vec<u32>,
    b_member_offsets: Vec<usize>,
    b_members: Vec<u32>,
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

struct HashingBufReader<R: Read> {
    inner: R,
    buf: Box<[u8; STREAM_BUF_CAP]>,
    pos: usize,
    filled: usize,
    hasher: Sha256,
    flushed_bytes: u64,
    file_len: u64,
}

impl<R: Read> HashingBufReader<R> {
    fn new(inner: R, file_len: u64) -> Self {
        let buf: Box<[u8; STREAM_BUF_CAP]> = vec![0u8; STREAM_BUF_CAP]
            .into_boxed_slice()
            .try_into()
            .expect("fixed stream buffer size");
        Self {
            inner,
            buf,
            pos: 0,
            filled: 0,
            hasher: Sha256::new(),
            flushed_bytes: 0,
            file_len,
        }
    }

    #[inline]
    fn bytes_consumed(&self) -> u64 {
        self.flushed_bytes + self.pos as u64
    }

    #[inline]
    fn remaining_bound(&self) -> u64 {
        self.file_len.saturating_sub(self.bytes_consumed())
    }

    fn refill(&mut self) -> Result<usize, String> {
        self.flushed_bytes += self.pos as u64;
        self.pos = 0;
        self.filled = 0;
        loop {
            match self.inner.read(self.buf.as_mut_slice()) {
                Ok(n) => {
                    if n > 0 {
                        self.hasher.update(&self.buf[..n]);
                        self.filled = n;
                    }
                    return Ok(n);
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(format!("I/O error reading dual_cert.bin: {}", e)),
            }
        }
    }

    #[inline]
    fn read_u8(&mut self) -> Result<Option<u8>, String> {
        if self.pos == self.filled && self.refill()? == 0 {
            return Ok(None);
        }
        let b = self.buf[self.pos];
        self.pos += 1;
        Ok(Some(b))
    }

    fn read_exact_bytes(&mut self, out: &mut [u8], context: &str) -> Result<(), String> {
        let mut dst = 0usize;
        while dst < out.len() {
            if self.pos == self.filled && self.refill()? == 0 {
                return Err(format!("unexpected EOF reading {} in dual_cert.bin", context));
            }
            let avail = self.filled - self.pos;
            let take = avail.min(out.len() - dst);
            out[dst..dst + take].copy_from_slice(&self.buf[self.pos..self.pos + take]);
            self.pos += take;
            dst += take;
        }
        Ok(())
    }

    #[inline]
    fn read_u32_le(&mut self) -> Result<u32, String> {
        if self.filled - self.pos >= 4 {
            let p = self.pos;
            let arr = [
                self.buf[p],
                self.buf[p + 1],
                self.buf[p + 2],
                self.buf[p + 3],
            ];
            self.pos = p + 4;
            return Ok(u32::from_le_bytes(arr));
        }
        let mut arr = [0u8; 4];
        self.read_exact_bytes(&mut arr, "u32")?;
        Ok(u32::from_le_bytes(arr))
    }

    #[inline]
    fn read_u64_le(&mut self) -> Result<u64, String> {
        if self.filled - self.pos >= 8 {
            let p = self.pos;
            let arr = [
                self.buf[p],
                self.buf[p + 1],
                self.buf[p + 2],
                self.buf[p + 3],
                self.buf[p + 4],
                self.buf[p + 5],
                self.buf[p + 6],
                self.buf[p + 7],
            ];
            self.pos = p + 8;
            return Ok(u64::from_le_bytes(arr));
        }
        let mut arr = [0u8; 8];
        self.read_exact_bytes(&mut arr, "u64")?;
        Ok(u64::from_le_bytes(arr))
    }

    #[inline]
    fn read_varint_u32(&mut self) -> Result<u32, String> {
        let mut val = 0u32;
        let mut shift = 0u32;
        for i in 0..5 {
            let b = self
                .read_u8()?
                .ok_or_else(|| "unexpected EOF reading varint in dual_cert.bin".to_string())?;
            let low = u32::from(b & 0x7F);
            if shift == 28 && low > 0x0F {
                return Err("varint u32 overflow in dual_cert.bin".to_string());
            }
            val |= low << shift;
            if (b & 0x80) == 0 {
                if i > 0 && b == 0 {
                    return Err("noncanonical varint encoding in dual_cert.bin".to_string());
                }
                return Ok(val);
            }
            shift += 7;
        }
        Err("overlong varint in dual_cert.bin".to_string())
    }

    fn finish_eof_and_sha256(mut self) -> Result<String, String> {
        if self.pos < self.filled || self.refill()? > 0 {
            return Err(format!(
                "trailing bytes in dual_cert.bin after {} parsed bytes",
                self.bytes_consumed()
            ));
        }
        Ok(format!("{:x}", self.hasher.finalize()))
    }
}

#[inline]
fn reserve_blossom_members(b_members: &mut Vec<u32>, member_count: usize) -> Result<(), String> {
    b_members
        .try_reserve(member_count)
        .map_err(|e| format!("failed to grow blossom member table: {}", e))
}

fn parse_dual_cert_reader<R: Read>(
    reader: R,
    file_len: u64,
    expected_width: u32,
    expected_height: u32,
    defect_idx: &[u32],
    expected_num_defects: usize,
    expected_sha256: &str,
) -> Result<ParsedDualCert, String> {
    if file_len < 28 {
        return Err("dual_cert.bin shorter than 28-byte header".to_string());
    }
    let mut r = HashingBufReader::new(reader, file_len);
    let mut magic = [0u8; 8];
    r.read_exact_bytes(&mut magic, "magic")?;
    if &magic != DUAL_CERT_MAGIC {
        return Err("dual_cert.bin magic mismatch".to_string());
    }
    let width = r.read_u32_le()?;
    let height = r.read_u32_le()?;
    let num_defects = r.read_u32_le()?;
    let dual_objective_2x = r.read_u64_le()?;

    let n_u64 = u64::from(width) * u64::from(height);
    if width < 3 || height < 3 || n_u64 > (u32::MAX as u64) / 4 {
        return Err("invalid dimensions in dual_cert.bin".to_string());
    }
    if width != expected_width || height != expected_height {
        return Err(format!(
            "dual_cert.bin dimensions {}x{} != manifest {}x{}",
            width, height, expected_width, expected_height
        ));
    }
    if num_defects as usize != expected_num_defects {
        return Err(format!(
            "dual_cert.bin num_defects {} != computed {}",
            num_defects, expected_num_defects
        ));
    }
    let n = n_u64 as usize;
    if defect_idx.len() != n {
        return Err(format!(
            "defect_idx length {} != expected {}",
            defect_idx.len(),
            n
        ));
    }

    let rem_for_y = r.remaining_bound();
    if (n as u64).saturating_add(4) > rem_for_y {
        return Err(format!(
            "dual_cert.bin too short for {} node duals ({} bytes remaining)",
            n, rem_for_y
        ));
    }

    let mut defect_y_2x: Vec<u32> = Vec::new();
    defect_y_2x
        .try_reserve_exact(expected_num_defects)
        .map_err(|e| format!("failed to allocate defect dual table: {}", e))?;
    defect_y_2x.resize(expected_num_defects, 0u32);
    for (v, &d_idx) in defect_idx.iter().enumerate() {
        let y = r.read_varint_u32()?;
        if y > i32::MAX as u32 {
            return Err("node dual exceeds i32::MAX".to_string());
        }
        if d_idx == NONE_U32 {
            if y != 0 {
                return Err(format!(
                    "non-defect dual face {} has nonzero y_2x = {}",
                    v, y
                ));
            }
        } else {
            defect_y_2x[d_idx as usize] = y;
        }
    }

    let num_blossoms = r.read_u32_le()? as usize;
    let rem_blossom_bytes = r.remaining_bound();
    if (num_blossoms as u64) > rem_blossom_bytes / 24 {
        return Err(format!(
            "blossom count {} exceeds remaining byte capacity ({} bytes)",
            num_blossoms, rem_blossom_bytes
        ));
    }
    if expected_num_defects.saturating_add(num_blossoms) >= NONE_U32 as usize {
        return Err(format!(
            "blossom count {} plus {} defects exceeds u32 region index limit",
            num_blossoms, expected_num_defects
        ));
    }
    if num_blossoms > 0 && expected_num_defects < 3 {
        return Err(format!(
            "blossom count {} invalid for {} defects (need at least 3 defects)",
            num_blossoms, expected_num_defects
        ));
    }
    let max_blossoms = expected_num_defects.saturating_sub(1) / 2;
    if num_blossoms > max_blossoms {
        return Err(format!(
            "blossom count {} exceeds laminar bound {} for {} defects",
            num_blossoms, max_blossoms, expected_num_defects
        ));
    }
    let expected_total_members = if num_blossoms == 0 {
        0usize
    } else {
        let member_bytes = rem_blossom_bytes.saturating_sub((num_blossoms as u64) * 12);
        let max_members_by_bytes = member_bytes / 4;
        let max_members_by_defects =
            (num_blossoms as u64).saturating_mul(expected_num_defects as u64);
        let raw_members = max_members_by_bytes.min(max_members_by_defects);
        let max_u32_elems = (isize::MAX as u64) / (std::mem::size_of::<u32>() as u64);
        if raw_members > max_u32_elems {
            return Err("blossom member storage size overflow".to_string());
        }
        raw_members as usize
    };

    let mut b_parent: Vec<u32> = Vec::new();
    b_parent
        .try_reserve_exact(num_blossoms)
        .map_err(|e| format!("failed to allocate blossom parent table: {}", e))?;
    let mut b_z_2x: Vec<u32> = Vec::new();
    b_z_2x
        .try_reserve_exact(num_blossoms)
        .map_err(|e| format!("failed to allocate blossom dual table: {}", e))?;
    let mut b_member_offsets: Vec<usize> = Vec::new();
    b_member_offsets
        .try_reserve_exact(num_blossoms + 1)
        .map_err(|e| format!("failed to allocate blossom offset table: {}", e))?;
    b_member_offsets.push(0usize);
    let mut b_members: Vec<u32> = Vec::new();
    b_members
        .try_reserve_exact(expected_total_members)
        .map_err(|e| format!("failed to allocate blossom member table: {}", e))?;

    for bi in 0..num_blossoms {
        let parent = r.read_u32_le()?;
        let z_2x = r.read_u32_le()?;
        let member_count = r.read_u32_le()? as usize;
        if z_2x == 0 || z_2x > i32::MAX as u32 {
            return Err("blossom z_2x out of valid positive range".to_string());
        }
        if member_count < 3 || (member_count & 1) == 0 {
            return Err(format!(
                "blossom has invalid member count {} (must be odd >= 3)",
                member_count
            ));
        }
        let rem_member_bytes = r.remaining_bound();
        let min_future_bytes = ((num_blossoms - 1 - bi) as u64) * 24;
        if rem_member_bytes < min_future_bytes
            || (member_count as u64) > (rem_member_bytes - min_future_bytes) / 4
        {
            return Err(format!(
                "blossom member count {} exceeds remaining byte capacity ({} bytes)",
                member_count, rem_member_bytes
            ));
        }
        if member_count > expected_num_defects {
            return Err(format!(
                "blossom member count {} exceeds total defect count {}",
                member_count, expected_num_defects
            ));
        }
        reserve_blossom_members(&mut b_members, member_count)?;
        for _ in 0..member_count {
            b_members.push(r.read_u32_le()?);
        }
        b_parent.push(parent);
        b_z_2x.push(z_2x);
        b_member_offsets.push(b_members.len());
    }

    let dual_hash = r.finish_eof_and_sha256()?;
    if dual_hash != expected_sha256 {
        return Err(format!(
            "dual_cert.bin SHA-256 mismatch: computed {} != manifest {}",
            dual_hash, expected_sha256
        ));
    }

    Ok(ParsedDualCert {
        dual_objective_2x,
        defect_y_2x,
        b_parent,
        b_z_2x,
        b_member_offsets,
        b_members,
    })
}

fn parse_dual_cert_file(
    path: &Path,
    expected_width: u32,
    expected_height: u32,
    defect_idx: &[u32],
    expected_num_defects: usize,
    expected_sha256: &str,
) -> Result<ParsedDualCert, String> {
    let file = File::open(path)
        .map_err(|e| format!("failed to open '{}': {}", path.display(), e))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("failed to stat '{}': {}", path.display(), e))?;
    if !meta.is_file() {
        return Err(format!("'{}' is not a regular file", path.display()));
    }
    let file_len = meta.len();
    parse_dual_cert_reader(
        file,
        file_len,
        expected_width,
        expected_height,
        defect_idx,
        expected_num_defects,
        expected_sha256,
    )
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
    n_def: usize,
    defect_idx: Vec<u32>,
    cert: ParsedDualCert,
) -> Result<u64, String> {
    let ParsedDualCert {
        dual_objective_2x,
        defect_y_2x,
        b_parent,
        b_z_2x,
        b_member_offsets,
        b_members,
    } = cert;

    let n = (width as usize) * (height as usize);
    let n_blossoms = b_parent.len();
    if n_def.saturating_add(n_blossoms) >= NONE_U32 as usize {
        return Err(format!(
            "total dual regions ({} + {}) exceeds u32 region index limit",
            n_def, n_blossoms
        ));
    }

    let mut dual_sum_2x = 0u64;
    for &y in &defect_y_2x {
        dual_sum_2x = dual_sum_2x
            .checked_add(u64::from(y))
            .ok_or_else(|| "dual objective overflow".to_string())?;
    }
    for &z in &b_z_2x {
        dual_sum_2x = dual_sum_2x
            .checked_add(u64::from(z))
            .ok_or_else(|| "dual objective overflow".to_string())?;
    }
    if dual_sum_2x != dual_objective_2x {
        return Err(format!(
            "computed dual_sum_2x ({}) != header dual_objective_2x ({})",
            dual_sum_2x, dual_objective_2x
        ));
    }
    if (dual_sum_2x & 1) != 0 {
        return Err(format!("dual_sum_2x ({}) is odd", dual_sum_2x));
    }

    let blossom_plan = if n_blossoms == 0 {
        drop(b_parent);
        drop(b_member_offsets);
        drop(b_members);
        None
    } else {
        for (bi, &p) in b_parent.iter().enumerate() {
            if p != NONE_U32 {
                let pidx = p as usize;
                if pidx >= n_blossoms || pidx == bi {
                    return Err(format!("invalid parent {} for blossom {}", p, bi));
                }
            }
        }

        let mut b_depth = vec![0u32; n_blossoms];
        let mut chain: Vec<u32> = Vec::new();
        for i in 0..n_blossoms {
            if b_depth[i] != 0 {
                continue;
            }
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
            chain.clear();
            let mut walk = i;
            while b_depth[walk] == 0 {
                chain.push(walk as u32);
                walk = b_parent[walk] as usize;
            }
            let mut d = b_depth[walk];
            while let Some(node) = chain.pop() {
                d += 1;
                b_depth[node as usize] = d;
            }
        }
        drop(chain);

        let mut deepest_blossom = vec![NONE_U32; n_def];
        let mut membership_count = vec![0u32; n_def];
        let mut seen_epoch = vec![0u32; n_def];

        for bi in 0..n_blossoms {
            let epoch = (bi + 1) as u32;
            let bd = b_depth[bi];
            let lo = b_member_offsets[bi];
            let hi = b_member_offsets[bi + 1];
            for &node in &b_members[lo..hi] {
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
        drop(seen_epoch);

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
        drop(membership_count);

        let mut b_child_offsets = vec![0u32; n_blossoms + 1];
        let mut n_roots = 0usize;
        for &p in &b_parent {
            if p == NONE_U32 {
                n_roots += 1;
            } else {
                b_child_offsets[p as usize + 1] += 1;
            }
        }
        for i in 0..n_blossoms {
            b_child_offsets[i + 1] += b_child_offsets[i];
        }
        let total_b_children = b_child_offsets[n_blossoms] as usize;
        let mut b_child_ids = vec![0u32; total_b_children];
        let mut b_child_cursor = b_child_offsets[..n_blossoms].to_vec();
        let mut b_roots = Vec::with_capacity(n_roots);
        for (bi, &p) in b_parent.iter().enumerate() {
            if p == NONE_U32 {
                b_roots.push(bi as u32);
            } else {
                let pi = p as usize;
                let pos = b_child_cursor[pi] as usize;
                b_child_ids[pos] = bi as u32;
                b_child_cursor[pi] = (pos + 1) as u32;
            }
        }
        drop(b_child_cursor);

        let mut tin = vec![0u32; n_blossoms];
        let mut tout = vec![0u32; n_blossoms];
        let mut timer = 0u32;
        let mut euler_stack: Vec<(u32, u32)> = Vec::new();
        for &root in &b_roots {
            timer += 1;
            tin[root as usize] = timer;
            euler_stack.push((root, b_child_offsets[root as usize]));
            while let Some((node, cursor)) = euler_stack.last_mut() {
                let ni = *node as usize;
                let end = b_child_offsets[ni + 1];
                if *cursor < end {
                    let child = b_child_ids[*cursor as usize];
                    *cursor += 1;
                    timer += 1;
                    tin[child as usize] = timer;
                    euler_stack.push((child, b_child_offsets[child as usize]));
                } else {
                    tout[ni] = timer;
                    euler_stack.pop();
                }
            }
        }
        drop(b_child_offsets);
        drop(b_child_ids);
        drop(b_roots);
        drop(euler_stack);

        for bi in 0..n_blossoms {
            let bi_in = tin[bi];
            let bi_out = tout[bi];
            let lo = b_member_offsets[bi];
            let hi = b_member_offsets[bi + 1];
            for &node in &b_members[lo..hi] {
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
        drop(tin);
        drop(tout);
        drop(b_members);
        drop(b_member_offsets);

        let mut child_offsets = vec![0u32; n_blossoms + 1];
        for &db in &deepest_blossom {
            if db != NONE_U32 {
                child_offsets[db as usize + 1] += 1;
            }
        }
        for &p in &b_parent {
            if p != NONE_U32 {
                child_offsets[p as usize + 1] += 1;
            }
        }
        for i in 0..n_blossoms {
            child_offsets[i + 1] += child_offsets[i];
        }
        let total_children = child_offsets[n_blossoms] as usize;
        let mut child_ids = vec![0u32; total_children];
        let mut child_cursor = child_offsets[..n_blossoms].to_vec();
        for (di, &db) in deepest_blossom.iter().enumerate() {
            if db != NONE_U32 {
                let dbi = db as usize;
                let pos = child_cursor[dbi] as usize;
                child_ids[pos] = di as u32;
                child_cursor[dbi] = (pos + 1) as u32;
            }
        }
        drop(deepest_blossom);
        for (bi, &p) in b_parent.iter().enumerate() {
            if p != NONE_U32 {
                let pi = p as usize;
                let pos = child_cursor[pi] as usize;
                child_ids[pos] = (n_def + bi) as u32;
                child_cursor[pi] = (pos + 1) as u32;
            }
        }
        drop(b_parent);
        drop(child_cursor);
        Some((b_depth, child_offsets, child_ids))
    };

    let total_regions = n_def + n_blossoms;
    let mut reg_owner = defect_idx;
    let mut reg_head = vec![NONE_U32; total_regions];
    let mut reg_excess = vec![0i32; n];
    for (v, &r) in reg_owner.iter().enumerate() {
        if r != NONE_U32 {
            let di = r as usize;
            if di >= n_def {
                return Err(format!("defect index {} out of range 0..{}", di, n_def));
            }
            reg_head[di] = v as u32;
            reg_excess[v] = defect_y_2x[di] as i32;
        }
    }
    drop(defect_y_2x);

    let mut vert_next = vec![NONE_U32; n];

    let mut bfs_buckets: Vec<Vec<u32>> = Vec::new();
    for di in 0..n_def {
        let r = di as u32;
        let d = reg_head[di];
        if d == NONE_U32 {
            return Err(format!("missing defect face for defect index {}", di));
        }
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

    if let Some((b_depth, child_offsets, child_ids)) = blossom_plan {
        let max_depth = b_depth.iter().copied().max().unwrap_or(0) as usize;
        let mut counts = vec![0u32; max_depth + 1];
        for &d in &b_depth {
            counts[d as usize] += 1;
        }
        let mut acc = 0u32;
        for d in (1..=max_depth).rev() {
            let c = counts[d];
            counts[d] = acc;
            acc += c;
        }
        let mut b_order = vec![0u32; n_blossoms];
        for (bi, &d) in b_depth.iter().enumerate() {
            let pos = counts[d as usize] as usize;
            b_order[pos] = bi as u32;
            counts[d as usize] = (pos + 1) as u32;
        }
        drop(b_depth);

        let mut seeds: Vec<(u32, i32)> = Vec::new();
        for bi_u32 in b_order {
            let bi = bi_u32 as usize;
            let r = (n_def + bi) as u32;
            let z = b_z_2x[bi] as i32;
            seeds.clear();
            let c_lo = child_offsets[bi] as usize;
            let c_hi = child_offsets[bi + 1] as usize;
            for &child in &child_ids[c_lo..c_hi] {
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
    }
    drop(bfs_buckets);
    drop(b_z_2x);
    drop(reg_head);
    drop(vert_next);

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

fn read_bounded_exact_file(path: &Path, expected_len: u64, label: &str) -> Result<Vec<u8>, String> {
    let file = File::open(path)
        .map_err(|e| format!("failed to open '{}': {}", path.display(), e))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("failed to stat '{}': {}", path.display(), e))?;
    if !meta.is_file() {
        return Err(format!("'{}' is not a regular file", path.display()));
    }
    if meta.len() != expected_len {
        return Err(format!(
            "{} length {} != expected {}",
            label,
            meta.len(),
            expected_len
        ));
    }
    let mut buf = Vec::with_capacity(expected_len as usize);
    file.take(expected_len.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| format!("failed to read '{}': {}", path.display(), e))?;
    if buf.len() as u64 != expected_len {
        return Err(format!(
            "{} length {} != expected {}",
            label,
            buf.len(),
            expected_len
        ));
    }
    Ok(buf)
}

fn read_bounded_max_file(path: &Path, max_len: u64, label: &str) -> Result<Vec<u8>, String> {
    let file = File::open(path)
        .map_err(|e| format!("failed to open '{}': {}", path.display(), e))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("failed to stat '{}': {}", path.display(), e))?;
    if !meta.is_file() {
        return Err(format!("'{}' is not a regular file", path.display()));
    }
    if meta.len() > max_len {
        return Err(format!(
            "{} length {} exceeds limit {} bytes",
            label,
            meta.len(),
            max_len
        ));
    }
    let mut buf = Vec::with_capacity(meta.len() as usize);
    file.take(max_len.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| format!("failed to read '{}': {}", path.display(), e))?;
    if buf.len() as u64 > max_len {
        return Err(format!(
            "{} length exceeds limit {} bytes",
            label, max_len
        ));
    }
    Ok(buf)
}

fn verify_bundle(bundle_dir: &Path) -> Result<i64, String> {
    let manifest_path = bundle_dir.join("manifest.json");
    let manifest_bytes = read_bounded_max_file(&manifest_path, MAX_MANIFEST_BYTES, "manifest.json")?;
    let manifest: Manifest = serde_json::from_slice(&manifest_bytes)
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

    if manifest.odd_faces > n || (manifest.odd_faces & 1) != 0 {
        return Err(format!(
            "invalid manifest odd_faces {} for {} dual faces",
            manifest.odd_faces, n
        ));
    }

    let wu = w as usize;
    let hu = h as usize;
    let mut defect_idx = vec![NONE_U32; n];
    let mut n_def = 0usize;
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
                if n_def >= manifest.odd_faces {
                    return Err(format!(
                        "odd dual face count exceeds manifest {}",
                        manifest.odd_faces
                    ));
                }
                defect_idx[u] = n_def as u32;
                n_def += 1;
            }
        }
    }
    if n_def != manifest.odd_faces {
        return Err(format!(
            "odd dual face count mismatch: computed {} != manifest {}",
            n_def, manifest.odd_faces
        ));
    }

    let spins_path = bundle_dir.join("spins.bin");
    let expected_spin_bytes = n.div_ceil(8);
    let spins_bytes = read_bounded_exact_file(&spins_path, expected_spin_bytes as u64, "spins.bin")?;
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
    let cert = parse_dual_cert_file(
        &dual_path,
        w,
        h,
        &defect_idx,
        n_def,
        &manifest.sha256.dual_cert_bin,
    )?;

    let dual_lb = verify_edmonds_dual(w, h, n_def, defect_idx, cert)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    struct ChunkedReader<'a> {
        data: &'a [u8],
        offset: usize,
        chunk: usize,
    }

    impl<'a> Read for ChunkedReader<'a> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if self.offset >= self.data.len() {
                return Ok(0);
            }
            let take = (self.data.len() - self.offset).min(self.chunk).min(buf.len());
            buf[..take].copy_from_slice(&self.data[self.offset..self.offset + take]);
            self.offset += take;
            Ok(take)
        }
    }

    fn encode_varint_u32(out: &mut Vec<u8>, mut v: u32) {
        loop {
            let mut b = (v & 0x7F) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
                out.push(b);
            } else {
                out.push(b);
                break;
            }
        }
    }

    fn build_dual_cert_bytes(
        width: u32,
        height: u32,
        num_defects: u32,
        dual_objective_2x: u64,
        y_2x: &[u32],
        blossoms: &[(u32, u32, &[u32])],
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(DUAL_CERT_MAGIC);
        out.extend_from_slice(&width.to_le_bytes());
        out.extend_from_slice(&height.to_le_bytes());
        out.extend_from_slice(&num_defects.to_le_bytes());
        out.extend_from_slice(&dual_objective_2x.to_le_bytes());
        for &y in y_2x {
            encode_varint_u32(&mut out, y);
        }
        out.extend_from_slice(&(blossoms.len() as u32).to_le_bytes());
        for &(parent, z_2x, members) in blossoms {
            out.extend_from_slice(&parent.to_le_bytes());
            out.extend_from_slice(&z_2x.to_le_bytes());
            out.extend_from_slice(&(members.len() as u32).to_le_bytes());
            for &m in members {
                out.extend_from_slice(&m.to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn hashing_buf_reader_handles_small_chunks_large_payloads_and_varint_errors() {
        let mut payload = Vec::new();
        let u32_vals = [0u32, 1, 0x1234_5678, u32::MAX];
        let u64_vals = [0u64, 1, 0x0123_4567_89AB_CDEF, u64::MAX];
        let varint_vals = [
            0u32,
            1,
            127,
            128,
            16_383,
            16_384,
            (1u32 << 28) - 1,
            1u32 << 28,
            i32::MAX as u32,
            u32::MAX,
        ];

        let reps = 4000usize;
        for _ in 0..reps {
            for &v in &u32_vals {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &u64_vals {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &varint_vals {
                encode_varint_u32(&mut payload, v);
            }
        }
        assert!(payload.len() > STREAM_BUF_CAP * 2);
        let expected_hash = sha256_hex(&payload);

        for chunk in [1usize, 3, 7, 17, STREAM_BUF_CAP - 1, STREAM_BUF_CAP, STREAM_BUF_CAP + 1] {
            let mut r = HashingBufReader::new(
                ChunkedReader {
                    data: &payload,
                    offset: 0,
                    chunk,
                },
                payload.len() as u64,
            );
            for _ in 0..reps {
                for &v in &u32_vals {
                    assert_eq!(r.read_u32_le().unwrap(), v);
                }
                for &v in &u64_vals {
                    assert_eq!(r.read_u64_le().unwrap(), v);
                }
                for &v in &varint_vals {
                    assert_eq!(r.read_varint_u32().unwrap(), v);
                }
            }
            assert_eq!(r.finish_eof_and_sha256().unwrap(), expected_hash);
        }

        let mut with_trailing = payload.clone();
        with_trailing.push(0xAA);
        for chunk in [1usize, 64, STREAM_BUF_CAP + 10] {
            let mut r = HashingBufReader::new(
                ChunkedReader {
                    data: &with_trailing,
                    offset: 0,
                    chunk,
                },
                with_trailing.len() as u64,
            );
            for _ in 0..reps {
                for _ in &u32_vals {
                    r.read_u32_le().unwrap();
                }
                for _ in &u64_vals {
                    r.read_u64_le().unwrap();
                }
                for _ in &varint_vals {
                    r.read_varint_u32().unwrap();
                }
            }
            let err = r.finish_eof_and_sha256().unwrap_err();
            assert!(err.contains("trailing bytes"), "unexpected err: {}", err);
        }

        let overflow_varint = [0x80u8, 0x80, 0x80, 0x80, 0x10];
        let mut r_ovf = HashingBufReader::new(Cursor::new(&overflow_varint), 5);
        assert!(r_ovf.read_varint_u32().unwrap_err().contains("overflow"));

        let overlong_varint = [0x80u8, 0x80, 0x80, 0x80, 0x80, 0x00];
        let mut r_long = HashingBufReader::new(Cursor::new(&overlong_varint), 6);
        assert!(r_long.read_varint_u32().is_err());
    }

    #[test]
    fn verify_edmonds_dual_handles_zero_defects_and_nested_blossoms_and_rejects_invalid() {
        let w = 16u32;
        let h = 16u32;
        let n = (w * h) as usize;

        let empty_defect_idx = vec![NONE_U32; n];
        let zero_bytes = build_dual_cert_bytes(w, h, 0, 0, &vec![0u32; n], &[]);
        let zero_hash = sha256_hex(&zero_bytes);
        let zero_cert = parse_dual_cert_reader(
            Cursor::new(&zero_bytes),
            zero_bytes.len() as u64,
            w,
            h,
            &empty_defect_idx,
            0,
            &zero_hash,
        )
        .unwrap();
        assert_eq!(
            verify_edmonds_dual(w, h, 0, empty_defect_idx, zero_cert).unwrap(),
            0
        );

        let f = |x: u32, y: u32| y * w + x;
        let defects = [
            f(0, 0),
            f(2, 0),
            f(0, 2),
            f(4, 0),
            f(4, 2),
            f(6, 0),
            f(6, 2),
            f(10, 10),
        ];
        let mut defect_idx = vec![NONE_U32; n];
        for (di, &v) in defects.iter().enumerate() {
            defect_idx[v as usize] = di as u32;
        }

        let mut y_2x = vec![0u32; n];
        y_2x[f(10, 10) as usize] = 2;
        let b_inner = [f(0, 0), f(2, 0), f(0, 2)];
        let b_mid = [f(0, 0), f(2, 0), f(0, 2), f(4, 0), f(4, 2)];
        let b_outer = [
            f(0, 0),
            f(2, 0),
            f(0, 2),
            f(4, 0),
            f(4, 2),
            f(6, 0),
            f(6, 2),
        ];
        let valid_blossoms: Vec<(u32, u32, &[u32])> = vec![
            (2, 2, &b_inner),
            (NONE_U32, 2, &b_outer),
            (1, 2, &b_mid),
        ];
        let valid_bytes = build_dual_cert_bytes(w, h, defects.len() as u32, 8, &y_2x, &valid_blossoms);
        let valid_hash = sha256_hex(&valid_bytes);
        let valid_cert = parse_dual_cert_reader(
            ChunkedReader {
                data: &valid_bytes,
                offset: 0,
                chunk: 5,
            },
            valid_bytes.len() as u64,
            w,
            h,
            &defect_idx,
            defects.len(),
            &valid_hash,
        )
        .unwrap();
        assert_eq!(valid_cert.b_members.len(), 15);
        assert_eq!(valid_cert.b_members.capacity(), 15);
        assert_eq!(valid_cert.b_member_offsets, vec![0, 3, 10, 15]);
        assert_eq!(
            verify_edmonds_dual(w, h, defects.len(), defect_idx.clone(), valid_cert).unwrap(),
            4
        );

        let bad_hash_err = parse_dual_cert_reader(
            Cursor::new(&valid_bytes),
            valid_bytes.len() as u64,
            w,
            h,
            &defect_idx,
            defects.len(),
            "0000000000000000000000000000000000000000000000000000000000000000",
        )
        .err()
        .expect("wrong hash must fail");
        assert!(bad_hash_err.contains("SHA-256 mismatch"));

        let mut bad_non_defect_y = y_2x.clone();
        bad_non_defect_y[f(1, 1) as usize] = 2;
        let bad_y_bytes = build_dual_cert_bytes(
            w,
            h,
            defects.len() as u32,
            10,
            &bad_non_defect_y,
            &valid_blossoms,
        );
        let bad_y_hash = sha256_hex(&bad_y_bytes);
        let bad_y_err = parse_dual_cert_reader(
            Cursor::new(&bad_y_bytes),
            bad_y_bytes.len() as u64,
            w,
            h,
            &defect_idx,
            defects.len(),
            &bad_y_hash,
        )
        .err()
        .expect("nonzero non-defect y must fail");
        assert!(bad_y_err.contains("non-defect dual face"));

        let cycle_blossoms: Vec<(u32, u32, &[u32])> =
            vec![(1, 2, &b_inner), (0, 2, &b_mid)];
        let cycle_bytes =
            build_dual_cert_bytes(w, h, defects.len() as u32, 6, &y_2x, &cycle_blossoms);
        let cycle_cert = parse_dual_cert_reader(
            Cursor::new(&cycle_bytes),
            cycle_bytes.len() as u64,
            w,
            h,
            &defect_idx,
            defects.len(),
            &sha256_hex(&cycle_bytes),
        )
        .unwrap();
        let cycle_err =
            verify_edmonds_dual(w, h, defects.len(), defect_idx.clone(), cycle_cert)
                .unwrap_err();
        assert!(cycle_err.contains("cycle"));

        let self_parent_blossoms: Vec<(u32, u32, &[u32])> = vec![(0, 2, &b_inner)];
        let sp_bytes =
            build_dual_cert_bytes(w, h, defects.len() as u32, 4, &y_2x, &self_parent_blossoms);
        let sp_cert = parse_dual_cert_reader(
            Cursor::new(&sp_bytes),
            sp_bytes.len() as u64,
            w,
            h,
            &defect_idx,
            defects.len(),
            &sha256_hex(&sp_bytes),
        )
        .unwrap();
        let sp_err = verify_edmonds_dual(w, h, defects.len(), defect_idx.clone(), sp_cert)
            .unwrap_err();
        assert!(sp_err.contains("invalid parent"));

        let dup_members = [f(0, 0), f(0, 0), f(2, 0)];
        let dup_blossoms: Vec<(u32, u32, &[u32])> = vec![(NONE_U32, 2, &dup_members)];
        let dup_bytes =
            build_dual_cert_bytes(w, h, defects.len() as u32, 4, &y_2x, &dup_blossoms);
        let dup_cert = parse_dual_cert_reader(
            Cursor::new(&dup_bytes),
            dup_bytes.len() as u64,
            w,
            h,
            &defect_idx,
            defects.len(),
            &sha256_hex(&dup_bytes),
        )
        .unwrap();
        let dup_err = verify_edmonds_dual(w, h, defects.len(), defect_idx.clone(), dup_cert)
            .unwrap_err();
        assert!(dup_err.contains("duplicate defect"));

        let b_euler_root0 = [f(0, 0), f(2, 0), f(4, 0)];
        let b_euler_child1 = [f(0, 0), f(2, 0), f(0, 2)];
        let b_euler_root2 = [f(0, 2), f(6, 0), f(6, 2)];
        let euler_blossoms: Vec<(u32, u32, &[u32])> = vec![
            (NONE_U32, 2, &b_euler_root0),
            (0, 2, &b_euler_child1),
            (NONE_U32, 2, &b_euler_root2),
        ];
        let euler_bytes =
            build_dual_cert_bytes(w, h, defects.len() as u32, 8, &y_2x, &euler_blossoms);
        let euler_cert = parse_dual_cert_reader(
            Cursor::new(&euler_bytes),
            euler_bytes.len() as u64,
            w,
            h,
            &defect_idx,
            defects.len(),
            &sha256_hex(&euler_bytes),
        )
        .unwrap();
        let euler_err =
            verify_edmonds_dual(w, h, defects.len(), defect_idx.clone(), euler_cert)
                .unwrap_err();
        assert!(
            euler_err.contains("strict laminarity"),
            "expected strict laminarity error, got: {}",
            euler_err
        );

        let overlap_a = [f(0, 0), f(2, 0), f(0, 2)];
        let overlap_b = [f(0, 2), f(4, 0), f(4, 2)];
        let overlap_blossoms: Vec<(u32, u32, &[u32])> =
            vec![(NONE_U32, 2, &overlap_a), (NONE_U32, 2, &overlap_b)];
        let overlap_bytes =
            build_dual_cert_bytes(w, h, defects.len() as u32, 6, &y_2x, &overlap_blossoms);
        let overlap_cert = parse_dual_cert_reader(
            Cursor::new(&overlap_bytes),
            overlap_bytes.len() as u64,
            w,
            h,
            &defect_idx,
            defects.len(),
            &sha256_hex(&overlap_bytes),
        )
        .unwrap();
        let overlap_err =
            verify_edmonds_dual(w, h, defects.len(), defect_idx, overlap_cert).unwrap_err();
        assert!(overlap_err.contains("non-laminar"));
    }

    #[test]
    fn parse_dual_cert_rejects_zero_defect_blossoms_and_oversized_file_len_dos() {
        let w = 16u32;
        let h = 16u32;
        let n = (w * h) as usize;
        let zeros = vec![0u32; n];

        let empty_defect_idx = vec![NONE_U32; n];
        let bogus_members = [0u32, 1, 2];
        let zero_def_blossom_bytes =
            build_dual_cert_bytes(w, h, 0, 2, &zeros, &[(NONE_U32, 2, &bogus_members)]);
        let zero_def_err = parse_dual_cert_reader(
            Cursor::new(&zero_def_blossom_bytes),
            zero_def_blossom_bytes.len() as u64,
            w,
            h,
            &empty_defect_idx,
            0,
            &sha256_hex(&zero_def_blossom_bytes),
        )
        .err()
        .expect("blossom with 0 defects must fail");
        assert!(
            zero_def_err.contains("invalid for 0 defects"),
            "unexpected err: {}",
            zero_def_err
        );

        let f = |x: u32, y: u32| y * w + x;
        let defects = [
            f(0, 0),
            f(2, 0),
            f(0, 2),
            f(4, 0),
            f(4, 2),
            f(6, 0),
            f(6, 2),
            f(10, 10),
        ];
        let mut defect_idx = vec![NONE_U32; n];
        for (di, &v) in defects.iter().enumerate() {
            defect_idx[v as usize] = di as u32;
        }

        let simulated_100_gib = 100u64 * 1024 * 1024 * 1024;
        let mut truncated_huge_len = Vec::new();
        truncated_huge_len.extend_from_slice(DUAL_CERT_MAGIC);
        truncated_huge_len.extend_from_slice(&w.to_le_bytes());
        truncated_huge_len.extend_from_slice(&h.to_le_bytes());
        truncated_huge_len.extend_from_slice(&(defects.len() as u32).to_le_bytes());
        truncated_huge_len.extend_from_slice(&2u64.to_le_bytes());
        truncated_huge_len.resize(28 + n, 0u8);
        truncated_huge_len.extend_from_slice(&1u32.to_le_bytes());
        truncated_huge_len.extend_from_slice(&NONE_U32.to_le_bytes());
        truncated_huge_len.extend_from_slice(&2u32.to_le_bytes());
        truncated_huge_len.extend_from_slice(&3u32.to_le_bytes());
        let err_trunc = parse_dual_cert_reader(
            Cursor::new(&truncated_huge_len),
            simulated_100_gib,
            w,
            h,
            &defect_idx,
            defects.len(),
            &sha256_hex(&truncated_huge_len),
        )
        .err()
        .expect("oversized file_len with truncated body must fail cleanly");
        assert!(
            err_trunc.contains("unexpected EOF"),
            "unexpected err: {}",
            err_trunc
        );

        let mut huge_member_count = Vec::new();
        huge_member_count.extend_from_slice(DUAL_CERT_MAGIC);
        huge_member_count.extend_from_slice(&w.to_le_bytes());
        huge_member_count.extend_from_slice(&h.to_le_bytes());
        huge_member_count.extend_from_slice(&(defects.len() as u32).to_le_bytes());
        huge_member_count.extend_from_slice(&2u64.to_le_bytes());
        huge_member_count.resize(28 + n, 0u8);
        huge_member_count.extend_from_slice(&1u32.to_le_bytes());
        huge_member_count.extend_from_slice(&NONE_U32.to_le_bytes());
        huge_member_count.extend_from_slice(&2u32.to_le_bytes());
        huge_member_count.extend_from_slice(&1_000_000_001u32.to_le_bytes());
        let err_mc = parse_dual_cert_reader(
            Cursor::new(&huge_member_count),
            simulated_100_gib,
            w,
            h,
            &defect_idx,
            defects.len(),
            &sha256_hex(&huge_member_count),
        )
        .err()
        .expect("member_count > expected_num_defects must fail cleanly");
        assert!(
            err_mc.contains("exceeds total defect count"),
            "unexpected err: {}",
            err_mc
        );

        let mut steal_future_budget = Vec::new();
        steal_future_budget.extend_from_slice(DUAL_CERT_MAGIC);
        steal_future_budget.extend_from_slice(&w.to_le_bytes());
        steal_future_budget.extend_from_slice(&h.to_le_bytes());
        steal_future_budget.extend_from_slice(&(defects.len() as u32).to_le_bytes());
        steal_future_budget.extend_from_slice(&4u64.to_le_bytes());
        steal_future_budget.resize(28 + n, 0u8);
        steal_future_budget.extend_from_slice(&2u32.to_le_bytes());
        steal_future_budget.extend_from_slice(&NONE_U32.to_le_bytes());
        steal_future_budget.extend_from_slice(&2u32.to_le_bytes());
        steal_future_budget.extend_from_slice(&7u32.to_le_bytes());
        for _ in 0..9 {
            steal_future_budget.extend_from_slice(&defects[0].to_le_bytes());
        }
        let err_steal = parse_dual_cert_reader(
            Cursor::new(&steal_future_budget),
            steal_future_budget.len() as u64,
            w,
            h,
            &defect_idx,
            defects.len(),
            &sha256_hex(&steal_future_budget),
        )
        .err()
        .expect("blossom 0 claiming bytes needed by blossom 1 must fail immediately");
        assert!(
            err_steal.contains("exceeds remaining byte capacity"),
            "unexpected err: {}",
            err_steal
        );

        let mut grow_buf: Vec<u32> = Vec::with_capacity(5);
        grow_buf.extend_from_slice(&[10, 20]);
        assert_eq!(grow_buf.capacity() - grow_buf.len(), 3);
        reserve_blossom_members(&mut grow_buf, 5).unwrap();
        assert!(grow_buf.capacity() >= 7);
        assert!(reserve_blossom_members(&mut grow_buf, usize::MAX).is_err());
    }

    #[test]
    fn verify_edmonds_dual_branching_multichild_forest_passes_and_rejects_tampering() {
        let w = 20u32;
        let h = 20u32;
        let n = (w * h) as usize;
        let f = |x: u32, y: u32| y * w + x;

        let defects = [
            f(0, 0),
            f(2, 0),
            f(0, 2),
            f(6, 0),
            f(8, 0),
            f(6, 2),
            f(4, 6),
            f(14, 14),
        ];
        let mut defect_idx = vec![NONE_U32; n];
        for (di, &v) in defects.iter().enumerate() {
            defect_idx[v as usize] = di as u32;
        }

        let mut y_2x = vec![0u32; n];
        y_2x[f(14, 14) as usize] = 2;

        let b_child_a = [f(0, 0), f(2, 0), f(0, 2)];
        let b_child_b = [f(6, 0), f(8, 0), f(6, 2)];
        let b_root = [
            f(0, 0),
            f(2, 0),
            f(0, 2),
            f(6, 0),
            f(8, 0),
            f(6, 2),
            f(4, 6),
        ];

        let valid_blossoms: Vec<(u32, u32, &[u32])> = vec![
            (2, 2, &b_child_a),
            (2, 2, &b_child_b),
            (NONE_U32, 2, &b_root),
        ];
        let valid_bytes =
            build_dual_cert_bytes(w, h, defects.len() as u32, 8, &y_2x, &valid_blossoms);
        let valid_cert = parse_dual_cert_reader(
            ChunkedReader {
                data: &valid_bytes,
                offset: 0,
                chunk: 7,
            },
            valid_bytes.len() as u64,
            w,
            h,
            &defect_idx,
            defects.len(),
            &sha256_hex(&valid_bytes),
        )
        .unwrap();
        assert_eq!(valid_cert.b_members.len(), 13);
        assert_eq!(valid_cert.b_members.capacity(), 13);
        assert_eq!(valid_cert.b_member_offsets, vec![0, 3, 6, 13]);
        assert_eq!(
            verify_edmonds_dual(w, h, defects.len(), defect_idx.clone(), valid_cert).unwrap(),
            4
        );

        let overlap_dual_blossoms: Vec<(u32, u32, &[u32])> = vec![
            (2, 8, &b_child_a),
            (2, 2, &b_child_b),
            (NONE_U32, 2, &b_root),
        ];
        let overlap_dual_bytes =
            build_dual_cert_bytes(w, h, defects.len() as u32, 14, &y_2x, &overlap_dual_blossoms);
        let overlap_dual_cert = parse_dual_cert_reader(
            Cursor::new(&overlap_dual_bytes),
            overlap_dual_bytes.len() as u64,
            w,
            h,
            &defect_idx,
            defects.len(),
            &sha256_hex(&overlap_dual_bytes),
        )
        .unwrap();
        let overlap_err =
            verify_edmonds_dual(w, h, defects.len(), defect_idx.clone(), overlap_dual_cert)
                .unwrap_err();
        assert!(
            overlap_err.contains("dual moat overlap"),
            "unexpected err: {}",
            overlap_err
        );

        let bad_child_b = [f(2, 0), f(6, 0), f(8, 0)];
        let bad_lam_blossoms: Vec<(u32, u32, &[u32])> = vec![
            (2, 2, &b_child_a),
            (2, 2, &bad_child_b),
            (NONE_U32, 2, &b_root),
        ];
        let bad_lam_bytes =
            build_dual_cert_bytes(w, h, defects.len() as u32, 8, &y_2x, &bad_lam_blossoms);
        let bad_lam_cert = parse_dual_cert_reader(
            Cursor::new(&bad_lam_bytes),
            bad_lam_bytes.len() as u64,
            w,
            h,
            &defect_idx,
            defects.len(),
            &sha256_hex(&bad_lam_bytes),
        )
        .unwrap();
        let bad_lam_err =
            verify_edmonds_dual(w, h, defects.len(), defect_idx, bad_lam_cert).unwrap_err();
        assert!(
            bad_lam_err.contains("non-laminar"),
            "unexpected err: {}",
            bad_lam_err
        );
    }

    #[test]
    fn rejects_noncanonical_varint_and_oversized_files() {
        let mut r = HashingBufReader::new(Cursor::new(vec![0x80u8, 0x00u8]), 2);
        let err = r.read_varint_u32().unwrap_err();
        assert!(err.contains("noncanonical"), "unexpected err: {}", err);

        let mut r0 = HashingBufReader::new(Cursor::new(vec![0x00u8]), 1);
        assert_eq!(r0.read_varint_u32().unwrap(), 0);

        let dir = std::env::temp_dir().join(format!(
            "phaseloom_verify_bounds_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let big_manifest = dir.join("manifest.json");
        std::fs::write(&big_manifest, vec![b' '; (MAX_MANIFEST_BYTES as usize) + 1]).unwrap();
        let m_err = read_bounded_max_file(&big_manifest, MAX_MANIFEST_BYTES, "manifest.json")
            .unwrap_err();
        assert!(m_err.contains("exceeds limit"), "unexpected err: {}", m_err);

        let big_spins = dir.join("spins.bin");
        std::fs::write(&big_spins, vec![0u8; 3]).unwrap();
        let s_err = read_bounded_exact_file(&big_spins, 2, "spins.bin").unwrap_err();
        assert!(s_err.contains("!= expected"), "unexpected err: {}", s_err);

        let _ = std::fs::remove_dir_all(&dir);
    }
}

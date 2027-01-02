use super::packed::{last_word_mask, BitPackedTorus, BIT_TORUS_GENERATOR, CERT_BUNDLE_SCHEMA, DUAL_CERT_MAGIC};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use warpblossom::BlossomDualEntry;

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


#[cfg(test)]
#[inline]
pub(super) fn push_varint_u32(out: &mut Vec<u8>, mut v: u32) {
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
pub(super) fn varint_u32_len(mut v: u32) -> usize {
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
        let member_count = u32::try_from(b.direct_member_nodes.len())
            .map_err(|_| "blossom direct member count exceeds u32".to_string())?;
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
        for &node in &b.direct_member_nodes {
            cw.write_bytes(&node.0.to_le_bytes())?;
        }
    }

    cw.flush_buf()?;
    Ok(())
}

pub(super) fn stream_dual_cert_to_file(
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

pub(super) fn encode_dual_cert_bytes(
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
        let member_count = u32::try_from(b.direct_member_nodes.len())
            .map_err(|_| "blossom direct member count exceeds u32".to_string())?;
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

pub(super) fn write_spins_and_manifest(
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

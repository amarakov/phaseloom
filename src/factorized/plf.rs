use super::model::FactorizedIsing;
use super::{MAX_PLF_ELEMS, PLF_MAGIC};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

impl FactorizedIsing {
    pub fn write_plf_file(&self, path: &Path) -> Result<(), String> {
        let file = File::create(path)
            .map_err(|e| format!("failed to create '{}': {}", path.display(), e))?;
        let mut w = BufWriter::new(file);
        let has_linear = self.linear.is_some();
        w.write_all(PLF_MAGIC)
            .map_err(|e| format!("failed to write header magic: {}", e))?;
        w.write_all(&(self.num_meas as u64).to_le_bytes())
            .map_err(|e| format!("write error: {}", e))?;
        w.write_all(&(self.num_vars as u64).to_le_bytes())
            .map_err(|e| format!("write error: {}", e))?;
        w.write_all(&(self.values.len() as u64).to_le_bytes())
            .map_err(|e| format!("write error: {}", e))?;
        w.write_all(&(self.reg_edges.len() as u64).to_le_bytes())
            .map_err(|e| format!("write error: {}", e))?;
        w.write_all(&(u64::from(has_linear)).to_le_bytes())
            .map_err(|e| format!("write error: {}", e))?;
        w.write_all(&self.mu.to_le_bytes())
            .map_err(|e| format!("write error: {}", e))?;

        write_u32_slice(&mut w, &self.col_offsets)?;
        write_u32_slice(&mut w, &self.row_idx)?;
        write_f64_slice(&mut w, &self.values)?;
        write_f64_slice(&mut w, &self.b)?;

        let reg_u: Vec<u32> = self.reg_edges.iter().map(|e| e.0).collect();
        let reg_v: Vec<u32> = self.reg_edges.iter().map(|e| e.1).collect();
        let reg_w: Vec<f64> = self.reg_edges.iter().map(|e| e.2).collect();
        write_u32_slice(&mut w, &reg_u)?;
        write_u32_slice(&mut w, &reg_v)?;
        write_f64_slice(&mut w, &reg_w)?;

        if let Some(linear) = &self.linear {
            write_f64_slice(&mut w, linear)?;
        }
        w.flush()
            .map_err(|e| format!("failed to flush '{}': {}", path.display(), e))?;
        Ok(())
    }

    pub fn load_plf_file(path: &Path) -> Result<Self, String> {
        let file = File::open(path)
            .map_err(|e| format!("failed to open '{}': {}", path.display(), e))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("failed to stat '{}': {}", path.display(), e))?
            .len();
        if file_len < 56 {
            return Err(format!(
                "PLF file '{}' too small ({} bytes < 56-byte header)",
                path.display(),
                file_len
            ));
        }
        let mut r = BufReader::new(file);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)
            .map_err(|e| format!("failed to read PLF magic from '{}': {}", path.display(), e))?;
        if &magic != PLF_MAGIC {
            return Err(format!("invalid PLF magic in '{}'", path.display()));
        }
        let num_meas_u64 = read_u64_le(&mut r)?;
        let num_vars_u64 = read_u64_le(&mut r)?;
        let nnz_u64 = read_u64_le(&mut r)?;
        let num_reg_u64 = read_u64_le(&mut r)?;
        let has_linear_u64 = read_u64_le(&mut r)?;
        let mu = read_f64_le(&mut r)?;

        if !mu.is_finite() {
            return Err("non-finite mu in PLF header".to_string());
        }
        if num_meas_u64 > MAX_PLF_ELEMS
            || num_vars_u64 > MAX_PLF_ELEMS
            || nnz_u64 > MAX_PLF_ELEMS
            || num_reg_u64 > MAX_PLF_ELEMS
        {
            return Err("PLF header dimensions exceed safety bound".to_string());
        }
        if has_linear_u64 > 1 {
            return Err(format!(
                "invalid PLF has_linear flag: {}",
                has_linear_u64
            ));
        }

        let expected_len = checked_plf_expected_len(
            num_meas_u64,
            num_vars_u64,
            nnz_u64,
            num_reg_u64,
            has_linear_u64,
        )?;
        if file_len != expected_len {
            return Err(format!(
                "PLF file '{}' size {} does not match expected {} bytes",
                path.display(),
                file_len,
                expected_len
            ));
        }

        let num_meas = usize::try_from(num_meas_u64)
            .map_err(|_| "PLF num_meas exceeds usize".to_string())?;
        let num_vars = usize::try_from(num_vars_u64)
            .map_err(|_| "PLF num_vars exceeds usize".to_string())?;
        let nnz =
            usize::try_from(nnz_u64).map_err(|_| "PLF nnz exceeds usize".to_string())?;
        let num_reg = usize::try_from(num_reg_u64)
            .map_err(|_| "PLF num_reg exceeds usize".to_string())?;
        let col_offsets_len = num_vars
            .checked_add(1)
            .ok_or_else(|| "PLF col_offsets length overflow".to_string())?;

        let col_offsets = read_u32_vec(&mut r, col_offsets_len)?;
        let row_idx = read_u32_vec(&mut r, nnz)?;
        let values = read_f64_vec(&mut r, nnz)?;
        let b = read_f64_vec(&mut r, num_meas)?;
        let reg_u = read_u32_vec(&mut r, num_reg)?;
        let reg_v = read_u32_vec(&mut r, num_reg)?;
        let reg_w = read_f64_vec(&mut r, num_reg)?;

        let mut reg_edges = Vec::with_capacity(num_reg);
        for k in 0..num_reg {
            reg_edges.push((reg_u[k], reg_v[k], reg_w[k]));
        }
        drop(reg_u);
        drop(reg_v);
        drop(reg_w);
        let linear = if has_linear_u64 == 1 {
            read_f64_vec(&mut r, num_vars)?
        } else {
            Vec::new()
        };
        let mut trailing = [0u8; 1];
        if r.read(&mut trailing)
            .map_err(|e| format!("failed to verify PLF EOF: {}", e))?
            != 0
        {
            return Err(format!("trailing garbage bytes in '{}'", path.display()));
        }
        drop(r);

        Self::new(
            num_meas,
            num_vars,
            col_offsets,
            row_idx,
            values,
            b,
            mu,
            reg_edges,
            linear,
        )
    }
}

fn write_u32_slice(w: &mut impl Write, data: &[u32]) -> Result<(), String> {
    let mut buf = Vec::with_capacity(data.len().min(65536) * 4);
    for chunk in data.chunks(65536) {
        buf.clear();
        for &v in chunk {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        w.write_all(&buf)
            .map_err(|e| format!("failed to write u32 payload: {}", e))?;
    }
    Ok(())
}

fn write_f64_slice(w: &mut impl Write, data: &[f64]) -> Result<(), String> {
    let mut buf = Vec::with_capacity(data.len().min(65536) * 8);
    for chunk in data.chunks(65536) {
        buf.clear();
        for &v in chunk {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        w.write_all(&buf)
            .map_err(|e| format!("failed to write f64 payload: {}", e))?;
    }
    Ok(())
}

fn read_u64_le(r: &mut impl Read) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)
        .map_err(|e| format!("failed to read u64: {}", e))?;
    Ok(u64::from_le_bytes(b))
}

fn read_f64_le(r: &mut impl Read) -> Result<f64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)
        .map_err(|e| format!("failed to read f64: {}", e))?;
    Ok(f64::from_le_bytes(b))
}

fn checked_plf_expected_len(
    num_meas: u64,
    num_vars: u64,
    nnz: u64,
    num_reg: u64,
    has_linear: u64,
) -> Result<u64, String> {
    let add_term = |acc: u64, count: u64, elem_bytes: u64| -> Result<u64, String> {
        let bytes = count
            .checked_mul(elem_bytes)
            .ok_or_else(|| "PLF expected byte length overflow".to_string())?;
        acc.checked_add(bytes)
            .ok_or_else(|| "PLF expected byte length overflow".to_string())
    };
    let col_off_len = num_vars
        .checked_add(1)
        .ok_or_else(|| "PLF col_offsets length overflow".to_string())?;
    let mut total = 56u64;
    total = add_term(total, col_off_len, 4)?;
    total = add_term(total, nnz, 4)?;
    total = add_term(total, nnz, 8)?;
    total = add_term(total, num_meas, 8)?;
    total = add_term(total, num_reg, 4)?;
    total = add_term(total, num_reg, 4)?;
    total = add_term(total, num_reg, 8)?;
    if has_linear == 1 {
        total = add_term(total, num_vars, 8)?;
    }
    Ok(total)
}

fn read_u32_vec(r: &mut impl Read, count: usize) -> Result<Vec<u32>, String> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(count);
    let max_elems = 16384usize;
    let mut buf = vec![0u8; count.min(max_elems) * 4];
    let mut remaining = count;
    while remaining > 0 {
        let chunk_elems = remaining.min(max_elems);
        let byte_len = chunk_elems * 4;
        r.read_exact(&mut buf[..byte_len])
            .map_err(|e| format!("failed to read u32 vector of len {}: {}", count, e))?;
        for chunk in buf[..byte_len].chunks_exact(4) {
            out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        remaining -= chunk_elems;
    }
    Ok(out)
}

fn read_f64_vec(r: &mut impl Read, count: usize) -> Result<Vec<f64>, String> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(count);
    let max_elems = 8192usize;
    let mut buf = vec![0u8; count.min(max_elems) * 8];
    let mut remaining = count;
    while remaining > 0 {
        let chunk_elems = remaining.min(max_elems);
        let byte_len = chunk_elems * 8;
        r.read_exact(&mut buf[..byte_len])
            .map_err(|e| format!("failed to read f64 vector of len {}: {}", count, e))?;
        for chunk in buf[..byte_len].chunks_exact(8) {
            out.push(f64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]));
        }
        remaining -= chunk_elems;
    }
    Ok(out)
}

use super::bundle::{
    encode_dual_cert_bytes, stream_dual_cert_to_file, write_spins_and_manifest,
    BitTorusCertResult, CertBundleManifest,
};
use super::matching::{
    apply_torus_matching_pairs, shift_defects_linear_into, torus_winding_xor, AttemptResult,
    DecodeResult, PackedRepair, TorusMatchingRepair,
};
use super::packed::{
    apply_kw_window_matching, build_kw_window_defects_packed, check_zero_face_parity_xor,
    cut_bits_packed, get_bit, last_word_mask, odd_face_defects_packed, project_seam_spins_packed,
    verify_spins_match_cut_xor, write_kw_window_spins_packed, BitPackedTorus,
};
use super::windows::kw_window_anchor;
use crate::graph::{detect_signed_torus_dimensions, extract_torus_prefer_cuts, Graph};
use rand::{Rng, RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::fs;
use std::path::Path;
use sha2::{Digest, Sha256};
use std::time::Instant;
use warpblossom::{
    BoundaryMode, NodeId, SolverConfig, Topology, WarmState,
    WarpBlossomSolver, WeightMode, WindowPlacement,
};

struct Grid {
    width: usize,
    height: usize,
    prefer_cut_h: Vec<u64>,
    prefer_cut_v: Vec<u64>,
    defects: Vec<NodeId>,
    positive: i64,
}


impl Grid {
    fn from_graph_with_dims(graph: &Graph, dims: Option<(usize, usize)>) -> Option<Self> {
        let (width, height) = match dims {
            Some((w, h)) => {
                if !graph.is_unit_weight_4_regular() {
                    return None;
                }
                let n = graph.num_nodes();
                if w < 3 || h < 3 || n < 9 || n > u32::MAX as usize {
                    return None;
                }
                if w.checked_mul(h) != Some(n) || n.checked_mul(2) != Some(graph.num_edges()) {
                    return None;
                }
                (w, h)
            }
            None => detect_signed_torus_dimensions(graph)?,
        };
        let (prefer_cut_h, prefer_cut_v, positive) =
            extract_torus_prefer_cuts(graph, width, height)?;
        let defects = odd_face_defects_packed(width, height, &prefer_cut_h, &prefer_cut_v);
        Some(Self {
            width,
            height,
            prefer_cut_h,
            prefer_cut_v,
            defects,
            positive,
        })
    }

    fn minimum_repair(
        &self,
        shift: (usize, usize),
        threads: usize,
        keep_warm_state: bool,
        shifted_scratch: &mut Vec<NodeId>,
    ) -> Result<(PackedRepair, Option<WarmState>), String> {
        let w = self.width;
        let h = self.height;
        let n = w * h;
        let n_words = n.div_ceil(64);
        if n > (u32::MAX as usize) / 4 {
            return Err(format!(
                "torus vertex count {} exceeds warpblossom index limit",
                n
            ));
        }
        let topo = Topology::TorusGrid2D {
            width: w as u32,
            height: h as u32,
        };
        let cfg = SolverConfig {
            parallel_threads: threads.max(1),
            enable_dist1_prematch: true,
            verify_certificate_debug: cfg!(debug_assertions),
            ..SolverConfig::default()
        };
        let (sx, sy) = (shift.0 % w, shift.1 % h);
        let native_coords = sx == 0 && sy == 0;

        if self.defects.is_empty() {
            let warm_opt = if keep_warm_state && native_coords {
                let mut solver = WarpBlossomSolver::new(topo, WeightMode::UnitWeight, cfg)
                    .map_err(|e| format!("warpblossom init failed: {}", e))?;
                let (_sol, warm) = solver
                    .solve_with_warm_state(&[], None)
                    .map_err(|e| format!("warpblossom empty torus solve failed: {}", e))?;
                Some(warm)
            } else {
                None
            };
            return Ok((
                PackedRepair {
                    h: vec![0u64; n_words],
                    v: vec![0u64; n_words],
                    cost: 0,
                },
                warm_opt,
            ));
        }

        let (sol, warm_opt) = {
            let defects_slice: &[NodeId] = if native_coords {
                &self.defects
            } else {
                shift_defects_linear_into(&self.defects, w, h, sx, sy, shifted_scratch);
                shifted_scratch.as_slice()
            };
            let mut solver = WarpBlossomSolver::new(topo, WeightMode::UnitWeight, cfg)
                .map_err(|e| format!("warpblossom init failed: {}", e))?;
            if keep_warm_state && native_coords {
                let (sol, warm) = solver
                    .solve_with_warm_state(defects_slice, None)
                    .map_err(|e| format!("warpblossom torus solve failed: {}", e))?;
                (sol, Some(warm))
            } else {
                let sol = solver
                    .solve(defects_slice, None)
                    .map_err(|e| format!("warpblossom torus solve failed: {}", e))?;
                (sol, None)
            }
        };

        let (repaired_h, repaired_v, repair_cost) =
            apply_torus_matching_pairs(w, h, (sx, sy), &sol)?;
        drop(sol);
        let cost =
            usize::try_from(repair_cost).map_err(|_| "matching repair size overflow".to_string())?;
        Ok((
            PackedRepair {
                h: repaired_h,
                v: repaired_v,
                cost,
            },
            warm_opt,
        ))
    }

    fn candidate(&self, repair: &PackedRepair) -> Result<AttemptResult, String> {
        let w = self.width;
        let h = self.height;
        let n = w * h;
        let n_words = n.div_ceil(64);
        let repaired_h = repair.h.as_slice();
        let repaired_v = repair.v.as_slice();
        if repaired_h.len() != n_words || repaired_v.len() != n_words {
            return Err("wrong number of repair edges".into());
        }
        let cost = repair.cost;
        if !check_zero_face_parity_xor(
            w,
            h,
            &self.prefer_cut_h,
            repaired_h,
            &self.prefer_cut_v,
            repaired_v,
        ) {
            return Err("matching failed a face parity check".into());
        }
        let winding = torus_winding_xor(w, h, &self.prefer_cut_h, repaired_h, &self.prefer_cut_v, repaired_v);
        let mut result = AttemptResult {
            matching_cost: cost,
            winding,
            cut: None,
        };
        if winding[0] || winding[1] {
            return Ok(result);
        }

        let spins = project_seam_spins_packed(
            w,
            h,
            &self.prefer_cut_h,
            &self.prefer_cut_v,
            repaired_h,
            repaired_v,
            w - 1,
            h - 1,
            false,
        );
        if !verify_spins_match_cut_xor(
            w,
            h,
            &self.prefer_cut_h,
            repaired_h,
            &self.prefer_cut_v,
            repaired_v,
            &spins,
        ) {
            return Err("reconstructed cut differs from matching".into());
        }
        let cut_val = cut_bits_packed(w, h, &self.prefer_cut_h, &self.prefer_cut_v, &spins);
        drop(spins);
        if cut_val != self.positive - cost as i64 {
            return Err("original-edge score differs from repair cost".into());
        }
        result.cut = Some(cut_val);
        Ok(result)
    }
}

pub fn certify_torus_graph_with_dims(
    graph: &Graph,
    dims: Option<(usize, usize)>,
    attempts: usize,
    seed: u64,
    stop_on_first: bool,
    threads: usize,
    keep_warm_state: bool,
) -> Result<Option<(DecodeResult, TorusMatchingRepair, Option<WarmState>)>, String> {
    if attempts == 0 {
        return Err("certify attempts must be >= 1".into());
    }
    let Some(grid) = Grid::from_graph_with_dims(graph, dims) else {
        return Ok(None);
    };
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut result = DecodeResult {
        width: grid.width,
        height: grid.height,
        odd_faces: grid.defects.len(),
        upper_bound: 0,
        attempts: Vec::new(),
        first_feasible_try: None,
        has_direct_witness: false,
    };
    let mut last_repaired_h = Vec::new();
    let mut last_repaired_v = Vec::new();
    let mut last_winding = [false, false];
    let mut last_warm: Option<WarmState> = None;
    let mut shifted_scratch: Vec<NodeId> = Vec::new();

    for index in 0..attempts {
        let shift = if index == 0 {
            (0usize, 0usize)
        } else {
            (
                rng.random_range(0..grid.width),
                rng.random_range(0..grid.height),
            )
        };
        if !result.has_direct_witness {
            drop(std::mem::take(&mut last_repaired_h));
            drop(std::mem::take(&mut last_repaired_v));
        }
        let want_warm = keep_warm_state
            && index == 0
            && attempts == 1
            && grid.width >= 4
            && grid.height >= 4;
        let (repair_bits, warm_opt) =
            grid.minimum_repair(shift, threads, want_warm, &mut shifted_scratch)?;
        let attempt = grid.candidate(&repair_bits)?;
        let upper = grid.positive - attempt.matching_cost as i64;
        if index > 0 && upper != result.upper_bound {
            return Err("matching upper bound changed across attempts".into());
        }
        result.upper_bound = upper;
        let found_witness = attempt.cut.is_some();
        if !result.has_direct_witness {
            last_winding = attempt.winding;
            last_repaired_h = repair_bits.h;
            last_repaired_v = repair_bits.v;
        } else {
            drop(repair_bits);
        }
        result.attempts.push(attempt);
        if !result.has_direct_witness && found_witness {
            result.first_feasible_try = Some(index + 1);
            result.has_direct_witness = true;
            drop(warm_opt);
            last_warm = None;
            if stop_on_first {
                break;
            }
        } else if !result.has_direct_witness {
            last_warm = warm_opt;
        } else {
            drop(warm_opt);
            last_warm = None;
        }
    }

    drop(shifted_scratch);
    let Grid {
        width,
        height,
        prefer_cut_h,
        prefer_cut_v,
        defects,
        ..
    } = grid;
    drop(defects);

    let repair_info = TorusMatchingRepair {
        width,
        height,
        prefer_cut_h,
        prefer_cut_v,
        repaired_h: last_repaired_h,
        repaired_v: last_repaired_v,
        winding: last_winding,
        upper_bound: result.upper_bound,
        graph_id: graph.graph_id(),
        certified_provenance: true,
    };
    Ok(Some((result, repair_info, last_warm)))
}

pub fn certify_torus_graph_with_options(
    graph: &Graph,
    attempts: usize,
    seed: u64,
    stop_on_first: bool,
    threads: usize,
    keep_warm_state: bool,
) -> Result<Option<(DecodeResult, TorusMatchingRepair, Option<WarmState>)>, String> {
    certify_torus_graph_with_dims(
        graph,
        None,
        attempts,
        seed,
        stop_on_first,
        threads,
        keep_warm_state,
    )
}

pub fn certify_torus_graph(
    graph: &Graph,
    attempts: usize,
    seed: u64,
    stop_on_first: bool,
) -> Result<Option<(DecodeResult, TorusMatchingRepair)>, String> {
    let Some((dec, repair, _warm)) =
        certify_torus_graph_with_options(graph, attempts, seed, stop_on_first, 1, false)?
    else {
        return Ok(None);
    };
    Ok(Some((dec, repair)))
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

    pub(super) fn project_seam_spins_compact(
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
                    .re_solve_window_owned(cur_warm, placement, &win_defects, None)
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

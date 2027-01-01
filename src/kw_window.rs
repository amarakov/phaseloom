use crate::bit_torus::{
    build_kw_window_defects_packed, cut_bits_packed, last_word_mask, toggle_bit,
    write_kw_window_spins_packed,
};
#[cfg(test)]
use crate::bit_torus::set_bit;
use crate::graph::{Adjacency, Graph, INDEX_MASK_U32, SIGN_BIT_U32};
use crate::torus_cert::{
    certify_torus_graph_with_options, detect_signed_torus_dimensions, project_mwpm_seam_spins,
    TorusMatchingRepair,
};
use serde::{Deserialize, Serialize};
use std::time::Instant;
use warpblossom::{
    BoundaryMode, SolverConfig, Topology, WarmState, WarpBlossomSolver, WeightMode,
    WindowPlacement,
};

#[derive(Debug, Clone)]
pub struct TorusWindowGrid {
    graph_id: u64,
    width: usize,
    height: usize,
    horiz_prefer_cut: Vec<u64>,
    vert_prefer_cut: Vec<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowSolveResult {
    pub anchor: (usize, usize),
    pub old_cut: i64,
    pub cut: i64,
    pub odd_faces: usize,
    pub repair_cost: usize,
    pub spins: Vec<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KwWindowRecord {
    pub window_idx: usize,
    pub anchor: (usize, usize),
    pub cut_before: i64,
    pub cut_after: i64,
    pub odd_faces: usize,
    pub repair_cost: usize,
    pub elapsed_s: f64,
}

#[derive(Debug, Clone)]
pub struct KwSolveResult {
    pub width: usize,
    pub height: usize,
    pub upper_bound: i64,
    pub winding: [bool; 2],
    pub init_cut: i64,
    pub best_cut: i64,
    pub best_bits: Vec<u64>,
    pub certified_direct: bool,
    pub certified_optimal: bool,
    pub windows_run: usize,
    pub elapsed_s: f64,
    pub window_records: Vec<KwWindowRecord>,
}

#[cfg(test)]
#[inline]
fn get_spin_bit(spins: &[u64], u: usize) -> bool {
    ((spins[u >> 6] >> (u & 63)) & 1) != 0
}

#[cfg(test)]
#[inline]
fn set_spin_bit(spins: &mut [u64], u: usize, val: bool) {
    set_bit(spins, u, val);
}

struct WindowSolveStep {
    anchor: (usize, usize),
    old_cut: i64,
    cut: i64,
    odd_faces: usize,
    repair_cost: usize,
}

#[allow(clippy::too_many_arguments)]
fn solve_window_packed_into(
    w: usize,
    h: usize,
    horiz_prefer_cut: &[u64],
    vert_prefer_cut: &[u64],
    spins: &mut [u64],
    prefer_cut_eff_h: &mut [u64],
    x0: usize,
    y0: usize,
    solver: &mut WarpBlossomSolver,
    warm_state: Option<WarmState>,
    known_old_cut: Option<i64>,
) -> Result<(WindowSolveStep, WarmState), String> {
    let ax = x0 % w;
    let ay = y0 % h;
    let iw = w - 2;
    let ih = h - 2;
    let dw = iw + 1;
    let dh = ih + 1;
    let num_faces = dw * dh;
    if num_faces > (u32::MAX as usize) / 4 {
        return Err(format!(
            "dual face count {} exceeds warpblossom index limit",
            num_faces
        ));
    }

    let old_cut = known_old_cut
        .unwrap_or_else(|| cut_bits_packed(w, h, horiz_prefer_cut, vert_prefer_cut, spins));
    debug_assert_eq!(
        old_cut,
        cut_bits_packed(w, h, horiz_prefer_cut, vert_prefer_cut, spins)
    );

    let defects = build_kw_window_defects_packed(
        w,
        h,
        horiz_prefer_cut,
        vert_prefer_cut,
        spins,
        ax,
        ay,
        prefer_cut_eff_h,
    );
    let odd_faces = defects.len();

    let placement = WindowPlacement::from_kw_anchor(w as u32, h as u32, ax as u32, ay as u32);
    let (sol, next_warm) = if let Some(ws) = warm_state {
        let out = solver
            .re_solve_window(&ws, placement, &defects, None)
            .map_err(|e| format!("warpblossom window warm solve failed: {}", e))?;
        drop(ws);
        out
    } else {
        let (sol, ws) = solver
            .solve_with_warm_state(&defects, None)
            .map_err(|e| format!("warpblossom window solve failed: {}", e))?;
        (sol, ws.with_placement(placement))
    };
    drop(defects);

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
    let sol_total_weight = sol.total_weight;
    let sol_dual_objective_2x = sol.dual_objective_2x;
    drop(sol);

    let repair_cost =
        usize::try_from(path_len).map_err(|_| "window repair size overflow".to_string())?;
    let expected_dual = i64::try_from(path_len)
        .ok()
        .and_then(|c| c.checked_mul(2))
        .ok_or_else(|| "window repair size overflow".to_string())?;
    if path_len != sol_total_weight || sol_dual_objective_2x != expected_dual {
        return Err(format!(
            "planar window matching mismatch: path_len={}, sol_total_weight={}, expected_dual_2x={}, sol_dual_objective_2x={}",
            path_len, sol_total_weight, expected_dual, sol_dual_objective_2x
        ));
    }

    write_kw_window_spins_packed(w, h, ax, ay, prefer_cut_eff_h, spins);

    let new_cut = cut_bits_packed(w, h, horiz_prefer_cut, vert_prefer_cut, spins);
    if new_cut < old_cut {
        return Err(format!(
            "planar window decreased cut from {} to {}",
            old_cut, new_cut
        ));
    }

    Ok((
        WindowSolveStep {
            anchor: (ax, ay),
            old_cut,
            cut: new_cut,
            odd_faces,
            repair_cost,
        },
        next_warm,
    ))
}

fn lookup_prefer_cut(row: &[u32; 4], target: usize) -> Option<bool> {
    let t = target as u32;
    for &entry in row {
        if (entry & INDEX_MASK_U32) == t {
            return Some((entry & SIGN_BIT_U32) == 0);
        }
    }
    None
}

impl TorusWindowGrid {
    pub fn from_graph(graph: &Graph) -> Result<Self, String> {
        let Some((width, height)) = detect_signed_torus_dimensions(graph) else {
            return Err("graph is not a signed +-1 2D periodic torus".to_string());
        };
        if width < 4 || height < 4 {
            return Err(format!(
                "planar (W-2)x(H-2) window requires W >= 4 and H >= 4, got {}x{}",
                width, height
            ));
        }
        let Adjacency::UnitDeg4(adj4) = graph.adj() else {
            return Err("signed 2D torus requires UnitDeg4 adjacency".to_string());
        };
        let n = width * height;
        assert_eq!(adj4.len(), n);
        let n_words = n.div_ceil(64);
        let mut horiz_prefer_cut = vec![0u64; n_words];
        let mut vert_prefer_cut = vec![0u64; n_words];
        for y in 0..height {
            let row = y * width;
            let next_row = if y + 1 == height { 0 } else { row + width };
            for x in 0..width {
                let u = row + x;
                let right = row + if x + 1 == width { 0 } else { x + 1 };
                let down = next_row + x;
                let h_pos = lookup_prefer_cut(&adj4[u], right)
                    .ok_or_else(|| format!("missing horizontal edge from vertex {}", u))?;
                let v_pos = lookup_prefer_cut(&adj4[u], down)
                    .ok_or_else(|| format!("missing vertical edge from vertex {}", u))?;
                let word_idx = u >> 6;
                let shift = u & 63;
                horiz_prefer_cut[word_idx] |= u64::from(h_pos) << shift;
                vert_prefer_cut[word_idx] |= u64::from(v_pos) << shift;
            }
        }
        Ok(Self {
            graph_id: graph.graph_id(),
            width,
            height,
            horiz_prefer_cut,
            vert_prefer_cut,
        })
    }

    pub fn from_repair(repair: &TorusMatchingRepair) -> Result<Self, String> {
        if !repair.is_certified() {
            return Err("repair lacks certified dual-bound provenance".into());
        }
        let width = repair.width();
        let height = repair.height();
        if width < 4 || height < 4 {
            return Err(format!(
                "planar (W-2)x(H-2) window requires W >= 4 and H >= 4, got {}x{}",
                width, height
            ));
        }
        let n = width
            .checked_mul(height)
            .ok_or_else(|| "torus dimensions overflow usize".to_string())?;
        let n_words = n.div_ceil(64);
        if repair.prefer_cut_h().len() != n_words || repair.prefer_cut_v().len() != n_words {
            return Err("repair prefer_cut buffer length does not match torus dimensions".into());
        }
        Ok(Self {
            graph_id: repair.graph_id(),
            width,
            height,
            horiz_prefer_cut: repair.prefer_cut_h().to_vec(),
            vert_prefer_cut: repair.prefer_cut_v().to_vec(),
        })
    }

    #[inline]
    pub fn width(&self) -> usize {
        self.width
    }

    #[inline]
    pub fn height(&self) -> usize {
        self.height
    }

    pub fn solve_window_with_warm(
        &self,
        graph: &Graph,
        spins: &[u64],
        x0: usize,
        y0: usize,
        solver: &mut WarpBlossomSolver,
        warm_state: Option<WarmState>,
    ) -> Result<(WindowSolveResult, WarmState), String> {
        if graph.graph_id() != self.graph_id {
            return Err(format!(
                "window grid graph_id {} does not match graph graph_id {}",
                self.graph_id,
                graph.graph_id()
            ));
        }
        let w = self.width;
        let h = self.height;
        let n = w * h;
        let n_words = n.div_ceil(64);
        assert_eq!(graph.num_nodes(), n);
        if spins.len() < graph.num_words() {
            return Err(format!(
                "spins word buffer too short: got {}, expected at least {}",
                spins.len(),
                graph.num_words()
            ));
        }
        let dw = w - 1;
        let ih = h - 2;
        let mut prefer_cut_eff_h = vec![0u64; (dw * ih).div_ceil(64)];
        let mut new_spins = spins[..n_words].to_vec();
        if let Some(last) = new_spins.last_mut() {
            *last &= last_word_mask(n);
        }
        let (step, next_warm) = solve_window_packed_into(
            w,
            h,
            &self.horiz_prefer_cut,
            &self.vert_prefer_cut,
            &mut new_spins,
            &mut prefer_cut_eff_h,
            x0,
            y0,
            solver,
            warm_state,
            None,
        )?;
        drop(prefer_cut_eff_h);
        debug_assert_eq!(step.cut, graph.calculate_cut_bits(&new_spins));
        Ok((
            WindowSolveResult {
                anchor: step.anchor,
                old_cut: step.old_cut,
                cut: step.cut,
                odd_faces: step.odd_faces,
                repair_cost: step.repair_cost,
                spins: new_spins,
            },
            next_warm,
        ))
    }

    pub fn solve_window(
        &self,
        graph: &Graph,
        spins: &[u64],
        x0: usize,
        y0: usize,
    ) -> Result<WindowSolveResult, String> {
        let topo = Topology::PlanarGrid2D {
            width: (self.width - 1) as u32,
            height: (self.height - 1) as u32,
            boundary_mode: BoundaryMode::Free,
        };
        let cfg = SolverConfig {
            parallel_threads: rayon::current_num_threads().max(1),
            enable_dist1_prematch: true,
            verify_certificate_debug: cfg!(debug_assertions),
            ..SolverConfig::default()
        };
        let mut solver = WarpBlossomSolver::new(topo, WeightMode::UnitWeight, cfg)
            .map_err(|e| format!("warpblossom window init failed: {}", e))?;
        let (res, _warm) = self.solve_window_with_warm(graph, spins, x0, y0, &mut solver, None)?;
        Ok(res)
    }
}

pub fn solve_planar_window(
    graph: &Graph,
    spins: &[u64],
    x0: usize,
    y0: usize,
) -> Result<WindowSolveResult, String> {
    let grid = TorusWindowGrid::from_graph(graph)?;
    grid.solve_window(graph, spins, x0, y0)
}

pub fn kw_window_anchor(width: usize, height: usize, window_idx: usize) -> (usize, usize) {
    assert!(width >= 4 && height >= 4);
    let q1 = |d: usize| -> usize {
        if d >= 8 {
            d / 4
        } else if d >= 6 {
            2
        } else {
            1
        }
    };
    let q3 = |d: usize| -> usize { (3 * d) / 4 };
    match window_idx {
        0 => (0, 0),
        1 => (q1(width), q1(height)),
        2 => (width / 2, height / 2),
        3 => (q3(width), q3(height)),
        4 => (q1(width), q3(height)),
        5 => (q3(width), q1(height)),
        6 => (width / 2, 0),
        7 => (0, height / 2),
        k => {
            let kf = (k - 7) as f64;
            let ax = ((kf * 0.618_033_988_749_894_9).fract() * (width as f64)) as usize % width;
            let ay = ((kf * 0.754_877_666_246_692_7).fract() * (height as f64)) as usize % height;
            (ax, ay)
        }
    }
}

pub fn solve_kw_from_repair_with_warm(
    graph: &Graph,
    repair: &TorusMatchingRepair,
    mut cur_warm: Option<WarmState>,
    kw_windows: usize,
    threads: usize,
) -> Result<KwSolveResult, String> {
    let t0 = Instant::now();
    repair.verify_matches_graph(graph)?;
    let w = repair.width();
    let h = repair.height();
    let u = repair.upper_bound();
    let winding = repair.winding();
    let direct = !winding[0] && !winding[1];
    let seam_x = w / 2;
    let seam_y = h / 2;

    if direct || kw_windows == 0 {
        cur_warm = None;
    }

    let mut cur_spins = project_mwpm_seam_spins(repair, seam_x, seam_y);
    let init_cut = graph.calculate_cut_bits(&cur_spins);
    let packed_init_cut = cut_bits_packed(
        w,
        h,
        repair.prefer_cut_h(),
        repair.prefer_cut_v(),
        &cur_spins,
    );
    if init_cut != packed_init_cut {
        return Err(format!(
            "initial cut mismatch: graph cut {} != packed cut {}",
            init_cut, packed_init_cut
        ));
    }
    if init_cut > u {
        return Err(format!(
            "initial cut {} exceeds repair upper bound {}",
            init_cut, u
        ));
    }

    if direct || init_cut == u || kw_windows == 0 {
        drop(cur_warm);
        return Ok(KwSolveResult {
            width: w,
            height: h,
            upper_bound: u,
            winding,
            init_cut,
            best_cut: init_cut,
            best_bits: cur_spins,
            certified_direct: direct,
            certified_optimal: repair.is_certified() && init_cut == u,
            windows_run: 0,
            elapsed_s: t0.elapsed().as_secs_f64(),
            window_records: Vec::new(),
        });
    }

    if w < 4 || h < 4 {
        return Err(format!(
            "planar (W-2)x(H-2) window requires W >= 4 and H >= 4, got {}x{}",
            w, h
        ));
    }

    let topo = Topology::PlanarGrid2D {
        width: (w - 1) as u32,
        height: (h - 1) as u32,
        boundary_mode: BoundaryMode::Free,
    };
    let cfg = SolverConfig {
        parallel_threads: threads.max(1),
        enable_dist1_prematch: true,
        verify_certificate_debug: cfg!(debug_assertions),
        ..SolverConfig::default()
    };
    let mut solver = WarpBlossomSolver::new(topo, WeightMode::UnitWeight, cfg)
        .map_err(|e| format!("warpblossom kw solver init failed: {}", e))?;

    let dw = w - 1;
    let ih = h - 2;
    let mut prefer_cut_eff_h = vec![0u64; (dw * ih).div_ceil(64)];
    let mut cur_cut = init_cut;
    let mut records = Vec::with_capacity(kw_windows);

    for win_idx in 0..kw_windows {
        let (ax, ay) = kw_window_anchor(w, h, win_idx);
        let tw = Instant::now();
        let cold_serial_win0 = win_idx == 0 && cur_warm.is_none() && threads <= 1;
        let (step, next_warm) = solve_window_packed_into(
            w,
            h,
            repair.prefer_cut_h(),
            repair.prefer_cut_v(),
            &mut cur_spins,
            &mut prefer_cut_eff_h,
            ax,
            ay,
            &mut solver,
            cur_warm.take(),
            Some(cur_cut),
        )?;
        let win_s = tw.elapsed().as_secs_f64();
        cur_warm = Some(next_warm);
        if step.cut < cur_cut || step.cut > u {
            return Err(format!(
                "window cut {} out of valid range [{}, {}]",
                step.cut, cur_cut, u
            ));
        }
        records.push(KwWindowRecord {
            window_idx: win_idx,
            anchor: step.anchor,
            cut_before: cur_cut,
            cut_after: step.cut,
            odd_faces: step.odd_faces,
            repair_cost: step.repair_cost,
            elapsed_s: win_s,
        });
        cur_cut = step.cut;
        if cur_cut == u {
            break;
        }
        if cold_serial_win0 && win_idx + 1 < kw_windows {
            drop(solver);
            solver = WarpBlossomSolver::new(topo, WeightMode::UnitWeight, cfg)
                .map_err(|e| format!("warpblossom kw solver reinit failed: {}", e))?;
        }
    }
    drop(prefer_cut_eff_h);
    drop(cur_warm);
    drop(solver);

    Ok(KwSolveResult {
        width: w,
        height: h,
        upper_bound: u,
        winding,
        init_cut,
        best_cut: cur_cut,
        best_bits: cur_spins,
        certified_direct: false,
        certified_optimal: repair.is_certified() && cur_cut == u,
        windows_run: records.len(),
        elapsed_s: t0.elapsed().as_secs_f64(),
        window_records: records,
    })
}

pub fn solve_kw_from_repair(
    graph: &Graph,
    repair: &TorusMatchingRepair,
    kw_windows: usize,
) -> Result<KwSolveResult, String> {
    solve_kw_from_repair_with_warm(graph, repair, None, kw_windows, 1)
}

pub fn solve_kw_certified_torus(
    graph: &Graph,
    certify_attempts: usize,
    seed: u64,
    kw_windows: usize,
) -> Result<Option<KwSolveResult>, String> {
    let threads = rayon::current_num_threads().max(1);
    let Some((_, repair, torus_warm)) = certify_torus_graph_with_options(
        graph,
        certify_attempts,
        seed,
        true,
        threads,
        kw_windows > 0,
    )?
    else {
        return Ok(None);
    };
    let res = solve_kw_from_repair_with_warm(graph, &repair, torus_warm, kw_windows, threads)?;
    Ok(Some(res))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{generate_torus_edges, TorusDim};
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn random_rect_torus(width: usize, height: usize, seed: u64) -> Graph {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let n = width * height;
        let mut edges = Vec::with_capacity(2 * n);
        for y in 0..height {
            let ny = (y + 1) % height;
            for x in 0..width {
                let nx = (x + 1) % width;
                let u = y * width + x;
                let r = y * width + nx;
                let d = ny * width + x;
                for v in [r, d] {
                    let w = if rng.random_bool(0.5) { 1i32 } else { -1i32 };
                    let (a, b) = if u < v {
                        (u as u32, v as u32)
                    } else {
                        (v as u32, u as u32)
                    };
                    edges.push((a, b, w));
                }
            }
        }
        Graph::from_edges(n, edges).unwrap()
    }

    fn brute_force_window_opt(
        graph: &Graph,
        width: usize,
        height: usize,
        base_spins: &[u64],
        x0: usize,
        y0: usize,
    ) -> i64 {
        let iw = width - 2;
        let ih = height - 2;
        let k = iw * ih;
        assert!(k <= 12);
        let ax = x0 % width;
        let ay = y0 % height;
        let mut interior_nodes = Vec::with_capacity(k);
        for iy in 0..ih {
            let ty = (ay + 2 + iy) % height;
            for ix in 0..iw {
                let tx = (ax + 2 + ix) % width;
                interior_nodes.push(ty * width + tx);
            }
        }
        let mut best = i64::MIN;
        let mut trial = base_spins.to_vec();
        for mask in 0u32..(1u32 << k) {
            for (bit_idx, &u) in interior_nodes.iter().enumerate() {
                set_spin_bit(&mut trial, u, ((mask >> bit_idx) & 1) != 0);
            }
            let c = graph.calculate_cut_bits(&trial);
            if c > best {
                best = c;
            }
        }
        best
    }

    fn is_frozen(width: usize, height: usize, x0: usize, y0: usize, u: usize) -> bool {
        let x = u % width;
        let y = u / width;
        let ax = x0 % width;
        let ay = y0 % height;
        x == ax || x == (ax + 1) % width || y == ay || y == (ay + 1) % height
    }

    #[test]
    fn exact_brute_force_window_optimality_on_4x4_and_6x4_tori() {
        for &(width, height, base_seed) in &[(4usize, 4usize, 100u64), (6usize, 4usize, 200u64)] {
            for case in 0..20u64 {
                let g = random_rect_torus(width, height, base_seed + case);
                let mut rng = ChaCha8Rng::seed_from_u64(base_seed * 100 + case + 7);
                let mut init_spins = vec![0u64; g.num_words()];
                for u in 0..g.num_nodes() {
                    set_spin_bit(&mut init_spins, u, rng.random_bool(0.5));
                }
                let x0 = rng.random_range(0..width);
                let y0 = rng.random_range(0..height);

                let expected = brute_force_window_opt(&g, width, height, &init_spins, x0, y0);
                let res = solve_planar_window(&g, &init_spins, x0, y0).unwrap();

                assert_eq!(res.anchor, (x0, y0));
                assert_eq!(res.cut, g.calculate_cut_bits(&res.spins));
                assert!(res.cut >= res.old_cut);
                assert_eq!(res.cut, expected);
                for u in 0..g.num_nodes() {
                    if is_frozen(width, height, x0, y0, u) {
                        assert_eq!(get_spin_bit(&res.spins, u), get_spin_bit(&init_spins, u));
                    }
                }
            }
        }
    }

    #[test]
    fn kw_windows_are_monotonic_valid_and_bounded_on_16x16_and_20x20_tori() {
        for &(side, base_seed) in &[(16usize, 1000u64), (20usize, 2000u64)] {
            for case in 0..10u64 {
                let (n, edges) = generate_torus_edges(TorusDim::D2, side, base_seed + case).unwrap();
                let g = Graph::from_edges(n, edges).unwrap();
                let res = solve_kw_certified_torus(&g, 1, base_seed + case, 4)
                    .unwrap()
                    .unwrap();

                assert_eq!(res.width, side);
                assert_eq!(res.height, side);
                assert_eq!(res.best_cut, g.calculate_cut_bits(&res.best_bits));
                assert!(res.best_cut >= res.init_cut);
                assert!(res.best_cut <= res.upper_bound);
                assert_eq!(res.certified_optimal, res.best_cut == res.upper_bound);

                let mut prev = res.init_cut;
                for rec in &res.window_records {
                    assert_eq!(rec.cut_before, prev);
                    assert!(rec.cut_after >= rec.cut_before);
                    assert!(rec.cut_after <= res.upper_bound);
                    prev = rec.cut_after;
                }
                assert_eq!(prev, res.best_cut);
            }
        }
    }

    #[test]
    fn kw_window_rejects_small_and_non_torus_graphs() {
        let (n3, e3) = generate_torus_edges(TorusDim::D2, 3, 1).unwrap();
        let g3 = Graph::from_edges(n3, e3).unwrap();
        let spins3 = vec![0u64; g3.num_words()];
        assert!(solve_planar_window(&g3, &spins3, 0, 0).is_err());

        let (n3d, e3d) = generate_torus_edges(TorusDim::D3, 4, 2).unwrap();
        let g3d = Graph::from_edges(n3d, e3d).unwrap();
        let spins3d = vec![0u64; g3d.num_words()];
        assert!(solve_planar_window(&g3d, &spins3d, 0, 0).is_err());
        assert!(solve_kw_certified_torus(&g3d, 1, 0, 4).unwrap().is_none());
    }

    #[test]
    fn solve_kw_from_repair_with_warm_ownership_multi_window_parity() {
        let mut tested_multi_window = 0usize;
        let mut tested_cold_serial_multi_window = 0usize;
        let mut tested_mt_warm = 0usize;
        for &(side, base_seed) in &[(16usize, 3000u64), (24usize, 4000u64)] {
            for offset in 0..32u64 {
                let seed = base_seed + offset;
                let (n, edges) = generate_torus_edges(TorusDim::D2, side, seed).unwrap();
                let g = Graph::from_edges(n, edges).unwrap();
                let (dec, repair, torus_warm) =
                    certify_torus_graph_with_options(&g, 1, seed, true, 1, true)
                        .unwrap()
                        .unwrap();
                if dec.has_direct_witness {
                    let kw0 =
                        solve_kw_from_repair_with_warm(&g, &repair, torus_warm, 4, 1).unwrap();
                    assert!(kw0.certified_direct);
                    assert_eq!(kw0.windows_run, 0);
                    assert_eq!(kw0.best_cut, dec.upper_bound);
                    continue;
                }
                assert!(torus_warm.is_some());

                let warm_res =
                    solve_kw_from_repair_with_warm(&g, &repair, torus_warm, 6, 1).unwrap();
                let cold_res = solve_kw_from_repair_with_warm(&g, &repair, None, 6, 1).unwrap();
                let mt_cold_res = solve_kw_from_repair_with_warm(&g, &repair, None, 6, 2).unwrap();

                assert_eq!(warm_res.upper_bound, dec.upper_bound);
                assert_eq!(warm_res.init_cut, cold_res.init_cut);
                assert_eq!(warm_res.best_cut, g.calculate_cut_bits(&warm_res.best_bits));
                assert_eq!(cold_res.best_cut, g.calculate_cut_bits(&cold_res.best_bits));
                assert_eq!(
                    mt_cold_res.best_cut,
                    g.calculate_cut_bits(&mt_cold_res.best_bits)
                );
                assert!(warm_res.best_cut >= warm_res.init_cut);
                assert!(warm_res.best_cut <= dec.upper_bound);
                assert!(cold_res.best_cut >= cold_res.init_cut);
                assert!(cold_res.best_cut <= dec.upper_bound);
                assert!(mt_cold_res.best_cut <= dec.upper_bound);
                assert_eq!(
                    warm_res.certified_optimal,
                    warm_res.best_cut == dec.upper_bound
                );

                if !warm_res.window_records.is_empty() && !cold_res.window_records.is_empty() {
                    assert_eq!(
                        warm_res.window_records[0].odd_faces,
                        cold_res.window_records[0].odd_faces
                    );
                    assert_eq!(
                        warm_res.window_records[0].repair_cost,
                        cold_res.window_records[0].repair_cost
                    );
                    assert_eq!(
                        warm_res.window_records[0].cut_after,
                        cold_res.window_records[0].cut_after
                    );
                }

                let mut prev = warm_res.init_cut;
                for rec in &warm_res.window_records {
                    assert_eq!(rec.cut_before, prev);
                    assert!(rec.cut_after >= rec.cut_before);
                    assert!(rec.cut_after <= dec.upper_bound);
                    prev = rec.cut_after;
                }
                assert_eq!(prev, warm_res.best_cut);

                let mut prev_cold = cold_res.init_cut;
                for rec in &cold_res.window_records {
                    assert_eq!(rec.cut_before, prev_cold);
                    assert!(rec.cut_after >= rec.cut_before);
                    assert!(rec.cut_after <= dec.upper_bound);
                    prev_cold = rec.cut_after;
                }
                assert_eq!(prev_cold, cold_res.best_cut);

                if cold_res.windows_run >= 2 {
                    tested_cold_serial_multi_window += 1;
                }

                let (dec_mt, repair_mt, torus_warm_mt) =
                    certify_torus_graph_with_options(&g, 1, seed, true, 2, true)
                        .unwrap()
                        .unwrap();
                assert_eq!(dec_mt.upper_bound, dec.upper_bound);
                if !dec_mt.has_direct_witness {
                    assert!(torus_warm_mt.is_some());
                    let mt_warm_res =
                        solve_kw_from_repair_with_warm(&g, &repair_mt, torus_warm_mt, 6, 2)
                            .unwrap();
                    let mt_ref_cold =
                        solve_kw_from_repair_with_warm(&g, &repair_mt, None, 6, 2).unwrap();
                    assert_eq!(mt_warm_res.upper_bound, dec_mt.upper_bound);
                    assert_eq!(mt_warm_res.init_cut, mt_ref_cold.init_cut);
                    assert_eq!(
                        mt_warm_res.best_cut,
                        g.calculate_cut_bits(&mt_warm_res.best_bits)
                    );
                    assert!(mt_warm_res.best_cut >= mt_warm_res.init_cut);
                    assert!(mt_warm_res.best_cut <= dec_mt.upper_bound);
                    if !mt_warm_res.window_records.is_empty()
                        && !mt_ref_cold.window_records.is_empty()
                    {
                        assert_eq!(
                            mt_warm_res.window_records[0].cut_after,
                            mt_ref_cold.window_records[0].cut_after
                        );
                        assert_eq!(
                            mt_warm_res.window_records[0].repair_cost,
                            mt_ref_cold.window_records[0].repair_cost
                        );
                    }
                    tested_mt_warm += 1;
                }

                if warm_res.windows_run >= 2 {
                    tested_multi_window += 1;
                    let grid = TorusWindowGrid::from_graph(&g).unwrap();
                    let topo = Topology::PlanarGrid2D {
                        width: (side - 1) as u32,
                        height: (side - 1) as u32,
                        boundary_mode: BoundaryMode::Free,
                    };
                    let cfg = SolverConfig {
                        parallel_threads: 1,
                        enable_dist1_prematch: true,
                        verify_certificate_debug: cfg!(debug_assertions),
                        ..SolverConfig::default()
                    };
                    let mut solver =
                        WarpBlossomSolver::new(topo, WeightMode::UnitWeight, cfg).unwrap();
                    let mut spins = project_mwpm_seam_spins(&repair, side / 2, side / 2);
                    let mut cur_warm: Option<WarmState> = None;
                    let mut prev_cut = g.calculate_cut_bits(&spins);
                    for win_idx in 0..3 {
                        let (ax, ay) = kw_window_anchor(side, side, win_idx);
                        let (wres, next_warm) = grid
                            .solve_window_with_warm(
                                &g,
                                &spins,
                                ax,
                                ay,
                                &mut solver,
                                cur_warm.take(),
                            )
                            .unwrap();
                        cur_warm = Some(next_warm);
                        assert!(wres.cut >= prev_cut);
                        assert!(wres.cut <= dec.upper_bound);
                        assert_eq!(wres.cut, g.calculate_cut_bits(&wres.spins));
                        prev_cut = wres.cut;
                        spins = wres.spins;
                    }
                    drop(cur_warm);
                    if tested_multi_window >= 2
                        && tested_cold_serial_multi_window >= 2
                        && tested_mt_warm >= 2
                    {
                        break;
                    }
                }
            }
        }
        assert!(tested_multi_window >= 2);
        assert!(tested_cold_serial_multi_window >= 2);
        assert!(tested_mt_warm >= 2);
    }

    #[test]
    fn from_repair_and_solve_window_packed_into_known_old_cut_parity() {
        let g = random_rect_torus(17, 19, 777);
        let (_dec, repair, _warm) =
            certify_torus_graph_with_options(&g, 1, 777, true, 1, false)
                .unwrap()
                .unwrap();

        let grid_g = TorusWindowGrid::from_graph(&g).unwrap();
        let grid_r = TorusWindowGrid::from_repair(&repair).unwrap();
        assert_eq!(grid_g.width(), grid_r.width());
        assert_eq!(grid_g.height(), grid_r.height());
        assert_eq!(grid_g.horiz_prefer_cut, grid_r.horiz_prefer_cut);
        assert_eq!(grid_g.vert_prefer_cut, grid_r.vert_prefer_cut);

        let w = repair.width();
        let h = repair.height();
        let dw = w - 1;
        let ih = h - 2;
        let topo = Topology::PlanarGrid2D {
            width: dw as u32,
            height: (h - 1) as u32,
            boundary_mode: BoundaryMode::Free,
        };
        let cfg = SolverConfig {
            parallel_threads: 1,
            enable_dist1_prematch: true,
            verify_certificate_debug: cfg!(debug_assertions),
            ..SolverConfig::default()
        };
        let mut solver_a = WarpBlossomSolver::new(topo, WeightMode::UnitWeight, cfg).unwrap();
        let mut solver_b = WarpBlossomSolver::new(topo, WeightMode::UnitWeight, cfg).unwrap();

        let mut spins_a = project_mwpm_seam_spins(&repair, w / 2, h / 2);
        let mut spins_b = spins_a.clone();
        let mut eff_a = vec![0u64; (dw * ih).div_ceil(64)];
        let mut eff_b = vec![0u64; (dw * ih).div_ceil(64)];
        let mut warm_a = None;
        let mut warm_b = None;
        let mut cur_cut = g.calculate_cut_bits(&spins_a);

        for win_idx in 0..3 {
            let (ax, ay) = kw_window_anchor(w, h, win_idx);
            let (step_a, next_a) = solve_window_packed_into(
                w,
                h,
                repair.prefer_cut_h(),
                repair.prefer_cut_v(),
                &mut spins_a,
                &mut eff_a,
                ax,
                ay,
                &mut solver_a,
                warm_a.take(),
                None,
            )
            .unwrap();
            let (step_b, next_b) = solve_window_packed_into(
                w,
                h,
                repair.prefer_cut_h(),
                repair.prefer_cut_v(),
                &mut spins_b,
                &mut eff_b,
                ax,
                ay,
                &mut solver_b,
                warm_b.take(),
                Some(cur_cut),
            )
            .unwrap();
            assert_eq!(step_a.anchor, step_b.anchor);
            assert_eq!(step_a.old_cut, step_b.old_cut);
            assert_eq!(step_a.cut, step_b.cut);
            assert_eq!(step_a.odd_faces, step_b.odd_faces);
            assert_eq!(step_a.repair_cost, step_b.repair_cost);
            assert_eq!(spins_a, spins_b);
            assert_eq!(step_b.cut, g.calculate_cut_bits(&spins_b));
            cur_cut = step_b.cut;
            warm_a = Some(next_a);
            warm_b = Some(next_b);
        }

        let mut bad_h = repair.prefer_cut_h().to_vec();
        bad_h.pop();
        let bad_len_repair = repair.clone().with_test_overrides(
            repair.width(),
            repair.height(),
            bad_h,
            repair.upper_bound(),
            repair.graph_id(),
            true,
        );
        assert!(TorusWindowGrid::from_repair(&bad_len_repair).is_err());

        let overflow_repair = repair.clone().with_test_overrides(
            usize::MAX,
            4,
            repair.prefer_cut_h().to_vec(),
            repair.upper_bound(),
            repair.graph_id(),
            true,
        );
        assert!(TorusWindowGrid::from_repair(&overflow_repair).is_err());

        let (n4, e4) = generate_torus_edges(TorusDim::D2, 4, 1).unwrap();
        let pos_edges: Vec<(u32, u32, i32)> = e4.into_iter().map(|(u, v, _)| (u, v, 1)).collect();
        let all_pos = Graph::from_edges(n4, pos_edges).unwrap();
        let (_, real_pos) = crate::torus_cert::certify_torus_graph(&all_pos, 1, 1, true)
            .unwrap()
            .unwrap();
        let forged_untrusted = real_pos.clone().with_test_overrides(
            4,
            4,
            vec![0xffff],
            0,
            all_pos.graph_id(),
            false,
        );
        assert!(solve_kw_from_repair_with_warm(&all_pos, &forged_untrusted, None, 0, 1).is_err());
        let forged_wrong_id = real_pos.clone().with_test_overrides(
            4,
            4,
            vec![0xffff],
            32,
            all_pos.graph_id().wrapping_add(1),
            true,
        );
        assert!(solve_kw_from_repair_with_warm(&all_pos, &forged_wrong_id, None, 0, 1).is_err());
        let forged_mismatch_bonds = real_pos.with_test_overrides(
            4,
            4,
            vec![0x0000],
            0,
            all_pos.graph_id(),
            true,
        );
        assert!(
            solve_kw_from_repair_with_warm(&all_pos, &forged_mismatch_bonds, None, 0, 1).is_err()
        );
    }
}

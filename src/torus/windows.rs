use super::certify::certify_torus_graph_with_options;
use super::matching::{project_mwpm_seam_spins, TorusMatchingRepair};
use super::packed::{
    apply_kw_window_matching, build_kw_window_defects_packed, cut_bits_packed, last_word_mask,
    write_kw_window_spins_packed,
};
#[cfg(test)]
use super::packed::set_bit;
use crate::graph::{detect_signed_torus_dimensions, extract_torus_prefer_cuts, Graph};
use serde::{Deserialize, Serialize};
use std::time::Instant;
use warpblossom::{
    BoundaryMode, SolverConfig, Topology, WarmState, WarpBlossomSolver, WeightMode,
    WindowPlacement,
};


#[derive(Debug, Clone)]
pub struct TorusWindowGrid {
    pub(super) graph_id: u64,
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) horiz_prefer_cut: Vec<u64>,
    pub(super) vert_prefer_cut: Vec<u64>,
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
pub(super) fn get_spin_bit(spins: &[u64], u: usize) -> bool {
    ((spins[u >> 6] >> (u & 63)) & 1) != 0
}

#[cfg(test)]
#[inline]
pub(super) fn set_spin_bit(spins: &mut [u64], u: usize, val: bool) {
    set_bit(spins, u, val);
}

pub(super) struct WindowSolveStep {
    pub(super) anchor: (usize, usize),
    pub(super) old_cut: i64,
    pub(super) cut: i64,
    pub(super) odd_faces: usize,
    pub(super) repair_cost: usize,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn solve_window_packed_into(
    w: usize,
    h: usize,
    horiz_prefer_cut: &[u64],
    vert_prefer_cut: &[u64],
    spins: &mut [u64],
    prefer_cut_eff_h: &mut [u64],
    face_odd: &mut [u64],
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
        face_odd,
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

    let repair_cost = apply_kw_window_matching(dw, &sol, prefer_cut_eff_h)?;
    drop(sol);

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
        let (horiz_prefer_cut, vert_prefer_cut, _) =
            extract_torus_prefer_cuts(graph, width, height)
                .ok_or_else(|| "graph is not a signed +-1 2D periodic torus".to_string())?;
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
        let dh = ih + 1;
        let mut prefer_cut_eff_h = vec![0u64; (dw * ih).div_ceil(64)];
        let mut face_odd = vec![0u64; (dw * dh).div_ceil(64)];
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
            &mut face_odd,
            x0,
            y0,
            solver,
            warm_state,
            None,
        )?;
        drop(prefer_cut_eff_h);
        drop(face_odd);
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
    let dh = ih + 1;
    let mut prefer_cut_eff_h = vec![0u64; (dw * ih).div_ceil(64)];
    let mut face_odd = vec![0u64; (dw * dh).div_ceil(64)];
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
            &mut face_odd,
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
    drop(face_odd);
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

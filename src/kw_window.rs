use crate::graph::{Adjacency, Graph, INDEX_MASK_U32, SIGN_BIT_U32};
use crate::torus_cert::{
    certify_torus_graph_with_options, detect_signed_torus_dimensions, project_mwpm_seam_spins,
    TorusMatchingRepair,
};
use serde::{Deserialize, Serialize};
use std::time::Instant;
use warpblossom::{
    BoundaryMode, NodeId, SolverConfig, Topology, WarmState, WarpBlossomSolver, WeightMode,
    WindowPlacement,
};

#[derive(Debug, Clone)]
pub struct TorusWindowGrid {
    width: usize,
    height: usize,
    horiz_prefer_cut: Vec<bool>,
    vert_prefer_cut: Vec<bool>,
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

#[inline]
fn get_spin_bit(spins: &[u64], u: usize) -> bool {
    ((spins[u >> 6] >> (u & 63)) & 1) != 0
}

#[inline]
fn set_spin_bit(spins: &mut [u64], u: usize, val: bool) {
    let mask = 1u64 << (u & 63);
    if val {
        spins[u >> 6] |= mask;
    } else {
        spins[u >> 6] &= !mask;
    }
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
        let mut horiz_prefer_cut = vec![false; n];
        let mut vert_prefer_cut = vec![false; n];
        for y in 0..height {
            let ny = (y + 1) % height;
            for x in 0..width {
                let nx = (x + 1) % width;
                let u = y * width + x;
                let right = y * width + nx;
                let down = ny * width + x;
                horiz_prefer_cut[u] = lookup_prefer_cut(&adj4[u], right)
                    .ok_or_else(|| format!("missing horizontal edge from vertex {}", u))?;
                vert_prefer_cut[u] = lookup_prefer_cut(&adj4[u], down)
                    .ok_or_else(|| format!("missing vertical edge from vertex {}", u))?;
            }
        }
        Ok(Self {
            width,
            height,
            horiz_prefer_cut,
            vert_prefer_cut,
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
        let w = self.width;
        let h = self.height;
        let n = w * h;
        assert_eq!(graph.num_nodes(), n);
        if spins.len() < graph.num_words() {
            return Err(format!(
                "spins word buffer too short: got {}, expected at least {}",
                spins.len(),
                graph.num_words()
            ));
        }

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

        let old_cut = graph.calculate_cut_bits(spins);

        let mut prefer_cut_eff_h = vec![false; dw * ih];
        let mut prefer_cut_eff_v = vec![false; iw * dh];
        let mut face_odd = vec![false; num_faces];

        for iy in 0..ih {
            let ty = (ay + 2 + iy) % h;
            let row_base = ty * w;
            for gx in 0..dw {
                let tx_left = (ax + 1 + gx) % w;
                let u_left = row_base + tx_left;
                let mut pref = self.horiz_prefer_cut[u_left];
                if gx == 0 {
                    pref ^= get_spin_bit(spins, u_left);
                } else if gx == iw {
                    let tx_right = (ax + 2 + gx) % w;
                    let u_right = row_base + tx_right;
                    pref ^= get_spin_bit(spins, u_right);
                }
                prefer_cut_eff_h[iy * dw + gx] = pref;
                if pref {
                    face_odd[iy * dw + gx] ^= true;
                    face_odd[(iy + 1) * dw + gx] ^= true;
                }
            }
        }

        for gy in 0..dh {
            let ty_top = (ay + 1 + gy) % h;
            let top_base = ty_top * w;
            let ty_bot = (ay + 2 + gy) % h;
            let bot_base = ty_bot * w;
            for ix in 0..iw {
                let tx = (ax + 2 + ix) % w;
                let u_top = top_base + tx;
                let mut pref = self.vert_prefer_cut[u_top];
                if gy == 0 {
                    pref ^= get_spin_bit(spins, u_top);
                } else if gy == ih {
                    let u_bot = bot_base + tx;
                    pref ^= get_spin_bit(spins, u_bot);
                }
                prefer_cut_eff_v[gy * iw + ix] = pref;
                if pref {
                    face_odd[gy * dw + ix] ^= true;
                    face_odd[gy * dw + ix + 1] ^= true;
                }
            }
        }

        let defect_count = face_odd.iter().filter(|&&odd| odd).count();
        let mut defects = Vec::with_capacity(defect_count);
        for (f, &odd) in face_odd.iter().enumerate() {
            if odd {
                defects.push(NodeId(f as u32));
            }
        }
        drop(face_odd);
        assert_eq!(defects.len() % 2, 0);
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

        let mut repaired_h = vec![false; dw * ih];
        let mut repaired_v = vec![false; iw * dh];

        for pair in &sol.pairs {
            let f1 = pair.u.index();
            let f2 = pair
                .v
                .ok_or_else(|| "unexpected virtual matching on open planar window".to_string())?
                .index();
            let mut x = f1 % dw;
            let mut y = f1 / dw;
            let x2 = f2 % dw;
            let y2 = f2 / dw;

            while x < x2 {
                repaired_v[y * iw + x] ^= true;
                x += 1;
            }
            while x > x2 {
                x -= 1;
                repaired_v[y * iw + x] ^= true;
            }
            while y < y2 {
                repaired_h[y * dw + x] ^= true;
                y += 1;
            }
            while y > y2 {
                y -= 1;
                repaired_h[y * dw + x] ^= true;
            }
        }
        let sol_total_weight = sol.total_weight;
        let sol_dual_objective_2x = sol.dual_objective_2x;
        drop(sol);

        let repair_cost = repaired_h.iter().filter(|&&b| b).count()
            + repaired_v.iter().filter(|&&b| b).count();
        let expected_dual = i64::try_from(repair_cost)
            .ok()
            .and_then(|c| c.checked_mul(2))
            .ok_or_else(|| "window repair size overflow".to_string())?;
        if repair_cost as u64 != sol_total_weight || sol_dual_objective_2x != expected_dual {
            return Err(format!(
                "planar window matching cost ({}) differs from solver dual bound ({})",
                expected_dual, sol_dual_objective_2x
            ));
        }

        for (dst, &r) in prefer_cut_eff_h.iter_mut().zip(&repaired_h) {
            *dst ^= r;
        }
        drop(repaired_h);
        for (dst, &r) in prefer_cut_eff_v.iter_mut().zip(&repaired_v) {
            *dst ^= r;
        }
        drop(repaired_v);
        let cut_eff_h = prefer_cut_eff_h;
        let cut_eff_v = prefer_cut_eff_v;

        let mut interior_spin = vec![0u8; iw * ih];
        for iy in 0..ih {
            let row_spin = iy * iw;
            let row_h = iy * dw;
            interior_spin[row_spin] = cut_eff_h[row_h] as u8;
            for ix in 1..iw {
                interior_spin[row_spin + ix] =
                    interior_spin[row_spin + ix - 1] ^ (cut_eff_h[row_h + ix] as u8);
            }
        }

        for iy in 0..ih {
            for gx in 0..dw {
                let left = if gx == 0 {
                    0u8
                } else {
                    interior_spin[iy * iw + gx - 1]
                };
                let right = if gx == iw {
                    0u8
                } else {
                    interior_spin[iy * iw + gx]
                };
                if ((left ^ right) != 0) != cut_eff_h[iy * dw + gx] {
                    return Err("reconstructed interior spins failed horizontal edge check".into());
                }
            }
        }
        drop(cut_eff_h);
        for gy in 0..dh {
            for ix in 0..iw {
                let top = if gy == 0 {
                    0u8
                } else {
                    interior_spin[(gy - 1) * iw + ix]
                };
                let bot = if gy == ih {
                    0u8
                } else {
                    interior_spin[gy * iw + ix]
                };
                if ((top ^ bot) != 0) != cut_eff_v[gy * iw + ix] {
                    return Err("reconstructed interior spins failed vertical edge check".into());
                }
            }
        }
        drop(cut_eff_v);

        let mut new_spins = spins[..graph.num_words()].to_vec();
        for iy in 0..ih {
            let ty = (ay + 2 + iy) % h;
            let row_base = ty * w;
            let spin_row = iy * iw;
            for ix in 0..iw {
                let tx = (ax + 2 + ix) % w;
                set_spin_bit(
                    &mut new_spins,
                    row_base + tx,
                    interior_spin[spin_row + ix] != 0,
                );
            }
        }
        drop(interior_spin);

        let new_cut = graph.calculate_cut_bits(&new_spins);
        if new_cut < old_cut {
            return Err(format!(
                "planar window decreased cut from {} to {}",
                old_cut, new_cut
            ));
        }

        Ok((
            WindowSolveResult {
                anchor: (ax, ay),
                old_cut,
                cut: new_cut,
                odd_faces,
                repair_cost,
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
    let w = repair.width;
    let h = repair.height;
    let u = repair.upper_bound;
    let direct = !repair.winding[0] && !repair.winding[1];
    let seam_x = w / 2;
    let seam_y = h / 2;

    if direct || kw_windows == 0 {
        cur_warm = None;
    }

    let mut cur_spins = project_mwpm_seam_spins(repair, seam_x, seam_y);
    let init_cut = graph.calculate_cut_bits(&cur_spins);
    assert!(init_cut <= u);

    if direct || init_cut == u || kw_windows == 0 {
        drop(cur_warm);
        return Ok(KwSolveResult {
            width: w,
            height: h,
            upper_bound: u,
            winding: repair.winding,
            init_cut,
            best_cut: init_cut,
            best_bits: cur_spins,
            certified_direct: direct,
            certified_optimal: init_cut == u,
            windows_run: 0,
            elapsed_s: t0.elapsed().as_secs_f64(),
            window_records: Vec::new(),
        });
    }

    let grid = TorusWindowGrid::from_graph(graph)?;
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

    let mut cur_cut = init_cut;
    let mut records = Vec::with_capacity(kw_windows);

    for win_idx in 0..kw_windows {
        let (ax, ay) = kw_window_anchor(w, h, win_idx);
        let tw = Instant::now();
        let cold_serial_win0 = win_idx == 0 && cur_warm.is_none() && threads <= 1;
        let (res, next_warm) = grid.solve_window_with_warm(
            graph,
            &cur_spins,
            ax,
            ay,
            &mut solver,
            cur_warm.take(),
        )?;
        let win_s = tw.elapsed().as_secs_f64();
        cur_warm = Some(next_warm);
        assert!(res.cut >= cur_cut);
        assert!(res.cut <= u);
        records.push(KwWindowRecord {
            window_idx: win_idx,
            anchor: res.anchor,
            cut_before: cur_cut,
            cut_after: res.cut,
            odd_faces: res.odd_faces,
            repair_cost: res.repair_cost,
            elapsed_s: win_s,
        });
        cur_cut = res.cut;
        cur_spins = res.spins;
        if cur_cut == u {
            break;
        }
        if cold_serial_win0 && win_idx + 1 < kw_windows {
            drop(solver);
            solver = WarpBlossomSolver::new(topo, WeightMode::UnitWeight, cfg)
                .map_err(|e| format!("warpblossom kw solver reinit failed: {}", e))?;
        }
    }
    drop(cur_warm);
    drop(solver);

    Ok(KwSolveResult {
        width: w,
        height: h,
        upper_bound: u,
        winding: repair.winding,
        init_cut,
        best_cut: cur_cut,
        best_bits: cur_spins,
        certified_direct: false,
        certified_optimal: cur_cut == u,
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
                if dec.first_witness.is_some() {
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
                if dec_mt.first_witness.is_none() {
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
                            .solve_window_with_warm(&g, &spins, ax, ay, &mut solver, cur_warm.take())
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
}

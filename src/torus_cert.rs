use crate::graph::{Adjacency, Graph, INDEX_MASK_U32, SIGN_BIT_U32};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use warpblossom::{NodeId, SolverConfig, Topology, WarmState, WarpBlossomSolver, WeightMode};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttemptResult {
    pub matching_cost: usize,
    pub winding: [bool; 2],
    pub cut: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecodeResult {
    pub width: usize,
    pub height: usize,
    pub odd_faces: usize,
    pub upper_bound: i64,
    pub attempts: Vec<AttemptResult>,
    pub first_feasible_try: Option<usize>,
    pub first_witness: Option<Vec<bool>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TorusMatchingRepair {
    pub width: usize,
    pub height: usize,
    pub prefer_cut: Vec<bool>,
    pub repaired: Vec<bool>,
    pub winding: [bool; 2],
    pub upper_bound: i64,
}

pub fn warm_start_seam_coords(
    width: usize,
    height: usize,
    winding: [bool; 2],
    idx: usize,
    n_warm: usize,
) -> (usize, usize) {
    if n_warm == 0 || width == 0 || height == 0 {
        return (0, 0);
    }
    match (winding[0], winding[1]) {
        (true, false) => ((idx * width) / n_warm, 0),
        (false, true) => (0, (idx * height) / n_warm),
        (true, true) => {
            let sx = (idx * width) / n_warm;
            let sy = ((((idx as f64) * 0.618_033_988_749_894_9).fract()) * (height as f64))
                as usize
                % height;
            (sx, sy)
        }
        (false, false) => (0, 0),
    }
}

pub fn project_mwpm_seam_spins(
    repair: &TorusMatchingRepair,
    seam_x: usize,
    seam_y: usize,
) -> Vec<u64> {
    let w = repair.width;
    let h = repair.height;
    let n = w * h;
    assert_eq!(repair.prefer_cut.len(), 2 * n);
    assert_eq!(repair.repaired.len(), 2 * n);
    if n == 0 {
        return Vec::new();
    }

    let cut_x = repair.winding[0];
    let cut_y = repair.winding[1];
    let sx = seam_x % w;
    let sy = seam_y % h;

    let mut visited = vec![false; n];
    let mut spin = vec![0u8; n];
    let mut queue = Vec::with_capacity(n);

    visited[0] = true;
    spin[0] = 0;
    queue.push(0usize);

    let mut head = 0usize;
    while head < queue.len() {
        let u = queue[head];
        head += 1;
        let y = u / w;
        let x = u % w;
        let su = spin[u];

        if !(cut_x && x == sx) {
            let v = y * w + (x + 1) % w;
            let e = 2 * u;
            let parity = (repair.prefer_cut[e] ^ repair.repaired[e]) as u8;
            if !visited[v] {
                visited[v] = true;
                spin[v] = su ^ parity;
                queue.push(v);
            } else {
                debug_assert_eq!(spin[v], su ^ parity);
            }
        }

        let lx = (x + w - 1) % w;
        if !(cut_x && lx == sx) {
            let v = y * w + lx;
            let e = 2 * v;
            let parity = (repair.prefer_cut[e] ^ repair.repaired[e]) as u8;
            if !visited[v] {
                visited[v] = true;
                spin[v] = su ^ parity;
                queue.push(v);
            } else {
                debug_assert_eq!(spin[v], su ^ parity);
            }
        }

        if !(cut_y && y == sy) {
            let v = ((y + 1) % h) * w + x;
            let e = 2 * u + 1;
            let parity = (repair.prefer_cut[e] ^ repair.repaired[e]) as u8;
            if !visited[v] {
                visited[v] = true;
                spin[v] = su ^ parity;
                queue.push(v);
            } else {
                debug_assert_eq!(spin[v], su ^ parity);
            }
        }

        let uy = (y + h - 1) % h;
        if !(cut_y && uy == sy) {
            let v = uy * w + x;
            let e = 2 * v + 1;
            let parity = (repair.prefer_cut[e] ^ repair.repaired[e]) as u8;
            if !visited[v] {
                visited[v] = true;
                spin[v] = su ^ parity;
                queue.push(v);
            } else {
                debug_assert_eq!(spin[v], su ^ parity);
            }
        }
    }

    debug_assert_eq!(queue.len(), n);

    let num_words = n.div_ceil(64);
    let mut bits = vec![0u64; num_words];
    for (u, &s) in spin.iter().enumerate() {
        if s != 0 {
            bits[u >> 6] |= 1u64 << (u & 63);
        }
    }
    bits
}

struct GridEdge {
    dual: (usize, usize),
    prefer_cut: bool,
}

struct Grid {
    width: usize,
    height: usize,
    edges: Vec<GridEdge>,
    defects: Vec<usize>,
    positive: i64,
}

fn score_edges(original: &[(u32, u32, i32)], spins: &[bool]) -> i64 {
    original
        .iter()
        .filter(|&&(u, v, _)| spins[u as usize] != spins[v as usize])
        .map(|&(_, _, w)| i64::from(w))
        .sum()
}

fn lookup_weight(adj: &[u32; 4], wts: &[i8; 4], target: usize) -> Option<i8> {
    let t = target as u32;
    for i in 0..4 {
        if adj[i] == t {
            return Some(wts[i]);
        }
    }
    None
}

pub fn detect_signed_torus_dimensions(graph: &Graph) -> Option<(usize, usize)> {
    if graph.has_fields() {
        return None;
    }
    let n = graph.num_nodes();
    if n < 9 || n > u32::MAX as usize || !graph.unit_weights() {
        return None;
    }
    let Adjacency::UnitDeg4(adj4) = graph.adj() else {
        return None;
    };
    if n.checked_mul(2) != Some(graph.num_edges()) {
        return None;
    }
    let mut candidates = [0u32; 4];
    for (dst, &src) in candidates.iter_mut().zip(adj4[0].iter()) {
        *dst = src & INDEX_MASK_U32;
    }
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
        let matches = (0..n).all(|u| {
            let y = u / width;
            let x = u % width;
            let right = (y * width + (x + 1) % width) as u32;
            let down = (((y + 1) % height) * width + x) as u32;
            let row = adj4[u];
            let has_right = row.iter().any(|&e| (e & INDEX_MASK_U32) == right);
            let has_down = row.iter().any(|&e| (e & INDEX_MASK_U32) == down);
            has_right && has_down
        });
        if matches {
            return Some((width, height));
        }
    }
    None
}

impl Grid {
    fn from_graph(graph: &Graph) -> Option<Self> {
        let (width, height) = detect_signed_torus_dimensions(graph)?;
        let n = graph.num_nodes();
        let Adjacency::UnitDeg4(adj4) = graph.adj() else {
            return None;
        };
        let mut adj = vec![[0u32; 4]; n];
        let mut wts = vec![[0i8; 4]; n];
        for (u, &row) in adj4.iter().enumerate() {
            for (k, &entry) in row.iter().enumerate() {
                adj[u][k] = entry & INDEX_MASK_U32;
                wts[u][k] = if (entry & SIGN_BIT_U32) != 0 {
                    -1i8
                } else {
                    1i8
                };
            }
        }
        Self::with_dims(n, width, height, &adj, &wts)
    }

    fn with_dims(
        n: usize,
        width: usize,
        height: usize,
        adj: &[[u32; 4]],
        wts: &[[i8; 4]],
    ) -> Option<Self> {
        let mut edges = Vec::with_capacity(2 * n);
        let mut odd = vec![false; n];
        let mut positive = 0i64;
        for u in 0..n {
            let (y, x) = (u / width, u % width);
            let right = y * width + (x + 1) % width;
            let down = ((y + 1) % height) * width + x;
            let above = ((y + height - 1) % height) * width + x;
            let left = y * width + (x + width - 1) % width;
            for (v, adjacent_face) in [(right, above), (down, left)] {
                let prefer_cut = lookup_weight(&adj[u], &wts[u], v)? == 1;
                if prefer_cut {
                    positive += 1;
                    odd[u] ^= true;
                    odd[adjacent_face] ^= true;
                }
                edges.push(GridEdge {
                    dual: (u, adjacent_face),
                    prefer_cut,
                });
            }
        }
        let defect_count = odd.iter().filter(|&&set| set).count();
        let mut defects = Vec::with_capacity(defect_count);
        for (face, &set) in odd.iter().enumerate() {
            if set {
                defects.push(face);
            }
        }
        Some(Self {
            width,
            height,
            edges,
            defects,
            positive,
        })
    }

    fn minimum_repair(
        &self,
        shift: (usize, usize),
        threads: usize,
        keep_warm_state: bool,
    ) -> Result<(Vec<bool>, Option<WarmState>), String> {
        let w = self.width;
        let h = self.height;
        let n = w * h;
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
            return Ok((vec![false; self.edges.len()], warm_opt));
        }

        let mut shifted_defects: Vec<NodeId> = Vec::with_capacity(self.defects.len());
        if native_coords {
            for &f in &self.defects {
                shifted_defects.push(NodeId(f as u32));
            }
        } else {
            for &f in &self.defects {
                let fx = (f % w + sx) % w;
                let fy = (f / w + sy) % h;
                shifted_defects.push(NodeId((fy * w + fx) as u32));
            }
            shifted_defects.sort_unstable();
        }

        let (sol, warm_opt) = {
            let mut solver = WarpBlossomSolver::new(topo, WeightMode::UnitWeight, cfg)
                .map_err(|e| format!("warpblossom init failed: {}", e))?;
            if keep_warm_state && native_coords {
                let (sol, warm) = solver
                    .solve_with_warm_state(&shifted_defects, None)
                    .map_err(|e| format!("warpblossom torus solve failed: {}", e))?;
                (sol, Some(warm))
            } else {
                let sol = solver
                    .solve(&shifted_defects, None)
                    .map_err(|e| format!("warpblossom torus solve failed: {}", e))?;
                (sol, None)
            }
        };
        drop(shifted_defects);

        let mut repaired = vec![false; self.edges.len()];
        for pair in &sol.pairs {
            let u_s = pair.u.index();
            let v_s = pair
                .v
                .ok_or_else(|| "unexpected virtual matching on closed torus".to_string())?
                .index();
            let mut x = (u_s % w + w - sx) % w;
            let mut y = (u_s / w + h - sy) % h;
            let x2 = (v_s % w + w - sx) % w;
            let y2 = (v_s / w + h - sy) % h;

            let dx_fwd = (x2 + w - x) % w;
            let dx_bwd = (x + w - x2) % w;
            if dx_fwd <= dx_bwd {
                for _ in 0..dx_fwd {
                    x = (x + 1) % w;
                    repaired[2 * (y * w + x) + 1] ^= true;
                }
            } else {
                for _ in 0..dx_bwd {
                    repaired[2 * (y * w + x) + 1] ^= true;
                    x = (x + w - 1) % w;
                }
            }

            let dy_fwd = (y2 + h - y) % h;
            let dy_bwd = (y + h - y2) % h;
            if dy_fwd <= dy_bwd {
                for _ in 0..dy_fwd {
                    y = (y + 1) % h;
                    repaired[2 * (y * w + x)] ^= true;
                }
            } else {
                for _ in 0..dy_bwd {
                    repaired[2 * (y * w + x)] ^= true;
                    y = (y + h - 1) % h;
                }
            }
        }
        let sol_total_weight = sol.total_weight;
        let sol_dual_objective_2x = sol.dual_objective_2x;
        drop(sol);

        let repair_cost = repaired.iter().filter(|&&b| b).count();
        let expected_dual = i64::try_from(repair_cost)
            .ok()
            .and_then(|len| len.checked_mul(2))
            .ok_or_else(|| "matching repair size overflow".to_string())?;
        if repair_cost as u64 != sol_total_weight || sol_dual_objective_2x != expected_dual {
            return Err("matching cost differs from the solver dual bound".into());
        }
        Ok((repaired, warm_opt))
    }

    fn candidate(
        &self,
        repair: &[bool],
        original: &[(u32, u32, i32)],
    ) -> Result<(AttemptResult, Option<Vec<bool>>), String> {
        if repair.len() != self.edges.len() {
            return Err("wrong number of repair edges".into());
        }
        let n = self.width * self.height;
        let cost = repair.iter().filter(|&&b| b).count();
        let cut_edges: Vec<bool> = self
            .edges
            .iter()
            .zip(repair)
            .map(|(edge, &failed)| edge.prefer_cut ^ failed)
            .collect();
        let mut face_parity = vec![false; n];
        for (edge, &crosses) in self.edges.iter().zip(&cut_edges) {
            if crosses {
                face_parity[edge.dual.0] ^= true;
                face_parity[edge.dual.1] ^= true;
            }
        }
        if face_parity.contains(&true) {
            return Err("matching failed a face parity check".into());
        }
        drop(face_parity);
        let horizontal = (0..self.width).fold(false, |parity, x| parity ^ cut_edges[2 * x]);
        let vertical = (0..self.height).fold(false, |parity, y| {
            parity ^ cut_edges[2 * y * self.width + 1]
        });
        let mut result = AttemptResult {
            matching_cost: cost,
            winding: [horizontal, vertical],
            cut: None,
        };
        if horizontal || vertical {
            return Ok((result, None));
        }

        let mut spins = vec![false; n];
        for u in 1..n {
            let (parent, direction) = if u % self.width == 0 {
                (u - self.width, 1)
            } else {
                (u - 1, 0)
            };
            spins[u] = spins[parent] ^ cut_edges[2 * parent + direction];
        }
        for u in 0..n {
            let (y, x) = (u / self.width, u % self.width);
            let right = y * self.width + (x + 1) % self.width;
            let down = ((y + 1) % self.height) * self.width + x;
            if cut_edges[2 * u] != (spins[u] ^ spins[right])
                || cut_edges[2 * u + 1] != (spins[u] ^ spins[down])
            {
                return Err("reconstructed cut differs from matching".into());
            }
        }
        let cut_val = score_edges(original, &spins);
        if cut_val != self.positive - cost as i64 {
            return Err("original-edge score differs from repair cost".into());
        }
        result.cut = Some(cut_val);
        Ok((result, Some(spins)))
    }
}

pub fn certify_torus_graph_with_options(
    graph: &Graph,
    attempts: usize,
    seed: u64,
    stop_on_first: bool,
    threads: usize,
    keep_warm_state: bool,
) -> Result<Option<(DecodeResult, TorusMatchingRepair, Option<WarmState>)>, String> {
    if attempts == 0 {
        return Err("certify attempts must be >= 1".into());
    }
    let Some(grid) = Grid::from_graph(graph) else {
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
        first_witness: None,
    };
    let mut last_repair = Vec::new();
    let mut last_winding = [false, false];
    let mut last_warm: Option<WarmState> = None;

    for index in 0..attempts {
        let shift = if index == 0 {
            (0usize, 0usize)
        } else {
            (
                rng.random_range(0..grid.width),
                rng.random_range(0..grid.height),
            )
        };
        drop(std::mem::take(&mut last_repair));
        let want_warm = keep_warm_state
            && index == 0
            && attempts == 1
            && grid.width >= 4
            && grid.height >= 4;
        let (repair, warm_opt) = grid.minimum_repair(shift, threads, want_warm)?;
        let (attempt, witness) = grid.candidate(&repair, graph.edges())?;
        let upper = grid.positive - attempt.matching_cost as i64;
        if index > 0 && upper != result.upper_bound {
            return Err("matching upper bound changed across attempts".into());
        }
        result.upper_bound = upper;
        last_winding = attempt.winding;
        last_repair = repair;
        result.attempts.push(attempt);
        if result.first_witness.is_none() && witness.is_some() {
            result.first_feasible_try = Some(index + 1);
            result.first_witness = witness;
            drop(warm_opt);
            last_warm = None;
            if stop_on_first {
                break;
            }
        } else if result.first_witness.is_none() {
            last_warm = warm_opt;
        } else {
            drop(warm_opt);
            last_warm = None;
        }
    }

    let prefer_cut: Vec<bool> = grid.edges.iter().map(|e| e.prefer_cut).collect();
    let repair_info = TorusMatchingRepair {
        width: grid.width,
        height: grid.height,
        prefer_cut,
        repaired: last_repair,
        winding: last_winding,
        upper_bound: result.upper_bound,
    };
    Ok(Some((result, repair_info, last_warm)))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{generate_torus_edges, TorusDim};

    fn small_torus_graph(signs: u32) -> Graph {
        let mut edges = Vec::new();
        for u in 0..9usize {
            let (y, x) = (u / 3, u % 3);
            for v in [3 * y + (x + 1) % 3, 3 * ((y + 1) % 3) + x] {
                let w = if signs & (1 << edges.len()) == 0 {
                    -1i32
                } else {
                    1i32
                };
                let (a, b) = if u < v { (u as u32, v as u32) } else { (v as u32, u as u32) };
                edges.push((a, b, w));
            }
        }
        Graph::from_edges(9, edges).unwrap()
    }

    #[test]
    fn certifier_matches_exact_enumeration_on_3x3_tori() {
        for signs in [0u32, 1, 0x15555, 0x295e, 0x37a94, 0x3ffff] {
            let g = small_torus_graph(signs);
            let mut raw_edges = Vec::new();
            for u in 0..9usize {
                let (y, x) = (u / 3, u % 3);
                for v in [3 * y + (x + 1) % 3, 3 * ((y + 1) % 3) + x] {
                    let w = if signs & (1 << raw_edges.len()) == 0 {
                        -1i8
                    } else {
                        1i8
                    };
                    raw_edges.push((u, v, w));
                }
            }
            let mut best = [i64::MIN; 4];
            for spins in (0u32..512).step_by(2) {
                for (twists, slot) in best.iter_mut().enumerate() {
                    let cut: i64 = raw_edges
                        .iter()
                        .enumerate()
                        .filter(|&(e, &(u, v, _))| {
                            let wrap_x = e % 2 == 0 && u % 3 == 2 && (twists & 1) != 0;
                            let wrap_y = e % 2 == 1 && u / 3 == 2 && (twists & 2) != 0;
                            ((((spins >> u) ^ (spins >> v)) & 1) != 0) ^ wrap_x ^ wrap_y
                        })
                        .map(|(_, &(_, _, w))| i64::from(w))
                        .sum();
                    *slot = (*slot).max(cut);
                }
            }
            let (dec, repair) = certify_torus_graph(&g, 4, 0, false).unwrap().unwrap();
            assert_eq!(dec.upper_bound, *best.iter().max().unwrap());
            let projected = project_mwpm_seam_spins(&repair, 1, 2);
            let proj_cut = g.calculate_cut_bits(&projected);
            assert!(proj_cut <= dec.upper_bound);
            assert!(proj_cut >= dec.upper_bound - 2 * ((repair.width + repair.height) as i64));
            if !repair.winding[0] && !repair.winding[1] {
                assert_eq!(proj_cut, dec.upper_bound);
            }
        }
    }

    #[test]
    fn certifier_returns_none_for_3d_torus() {
        let (n, edges) = generate_torus_edges(TorusDim::D3, 4, 9).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        assert!(certify_torus_graph(&g, 1, 0, true).unwrap().is_none());
    }

    #[test]
    fn certifier_returns_none_for_2d_torus_with_fields() {
        let (n, edges) = generate_torus_edges(TorusDim::D2, 4, 9).unwrap();
        let mut fields = vec![0i32; n];
        fields[0] = 1;
        let g = Graph::from_edges_and_fields(n, edges, fields).unwrap();
        assert!(detect_signed_torus_dimensions(&g).is_none());
        assert!(certify_torus_graph(&g, 1, 0, true).unwrap().is_none());
    }

    #[test]
    fn certify_torus_graph_with_options_warm_state_consistency_across_attempts() {
        use crate::kw_window::solve_kw_from_repair_with_warm;

        let mut saw_direct_single = false;
        let mut saw_nonzero_single = false;
        let mut saw_multi_found = false;
        let mut saw_multi_unfound = false;

        for seed in 1u64..=64 {
            let (n, edges) = generate_torus_edges(TorusDim::D2, 16, seed).unwrap();
            let g = Graph::from_edges(n, edges).unwrap();

            let (d1_nowarm, _r1_nowarm, w1_nowarm) =
                certify_torus_graph_with_options(&g, 1, seed, true, 1, false)
                    .unwrap()
                    .unwrap();
            assert!(w1_nowarm.is_none());

            let (d1, r1, w1) = certify_torus_graph_with_options(&g, 1, seed, true, 1, true)
                .unwrap()
                .unwrap();
            assert_eq!(d1.upper_bound, d1_nowarm.upper_bound);
            if d1.first_witness.is_some() {
                assert!(w1.is_none());
                assert!(!r1.winding[0] && !r1.winding[1]);
                saw_direct_single = true;
            } else {
                assert!(w1.is_some());
                assert!(r1.winding[0] || r1.winding[1]);
                let kw_warm = solve_kw_from_repair_with_warm(&g, &r1, w1, 4, 1).unwrap();
                let kw_cold = solve_kw_from_repair_with_warm(&g, &r1, None, 4, 1).unwrap();
                assert_eq!(kw_warm.upper_bound, d1.upper_bound);
                assert_eq!(kw_warm.init_cut, kw_cold.init_cut);
                assert_eq!(kw_warm.best_cut, g.calculate_cut_bits(&kw_warm.best_bits));
                assert!(kw_warm.best_cut <= d1.upper_bound);
                if !kw_warm.window_records.is_empty() && !kw_cold.window_records.is_empty() {
                    assert_eq!(
                        kw_warm.window_records[0].cut_after,
                        kw_cold.window_records[0].cut_after
                    );
                    assert_eq!(
                        kw_warm.window_records[0].repair_cost,
                        kw_cold.window_records[0].repair_cost
                    );
                }
                saw_nonzero_single = true;
            }

            let (dm, rm, wm) = certify_torus_graph_with_options(&g, 4, seed, true, 1, true)
                .unwrap()
                .unwrap();
            assert!(wm.is_none());
            assert_eq!(dm.upper_bound, d1.upper_bound);
            if dm.first_witness.is_some() {
                saw_multi_found = true;
            } else {
                assert_eq!(dm.attempts.len(), 4);
                let kw_multi = solve_kw_from_repair_with_warm(&g, &rm, wm, 4, 1).unwrap();
                assert_eq!(kw_multi.upper_bound, dm.upper_bound);
                assert_eq!(kw_multi.best_cut, g.calculate_cut_bits(&kw_multi.best_bits));
                assert!(kw_multi.best_cut >= kw_multi.init_cut);
                assert!(kw_multi.best_cut <= dm.upper_bound);
                saw_multi_unfound = true;
            }

            let (dm_all, _rm_all, wm_all) =
                certify_torus_graph_with_options(&g, 3, seed, false, 1, true)
                    .unwrap()
                    .unwrap();
            assert!(wm_all.is_none());
            assert_eq!(dm_all.attempts.len(), 3);
            assert_eq!(dm_all.upper_bound, d1.upper_bound);

            if saw_direct_single && saw_nonzero_single && saw_multi_found && saw_multi_unfound {
                break;
            }
        }

        assert!(saw_direct_single);
        assert!(saw_nonzero_single);
        assert!(saw_multi_found);
        assert!(saw_multi_unfound);

        let (n, edges) = generate_torus_edges(TorusDim::D2, 4, 1).unwrap();
        let g = Graph::from_edges(n, edges).unwrap();
        assert!(certify_torus_graph_with_options(&g, 0, 1, true, 1, true).is_err());

        let mut saw_small_nonzero = false;
        for signs in [0u32, 1, 0x15555, 0x295e, 0x37a94, 0x3ffff] {
            let g3 = small_torus_graph(signs);
            let (d3, _r3, w3) = certify_torus_graph_with_options(&g3, 1, 0, true, 1, true)
                .unwrap()
                .unwrap();
            assert!(w3.is_none());
            if d3.first_witness.is_none() {
                saw_small_nonzero = true;
            }
        }
        assert!(saw_small_nonzero);
    }
}

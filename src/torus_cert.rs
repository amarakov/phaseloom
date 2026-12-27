use crate::graph::{Adjacency, Graph, INDEX_MASK_U32, SIGN_BIT_U32};
use fusion_blossom::dual_module::{DualModuleImpl, DualModuleInterfacePtr, DualNodeClass};
use fusion_blossom::dual_module_serial::DualModuleSerial;
use fusion_blossom::primal_module::PrimalModuleImpl;
use fusion_blossom::primal_module_serial::PrimalModuleSerialPtr;
use fusion_blossom::util::{SolverInitializer, SyndromePattern, VertexIndex};
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

const MWPM_STACK_BYTES: usize = 64 * 1024 * 1024;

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
        let defects = odd
            .iter()
            .enumerate()
            .filter_map(|(face, &set)| set.then_some(face))
            .collect();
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
        order: &[usize],
        face_labels: &[usize],
        defects: &[usize],
    ) -> Result<Vec<bool>, String> {
        let n = self.width * self.height;
        let mut repaired = vec![false; self.edges.len()];
        if defects.is_empty() {
            return Ok(repaired);
        }
        if n > (i32::MAX as usize) / 4 {
            return Err(format!(
                "torus vertex count {} exceeds fusion-blossom i32 weight/index guard",
                n
            ));
        }

        let weighted_edges: Vec<(VertexIndex, VertexIndex, i32)> = order
            .iter()
            .map(|&e| {
                let (u, v) = self.edges[e].dual;
                (face_labels[u] as VertexIndex, face_labels[v] as VertexIndex, 2)
            })
            .collect();
        let mut labeled_defects: Vec<VertexIndex> = defects
            .iter()
            .map(|&f| face_labels[f] as VertexIndex)
            .collect();
        labeled_defects.sort_unstable();

        let mut inv_face_labels = vec![0usize; n];
        for (orig_face, &label) in face_labels.iter().enumerate() {
            inv_face_labels[label] = orig_face;
        }

        let handle = std::thread::Builder::new()
            .name("torus-mwpm".into())
            .stack_size(MWPM_STACK_BYTES)
            .spawn(move || -> Result<(i32, Vec<(usize, usize)>), String> {
                let initializer = SolverInitializer {
                    vertex_num: n as VertexIndex,
                    weighted_edges,
                    virtual_vertices: vec![],
                };
                let mut dual_module = DualModuleSerial::new_empty(&initializer);
                let mut primal_module = PrimalModuleSerialPtr::new_empty(&initializer);
                let interface_ptr = DualModuleInterfacePtr::new_empty();
                let syndrome = SyndromePattern::new_vertices(labeled_defects);
                primal_module.solve(&interface_ptr, &syndrome, &mut dual_module);
                let pm = primal_module.perfect_matching(&interface_ptr, &mut dual_module);
                if !pm.virtual_matchings.is_empty() {
                    return Err("unexpected virtual matching on closed torus".into());
                }
                let dual_sum = interface_ptr.sum_dual_variables();
                let mut pairs = Vec::with_capacity(pm.peer_matchings.len());
                for (ptr_1, ptr_2) in &pm.peer_matchings {
                    let a_lbl = match &ptr_1.read_recursive().class {
                        DualNodeClass::DefectVertex { defect_index } => *defect_index as usize,
                        _ => return Err("matched node is not a defect vertex".into()),
                    };
                    let b_lbl = match &ptr_2.read_recursive().class {
                        DualNodeClass::DefectVertex { defect_index } => *defect_index as usize,
                        _ => return Err("matched node is not a defect vertex".into()),
                    };
                    pairs.push((inv_face_labels[a_lbl], inv_face_labels[b_lbl]));
                }
                Ok((dual_sum, pairs))
            })
            .map_err(|e| format!("failed to spawn torus-mwpm worker thread: {}", e))?;

        let (dual_sum, pairs) = handle
            .join()
            .map_err(|_| "torus-mwpm worker thread panicked".to_string())??;

        let w = self.width;
        let h = self.height;
        for (f1, f2) in pairs {
            let (mut y, mut x) = (f1 / w, f1 % w);
            let (y2, x2) = (f2 / w, f2 % w);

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

        let repair_cost = repaired.iter().filter(|&&b| b).count();
        let expected_dual = i64::try_from(repair_cost)
            .ok()
            .and_then(|len| len.checked_mul(2))
            .ok_or_else(|| "matching repair size overflow".to_string())?;
        if i64::from(dual_sum) != expected_dual {
            return Err("matching cost differs from the solver dual bound".into());
        }
        Ok(repaired)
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

pub fn certify_torus_graph(
    graph: &Graph,
    attempts: usize,
    seed: u64,
    stop_on_first: bool,
) -> Result<Option<(DecodeResult, TorusMatchingRepair)>, String> {
    if attempts == 0 {
        return Err("certify attempts must be >= 1".into());
    }
    let Some(grid) = Grid::from_graph(graph) else {
        return Ok(None);
    };
    let n = grid.width * grid.height;
    let mut order: Vec<usize> = (0..grid.edges.len()).collect();
    let mut face_labels: Vec<usize> = (0..n).collect();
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

    for index in 0..attempts {
        if index > 0 {
            order.shuffle(&mut rng);
            face_labels.shuffle(&mut rng);
        }
        let repair = grid.minimum_repair(&order, &face_labels, &grid.defects)?;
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
            if stop_on_first {
                break;
            }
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
    Ok(Some((result, repair_info)))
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
}

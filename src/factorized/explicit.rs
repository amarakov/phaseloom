use super::candidate::FactorizedEnergy;
use super::model::FactorizedIsing;

#[derive(Debug, Clone)]
pub struct ExplicitIsingQubo {
    pub num_vars: usize,
    pub edges: Vec<(u32, u32, f64)>,
    pub fields: Vec<f64>,
    pub const_offset: f64,
}

impl ExplicitIsingQubo {
    pub fn from_graph(graph: &crate::graph::Graph) -> Self {
        let num_vars = graph.num_nodes();
        let edges = graph
            .edges()
            .iter()
            .map(|&(u, v, w)| (u, v, w as f64))
            .collect();
        let mut fields = vec![0.0f64; num_vars];
        for (i, &h) in graph.fields().iter().enumerate() {
            fields[i] = -(h as f64);
        }
        Self {
            num_vars,
            edges,
            fields,
            const_offset: 0.0,
        }
    }

    pub fn eval_binary(&self, x: &[u8]) -> f64 {
        assert_eq!(x.len(), self.num_vars);
        let mut e = self.const_offset;
        for &(u, v, w) in &self.edges {
            let su = if x[u as usize] != 0 { 1.0 } else { -1.0 };
            let sv = if x[v as usize] != 0 { 1.0 } else { -1.0 };
            e += w * su * sv;
        }
        for (i, &h) in self.fields.iter().enumerate() {
            let si = if x[i] != 0 { 1.0 } else { -1.0 };
            e -= h * si;
        }
        e
    }

    #[inline]
    pub fn eval_binary_energy(&self, x: &[u8]) -> FactorizedEnergy {
        FactorizedEnergy(self.eval_binary(x))
    }

    pub fn local_field_s1(&self, u: &[[f64; 2]], i: usize) -> [f64; 2] {
        assert_eq!(u.len(), self.num_vars);
        assert!(i < self.num_vars);
        let mut f = [self.fields[i], 0.0];
        let target = i as u32;
        for &(a, b, w) in &self.edges {
            if a == target {
                let nb = u[b as usize];
                f[0] -= w * nb[0];
                f[1] -= w * nb[1];
            } else if b == target {
                let nb = u[a as usize];
                f[0] -= w * nb[0];
                f[1] -= w * nb[1];
            }
        }
        f
    }

    pub fn local_field_s3(&self, q: &[[f64; 4]], i: usize) -> [f64; 4] {
        assert_eq!(q.len(), self.num_vars);
        assert!(i < self.num_vars);
        let mut f = [self.fields[i], 0.0, 0.0, 0.0];
        let target = i as u32;
        for &(a, b, w) in &self.edges {
            if a == target {
                let nb = q[b as usize];
                for c in 0..4 {
                    f[c] -= w * nb[c];
                }
            } else if b == target {
                let nb = q[a as usize];
                for c in 0..4 {
                    f[c] -= w * nb[c];
                }
            }
        }
        f
    }
}


impl FactorizedIsing {
    pub fn to_explicit_ising_qubo(&self) -> ExplicitIsingQubo {
        let n = self.num_vars;
        let mut row_entries: Vec<Vec<(u32, f64)>> = vec![Vec::new(); self.num_meas];
        for col in 0..n {
            let lo = self.col_offsets[col] as usize;
            let hi = self.col_offsets[col + 1] as usize;
            for idx in lo..hi {
                row_entries[self.row_idx[idx] as usize].push((col as u32, self.values[idx]));
            }
        }

        let mut raw_pairs: Vec<(u32, u32, f64)> = Vec::new();
        let scale = 0.25 * self.mu * self.mu;
        for entries in &row_entries {
            let k = entries.len();
            for p in 0..k {
                let (u, au) = entries[p];
                for &(v, av) in entries.iter().take(k).skip(p + 1) {
                    let (a, b) = if u < v { (u, v) } else { (v, u) };
                    raw_pairs.push((a, b, scale * au * av));
                }
            }
        }
        for &(u, v, w) in &self.reg_edges {
            raw_pairs.push((u, v, -0.5 * w));
        }
        raw_pairs.sort_unstable_by(|x, y| x.0.cmp(&y.0).then_with(|| x.1.cmp(&y.1)));

        let mut edges: Vec<(u32, u32, f64)> = Vec::new();
        for (u, v, w) in raw_pairs {
            if let Some(last) = edges.last_mut() {
                if last.0 == u && last.1 == v {
                    last.2 += w;
                    continue;
                }
            }
            edges.push((u, v, w));
        }
        edges.retain(|&(_, _, w)| w.abs() > 0.0);

        ExplicitIsingQubo {
            num_vars: n,
            edges,
            fields: self.ising_field.clone(),
            const_offset: self.ising_const,
        }
    }
}

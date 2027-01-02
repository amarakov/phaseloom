use crate::graph::{Adjacency, Graph, VertexColoring, INDEX_MASK_U32};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum S3RetractionMode {
    #[default]
    Cayley,
    Projective,
}

impl S3RetractionMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "cayley" => Ok(Self::Cayley),
            "projective" | "proj" => Ok(Self::Projective),
            other => Err(format!(
                "invalid S3 retraction mode '{}': expected cayley or projective",
                other
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cayley => "cayley",
            Self::Projective => "projective",
        }
    }
}

#[derive(Debug, Clone)]
pub(super) enum S3ColorStorage {
    UnitDeg4 {
        colors: Vec<(Vec<u32>, Vec<[u32; 4]>)>,
    },
    UnitDeg4Ref {
        num_colors: usize,
    },
    Csr {
        colors: Vec<Vec<u32>>,
        offsets: Vec<u32>,
        nbr_idx: Vec<u32>,
        nbr_w: Vec<i32>,
        fields: Vec<i32>,
    },
    CsrRef {
        num_colors: usize,
        num_half_edges: usize,
    },
}

pub(super) enum S3ExtRef<'a> {
    None,
    UnitDeg4 {
        coloring: &'a VertexColoring,
        adj4: &'a [[u32; 4]],
    },
    Csr {
        coloring: &'a VertexColoring,
        offsets: &'a [u32],
        nbr_idx: &'a [u32],
        nbr_w: &'a [i32],
        fields: &'a [i32],
    },
}

#[derive(Debug, Clone)]
pub struct S3ColorGraph {
    pub(super) graph_id: u64,
    pub(super) num_nodes: usize,
    pub(super) storage: S3ColorStorage,
}

impl S3ColorGraph {
    pub fn from_graph(graph: &Graph, coloring: &VertexColoring) -> Self {
        Self::from_graph_inner(graph, coloring, false)
    }

    pub fn from_graph_ref(graph: &Graph, coloring: &VertexColoring) -> Self {
        Self::from_graph_inner(graph, coloring, true)
    }

    fn from_graph_inner(graph: &Graph, coloring: &VertexColoring, borrow_graph: bool) -> Self {
        let n = graph.num_nodes();
        assert_eq!(coloring.graph_id(), graph.graph_id());
        assert_eq!(coloring.num_nodes(), n);
        let storage = match graph.adj() {
            Adjacency::UnitDeg4(adj4) => {
                assert_eq!(adj4.len(), n);
                if borrow_graph {
                    for row in adj4 {
                        for &entry in row {
                            assert!(((entry & INDEX_MASK_U32) as usize) < n);
                        }
                    }
                    for c in 0..coloring.num_colors() {
                        coloring.color_class(c).for_each_usize(|ui| assert!(ui < n));
                    }
                    S3ColorStorage::UnitDeg4Ref {
                        num_colors: coloring.num_colors(),
                    }
                } else {
                    let mut colors = Vec::with_capacity(coloring.num_colors());
                    for c in 0..coloring.num_colors() {
                        let cls = coloring.color_class(c);
                        let mut idxs = Vec::with_capacity(cls.len());
                        let mut nbrs = Vec::with_capacity(cls.len());
                        cls.for_each_usize(|ui| {
                            assert!(ui < n);
                            let row = adj4[ui];
                            for entry in row {
                                assert!(((entry & INDEX_MASK_U32) as usize) < n);
                            }
                            idxs.push(ui as u32);
                            nbrs.push(row);
                        });
                        colors.push((idxs, nbrs));
                    }
                    S3ColorStorage::UnitDeg4 { colors }
                }
            }
            Adjacency::Csr {
                offsets,
                nbr_idx,
                nbr_w,
            } => {
                assert_eq!(offsets.len(), n + 1);
                assert_eq!(nbr_idx.len(), nbr_w.len());
                assert_eq!(offsets[n] as usize, nbr_idx.len());
                for &v in nbr_idx {
                    assert!((v as usize) < n);
                }
                for c in 0..coloring.num_colors() {
                    coloring.color_class(c).for_each_usize(|ui| assert!(ui < n));
                }
                if borrow_graph {
                    S3ColorStorage::CsrRef {
                        num_colors: coloring.num_colors(),
                        num_half_edges: nbr_idx.len(),
                    }
                } else {
                    S3ColorStorage::Csr {
                        colors: coloring.colors_to_vec(),
                        offsets: offsets.clone(),
                        nbr_idx: nbr_idx.clone(),
                        nbr_w: nbr_w.clone(),
                        fields: graph.fields().to_vec(),
                    }
                }
            }
        };
        Self {
            graph_id: graph.graph_id(),
            num_nodes: n,
            storage,
        }
    }

    #[inline]
    pub fn graph_id(&self) -> u64 {
        self.graph_id
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    #[inline]
    pub fn is_borrowed(&self) -> bool {
        matches!(
            self.storage,
            S3ColorStorage::UnitDeg4Ref { .. } | S3ColorStorage::CsrRef { .. }
        )
    }

    #[inline]
    pub fn is_borrowed_csr(&self) -> bool {
        matches!(self.storage, S3ColorStorage::CsrRef { .. })
    }

    pub fn heap_bytes(&self) -> usize {
        match &self.storage {
            S3ColorStorage::UnitDeg4 { colors } => colors
                .iter()
                .map(|(i, n)| {
                    i.len() * std::mem::size_of::<u32>()
                        + n.len() * std::mem::size_of::<[u32; 4]>()
                })
                .sum(),
            S3ColorStorage::UnitDeg4Ref { .. } => 0,
            S3ColorStorage::Csr {
                colors,
                offsets,
                nbr_idx,
                nbr_w,
                fields,
            } => {
                colors.iter().map(|v| v.len() * 4).sum::<usize>()
                    + offsets.len() * 4
                    + nbr_idx.len() * 4
                    + nbr_w.len() * 4
                    + fields.len() * 4
            }
            S3ColorStorage::CsrRef { .. } => 0,
        }
    }
}

pub(crate) fn random_unit_4d(rng: &mut ChaCha8Rng) -> [f64; 4] {
    loop {
        let x0: f64 = StandardNormal.sample(rng);
        let x1: f64 = StandardNormal.sample(rng);
        let x2: f64 = StandardNormal.sample(rng);
        let x3: f64 = StandardNormal.sample(rng);
        let n2 = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        if n2 > 1e-24 && n2.is_finite() {
            let inv = 1.0 / n2.sqrt();
            return [x0 * inv, x1 * inv, x2 * inv, x3 * inv];
        }
    }
}

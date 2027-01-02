use crate::graph::{Adjacency, Graph, VertexColoring, INDEX_MASK_U32, SIGN_BIT_U32};

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy)]
pub(super) struct Node4U16 {
    pub(super) nbr: [u16; 4],
    pub(super) sign: [u16; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(super) struct Node4U32 {
    pub(super) nbr: [u32; 4],
    pub(super) sign: [u16; 4],
}

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy)]
pub(super) struct Node6U16 {
    pub(super) nbr: [u16; 6],
    pub(super) _pad: [u16; 2],
    pub(super) sign: [u16; 8],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(super) struct Node6U32 {
    pub(super) sign: [u16; 8],
    pub(super) nbr: [u32; 6],
}

const _: () = assert!(std::mem::size_of::<Node4U32>() == 24);
const _: () = assert!(std::mem::size_of::<Node6U32>() == 40);

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy)]
pub(super) struct Lane8(pub(super) [u16; 8]);

#[repr(C, align(32))]
#[derive(Debug, Clone, Copy)]
pub(super) struct Lane16(pub(super) [u16; 16]);

#[derive(Debug, Clone)]
pub(super) enum S1ColorStorage {
    Deg4U16 {
        colors: Vec<(Vec<u16>, Vec<Node4U16>)>,
    },
    Deg4U32 {
        colors: Vec<(Vec<u32>, Vec<Node4U32>)>,
    },
    Deg4Ref {
        num_colors: usize,
    },
    Deg6U16 {
        colors: Vec<(Vec<u16>, Vec<Node6U16>)>,
        uniform_deg6: bool,
    },
    Deg6U32 {
        colors: Vec<(Vec<u32>, Vec<Node6U32>)>,
        uniform_deg6: bool,
    },
    CsrI8 {
        colors: Vec<Vec<u32>>,
        offsets: Vec<u32>,
        nbr_idx: Vec<u32>,
        nbr_w: Vec<i8>,
    },
    CsrI8Ref {
        num_colors: usize,
        nbr_w: Vec<i8>,
    },
    CsrFieldI32 {
        colors: Vec<Vec<u32>>,
        offsets: Vec<u32>,
        nbr_idx: Vec<u32>,
        nbr_w: Vec<i32>,
        fields: Vec<i32>,
        small_coeffs: bool,
        weights_fit_i16: bool,
        force_fits_i32: bool,
        max_abs_force: u64,
    },
    CsrFieldI32Ref {
        num_colors: usize,
        num_half_edges: usize,
        has_fields: bool,
        small_coeffs: bool,
        weights_fit_i16: bool,
        force_fits_i32: bool,
        max_abs_force: u64,
    },
}

#[derive(Debug, Clone)]
pub struct S1ColorGraph {
    pub(super) graph_id: u64,
    pub(super) num_nodes: usize,
    pub(super) storage: S1ColorStorage,
}

impl S1ColorGraph {
    pub fn from_graph(graph: &Graph, coloring: &VertexColoring) -> Self {
        Self::from_graph_inner(graph, coloring, false, false, false, false)
    }

    pub fn from_graph_ref(graph: &Graph, coloring: &VertexColoring) -> Self {
        Self::from_graph_inner(graph, coloring, false, false, false, true)
    }

    pub fn from_graph_force_u32(graph: &Graph, coloring: &VertexColoring) -> Self {
        Self::from_graph_inner(graph, coloring, true, false, false, false)
    }

    pub fn from_graph_force_csr(graph: &Graph, coloring: &VertexColoring) -> Self {
        Self::from_graph_inner(graph, coloring, false, true, false, false)
    }

    pub fn from_graph_force_i64_fallback(graph: &Graph, coloring: &VertexColoring) -> Self {
        Self::from_graph_inner(graph, coloring, false, true, true, false)
    }

    fn from_graph_inner(
        graph: &Graph,
        coloring: &VertexColoring,
        force_u32: bool,
        force_csr: bool,
        force_i64_fallback: bool,
        borrow_graph: bool,
    ) -> Self {
        let n = graph.num_nodes();
        assert_eq!(coloring.graph_id(), graph.graph_id());
        assert_eq!(coloring.num_nodes(), n);
        let storage = match graph.adj() {
            Adjacency::UnitDeg4(adj4) if !force_csr => {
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
                    S1ColorStorage::Deg4Ref {
                        num_colors: coloring.num_colors(),
                    }
                } else if !force_u32 && n <= (u16::MAX as usize) + 1 {
                    let mut colors = Vec::with_capacity(coloring.num_colors());
                    for c in 0..coloring.num_colors() {
                        let cls = coloring.color_class(c);
                        let mut idxs = Vec::with_capacity(cls.len());
                        let mut nodes = Vec::with_capacity(cls.len());
                        cls.for_each_usize(|ui| {
                            assert!(ui < n);
                            let raw = adj4[ui];
                            let mut nbr = [0u16; 4];
                            let mut sign = [0u16; 4];
                            for k in 0..4 {
                                let v = (raw[k] & INDEX_MASK_U32) as usize;
                                assert!(v < n);
                                nbr[k] = v as u16;
                                sign[k] = if (raw[k] & SIGN_BIT_U32) != 0 {
                                    0xFFFF
                                } else {
                                    0x0000
                                };
                            }
                            idxs.push(ui as u16);
                            nodes.push(Node4U16 { nbr, sign });
                        });
                        colors.push((idxs, nodes));
                    }
                    S1ColorStorage::Deg4U16 { colors }
                } else {
                    let mut colors = Vec::with_capacity(coloring.num_colors());
                    for c in 0..coloring.num_colors() {
                        let cls = coloring.color_class(c);
                        let mut idxs = Vec::with_capacity(cls.len());
                        let mut nodes = Vec::with_capacity(cls.len());
                        cls.for_each_usize(|ui| {
                            assert!(ui < n);
                            let raw = adj4[ui];
                            let mut nbr = [0u32; 4];
                            let mut sign = [0u16; 4];
                            for k in 0..4 {
                                let v = raw[k] & INDEX_MASK_U32;
                                assert!((v as usize) < n);
                                nbr[k] = v;
                                sign[k] = if (raw[k] & SIGN_BIT_U32) != 0 {
                                    0xFFFF
                                } else {
                                    0x0000
                                };
                            }
                            idxs.push(ui as u32);
                            nodes.push(Node4U32 { nbr, sign });
                        });
                        colors.push((idxs, nodes));
                    }
                    S1ColorStorage::Deg4U32 { colors }
                }
            }
            Adjacency::UnitDeg4(adj4) => {
                let mut offsets = Vec::with_capacity(n + 1);
                let mut nbr_idx = Vec::with_capacity(4 * n);
                let mut nbr_w = Vec::with_capacity(4 * n);
                offsets.push(0u32);
                for row in adj4 {
                    for &entry in row {
                        let v = entry & INDEX_MASK_U32;
                        assert!((v as usize) < n);
                        nbr_idx.push(v);
                        nbr_w.push(if (entry & SIGN_BIT_U32) != 0 { -1i32 } else { 1i32 });
                    }
                    offsets.push(nbr_idx.len() as u32);
                }
                for c in 0..coloring.num_colors() {
                    coloring.color_class(c).for_each_usize(|ui| assert!(ui < n));
                }
                if !force_i64_fallback {
                    let nbr_w_i8: Vec<i8> = nbr_w.iter().map(|&w| w as i8).collect();
                    S1ColorStorage::CsrI8 {
                        colors: coloring.colors_to_vec(),
                        offsets,
                        nbr_idx,
                        nbr_w: nbr_w_i8,
                    }
                } else {
                    S1ColorStorage::CsrFieldI32 {
                        colors: coloring.colors_to_vec(),
                        offsets,
                        nbr_idx,
                        nbr_w,
                        fields: Vec::new(),
                        small_coeffs: true,
                        weights_fit_i16: true,
                        force_fits_i32: false,
                        max_abs_force: 4,
                    }
                }
            }
            Adjacency::Csr {
                offsets,
                nbr_idx,
                nbr_w,
            } => {
                assert_eq!(offsets.len(), n + 1);
                assert_eq!(nbr_idx.len(), nbr_w.len());
                for &v in nbr_idx {
                    assert!((v as usize) < n);
                }
                for c in 0..coloring.num_colors() {
                    coloring.color_class(c).for_each_usize(|ui| assert!(ui < n));
                }
                if !force_csr
                    && !force_i64_fallback
                    && !graph.has_fields()
                    && graph.unit_weights()
                    && graph.max_degree() <= 6
                    && n > 0
                {
                    let uniform_deg6 = graph.min_degree() == 6 && graph.max_degree() == 6;
                    if !force_u32 && n <= (u16::MAX as usize) + 1 {
                        let mut colors = Vec::with_capacity(coloring.num_colors());
                        for c in 0..coloring.num_colors() {
                            let cls = coloring.color_class(c);
                            let mut idxs = Vec::with_capacity(cls.len());
                            let mut nodes = Vec::with_capacity(cls.len());
                            cls.for_each_usize(|ui| {
                                let lo = offsets[ui] as usize;
                                let hi = offsets[ui + 1] as usize;
                                let deg = hi - lo;
                                assert!(deg <= 6);
                                let mut nbr = [ui as u16; 6];
                                let mut sign = [0u16; 8];
                                for k in 0..deg {
                                    let v = nbr_idx[lo + k] as usize;
                                    nbr[k] = v as u16;
                                    sign[k] = if nbr_w[lo + k] < 0 { 0xFFFF } else { 0x0000 };
                                }
                                sign[6] = (deg as u16).wrapping_neg();
                                sign[7] = deg as u16;
                                idxs.push(ui as u16);
                                nodes.push(Node6U16 {
                                    nbr,
                                    _pad: [0u16; 2],
                                    sign,
                                });
                            });
                            colors.push((idxs, nodes));
                        }
                        S1ColorStorage::Deg6U16 {
                            colors,
                            uniform_deg6,
                        }
                    } else {
                        let mut colors = Vec::with_capacity(coloring.num_colors());
                        for c in 0..coloring.num_colors() {
                            let cls = coloring.color_class(c);
                            let mut idxs = Vec::with_capacity(cls.len());
                            let mut nodes = Vec::with_capacity(cls.len());
                            cls.for_each_usize(|ui| {
                                let lo = offsets[ui] as usize;
                                let hi = offsets[ui + 1] as usize;
                                let deg = hi - lo;
                                assert!(deg <= 6);
                                let mut nbr = [ui as u32; 6];
                                let mut sign = [0u16; 8];
                                for k in 0..deg {
                                    nbr[k] = nbr_idx[lo + k];
                                    sign[k] = if nbr_w[lo + k] < 0 { 0xFFFF } else { 0x0000 };
                                }
                                sign[6] = (deg as u16).wrapping_neg();
                                sign[7] = deg as u16;
                                idxs.push(ui as u32);
                                nodes.push(Node6U32 { nbr, sign });
                            });
                            colors.push((idxs, nodes));
                        }
                        S1ColorStorage::Deg6U32 {
                            colors,
                            uniform_deg6,
                        }
                    }
                } else if !force_i64_fallback && !graph.has_fields() && graph.weights_fit_i8() {
                    let nbr_w_i8: Vec<i8> = nbr_w.iter().map(|&w| w as i8).collect();
                    if borrow_graph {
                        S1ColorStorage::CsrI8Ref {
                            num_colors: coloring.num_colors(),
                            nbr_w: nbr_w_i8,
                        }
                    } else {
                        S1ColorStorage::CsrI8 {
                            colors: coloring.colors_to_vec(),
                            offsets: offsets.clone(),
                            nbr_idx: nbr_idx.clone(),
                            nbr_w: nbr_w_i8,
                        }
                    }
                } else {
                    let max_abs_field = graph
                        .field_min()
                        .unsigned_abs()
                        .max(graph.field_max().unsigned_abs());
                    let small_coeffs = graph.weights_fit_i8() && max_abs_field <= 127;
                    let fields_slice = graph.fields();
                    let mut max_abs_force: u128 = 0;
                    for i in 0..n {
                        let lo = offsets[i] as usize;
                        let hi = offsets[i + 1] as usize;
                        let mut bound: u128 = if fields_slice.is_empty() {
                            0
                        } else {
                            u128::from(fields_slice[i].unsigned_abs())
                        };
                        for &w in &nbr_w[lo..hi] {
                            bound += u128::from(w.unsigned_abs());
                        }
                        if bound > max_abs_force {
                            max_abs_force = bound;
                        }
                    }
                    let weights_fit_i16 = graph.weight_min() >= i32::from(i16::MIN)
                        && graph.weight_max() <= i32::from(i16::MAX);
                    let force_fits_i32 =
                        !force_i64_fallback && max_abs_force <= u128::from(i32::MAX as u32);
                    let max_abs_force_u64 = max_abs_force.min(u128::from(u64::MAX)) as u64;
                    if borrow_graph {
                        S1ColorStorage::CsrFieldI32Ref {
                            num_colors: coloring.num_colors(),
                            num_half_edges: nbr_idx.len(),
                            has_fields: !fields_slice.is_empty(),
                            small_coeffs,
                            weights_fit_i16,
                            force_fits_i32,
                            max_abs_force: max_abs_force_u64,
                        }
                    } else {
                        S1ColorStorage::CsrFieldI32 {
                            colors: coloring.colors_to_vec(),
                            offsets: offsets.clone(),
                            nbr_idx: nbr_idx.clone(),
                            nbr_w: nbr_w.clone(),
                            fields: fields_slice.to_vec(),
                            small_coeffs,
                            weights_fit_i16,
                            force_fits_i32,
                            max_abs_force: max_abs_force_u64,
                        }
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
    pub fn is_deg6_storage(&self) -> bool {
        matches!(
            self.storage,
            S1ColorStorage::Deg6U16 { .. } | S1ColorStorage::Deg6U32 { .. }
        )
    }

    #[inline]
    pub fn is_csr_field_i32_fast(&self) -> bool {
        matches!(
            self.storage,
            S1ColorStorage::CsrFieldI32 {
                force_fits_i32: true,
                ..
            } | S1ColorStorage::CsrFieldI32Ref {
                force_fits_i32: true,
                ..
            }
        )
    }

    #[inline]
    pub fn is_borrowed(&self) -> bool {
        matches!(
            self.storage,
            S1ColorStorage::Deg4Ref { .. }
                | S1ColorStorage::CsrI8Ref { .. }
                | S1ColorStorage::CsrFieldI32Ref { .. }
        )
    }

    #[inline]
    pub fn is_borrowed_csr(&self) -> bool {
        matches!(
            self.storage,
            S1ColorStorage::CsrI8Ref { .. } | S1ColorStorage::CsrFieldI32Ref { .. }
        )
    }

    pub fn heap_bytes(&self) -> usize {
        match &self.storage {
            S1ColorStorage::Deg4U16 { colors } => colors
                .iter()
                .map(|(i, n)| {
                    i.len() * std::mem::size_of::<u16>()
                        + n.len() * std::mem::size_of::<Node4U16>()
                })
                .sum(),
            S1ColorStorage::Deg4U32 { colors } => colors
                .iter()
                .map(|(i, n)| {
                    i.len() * std::mem::size_of::<u32>()
                        + n.len() * std::mem::size_of::<Node4U32>()
                })
                .sum(),
            S1ColorStorage::Deg4Ref { .. } => 0,
            S1ColorStorage::Deg6U16 { colors, .. } => colors
                .iter()
                .map(|(i, n)| {
                    i.len() * std::mem::size_of::<u16>()
                        + n.len() * std::mem::size_of::<Node6U16>()
                })
                .sum(),
            S1ColorStorage::Deg6U32 { colors, .. } => colors
                .iter()
                .map(|(i, n)| {
                    i.len() * std::mem::size_of::<u32>()
                        + n.len() * std::mem::size_of::<Node6U32>()
                })
                .sum(),
            S1ColorStorage::CsrI8 {
                colors,
                offsets,
                nbr_idx,
                nbr_w,
            } => {
                colors.iter().map(|v| v.len() * 4).sum::<usize>()
                    + offsets.len() * 4
                    + nbr_idx.len() * 4
                    + nbr_w.len()
            }
            S1ColorStorage::CsrI8Ref { nbr_w, .. } => nbr_w.len(),
            S1ColorStorage::CsrFieldI32 {
                colors,
                offsets,
                nbr_idx,
                nbr_w,
                fields,
                ..
            } => {
                colors.iter().map(|v| v.len() * 4).sum::<usize>()
                    + offsets.len() * 4
                    + nbr_idx.len() * 4
                    + nbr_w.len() * 4
                    + fields.len() * 4
            }
            S1ColorStorage::CsrFieldI32Ref { .. } => 0,
        }
    }

    #[inline]
    pub fn num_colors(&self) -> usize {
        match &self.storage {
            S1ColorStorage::Deg4U16 { colors } => colors.len(),
            S1ColorStorage::Deg4U32 { colors } => colors.len(),
            S1ColorStorage::Deg4Ref { num_colors } => *num_colors,
            S1ColorStorage::Deg6U16 { colors, .. } => colors.len(),
            S1ColorStorage::Deg6U32 { colors, .. } => colors.len(),
            S1ColorStorage::CsrI8 { colors, .. } => colors.len(),
            S1ColorStorage::CsrI8Ref { num_colors, .. } => *num_colors,
            S1ColorStorage::CsrFieldI32 { colors, .. } => colors.len(),
            S1ColorStorage::CsrFieldI32Ref { num_colors, .. } => *num_colors,
        }
    }
}

macro_rules! for_class_idx {
    ($cls:expr, $i:ident, $body:block) => {
        match $cls {
            ColorClassRef::Range { start, len } => {
                let s = start as usize;
                let e = s + len as usize;
                for $i in s..e $body
            }
            ColorClassRef::Slice(verts) => {
                for &u in verts {
                    let $i = u as usize;
                    $body
                }
            }
        }
    };
}

pub(super) use for_class_idx;

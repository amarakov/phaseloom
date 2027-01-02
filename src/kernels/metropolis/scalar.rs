use super::schedule::{geometric_schedule_temp, metropolis_accept, FastXoshiro256Pp};
use crate::graph::{Adjacency, ColorClassRef, Graph, VertexColoring, INDEX_MASK_U32, SIGN_BIT_U32};

#[derive(Debug, Clone)]
enum GeneralMetropolisStorage {
    Owned {
        colors: Vec<Vec<u32>>,
        offsets: Vec<u32>,
        nbr_idx: Vec<u32>,
        nbr_w: Vec<i32>,
        fields: Vec<i32>,
    },
    Borrowed,
}

#[derive(Debug, Clone)]
pub struct GeneralMetropolisGraph {
    graph_id: u64,
    num_nodes: usize,
    storage: GeneralMetropolisStorage,
}

#[derive(Clone, Copy)]
enum ColorSource<'a> {
    Owned(&'a [Vec<u32>]),
    Coloring(&'a VertexColoring),
}

impl<'a> ColorSource<'a> {
    #[inline(always)]
    fn num_colors(self) -> usize {
        match self {
            Self::Owned(classes) => classes.len(),
            Self::Coloring(coloring) => coloring.num_colors(),
        }
    }

    #[inline(always)]
    fn color_class(self, c: usize) -> ColorClassRef<'a> {
        match self {
            Self::Owned(classes) => ColorClassRef::Slice(&classes[c]),
            Self::Coloring(coloring) => coloring.color_class(c),
        }
    }

    #[inline(always)]
    fn assert_ranges_in_bounds(self, n: usize) {
        if let Self::Coloring(coloring) = self {
            for c in 0..coloring.num_colors() {
                if let ColorClassRef::Range { start, len } = coloring.color_class(c) {
                    assert!(u64::from(start) + u64::from(len) <= n as u64);
                }
            }
        }
    }
}

macro_rules! for_color_source_idx {
    ($cls:expr, $i:ident, $body:block) => {
        match $cls {
            ColorClassRef::Range { start, len } => {
                let s = start as usize;
                let e = s + len as usize;
                for $i in s..e $body
            }
            ColorClassRef::Slice(verts) => {
                for &u_u32 in verts {
                    let $i = u_u32 as usize;
                    $body
                }
            }
        }
    };
}

impl GeneralMetropolisGraph {
    pub fn from_graph(graph: &Graph, coloring: &VertexColoring) -> Self {
        let n = graph.num_nodes();
        assert_eq!(coloring.graph_id(), graph.graph_id());
        assert_eq!(coloring.num_nodes(), n);
        let (offsets, nbr_idx, nbr_w) = match graph.adj() {
            Adjacency::UnitDeg4(adj4) => {
                let mut offsets = Vec::with_capacity(n + 1);
                let mut nbr_idx = Vec::with_capacity(4 * n);
                let mut nbr_w = Vec::with_capacity(4 * n);
                offsets.push(0u32);
                for row in adj4 {
                    for &entry in row {
                        nbr_idx.push(entry & INDEX_MASK_U32);
                        nbr_w.push(if (entry & SIGN_BIT_U32) != 0 { -1 } else { 1 });
                    }
                    offsets.push(nbr_idx.len() as u32);
                }
                (offsets, nbr_idx, nbr_w)
            }
            Adjacency::Csr {
                offsets,
                nbr_idx,
                nbr_w,
            } => (offsets.clone(), nbr_idx.clone(), nbr_w.clone()),
        };
        let fields = graph.fields().to_vec();
        assert_eq!(offsets.len(), n + 1);
        assert_eq!(nbr_idx.len(), nbr_w.len());
        assert_eq!(offsets[n] as usize, nbr_idx.len());
        assert!(offsets.windows(2).all(|w| w[0] <= w[1]));
        assert!(nbr_idx.iter().all(|&v| (v as usize) < n));
        assert!(fields.is_empty() || fields.len() == n);
        Self {
            graph_id: graph.graph_id(),
            num_nodes: n,
            storage: GeneralMetropolisStorage::Owned {
                colors: coloring.colors_to_vec(),
                offsets,
                nbr_idx,
                nbr_w,
                fields,
            },
        }
    }

    pub fn from_graph_ref(graph: &Graph, coloring: &VertexColoring) -> Self {
        let n = graph.num_nodes();
        assert_eq!(coloring.graph_id(), graph.graph_id());
        assert_eq!(coloring.num_nodes(), n);
        match graph.adj() {
            Adjacency::UnitDeg4(adj4) => {
                assert_eq!(adj4.len(), n);
                for row in adj4 {
                    for &entry in row {
                        assert!(((entry & INDEX_MASK_U32) as usize) < n);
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
                assert_eq!(offsets[n] as usize, nbr_idx.len());
                assert!(offsets.windows(2).all(|w| w[0] <= w[1]));
                assert!(nbr_idx.iter().all(|&v| (v as usize) < n));
            }
        }
        assert!(graph.fields().is_empty() || graph.fields().len() == n);
        Self {
            graph_id: graph.graph_id(),
            num_nodes: n,
            storage: GeneralMetropolisStorage::Borrowed,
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
        matches!(self.storage, GeneralMetropolisStorage::Borrowed)
    }

    pub fn heap_bytes(&self) -> usize {
        match &self.storage {
            GeneralMetropolisStorage::Owned {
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
            GeneralMetropolisStorage::Borrowed => 0,
        }
    }

    fn init_local_fields_csr(
        n: usize,
        offsets: &[u32],
        nbr_idx: &[u32],
        nbr_w: &[i32],
        fields: &[i32],
        bits: &[u64],
        h_eff: &mut Vec<i64>,
    ) {
        assert!(bits.len() >= n.div_ceil(64));
        assert_eq!(offsets.len(), n + 1);
        assert_eq!(nbr_idx.len(), nbr_w.len());
        assert_eq!(offsets[n] as usize, nbr_idx.len());
        assert!(fields.is_empty() || fields.len() == n);
        h_eff.resize(n, 0);
        if n == 0 {
            return;
        }
        let has_fields = !fields.is_empty();
        unsafe {
            for i in 0..n {
                let mut acc = if has_fields {
                    i64::from(*fields.get_unchecked(i))
                } else {
                    0i64
                };
                let lo = *offsets.get_unchecked(i) as usize;
                let hi = *offsets.get_unchecked(i + 1) as usize;
                for e in lo..hi {
                    let j = *nbr_idx.get_unchecked(e) as usize;
                    let sj = (*bits.get_unchecked(j >> 6) >> (j & 63)) & 1;
                    let w = i64::from(*nbr_w.get_unchecked(e));
                    acc += if sj != 0 { w } else { -w };
                }
                *h_eff.get_unchecked_mut(i) = acc;
            }
        }
    }

    fn init_local_fields_deg4(n: usize, adj4: &[[u32; 4]], bits: &[u64], h_eff: &mut Vec<i64>) {
        assert_eq!(adj4.len(), n);
        assert!(bits.len() >= n.div_ceil(64));
        h_eff.resize(n, 0);
        if n == 0 {
            return;
        }
        unsafe {
            for i in 0..n {
                let mut acc = 0i64;
                for &entry in adj4.get_unchecked(i) {
                    let j = (entry & INDEX_MASK_U32) as usize;
                    let sj = (*bits.get_unchecked(j >> 6) >> (j & 63)) & 1;
                    let w = if (entry & SIGN_BIT_U32) != 0 {
                        -1i64
                    } else {
                        1i64
                    };
                    acc += if sj != 0 { w } else { -w };
                }
                *h_eff.get_unchecked_mut(i) = acc;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_sweeps_csr(
        n: usize,
        colors: ColorSource<'_>,
        offsets: &[u32],
        nbr_idx: &[u32],
        nbr_w: &[i32],
        fields: &[i32],
        bits: &mut [u64],
        h_eff: &mut [i64],
        rng: &mut FastXoshiro256Pp,
        temp: f64,
        num_sweeps: usize,
    ) -> i64 {
        if num_sweeps == 0 || n == 0 {
            return 0;
        }
        assert_eq!(h_eff.len(), n);
        assert!(bits.len() >= n.div_ceil(64));
        assert_eq!(offsets.len(), n + 1);
        assert_eq!(nbr_idx.len(), nbr_w.len());
        assert_eq!(offsets[n] as usize, nbr_idx.len());
        assert!(fields.is_empty() || fields.len() == n);
        let has_fields = !fields.is_empty();
        let reject_cutoff = if temp > 0.0 { -20.0 * temp } else { 0.0 };
        let inv_temp = if temp > 0.0 { 1.0 / temp } else { 0.0 };
        let mut delta_cut = 0i64;
        colors.assert_ranges_in_bounds(n);

        unsafe {
            for _ in 0..num_sweeps {
                for c in 0..colors.num_colors() {
                    for_color_source_idx!(colors.color_class(c), i, {
                        let word_idx = i >> 6;
                        let bit_shift = i & 63;
                        let si = (*bits.get_unchecked(word_idx) >> bit_shift) & 1;
                        let h_i = *h_eff.get_unchecked(i);
                        let signed_h = if si != 0 { h_i } else { -h_i };
                        let neg_delta_e = signed_h << 1;
                        if metropolis_accept(neg_delta_e, temp, inv_temp, reject_cutoff, rng) {
                            *bits.get_unchecked_mut(word_idx) ^= 1u64 << bit_shift;
                            delta_cut += if has_fields { neg_delta_e } else { signed_h };
                            let lo = *offsets.get_unchecked(i) as usize;
                            let hi = *offsets.get_unchecked(i + 1) as usize;
                            if si != 0 {
                                for e in lo..hi {
                                    let j = *nbr_idx.get_unchecked(e) as usize;
                                    let w2 = i64::from(*nbr_w.get_unchecked(e)) << 1;
                                    *h_eff.get_unchecked_mut(j) -= w2;
                                }
                            } else {
                                for e in lo..hi {
                                    let j = *nbr_idx.get_unchecked(e) as usize;
                                    let w2 = i64::from(*nbr_w.get_unchecked(e)) << 1;
                                    *h_eff.get_unchecked_mut(j) += w2;
                                }
                            }
                        }
                    });
                }
            }
        }
        delta_cut
    }

    #[allow(clippy::too_many_arguments)]
    fn run_sweeps_deg4(
        n: usize,
        colors: ColorSource<'_>,
        adj4: &[[u32; 4]],
        bits: &mut [u64],
        h_eff: &mut [i64],
        rng: &mut FastXoshiro256Pp,
        temp: f64,
        num_sweeps: usize,
    ) -> i64 {
        if num_sweeps == 0 || n == 0 {
            return 0;
        }
        assert_eq!(adj4.len(), n);
        assert_eq!(h_eff.len(), n);
        assert!(bits.len() >= n.div_ceil(64));
        let reject_cutoff = if temp > 0.0 { -20.0 * temp } else { 0.0 };
        let inv_temp = if temp > 0.0 { 1.0 / temp } else { 0.0 };
        let mut delta_cut = 0i64;
        colors.assert_ranges_in_bounds(n);

        unsafe {
            for _ in 0..num_sweeps {
                for c in 0..colors.num_colors() {
                    for_color_source_idx!(colors.color_class(c), i, {
                        let word_idx = i >> 6;
                        let bit_shift = i & 63;
                        let si = (*bits.get_unchecked(word_idx) >> bit_shift) & 1;
                        let h_i = *h_eff.get_unchecked(i);
                        let signed_h = if si != 0 { h_i } else { -h_i };
                        let neg_delta_e = signed_h << 1;
                        if metropolis_accept(neg_delta_e, temp, inv_temp, reject_cutoff, rng) {
                            *bits.get_unchecked_mut(word_idx) ^= 1u64 << bit_shift;
                            delta_cut += signed_h;
                            let row = adj4.get_unchecked(i);
                            if si != 0 {
                                for &entry in row {
                                    let j = (entry & INDEX_MASK_U32) as usize;
                                    let w2 = if (entry & SIGN_BIT_U32) != 0 {
                                        -2i64
                                    } else {
                                        2i64
                                    };
                                    *h_eff.get_unchecked_mut(j) -= w2;
                                }
                            } else {
                                for &entry in row {
                                    let j = (entry & INDEX_MASK_U32) as usize;
                                    let w2 = if (entry & SIGN_BIT_U32) != 0 {
                                        -2i64
                                    } else {
                                        2i64
                                    };
                                    *h_eff.get_unchecked_mut(j) += w2;
                                }
                            }
                        }
                    });
                }
            }
        }
        delta_cut
    }

    #[allow(clippy::too_many_arguments)]
    fn quench_csr(
        n: usize,
        colors: ColorSource<'_>,
        offsets: &[u32],
        nbr_idx: &[u32],
        nbr_w: &[i32],
        fields: &[i32],
        bits: &mut [u64],
        h_eff: &mut [i64],
    ) -> i64 {
        if n == 0 {
            return 0;
        }
        assert_eq!(h_eff.len(), n);
        assert!(bits.len() >= n.div_ceil(64));
        assert_eq!(offsets.len(), n + 1);
        assert_eq!(nbr_idx.len(), nbr_w.len());
        assert_eq!(offsets[n] as usize, nbr_idx.len());
        assert!(fields.is_empty() || fields.len() == n);
        let has_fields = !fields.is_empty();
        let mut delta_cut = 0i64;
        colors.assert_ranges_in_bounds(n);
        unsafe {
            loop {
                let mut flipped_any = false;
                for c in 0..colors.num_colors() {
                    for_color_source_idx!(colors.color_class(c), i, {
                        let word_idx = i >> 6;
                        let bit_shift = i & 63;
                        let si = (*bits.get_unchecked(word_idx) >> bit_shift) & 1;
                        let h_i = *h_eff.get_unchecked(i);
                        let signed_h = if si != 0 { h_i } else { -h_i };
                        let neg_delta_e = signed_h << 1;
                        if neg_delta_e > 0 {
                            *bits.get_unchecked_mut(word_idx) ^= 1u64 << bit_shift;
                            delta_cut += if has_fields { neg_delta_e } else { signed_h };
                            let lo = *offsets.get_unchecked(i) as usize;
                            let hi = *offsets.get_unchecked(i + 1) as usize;
                            if si != 0 {
                                for e in lo..hi {
                                    let j = *nbr_idx.get_unchecked(e) as usize;
                                    let w2 = i64::from(*nbr_w.get_unchecked(e)) << 1;
                                    *h_eff.get_unchecked_mut(j) -= w2;
                                }
                            } else {
                                for e in lo..hi {
                                    let j = *nbr_idx.get_unchecked(e) as usize;
                                    let w2 = i64::from(*nbr_w.get_unchecked(e)) << 1;
                                    *h_eff.get_unchecked_mut(j) += w2;
                                }
                            }
                            flipped_any = true;
                        }
                    });
                }
                if !flipped_any {
                    break;
                }
            }
        }
        delta_cut
    }

    fn quench_deg4(
        n: usize,
        colors: ColorSource<'_>,
        adj4: &[[u32; 4]],
        bits: &mut [u64],
        h_eff: &mut [i64],
    ) -> i64 {
        if n == 0 {
            return 0;
        }
        assert_eq!(adj4.len(), n);
        assert_eq!(h_eff.len(), n);
        assert!(bits.len() >= n.div_ceil(64));
        let mut delta_cut = 0i64;
        colors.assert_ranges_in_bounds(n);
        unsafe {
            loop {
                let mut flipped_any = false;
                for c in 0..colors.num_colors() {
                    for_color_source_idx!(colors.color_class(c), i, {
                        let word_idx = i >> 6;
                        let bit_shift = i & 63;
                        let si = (*bits.get_unchecked(word_idx) >> bit_shift) & 1;
                        let h_i = *h_eff.get_unchecked(i);
                        let signed_h = if si != 0 { h_i } else { -h_i };
                        let neg_delta_e = signed_h << 1;
                        if neg_delta_e > 0 {
                            *bits.get_unchecked_mut(word_idx) ^= 1u64 << bit_shift;
                            delta_cut += signed_h;
                            let row = adj4.get_unchecked(i);
                            if si != 0 {
                                for &entry in row {
                                    let j = (entry & INDEX_MASK_U32) as usize;
                                    let w2 = if (entry & SIGN_BIT_U32) != 0 {
                                        -2i64
                                    } else {
                                        2i64
                                    };
                                    *h_eff.get_unchecked_mut(j) -= w2;
                                }
                            } else {
                                for &entry in row {
                                    let j = (entry & INDEX_MASK_U32) as usize;
                                    let w2 = if (entry & SIGN_BIT_U32) != 0 {
                                        -2i64
                                    } else {
                                        2i64
                                    };
                                    *h_eff.get_unchecked_mut(j) += w2;
                                }
                            }
                            flipped_any = true;
                        }
                    });
                }
                if !flipped_any {
                    break;
                }
            }
        }
        delta_cut
    }

    pub fn init_local_fields(&self, bits: &[u64], h_eff: &mut Vec<i64>) {
        match &self.storage {
            GeneralMetropolisStorage::Owned {
                offsets,
                nbr_idx,
                nbr_w,
                fields,
                ..
            } => Self::init_local_fields_csr(
                self.num_nodes,
                offsets,
                nbr_idx,
                nbr_w,
                fields,
                bits,
                h_eff,
            ),
            GeneralMetropolisStorage::Borrowed => {
                panic!("borrowed GeneralMetropolisGraph requires init_local_fields_with_graph")
            }
        }
    }

    pub fn init_local_fields_with_graph(
        &self,
        graph: &Graph,
        bits: &[u64],
        h_eff: &mut Vec<i64>,
    ) {
        assert_eq!(graph.graph_id(), self.graph_id);
        match &self.storage {
            GeneralMetropolisStorage::Owned {
                offsets,
                nbr_idx,
                nbr_w,
                fields,
                ..
            } => Self::init_local_fields_csr(
                self.num_nodes,
                offsets,
                nbr_idx,
                nbr_w,
                fields,
                bits,
                h_eff,
            ),
            GeneralMetropolisStorage::Borrowed => {
                assert_eq!(graph.num_nodes(), self.num_nodes);
                match graph.adj() {
                    Adjacency::UnitDeg4(adj4) => {
                        Self::init_local_fields_deg4(self.num_nodes, adj4, bits, h_eff);
                    }
                    Adjacency::Csr {
                        offsets,
                        nbr_idx,
                        nbr_w,
                    } => {
                        Self::init_local_fields_csr(
                            self.num_nodes,
                            offsets,
                            nbr_idx,
                            nbr_w,
                            graph.fields(),
                            bits,
                            h_eff,
                        );
                    }
                }
            }
        }
    }

    pub fn run_sweeps_with_fields(
        &self,
        bits: &mut [u64],
        h_eff: &mut [i64],
        rng: &mut FastXoshiro256Pp,
        temp: f64,
        num_sweeps: usize,
    ) -> i64 {
        match &self.storage {
            GeneralMetropolisStorage::Owned {
                colors,
                offsets,
                nbr_idx,
                nbr_w,
                fields,
            } => Self::run_sweeps_csr(
                self.num_nodes,
                ColorSource::Owned(colors),
                offsets,
                nbr_idx,
                nbr_w,
                fields,
                bits,
                h_eff,
                rng,
                temp,
                num_sweeps,
            ),
            GeneralMetropolisStorage::Borrowed => {
                panic!("borrowed GeneralMetropolisGraph requires run_sweeps_with_fields_and_graph")
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_sweeps_with_fields_and_graph(
        &self,
        graph: &Graph,
        coloring: &VertexColoring,
        bits: &mut [u64],
        h_eff: &mut [i64],
        rng: &mut FastXoshiro256Pp,
        temp: f64,
        num_sweeps: usize,
    ) -> i64 {
        assert_eq!(graph.graph_id(), self.graph_id);
        if matches!(self.storage, GeneralMetropolisStorage::Borrowed) {
            assert_eq!(coloring.graph_id(), graph.graph_id());
            assert_eq!(coloring.num_nodes(), self.num_nodes);
        }
        if num_sweeps == 0 || self.num_nodes == 0 {
            return 0;
        }
        match &self.storage {
            GeneralMetropolisStorage::Owned {
                colors,
                offsets,
                nbr_idx,
                nbr_w,
                fields,
            } => Self::run_sweeps_csr(
                self.num_nodes,
                ColorSource::Owned(colors),
                offsets,
                nbr_idx,
                nbr_w,
                fields,
                bits,
                h_eff,
                rng,
                temp,
                num_sweeps,
            ),
            GeneralMetropolisStorage::Borrowed => {
                assert_eq!(graph.num_nodes(), self.num_nodes);
                match graph.adj() {
                    Adjacency::UnitDeg4(adj4) => Self::run_sweeps_deg4(
                        self.num_nodes,
                        ColorSource::Coloring(coloring),
                        adj4,
                        bits,
                        h_eff,
                        rng,
                        temp,
                        num_sweeps,
                    ),
                    Adjacency::Csr {
                        offsets,
                        nbr_idx,
                        nbr_w,
                    } => Self::run_sweeps_csr(
                        self.num_nodes,
                        ColorSource::Coloring(coloring),
                        offsets,
                        nbr_idx,
                        nbr_w,
                        graph.fields(),
                        bits,
                        h_eff,
                        rng,
                        temp,
                        num_sweeps,
                    ),
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_sweeps_schedule_with_fields(
        &self,
        bits: &mut [u64],
        h_eff: &mut [i64],
        rng: &mut FastXoshiro256Pp,
        t_init: f64,
        t_final: f64,
        start_sweep: usize,
        total_sweeps: usize,
        num_sweeps: usize,
    ) -> i64 {
        if num_sweeps == 0 || self.num_nodes == 0 {
            return 0;
        }
        let mut delta_cut = 0i64;
        for k in 0..num_sweeps {
            let temp = geometric_schedule_temp(t_init, t_final, start_sweep + k, total_sweeps);
            delta_cut += self.run_sweeps_with_fields(bits, h_eff, rng, temp, 1);
        }
        delta_cut
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_sweeps_schedule_with_fields_and_graph(
        &self,
        graph: &Graph,
        coloring: &VertexColoring,
        bits: &mut [u64],
        h_eff: &mut [i64],
        rng: &mut FastXoshiro256Pp,
        t_init: f64,
        t_final: f64,
        start_sweep: usize,
        total_sweeps: usize,
        num_sweeps: usize,
    ) -> i64 {
        assert_eq!(graph.graph_id(), self.graph_id);
        if matches!(self.storage, GeneralMetropolisStorage::Borrowed) {
            assert_eq!(coloring.graph_id(), graph.graph_id());
            assert_eq!(coloring.num_nodes(), self.num_nodes);
        }
        if num_sweeps == 0 || self.num_nodes == 0 {
            return 0;
        }
        match &self.storage {
            GeneralMetropolisStorage::Owned {
                colors,
                offsets,
                nbr_idx,
                nbr_w,
                fields,
            } => {
                let mut delta_cut = 0i64;
                for k in 0..num_sweeps {
                    let temp =
                        geometric_schedule_temp(t_init, t_final, start_sweep + k, total_sweeps);
                    delta_cut += Self::run_sweeps_csr(
                        self.num_nodes,
                        ColorSource::Owned(colors),
                        offsets,
                        nbr_idx,
                        nbr_w,
                        fields,
                        bits,
                        h_eff,
                        rng,
                        temp,
                        1,
                    );
                }
                delta_cut
            }
            GeneralMetropolisStorage::Borrowed => {
                assert_eq!(graph.num_nodes(), self.num_nodes);
                let mut delta_cut = 0i64;
                match graph.adj() {
                    Adjacency::UnitDeg4(adj4) => {
                        for k in 0..num_sweeps {
                            let temp = geometric_schedule_temp(
                                t_init,
                                t_final,
                                start_sweep + k,
                                total_sweeps,
                            );
                            delta_cut += Self::run_sweeps_deg4(
                                self.num_nodes,
                                ColorSource::Coloring(coloring),
                                adj4,
                                bits,
                                h_eff,
                                rng,
                                temp,
                                1,
                            );
                        }
                    }
                    Adjacency::Csr {
                        offsets,
                        nbr_idx,
                        nbr_w,
                    } => {
                        let fields = graph.fields();
                        for k in 0..num_sweeps {
                            let temp = geometric_schedule_temp(
                                t_init,
                                t_final,
                                start_sweep + k,
                                total_sweeps,
                            );
                            delta_cut += Self::run_sweeps_csr(
                                self.num_nodes,
                                ColorSource::Coloring(coloring),
                                offsets,
                                nbr_idx,
                                nbr_w,
                                fields,
                                bits,
                                h_eff,
                                rng,
                                temp,
                                1,
                            );
                        }
                    }
                }
                delta_cut
            }
        }
    }

    pub fn quench_with_fields(&self, bits: &mut [u64], h_eff: &mut [i64]) -> i64 {
        match &self.storage {
            GeneralMetropolisStorage::Owned {
                colors,
                offsets,
                nbr_idx,
                nbr_w,
                fields,
            } => Self::quench_csr(
                self.num_nodes,
                ColorSource::Owned(colors),
                offsets,
                nbr_idx,
                nbr_w,
                fields,
                bits,
                h_eff,
            ),
            GeneralMetropolisStorage::Borrowed => {
                panic!("borrowed GeneralMetropolisGraph requires quench_with_fields_and_graph")
            }
        }
    }

    pub fn quench_with_fields_and_graph(
        &self,
        graph: &Graph,
        coloring: &VertexColoring,
        bits: &mut [u64],
        h_eff: &mut [i64],
    ) -> i64 {
        assert_eq!(graph.graph_id(), self.graph_id);
        if matches!(self.storage, GeneralMetropolisStorage::Borrowed) {
            assert_eq!(coloring.graph_id(), graph.graph_id());
            assert_eq!(coloring.num_nodes(), self.num_nodes);
        }
        if self.num_nodes == 0 {
            return 0;
        }
        match &self.storage {
            GeneralMetropolisStorage::Owned {
                colors,
                offsets,
                nbr_idx,
                nbr_w,
                fields,
            } => Self::quench_csr(
                self.num_nodes,
                ColorSource::Owned(colors),
                offsets,
                nbr_idx,
                nbr_w,
                fields,
                bits,
                h_eff,
            ),
            GeneralMetropolisStorage::Borrowed => {
                assert_eq!(graph.num_nodes(), self.num_nodes);
                match graph.adj() {
                    Adjacency::UnitDeg4(adj4) => Self::quench_deg4(
                        self.num_nodes,
                        ColorSource::Coloring(coloring),
                        adj4,
                        bits,
                        h_eff,
                    ),
                    Adjacency::Csr {
                        offsets,
                        nbr_idx,
                        nbr_w,
                    } => Self::quench_csr(
                        self.num_nodes,
                        ColorSource::Coloring(coloring),
                        offsets,
                        nbr_idx,
                        nbr_w,
                        graph.fields(),
                        bits,
                        h_eff,
                    ),
                }
            }
        }
    }

    pub fn run_sweeps_single(
        &self,
        bits: &mut [u64],
        rng: &mut FastXoshiro256Pp,
        temp: f64,
        num_sweeps: usize,
    ) -> i64 {
        if num_sweeps == 0 || self.num_nodes == 0 {
            return 0;
        }
        let mut h_eff = Vec::with_capacity(self.num_nodes);
        self.init_local_fields(bits, &mut h_eff);
        self.run_sweeps_with_fields(bits, &mut h_eff, rng, temp, num_sweeps)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_sweeps_schedule_single(
        &self,
        bits: &mut [u64],
        rng: &mut FastXoshiro256Pp,
        t_init: f64,
        t_final: f64,
        start_sweep: usize,
        total_sweeps: usize,
        num_sweeps: usize,
    ) -> i64 {
        if num_sweeps == 0 || self.num_nodes == 0 {
            return 0;
        }
        let mut h_eff = Vec::with_capacity(self.num_nodes);
        self.init_local_fields(bits, &mut h_eff);
        self.run_sweeps_schedule_with_fields(
            bits,
            &mut h_eff,
            rng,
            t_init,
            t_final,
            start_sweep,
            total_sweeps,
            num_sweeps,
        )
    }

    pub fn quench_single(&self, bits: &mut [u64]) -> i64 {
        if self.num_nodes == 0 {
            return 0;
        }
        let mut h_eff = Vec::with_capacity(self.num_nodes);
        self.init_local_fields(bits, &mut h_eff);
        self.quench_with_fields(bits, &mut h_eff)
    }

    pub fn run_sweeps_single_full_recompute(
        &self,
        bits: &mut [u64],
        rng: &mut FastXoshiro256Pp,
        temp: f64,
        num_sweeps: usize,
    ) -> i64 {
        if num_sweeps == 0 || self.num_nodes == 0 {
            return 0;
        }
        let GeneralMetropolisStorage::Owned {
            colors,
            offsets,
            nbr_idx,
            nbr_w,
            fields,
        } = &self.storage
        else {
            panic!("run_sweeps_single_full_recompute requires owned GeneralMetropolisGraph");
        };
        let has_fields = !fields.is_empty();
        let reject_cutoff = if temp > 0.0 { -20.0 * temp } else { 0.0 };
        let inv_temp = if temp > 0.0 { 1.0 / temp } else { 0.0 };
        let mut delta_cut = 0i64;

        for _ in 0..num_sweeps {
            for color_verts in colors {
                for &u_u32 in color_verts {
                    let i = u_u32 as usize;
                    let si = (bits[i >> 6] >> (i & 63)) & 1;
                    let lo = offsets[i] as usize;
                    let hi = offsets[i + 1] as usize;
                    let mut g_pair = 0i64;
                    for e in lo..hi {
                        let j = nbr_idx[e] as usize;
                        let sj = (bits[j >> 6] >> (j & 63)) & 1;
                        let w = i64::from(nbr_w[e]);
                        g_pair += if si == sj { w } else { -w };
                    }
                    let (neg_delta_e, delta_obj) = if has_fields {
                        let h = i64::from(fields[i]);
                        let g = (g_pair << 1) + if si != 0 { h << 1 } else { -(h << 1) };
                        (g, g)
                    } else {
                        (g_pair << 1, g_pair)
                    };
                    if metropolis_accept(neg_delta_e, temp, inv_temp, reject_cutoff, rng) {
                        bits[i >> 6] ^= 1u64 << (i & 63);
                        delta_cut += delta_obj;
                    }
                }
            }
        }
        delta_cut
    }

    pub fn quench_single_full_recompute(&self, bits: &mut [u64]) -> i64 {
        if self.num_nodes == 0 {
            return 0;
        }
        let GeneralMetropolisStorage::Owned {
            colors,
            offsets,
            nbr_idx,
            nbr_w,
            fields,
        } = &self.storage
        else {
            panic!("quench_single_full_recompute requires owned GeneralMetropolisGraph");
        };
        let has_fields = !fields.is_empty();
        let mut delta_cut = 0i64;
        loop {
            let mut flipped_any = false;
            for color_verts in colors {
                for &u_u32 in color_verts {
                    let i = u_u32 as usize;
                    let si = (bits[i >> 6] >> (i & 63)) & 1;
                    let lo = offsets[i] as usize;
                    let hi = offsets[i + 1] as usize;
                    let mut g_pair = 0i64;
                    for e in lo..hi {
                        let j = nbr_idx[e] as usize;
                        let sj = (bits[j >> 6] >> (j & 63)) & 1;
                        let w = i64::from(nbr_w[e]);
                        g_pair += if si == sj { w } else { -w };
                    }
                    let (neg_delta_e, delta_obj) = if has_fields {
                        let h = i64::from(fields[i]);
                        let g = (g_pair << 1) + if si != 0 { h << 1 } else { -(h << 1) };
                        (g, g)
                    } else {
                        (g_pair << 1, g_pair)
                    };
                    if neg_delta_e > 0 {
                        bits[i >> 6] ^= 1u64 << (i & 63);
                        delta_cut += delta_obj;
                        flipped_any = true;
                    }
                }
            }
            if !flipped_any {
                break;
            }
        }
        delta_cut
    }
}

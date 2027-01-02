use super::bisector::*;
use super::layout::{Lane16, Lane8, S1ColorGraph, S1ColorStorage};
use super::pinned::*;
use super::w16::*;
use super::w8::*;
use crate::graph::{Adjacency, ColorClassRef, Graph, VertexColoring};
use crate::kernels::phase::{rad_to_u16, RAD_TO_U16};
use rand::distr::{Distribution, Uniform};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

pub struct S1StateW8 {
    pub(super) phases: Vec<Lane8>,
}

impl S1StateW8 {
    pub fn new(num_nodes: usize, seeds: &[u64; 8]) -> Self {
        let dist = Uniform::new(0.0_f64, 2.0 * std::f64::consts::PI).expect("valid uniform range");
        let mut rngs: [ChaCha8Rng; 8] =
            std::array::from_fn(|lane| ChaCha8Rng::seed_from_u64(seeds[lane]));
        let mut phases = Vec::with_capacity(num_nodes);
        for _ in 0..num_nodes {
            let mut row = [0u16; 8];
            for (slot, rng) in row.iter_mut().zip(rngs.iter_mut()) {
                *slot = rad_to_u16(dist.sample(rng));
            }
            phases.push(Lane8(row));
        }
        Self { phases }
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.phases.len()
    }

    pub fn step_sweeps(&mut self, graph: &S1ColorGraph, num_sweeps: usize, alpha_rad: f64) {
        self.step_sweeps_inner(graph, None, num_sweeps, alpha_rad);
    }

    pub fn step_sweeps_with_graph(
        &mut self,
        s1_graph: &S1ColorGraph,
        graph: &Graph,
        coloring: &VertexColoring,
        num_sweeps: usize,
        alpha_rad: f64,
    ) {
        self.step_sweeps_inner(s1_graph, Some((graph, coloring)), num_sweeps, alpha_rad);
    }

    fn step_sweeps_inner(
        &mut self,
        graph: &S1ColorGraph,
        ext: Option<(&Graph, &VertexColoring)>,
        num_sweeps: usize,
        alpha_rad: f64,
    ) {
        assert_eq!(self.phases.len(), graph.num_nodes);
        if let Some((ext_graph, _)) = ext {
            assert_eq!(ext_graph.graph_id(), graph.graph_id);
        }
        if num_sweeps == 0 || alpha_rad == 0.0 {
            return;
        }
        let step_u16 = rad_to_u16(alpha_rad);
        let step_f64 = alpha_rad * RAD_TO_U16;
        match &graph.storage {
            S1ColorStorage::Deg4U16 { colors } => {
                if step_u16 == 0 {
                    return;
                }
                for _ in 0..num_sweeps {
                    for (idxs, nodes) in colors {
                        color_step_deg4_u16_w8(&mut self.phases, idxs, nodes, step_u16);
                    }
                }
            }
            S1ColorStorage::Deg4U32 { colors } => {
                if step_u16 == 0 {
                    return;
                }
                for _ in 0..num_sweeps {
                    for (idxs, nodes) in colors {
                        color_step_deg4_u32_w8(&mut self.phases, idxs, nodes, step_u16);
                    }
                }
            }
            S1ColorStorage::Deg4Ref { num_colors } => {
                let (ext_graph, ext_coloring) =
                    ext.expect("borrowed S1ColorGraph requires step_sweeps_with_graph");
                assert_eq!(ext_coloring.graph_id(), ext_graph.graph_id());
                let n = graph.num_nodes;
                assert_eq!(ext_graph.num_nodes(), n);
                assert_eq!(ext_coloring.num_nodes(), n);
                assert_eq!(ext_coloring.num_colors(), *num_colors);
                if step_u16 == 0 {
                    return;
                }
                let Adjacency::UnitDeg4(adj4) = ext_graph.adj() else {
                    panic!("borrowed S1 Deg4Ref requires Adjacency::UnitDeg4");
                };
                assert_eq!(adj4.len(), n);
                for _ in 0..num_sweeps {
                    for c in 0..ext_coloring.num_colors() {
                        color_step_deg4_ref_w8(
                            &mut self.phases,
                            ext_coloring.color_class(c),
                            adj4,
                            step_u16,
                        );
                    }
                }
            }
            S1ColorStorage::Deg6U16 {
                colors,
                uniform_deg6,
            } => {
                if step_u16 == 0 {
                    return;
                }
                for _ in 0..num_sweeps {
                    for (idxs, nodes) in colors {
                        color_step_deg6_u16_w8(
                            &mut self.phases,
                            idxs,
                            nodes,
                            step_u16,
                            *uniform_deg6,
                        );
                    }
                }
            }
            S1ColorStorage::Deg6U32 {
                colors,
                uniform_deg6,
            } => {
                if step_u16 == 0 {
                    return;
                }
                for _ in 0..num_sweeps {
                    for (idxs, nodes) in colors {
                        color_step_deg6_u32_w8(
                            &mut self.phases,
                            idxs,
                            nodes,
                            step_u16,
                            *uniform_deg6,
                        );
                    }
                }
            }
            S1ColorStorage::CsrI8 {
                colors,
                offsets,
                nbr_idx,
                nbr_w,
            } => {
                if step_u16 == 0 {
                    return;
                }
                for _ in 0..num_sweeps {
                    for idxs in colors {
                        color_step_csr_w8(
                            &mut self.phases,
                            ColorClassRef::Slice(idxs),
                            offsets,
                            nbr_idx,
                            nbr_w,
                            step_u16,
                        );
                    }
                }
            }
            S1ColorStorage::CsrI8Ref { num_colors, nbr_w } => {
                let (ext_graph, ext_coloring) =
                    ext.expect("borrowed S1ColorGraph requires step_sweeps_with_graph");
                assert_eq!(ext_coloring.graph_id(), ext_graph.graph_id());
                let n = graph.num_nodes;
                assert_eq!(ext_graph.num_nodes(), n);
                assert_eq!(ext_coloring.num_nodes(), n);
                assert_eq!(ext_coloring.num_colors(), *num_colors);
                if step_u16 == 0 {
                    return;
                }
                let Adjacency::Csr {
                    offsets, nbr_idx, ..
                } = ext_graph.adj()
                else {
                    panic!("borrowed S1 CsrI8Ref requires Adjacency::Csr");
                };
                assert_eq!(offsets.len(), n + 1);
                assert_eq!(nbr_idx.len(), nbr_w.len());
                assert_eq!(offsets[n] as usize, nbr_idx.len());
                for _ in 0..num_sweeps {
                    for c in 0..ext_coloring.num_colors() {
                        color_step_csr_w8(
                            &mut self.phases,
                            ext_coloring.color_class(c),
                            offsets,
                            nbr_idx,
                            nbr_w,
                            step_u16,
                        );
                    }
                }
            }
            S1ColorStorage::CsrFieldI32 {
                colors,
                offsets,
                nbr_idx,
                nbr_w,
                fields,
                small_coeffs,
                weights_fit_i16,
                force_fits_i32,
                max_abs_force,
            } => {
                let use_exact_u16 = *small_coeffs && step_u16 > 0;
                for _ in 0..num_sweeps {
                    for idxs in colors {
                        color_step_csr_field_i32_w8(
                            &mut self.phases,
                            ColorClassRef::Slice(idxs),
                            offsets,
                            nbr_idx,
                            nbr_w,
                            fields,
                            step_u16,
                            step_f64,
                            use_exact_u16,
                            *weights_fit_i16,
                            *force_fits_i32,
                            *max_abs_force,
                        );
                    }
                }
            }
            S1ColorStorage::CsrFieldI32Ref {
                num_colors,
                num_half_edges,
                has_fields,
                small_coeffs,
                weights_fit_i16,
                force_fits_i32,
                max_abs_force,
            } => {
                let (ext_graph, ext_coloring) =
                    ext.expect("borrowed S1ColorGraph requires step_sweeps_with_graph");
                assert_eq!(ext_coloring.graph_id(), ext_graph.graph_id());
                let n = graph.num_nodes;
                assert_eq!(ext_graph.num_nodes(), n);
                assert_eq!(ext_coloring.num_nodes(), n);
                assert_eq!(ext_coloring.num_colors(), *num_colors);
                let Adjacency::Csr {
                    offsets,
                    nbr_idx,
                    nbr_w,
                } = ext_graph.adj()
                else {
                    panic!("borrowed S1 CsrFieldI32Ref requires Adjacency::Csr");
                };
                let fields = ext_graph.fields();
                assert_eq!(offsets.len(), n + 1);
                assert_eq!(nbr_idx.len(), *num_half_edges);
                assert_eq!(nbr_idx.len(), nbr_w.len());
                assert_eq!(offsets[n] as usize, nbr_idx.len());
                assert_eq!(!fields.is_empty(), *has_fields);
                assert!(fields.is_empty() || fields.len() == n);
                let use_exact_u16 = *small_coeffs && step_u16 > 0;
                for _ in 0..num_sweeps {
                    for c in 0..ext_coloring.num_colors() {
                        color_step_csr_field_i32_w8(
                            &mut self.phases,
                            ext_coloring.color_class(c),
                            offsets,
                            nbr_idx,
                            nbr_w,
                            fields,
                            step_u16,
                            step_f64,
                            use_exact_u16,
                            *weights_fit_i16,
                            *force_fits_i32,
                            *max_abs_force,
                        );
                    }
                }
            }
        }
    }

    pub fn unpack_into(&self, dst: &mut [&mut [u16]]) {
        let count = dst.len().min(8);
        let n = self.phases.len();
        for slice in dst.iter().take(count) {
            assert_eq!(slice.len(), n);
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if count == 8 {
            use std::arch::aarch64::*;
            let blocks = n / 8;
            let tail_start = blocks * 8;
            assert!(blocks * 8 <= self.phases.len());
            assert!(dst.iter().take(8).all(|s| s.len() >= blocks * 8));
            unsafe {
                let src_base = self.phases.as_ptr() as *const u16;
                for blk in 0..blocks {
                    let node = blk * 8;
                    let p_ptr = src_base.add(node * 8);
                    let cols = transpose_8x8_u16([
                        vld1q_u16(p_ptr),
                        vld1q_u16(p_ptr.add(8)),
                        vld1q_u16(p_ptr.add(16)),
                        vld1q_u16(p_ptr.add(24)),
                        vld1q_u16(p_ptr.add(32)),
                        vld1q_u16(p_ptr.add(40)),
                        vld1q_u16(p_ptr.add(48)),
                        vld1q_u16(p_ptr.add(56)),
                    ]);
                    for (lane, &col) in cols.iter().enumerate() {
                        vst1q_u16(dst[lane].as_mut_ptr().add(node), col);
                    }
                }
            }
            for (node, lanes) in self.phases.iter().enumerate().skip(tail_start) {
                for (lane, slice) in dst.iter_mut().take(8).enumerate() {
                    slice[node] = lanes.0[lane];
                }
            }
            return;
        }
        for (node, lanes) in self.phases.iter().enumerate() {
            for (lane, slice) in dst.iter_mut().take(count).enumerate() {
                slice[node] = lanes.0[lane];
            }
        }
    }

    pub fn pack_from(&mut self, src: &[&[u16]]) {
        let count = src.len().min(8);
        let n = self.phases.len();
        for slice in src.iter().take(count) {
            assert_eq!(slice.len(), n);
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if count == 8 {
            use std::arch::aarch64::*;
            let blocks = n / 8;
            let tail_start = blocks * 8;
            assert!(blocks * 8 <= self.phases.len());
            assert!(src.iter().take(8).all(|s| s.len() >= blocks * 8));
            unsafe {
                let dst_base = self.phases.as_mut_ptr() as *mut u16;
                for blk in 0..blocks {
                    let node = blk * 8;
                    let rows = transpose_8x8_u16([
                        vld1q_u16(src[0].as_ptr().add(node)),
                        vld1q_u16(src[1].as_ptr().add(node)),
                        vld1q_u16(src[2].as_ptr().add(node)),
                        vld1q_u16(src[3].as_ptr().add(node)),
                        vld1q_u16(src[4].as_ptr().add(node)),
                        vld1q_u16(src[5].as_ptr().add(node)),
                        vld1q_u16(src[6].as_ptr().add(node)),
                        vld1q_u16(src[7].as_ptr().add(node)),
                    ]);
                    let p_ptr = dst_base.add(node * 8);
                    vst1q_u16(p_ptr, rows[0]);
                    vst1q_u16(p_ptr.add(8), rows[1]);
                    vst1q_u16(p_ptr.add(16), rows[2]);
                    vst1q_u16(p_ptr.add(24), rows[3]);
                    vst1q_u16(p_ptr.add(32), rows[4]);
                    vst1q_u16(p_ptr.add(40), rows[5]);
                    vst1q_u16(p_ptr.add(48), rows[6]);
                    vst1q_u16(p_ptr.add(56), rows[7]);
                }
            }
            for (node, lanes) in self.phases.iter_mut().enumerate().skip(tail_start) {
                for (lane, slice) in src.iter().take(8).enumerate() {
                    lanes.0[lane] = slice[node];
                }
            }
            return;
        }
        for (node, lanes) in self.phases.iter_mut().enumerate() {
            for (lane, slice) in src.iter().take(count).enumerate() {
                lanes.0[lane] = slice[node];
            }
        }
    }

    pub fn fill_lane(&mut self, lane: usize, mut f: impl FnMut(usize) -> u16) {
        assert!(lane < 8);
        for (i, node) in self.phases.iter_mut().enumerate() {
            node.0[lane] = f(i);
        }
    }

    pub fn align_and_binarize_bisector64(
        &self,
        graph: &Graph,
        dst_phases: &mut [&mut [u16]; 8],
        dst_bits: &mut [&mut [u64]; 8],
    ) -> [i64; 8] {
        assert!(!graph.has_fields());
        let n = self.phases.len();
        assert_eq!(n, graph.num_nodes());
        let num_words = n.div_ceil(64);
        for lane in 0..8 {
            assert_eq!(dst_phases[lane].len(), n);
            assert!(dst_bits[lane].len() >= num_words);
        }
        let edges = graph.edges();
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            let (best_cuts, best_thetas) = if graph.weights_fit_i8() {
                bisector64_best_w8_neon(&self.phases, edges)
            } else {
                bisector64_best_w8_portable(&self.phases, edges)
            };
            rotate_unpack_binarize_w8_neon(&self.phases, best_thetas, dst_phases, dst_bits);
            best_cuts
        }
        #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
        {
            let (best_cuts, best_thetas) = bisector64_best_w8_portable(&self.phases, edges);
            rotate_unpack_binarize_w8_portable(&self.phases, best_thetas, dst_phases, dst_bits);
            best_cuts
        }
    }

    pub fn align_and_binarize_bisector64_bits_only(
        &self,
        graph: &Graph,
        dst_bits: &mut [&mut [u64]; 8],
    ) -> [i64; 8] {
        assert!(!graph.has_fields());
        let n = self.phases.len();
        assert_eq!(n, graph.num_nodes());
        let num_words = n.div_ceil(64);
        for bits in dst_bits.iter() {
            assert!(bits.len() >= num_words);
        }
        let edges = graph.edges();
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            let (best_cuts, best_thetas) = if graph.weights_fit_i8() {
                bisector64_best_w8_neon(&self.phases, edges)
            } else {
                bisector64_best_w8_portable(&self.phases, edges)
            };
            rotate_binarize_w8_neon(&self.phases, best_thetas, dst_bits);
            best_cuts
        }
        #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
        {
            let (best_cuts, best_thetas) = bisector64_best_w8_portable(&self.phases, edges);
            rotate_binarize_w8_portable(&self.phases, best_thetas, dst_bits);
            best_cuts
        }
    }

    pub fn unpack_and_binarize_pinned_axis(
        &self,
        graph: &Graph,
        dst_phases: &mut [&mut [u16]; 8],
        dst_bits: &mut [&mut [u64]; 8],
    ) -> [i64; 8] {
        let n = self.phases.len();
        assert_eq!(n, graph.num_nodes());
        let num_words = graph.num_words();
        for lane in 0..8 {
            assert_eq!(dst_phases[lane].len(), n);
            assert!(dst_bits[lane].len() >= num_words);
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            unpack_binarize_pinned_w8_neon(&self.phases, dst_phases, dst_bits);
            pinned_axis_obj_w8_neon(&self.phases, graph)
        }
        #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
        {
            unpack_binarize_pinned_w8_portable(&self.phases, dst_phases, dst_bits);
            pinned_axis_obj_w8_portable(&self.phases, graph)
        }
    }

    pub fn binarize_pinned_axis_bits_only(
        &self,
        graph: &Graph,
        dst_bits: &mut [&mut [u64]; 8],
    ) -> [i64; 8] {
        let n = self.phases.len();
        assert_eq!(n, graph.num_nodes());
        let num_words = graph.num_words();
        for bits in dst_bits.iter() {
            assert!(bits.len() >= num_words);
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            binarize_pinned_w8_neon(&self.phases, dst_bits);
            pinned_axis_obj_w8_neon(&self.phases, graph)
        }
        #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
        {
            binarize_pinned_w8_portable(&self.phases, dst_bits);
            pinned_axis_obj_w8_portable(&self.phases, graph)
        }
    }
}

pub struct S1StateW16 {
    pub(super) phases: Vec<Lane16>,
}

impl S1StateW16 {
    pub fn new(num_nodes: usize, seeds: &[u64; 16]) -> Self {
        let dist = Uniform::new(0.0_f64, 2.0 * std::f64::consts::PI).expect("valid uniform range");
        let mut rngs: [ChaCha8Rng; 16] =
            std::array::from_fn(|lane| ChaCha8Rng::seed_from_u64(seeds[lane]));
        let mut phases = Vec::with_capacity(num_nodes);
        for _ in 0..num_nodes {
            let mut row = [0u16; 16];
            for (slot, rng) in row.iter_mut().zip(rngs.iter_mut()) {
                *slot = rad_to_u16(dist.sample(rng));
            }
            phases.push(Lane16(row));
        }
        Self { phases }
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.phases.len()
    }

    pub fn step_sweeps(&mut self, graph: &S1ColorGraph, num_sweeps: usize, alpha_rad: f64) {
        self.step_sweeps_inner(graph, None, num_sweeps, alpha_rad);
    }

    pub fn step_sweeps_with_graph(
        &mut self,
        s1_graph: &S1ColorGraph,
        graph: &Graph,
        coloring: &VertexColoring,
        num_sweeps: usize,
        alpha_rad: f64,
    ) {
        self.step_sweeps_inner(s1_graph, Some((graph, coloring)), num_sweeps, alpha_rad);
    }

    fn step_sweeps_inner(
        &mut self,
        graph: &S1ColorGraph,
        ext: Option<(&Graph, &VertexColoring)>,
        num_sweeps: usize,
        alpha_rad: f64,
    ) {
        assert_eq!(self.phases.len(), graph.num_nodes);
        if let Some((ext_graph, _)) = ext {
            assert_eq!(ext_graph.graph_id(), graph.graph_id);
        }
        if num_sweeps == 0 || alpha_rad == 0.0 {
            return;
        }
        let step_u16 = rad_to_u16(alpha_rad);
        let step_f64 = alpha_rad * RAD_TO_U16;
        match &graph.storage {
            S1ColorStorage::Deg4U16 { colors } => {
                if step_u16 == 0 {
                    return;
                }
                for _ in 0..num_sweeps {
                    for (idxs, nodes) in colors {
                        color_step_deg4_u16_w16(&mut self.phases, idxs, nodes, step_u16);
                    }
                }
            }
            S1ColorStorage::Deg4U32 { colors } => {
                if step_u16 == 0 {
                    return;
                }
                for _ in 0..num_sweeps {
                    for (idxs, nodes) in colors {
                        color_step_deg4_u32_w16(&mut self.phases, idxs, nodes, step_u16);
                    }
                }
            }
            S1ColorStorage::Deg4Ref { num_colors } => {
                let (ext_graph, ext_coloring) =
                    ext.expect("borrowed S1ColorGraph requires step_sweeps_with_graph");
                assert_eq!(ext_coloring.graph_id(), ext_graph.graph_id());
                let n = graph.num_nodes;
                assert_eq!(ext_graph.num_nodes(), n);
                assert_eq!(ext_coloring.num_nodes(), n);
                assert_eq!(ext_coloring.num_colors(), *num_colors);
                if step_u16 == 0 {
                    return;
                }
                let Adjacency::UnitDeg4(adj4) = ext_graph.adj() else {
                    panic!("borrowed S1 Deg4Ref requires Adjacency::UnitDeg4");
                };
                assert_eq!(adj4.len(), n);
                for _ in 0..num_sweeps {
                    for c in 0..ext_coloring.num_colors() {
                        color_step_deg4_ref_w16(
                            &mut self.phases,
                            ext_coloring.color_class(c),
                            adj4,
                            step_u16,
                        );
                    }
                }
            }
            S1ColorStorage::Deg6U16 {
                colors,
                uniform_deg6,
            } => {
                if step_u16 == 0 {
                    return;
                }
                for _ in 0..num_sweeps {
                    for (idxs, nodes) in colors {
                        color_step_deg6_u16_w16(
                            &mut self.phases,
                            idxs,
                            nodes,
                            step_u16,
                            *uniform_deg6,
                        );
                    }
                }
            }
            S1ColorStorage::Deg6U32 {
                colors,
                uniform_deg6,
            } => {
                if step_u16 == 0 {
                    return;
                }
                for _ in 0..num_sweeps {
                    for (idxs, nodes) in colors {
                        color_step_deg6_u32_w16(
                            &mut self.phases,
                            idxs,
                            nodes,
                            step_u16,
                            *uniform_deg6,
                        );
                    }
                }
            }
            S1ColorStorage::CsrI8 {
                colors,
                offsets,
                nbr_idx,
                nbr_w,
            } => {
                if step_u16 == 0 {
                    return;
                }
                for _ in 0..num_sweeps {
                    for idxs in colors {
                        color_step_csr_w16(
                            &mut self.phases,
                            ColorClassRef::Slice(idxs),
                            offsets,
                            nbr_idx,
                            nbr_w,
                            step_u16,
                        );
                    }
                }
            }
            S1ColorStorage::CsrI8Ref { num_colors, nbr_w } => {
                let (ext_graph, ext_coloring) =
                    ext.expect("borrowed S1ColorGraph requires step_sweeps_with_graph");
                assert_eq!(ext_coloring.graph_id(), ext_graph.graph_id());
                let n = graph.num_nodes;
                assert_eq!(ext_graph.num_nodes(), n);
                assert_eq!(ext_coloring.num_nodes(), n);
                assert_eq!(ext_coloring.num_colors(), *num_colors);
                if step_u16 == 0 {
                    return;
                }
                let Adjacency::Csr {
                    offsets, nbr_idx, ..
                } = ext_graph.adj()
                else {
                    panic!("borrowed S1 CsrI8Ref requires Adjacency::Csr");
                };
                assert_eq!(offsets.len(), n + 1);
                assert_eq!(nbr_idx.len(), nbr_w.len());
                assert_eq!(offsets[n] as usize, nbr_idx.len());
                for _ in 0..num_sweeps {
                    for c in 0..ext_coloring.num_colors() {
                        color_step_csr_w16(
                            &mut self.phases,
                            ext_coloring.color_class(c),
                            offsets,
                            nbr_idx,
                            nbr_w,
                            step_u16,
                        );
                    }
                }
            }
            S1ColorStorage::CsrFieldI32 {
                colors,
                offsets,
                nbr_idx,
                nbr_w,
                fields,
                small_coeffs,
                weights_fit_i16,
                force_fits_i32,
                max_abs_force,
            } => {
                let use_exact_u16 = *small_coeffs && step_u16 > 0;
                for _ in 0..num_sweeps {
                    for idxs in colors {
                        color_step_csr_field_i32_w16(
                            &mut self.phases,
                            ColorClassRef::Slice(idxs),
                            offsets,
                            nbr_idx,
                            nbr_w,
                            fields,
                            step_u16,
                            step_f64,
                            use_exact_u16,
                            *weights_fit_i16,
                            *force_fits_i32,
                            *max_abs_force,
                        );
                    }
                }
            }
            S1ColorStorage::CsrFieldI32Ref {
                num_colors,
                num_half_edges,
                has_fields,
                small_coeffs,
                weights_fit_i16,
                force_fits_i32,
                max_abs_force,
            } => {
                let (ext_graph, ext_coloring) =
                    ext.expect("borrowed S1ColorGraph requires step_sweeps_with_graph");
                assert_eq!(ext_coloring.graph_id(), ext_graph.graph_id());
                let n = graph.num_nodes;
                assert_eq!(ext_graph.num_nodes(), n);
                assert_eq!(ext_coloring.num_nodes(), n);
                assert_eq!(ext_coloring.num_colors(), *num_colors);
                let Adjacency::Csr {
                    offsets,
                    nbr_idx,
                    nbr_w,
                } = ext_graph.adj()
                else {
                    panic!("borrowed S1 CsrFieldI32Ref requires Adjacency::Csr");
                };
                let fields = ext_graph.fields();
                assert_eq!(offsets.len(), n + 1);
                assert_eq!(nbr_idx.len(), *num_half_edges);
                assert_eq!(nbr_idx.len(), nbr_w.len());
                assert_eq!(offsets[n] as usize, nbr_idx.len());
                assert_eq!(!fields.is_empty(), *has_fields);
                assert!(fields.is_empty() || fields.len() == n);
                let use_exact_u16 = *small_coeffs && step_u16 > 0;
                for _ in 0..num_sweeps {
                    for c in 0..ext_coloring.num_colors() {
                        color_step_csr_field_i32_w16(
                            &mut self.phases,
                            ext_coloring.color_class(c),
                            offsets,
                            nbr_idx,
                            nbr_w,
                            fields,
                            step_u16,
                            step_f64,
                            use_exact_u16,
                            *weights_fit_i16,
                            *force_fits_i32,
                            *max_abs_force,
                        );
                    }
                }
            }
        }
    }

    pub fn unpack_into(&self, dst: &mut [&mut [u16]]) {
        let count = dst.len().min(16);
        let n = self.phases.len();
        for slice in dst.iter().take(count) {
            assert_eq!(slice.len(), n);
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if count == 16 {
            use std::arch::aarch64::*;
            let blocks = n / 8;
            let tail_start = blocks * 8;
            assert!(blocks * 8 <= self.phases.len());
            assert!(dst.iter().take(16).all(|s| s.len() >= blocks * 8));
            unsafe {
                let src_base = self.phases.as_ptr() as *const u16;
                for blk in 0..blocks {
                    let node = blk * 8;
                    let p_ptr = src_base.add(node * 16);
                    let cols_lo = transpose_8x8_u16([
                        vld1q_u16(p_ptr),
                        vld1q_u16(p_ptr.add(16)),
                        vld1q_u16(p_ptr.add(32)),
                        vld1q_u16(p_ptr.add(48)),
                        vld1q_u16(p_ptr.add(64)),
                        vld1q_u16(p_ptr.add(80)),
                        vld1q_u16(p_ptr.add(96)),
                        vld1q_u16(p_ptr.add(112)),
                    ]);
                    for (lane, &col) in cols_lo.iter().enumerate() {
                        vst1q_u16(dst[lane].as_mut_ptr().add(node), col);
                    }
                    let cols_hi = transpose_8x8_u16([
                        vld1q_u16(p_ptr.add(8)),
                        vld1q_u16(p_ptr.add(24)),
                        vld1q_u16(p_ptr.add(40)),
                        vld1q_u16(p_ptr.add(56)),
                        vld1q_u16(p_ptr.add(72)),
                        vld1q_u16(p_ptr.add(88)),
                        vld1q_u16(p_ptr.add(104)),
                        vld1q_u16(p_ptr.add(120)),
                    ]);
                    for (lane, &col) in cols_hi.iter().enumerate() {
                        vst1q_u16(dst[lane + 8].as_mut_ptr().add(node), col);
                    }
                }
            }
            for (node, lanes) in self.phases.iter().enumerate().skip(tail_start) {
                for (lane, slice) in dst.iter_mut().take(16).enumerate() {
                    slice[node] = lanes.0[lane];
                }
            }
            return;
        }
        for (node, lanes) in self.phases.iter().enumerate() {
            for (lane, slice) in dst.iter_mut().take(count).enumerate() {
                slice[node] = lanes.0[lane];
            }
        }
    }

    pub fn pack_from(&mut self, src: &[&[u16]]) {
        let count = src.len().min(16);
        let n = self.phases.len();
        for slice in src.iter().take(count) {
            assert_eq!(slice.len(), n);
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if count == 16 {
            use std::arch::aarch64::*;
            let blocks = n / 8;
            let tail_start = blocks * 8;
            assert!(blocks * 8 <= self.phases.len());
            assert!(src.iter().take(16).all(|s| s.len() >= blocks * 8));
            unsafe {
                let dst_base = self.phases.as_mut_ptr() as *mut u16;
                for blk in 0..blocks {
                    let node = blk * 8;
                    let rows_lo = transpose_8x8_u16([
                        vld1q_u16(src[0].as_ptr().add(node)),
                        vld1q_u16(src[1].as_ptr().add(node)),
                        vld1q_u16(src[2].as_ptr().add(node)),
                        vld1q_u16(src[3].as_ptr().add(node)),
                        vld1q_u16(src[4].as_ptr().add(node)),
                        vld1q_u16(src[5].as_ptr().add(node)),
                        vld1q_u16(src[6].as_ptr().add(node)),
                        vld1q_u16(src[7].as_ptr().add(node)),
                    ]);
                    let rows_hi = transpose_8x8_u16([
                        vld1q_u16(src[8].as_ptr().add(node)),
                        vld1q_u16(src[9].as_ptr().add(node)),
                        vld1q_u16(src[10].as_ptr().add(node)),
                        vld1q_u16(src[11].as_ptr().add(node)),
                        vld1q_u16(src[12].as_ptr().add(node)),
                        vld1q_u16(src[13].as_ptr().add(node)),
                        vld1q_u16(src[14].as_ptr().add(node)),
                        vld1q_u16(src[15].as_ptr().add(node)),
                    ]);
                    let p_ptr = dst_base.add(node * 16);
                    for k in 0..8 {
                        vst1q_u16(p_ptr.add(k * 16), rows_lo[k]);
                        vst1q_u16(p_ptr.add(k * 16 + 8), rows_hi[k]);
                    }
                }
            }
            for (node, lanes) in self.phases.iter_mut().enumerate().skip(tail_start) {
                for (lane, slice) in src.iter().take(16).enumerate() {
                    lanes.0[lane] = slice[node];
                }
            }
            return;
        }
        for (node, lanes) in self.phases.iter_mut().enumerate() {
            for (lane, slice) in src.iter().take(count).enumerate() {
                lanes.0[lane] = slice[node];
            }
        }
    }

    pub fn fill_lane(&mut self, lane: usize, mut f: impl FnMut(usize) -> u16) {
        assert!(lane < 16);
        for (i, node) in self.phases.iter_mut().enumerate() {
            node.0[lane] = f(i);
        }
    }

    pub fn align_and_binarize_bisector64(
        &self,
        graph: &Graph,
        dst_phases: &mut [&mut [u16]; 16],
        dst_bits: &mut [&mut [u64]; 16],
    ) -> [i64; 16] {
        assert!(!graph.has_fields());
        let n = self.phases.len();
        assert_eq!(n, graph.num_nodes());
        let num_words = n.div_ceil(64);
        for lane in 0..16 {
            assert_eq!(dst_phases[lane].len(), n);
            assert!(dst_bits[lane].len() >= num_words);
        }
        let edges = graph.edges();
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            let (best_cuts, best_thetas) = if graph.weights_fit_i8() {
                bisector64_best_w16_neon(&self.phases, edges)
            } else {
                bisector64_best_w16_portable(&self.phases, edges)
            };
            rotate_unpack_binarize_w16_neon(&self.phases, best_thetas, dst_phases, dst_bits);
            best_cuts
        }
        #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
        {
            let (best_cuts, best_thetas) = bisector64_best_w16_portable(&self.phases, edges);
            rotate_unpack_binarize_w16_portable(&self.phases, best_thetas, dst_phases, dst_bits);
            best_cuts
        }
    }

    pub fn align_and_binarize_bisector64_bits_only(
        &self,
        graph: &Graph,
        dst_bits: &mut [&mut [u64]; 16],
    ) -> [i64; 16] {
        assert!(!graph.has_fields());
        let n = self.phases.len();
        assert_eq!(n, graph.num_nodes());
        let num_words = n.div_ceil(64);
        for bits in dst_bits.iter() {
            assert!(bits.len() >= num_words);
        }
        let edges = graph.edges();
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            let (best_cuts, best_thetas) = if graph.weights_fit_i8() {
                bisector64_best_w16_neon(&self.phases, edges)
            } else {
                bisector64_best_w16_portable(&self.phases, edges)
            };
            rotate_binarize_w16_neon(&self.phases, best_thetas, dst_bits);
            best_cuts
        }
        #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
        {
            let (best_cuts, best_thetas) = bisector64_best_w16_portable(&self.phases, edges);
            rotate_binarize_w16_portable(&self.phases, best_thetas, dst_bits);
            best_cuts
        }
    }

    pub fn unpack_and_binarize_pinned_axis(
        &self,
        graph: &Graph,
        dst_phases: &mut [&mut [u16]; 16],
        dst_bits: &mut [&mut [u64]; 16],
    ) -> [i64; 16] {
        let n = self.phases.len();
        assert_eq!(n, graph.num_nodes());
        let num_words = graph.num_words();
        for lane in 0..16 {
            assert_eq!(dst_phases[lane].len(), n);
            assert!(dst_bits[lane].len() >= num_words);
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            unpack_binarize_pinned_w16_neon(&self.phases, dst_phases, dst_bits);
            pinned_axis_obj_w16_neon(&self.phases, graph)
        }
        #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
        {
            unpack_binarize_pinned_w16_portable(&self.phases, dst_phases, dst_bits);
            pinned_axis_obj_w16_portable(&self.phases, graph)
        }
    }

    pub fn binarize_pinned_axis_bits_only(
        &self,
        graph: &Graph,
        dst_bits: &mut [&mut [u64]; 16],
    ) -> [i64; 16] {
        let n = self.phases.len();
        assert_eq!(n, graph.num_nodes());
        let num_words = graph.num_words();
        for bits in dst_bits.iter() {
            assert!(bits.len() >= num_words);
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            binarize_pinned_w16_neon(&self.phases, dst_bits);
            pinned_axis_obj_w16_neon(&self.phases, graph)
        }
        #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
        {
            binarize_pinned_w16_portable(&self.phases, dst_bits);
            pinned_axis_obj_w16_portable(&self.phases, graph)
        }
    }
}

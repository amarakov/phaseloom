use super::{Adjacency, Graph, INDEX_MASK_U32};
use std::collections::VecDeque;

#[derive(Debug, Clone, Copy)]
pub enum ColorClassRef<'a> {
    Range { start: u32, len: u32 },
    Slice(&'a [u32]),
}

impl ColorClassRef<'_> {
    #[inline(always)]
    pub fn len(self) -> usize {
        match self {
            Self::Range { len, .. } => len as usize,
            Self::Slice(verts) => verts.len(),
        }
    }

    #[inline(always)]
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    #[inline(always)]
    pub fn for_each_usize(self, mut f: impl FnMut(usize)) {
        match self {
            Self::Range { start, len } => {
                let s = start as usize;
                let e = s + len as usize;
                for i in s..e {
                    f(i);
                }
            }
            Self::Slice(verts) => {
                for &u in verts {
                    f(u as usize);
                }
            }
        }
    }
}

fn expand_contiguous_ranges(ranges: &[(u32, u32)]) -> Vec<Vec<u32>> {
    ranges
        .iter()
        .map(|&(start, len)| (0..len).map(|k| start + k).collect())
        .collect()
}

#[derive(Debug)]
enum ColorClassLayout {
    Indexed(Vec<Vec<u32>>),
    ContiguousRanges {
        ranges: Vec<(u32, u32)>,
        cached_indexed: std::sync::OnceLock<Vec<Vec<u32>>>,
    },
}

impl Clone for ColorClassLayout {
    fn clone(&self) -> Self {
        match self {
            Self::Indexed(classes) => Self::Indexed(classes.clone()),
            Self::ContiguousRanges { ranges, .. } => Self::ContiguousRanges {
                ranges: ranges.clone(),
                cached_indexed: std::sync::OnceLock::new(),
            },
        }
    }
}

#[derive(Debug, Clone)]
pub struct VertexColoring {
    graph_id: u64,
    num_nodes: usize,
    is_bipartite: bool,
    layout: ColorClassLayout,
}

impl VertexColoring {
    pub fn compute(graph: &Graph) -> Self {
        let graph_id = graph.graph_id();
        let n = graph.num_nodes();
        if n == 0 {
            return Self {
                graph_id,
                num_nodes: 0,
                is_bipartite: true,
                layout: ColorClassLayout::Indexed(Vec::new()),
            };
        }
        if let Some(two_colors) = try_bfs_two_color(graph) {
            return Self {
                graph_id,
                num_nodes: n,
                is_bipartite: true,
                layout: ColorClassLayout::Indexed(two_colors),
            };
        }
        let greedy_colors = greedy_vertex_color(graph);
        Self {
            graph_id,
            num_nodes: n,
            is_bipartite: false,
            layout: ColorClassLayout::Indexed(greedy_colors),
        }
    }

    pub fn from_contiguous_ranges(
        graph_id: u64,
        num_nodes: usize,
        is_bipartite: bool,
        ranges: Vec<(u32, u32)>,
    ) -> Self {
        assert!(
            num_nodes <= u32::MAX as usize,
            "num_nodes {} exceeds u32::MAX",
            num_nodes
        );
        let mut expected = 0u64;
        for &(start, len) in &ranges {
            assert_eq!(
                u64::from(start),
                expected,
                "contiguous color ranges must partition 0..num_nodes without gaps or overlap"
            );
            expected = expected
                .checked_add(u64::from(len))
                .expect("contiguous color range length overflow");
        }
        assert_eq!(
            expected, num_nodes as u64,
            "contiguous color range total length must equal num_nodes"
        );
        Self {
            graph_id,
            num_nodes,
            is_bipartite,
            layout: ColorClassLayout::ContiguousRanges {
                ranges,
                cached_indexed: std::sync::OnceLock::new(),
            },
        }
    }

    pub fn to_rcm_contiguous_ranges(&self, new_graph_id: u64) -> Self {
        assert!(
            self.num_nodes <= u32::MAX as usize,
            "num_nodes {} exceeds u32::MAX",
            self.num_nodes
        );
        let num_colors = self.num_colors();
        let mut ranges = Vec::with_capacity(num_colors);
        let mut acc = 0u32;
        for c in 0..num_colors {
            let len = self.color_class(c).len() as u32;
            ranges.push((acc, len));
            acc = acc
                .checked_add(len)
                .expect("RCM contiguous color range overflow");
        }
        assert_eq!(acc as usize, self.num_nodes);
        Self {
            graph_id: new_graph_id,
            num_nodes: self.num_nodes,
            is_bipartite: self.is_bipartite,
            layout: ColorClassLayout::ContiguousRanges {
                ranges,
                cached_indexed: std::sync::OnceLock::new(),
            },
        }
    }

    pub fn detect_contiguous_ranges(&self) -> Option<Vec<(u32, u32)>> {
        match &self.layout {
            ColorClassLayout::ContiguousRanges { ranges, .. } => Some(ranges.clone()),
            ColorClassLayout::Indexed(classes) => {
                if self.num_nodes > u32::MAX as usize {
                    return None;
                }
                let mut ranges = Vec::with_capacity(classes.len());
                let mut expected = 0usize;
                for verts in classes {
                    let start = expected;
                    for &u in verts {
                        if u as usize != expected {
                            return None;
                        }
                        expected += 1;
                    }
                    ranges.push((start as u32, verts.len() as u32));
                }
                if expected == self.num_nodes {
                    Some(ranges)
                } else {
                    None
                }
            }
        }
    }

    pub fn into_compact_if_contiguous(self) -> Self {
        if matches!(self.layout, ColorClassLayout::ContiguousRanges { .. }) {
            return self;
        }
        if let Some(ranges) = self.detect_contiguous_ranges() {
            Self {
                graph_id: self.graph_id,
                num_nodes: self.num_nodes,
                is_bipartite: self.is_bipartite,
                layout: ColorClassLayout::ContiguousRanges {
                    ranges,
                    cached_indexed: std::sync::OnceLock::new(),
                },
            }
        } else {
            self
        }
    }

    pub fn ensure_indexed(&mut self) {
        if let ColorClassLayout::ContiguousRanges {
            ranges,
            cached_indexed,
        } = &mut self.layout
        {
            let classes = cached_indexed
                .take()
                .unwrap_or_else(|| expand_contiguous_ranges(ranges));
            self.layout = ColorClassLayout::Indexed(classes);
        }
    }

    pub fn colors_to_vec(&self) -> Vec<Vec<u32>> {
        match &self.layout {
            ColorClassLayout::Indexed(classes) => classes.clone(),
            ColorClassLayout::ContiguousRanges {
                ranges,
                cached_indexed,
            } => {
                if let Some(classes) = cached_indexed.get() {
                    classes.clone()
                } else {
                    expand_contiguous_ranges(ranges)
                }
            }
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
    pub fn is_bipartite(&self) -> bool {
        self.is_bipartite
    }

    #[inline]
    pub fn is_stored_contiguous(&self) -> bool {
        matches!(self.layout, ColorClassLayout::ContiguousRanges { .. })
    }

    #[inline]
    pub fn contiguous_ranges(&self) -> Option<&[(u32, u32)]> {
        match &self.layout {
            ColorClassLayout::ContiguousRanges { ranges, .. } => Some(ranges.as_slice()),
            ColorClassLayout::Indexed(_) => None,
        }
    }

    #[inline]
    pub fn num_colors(&self) -> usize {
        match &self.layout {
            ColorClassLayout::Indexed(classes) => classes.len(),
            ColorClassLayout::ContiguousRanges { ranges, .. } => ranges.len(),
        }
    }

    #[inline]
    pub fn color_class(&self, color_idx: usize) -> ColorClassRef<'_> {
        match &self.layout {
            ColorClassLayout::Indexed(classes) => ColorClassRef::Slice(&classes[color_idx]),
            ColorClassLayout::ContiguousRanges { ranges, .. } => {
                let (start, len) = ranges[color_idx];
                ColorClassRef::Range { start, len }
            }
        }
    }

    #[inline]
    pub fn colors(&self) -> &[Vec<u32>] {
        match &self.layout {
            ColorClassLayout::Indexed(classes) => classes,
            ColorClassLayout::ContiguousRanges {
                ranges,
                cached_indexed,
            } => cached_indexed
                .get_or_init(|| expand_contiguous_ranges(ranges))
                .as_slice(),
        }
    }

    pub fn heap_bytes(&self) -> usize {
        match &self.layout {
            ColorClassLayout::Indexed(classes) => classes
                .iter()
                .map(|v| v.len() * std::mem::size_of::<u32>())
                .sum(),
            ColorClassLayout::ContiguousRanges {
                ranges,
                cached_indexed,
            } => {
                let base = ranges.len() * std::mem::size_of::<(u32, u32)>();
                let cached = cached_indexed.get().map_or(0, |classes| {
                    classes
                        .iter()
                        .map(|v| v.len() * std::mem::size_of::<u32>())
                        .sum()
                });
                base + cached
            }
        }
    }

    pub fn is_contiguous(&self, num_nodes: usize) -> bool {
        match &self.layout {
            ColorClassLayout::Indexed(classes) => {
                let mut expected = 0usize;
                for verts in classes {
                    for &u in verts {
                        if u as usize != expected {
                            return false;
                        }
                        expected += 1;
                    }
                }
                expected == num_nodes
            }
            ColorClassLayout::ContiguousRanges { ranges, .. } => {
                let mut expected = 0u64;
                for &(start, len) in ranges {
                    if u64::from(start) != expected {
                        return false;
                    }
                    expected += u64::from(len);
                }
                expected == num_nodes as u64
            }
        }
    }
}

fn try_bfs_two_color(graph: &Graph) -> Option<Vec<Vec<u32>>> {
    let n = graph.num_nodes();
    assert!(n <= u32::MAX as usize, "num_nodes {} exceeds u32::MAX", n);
    let mut color = vec![-1i8; n];
    let mut queue: VecDeque<u32> = VecDeque::new();
    let mut even_count = 0usize;

    for start in 0..n {
        if color[start] != -1 {
            continue;
        }
        color[start] = 0;
        even_count += 1;
        queue.push_back(start as u32);
        while let Some(u_u32) = queue.pop_front() {
            let u = u_u32 as usize;
            let next_c = 1 - color[u];
            match graph.adj() {
                Adjacency::UnitDeg4(adj4) => {
                    for &entry in &adj4[u] {
                        let v_u32 = entry & INDEX_MASK_U32;
                        let v = v_u32 as usize;
                        if color[v] == -1 {
                            color[v] = next_c;
                            if next_c == 0 {
                                even_count += 1;
                            }
                            queue.push_back(v_u32);
                        } else if color[v] != next_c {
                            return None;
                        }
                    }
                }
                Adjacency::Csr {
                    offsets, nbr_idx, ..
                } => {
                    let lo = offsets[u] as usize;
                    let hi = offsets[u + 1] as usize;
                    for &v_u32 in &nbr_idx[lo..hi] {
                        let v = v_u32 as usize;
                        if color[v] == -1 {
                            color[v] = next_c;
                            if next_c == 0 {
                                even_count += 1;
                            }
                            queue.push_back(v_u32);
                        } else if color[v] != next_c {
                            return None;
                        }
                    }
                }
            }
        }
    }
    drop(queue);

    let mut even = Vec::with_capacity(even_count);
    let mut odd = Vec::with_capacity(n - even_count);
    for (u, &c) in color.iter().enumerate() {
        if c == 0 {
            even.push(u as u32);
        } else {
            odd.push(u as u32);
        }
    }
    drop(color);
    let mut classes = Vec::with_capacity(2);
    if !even.is_empty() {
        classes.push(even);
    }
    if !odd.is_empty() {
        classes.push(odd);
    }
    Some(classes)
}

fn greedy_vertex_color(graph: &Graph) -> Vec<Vec<u32>> {
    let n = graph.num_nodes();
    let mut color = vec![u32::MAX; n];
    let mut num_colors = 0usize;
    let mut overflow_mark: Vec<u32> = Vec::new();
    let mut overflow_stamp = 0u32;

    match graph.adj() {
        Adjacency::UnitDeg4(adj4) => {
            for (u, row) in adj4.iter().enumerate() {
                let mut mask = 0u64;
                for &entry in row {
                    let cv = color[(entry & INDEX_MASK_U32) as usize];
                    if cv != u32::MAX {
                        debug_assert!(cv < 5);
                        mask |= 1u64 << cv;
                    }
                }
                let chosen = (!mask).trailing_zeros();
                color[u] = chosen;
                if (chosen as usize) + 1 > num_colors {
                    num_colors = (chosen as usize) + 1;
                }
            }
        }
        Adjacency::Csr {
            offsets, nbr_idx, ..
        } => {
            for u in 0..n {
                let mut mask = 0u64;
                let mut has_high = false;
                let lo = offsets[u] as usize;
                let hi = offsets[u + 1] as usize;
                for &v_u32 in &nbr_idx[lo..hi] {
                    let cv = color[v_u32 as usize];
                    if cv != u32::MAX {
                        if cv < 64 {
                            mask |= 1u64 << cv;
                        } else {
                            has_high = true;
                        }
                    }
                }

                let chosen = if mask != u64::MAX {
                    (!mask).trailing_zeros()
                } else {
                    overflow_stamp += 1;
                    if overflow_mark.len() < num_colors + 1 {
                        overflow_mark.resize(num_colors + 1, 0);
                    }
                    if has_high {
                        for &v_u32 in &nbr_idx[lo..hi] {
                            let cv = color[v_u32 as usize];
                            if cv != u32::MAX && cv >= 64 {
                                overflow_mark[cv as usize] = overflow_stamp;
                            }
                        }
                    }
                    let mut c = 64usize;
                    while c < overflow_mark.len() && overflow_mark[c] == overflow_stamp {
                        c += 1;
                    }
                    c as u32
                };

                color[u] = chosen;
                if (chosen as usize) + 1 > num_colors {
                    num_colors = (chosen as usize) + 1;
                }
            }
        }
    }

    drop(overflow_mark);
    let mut counts = vec![0usize; num_colors];
    for &c in &color {
        counts[c as usize] += 1;
    }
    let mut classes: Vec<Vec<u32>> = counts.into_iter().map(Vec::with_capacity).collect();
    for (u, &c) in color.iter().enumerate() {
        classes[c as usize].push(u as u32);
    }
    drop(color);
    classes
}

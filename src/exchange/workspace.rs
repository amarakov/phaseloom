use crate::graph::Graph;
use std::ops::{Deref, DerefMut};
use std::sync::Mutex;

#[inline]
pub(crate) fn rgcx_cluster_cap(num_nodes: usize, has_fields: bool) -> usize {
    if has_fields {
        num_nodes.max(1)
    } else {
        (num_nodes / 2).max(1)
    }
}

#[inline]
pub fn estimate_rgcx_workspace_bytes(num_nodes: usize, has_fields: bool) -> usize {
    let words = num_nodes.div_ceil(64);
    let cluster_cap = rgcx_cluster_cap(num_nodes, has_fields);
    words
        .saturating_mul(8)
        .saturating_add(words.saturating_mul(8))
        .saturating_add(cluster_cap.saturating_mul(4))
}

#[derive(Debug, Clone)]
pub struct RgcxWorkspace {
    pub(super) xor_bits: Vec<u64>,
    pub(super) visited_bits: Vec<u64>,
    pub(super) cluster: Vec<u32>,
}

impl RgcxWorkspace {
    pub fn new(graph: &Graph) -> Self {
        let cluster_cap = rgcx_cluster_cap(graph.num_nodes(), graph.has_fields());
        let num_words = graph.num_words();
        Self {
            xor_bits: vec![0u64; num_words],
            visited_bits: vec![0u64; num_words],
            cluster: vec![0u32; cluster_cap],
        }
    }

    pub fn resize_for_graph(&mut self, graph: &Graph) {
        let num_words = graph.num_words();
        let cluster_cap = rgcx_cluster_cap(graph.num_nodes(), graph.has_fields());
        self.xor_bits.resize(num_words, 0);
        self.visited_bits.resize(num_words, 0);
        self.visited_bits.fill(0);
        self.cluster.resize(cluster_cap, 0);
    }

    #[inline]
    pub fn heap_bytes(&self) -> usize {
        self.xor_bits
            .len()
            .saturating_mul(8)
            .saturating_add(self.visited_bits.len().saturating_mul(8))
            .saturating_add(self.cluster.len().saturating_mul(4))
    }
}

pub(crate) struct ScratchPool<T> {
    items: Mutex<Vec<T>>,
}

pub(crate) struct ScratchGuard<'a, T> {
    pool: &'a ScratchPool<T>,
    item: Option<T>,
}

impl<T> ScratchPool<T> {
    pub(crate) fn new(items: Vec<T>) -> Self {
        Self {
            items: Mutex::new(items),
        }
    }

    pub(crate) fn checkout(&self, fallback: impl FnOnce() -> T) -> ScratchGuard<'_, T> {
        let popped = self
            .items
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop();
        let item = popped.unwrap_or_else(fallback);
        ScratchGuard {
            pool: self,
            item: Some(item),
        }
    }

    pub(crate) fn into_inner(self) -> Vec<T> {
        self.items
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
    }
}

impl<T> Deref for ScratchGuard<'_, T> {
    type Target = T;
    fn deref(&self) -> &Self::Target {
        self.item.as_ref().expect("scratch guard occupied")
    }
}

impl<T> DerefMut for ScratchGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.item.as_mut().expect("scratch guard occupied")
    }
}

impl<T> Drop for ScratchGuard<'_, T> {
    fn drop(&mut self) {
        if let Some(item) = self.item.take() {
            if let Ok(mut guard) = self.pool.items.lock() {
                guard.push(item);
            }
        }
    }
}

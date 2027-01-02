use crate::graph::Graph;

#[derive(Debug, Clone)]
pub struct TorusMatchingRepair(());

impl TorusMatchingRepair {
    #[inline]
    pub fn heap_bytes(&self) -> usize {
        0
    }

    #[inline]
    pub fn verify_matches_graph(&self, _graph: &Graph) -> Result<(), String> {
        Err("torus-cert feature is disabled".to_string())
    }
}

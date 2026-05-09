/// Summary statistics of a constraint manifold.
#[derive(Debug, Clone, PartialEq)]
pub struct ManifoldStats {
    pub ambient_dim: usize,
    pub intrinsic_dim: usize,
    pub compression_ratio: f64,
    pub avg_curvature: f64,
}

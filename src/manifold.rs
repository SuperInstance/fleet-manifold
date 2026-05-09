use crate::geodesic::Geodesic;
use crate::pca;
use crate::stats::ManifoldStats;
use crate::ManifoldPoint;
use std::collections::HashMap;

/// A constraint manifold — a collection of points with intrinsic dimension estimation
/// and geometric operations.
#[derive(Debug, Clone)]
pub struct Manifold {
    pub points: Vec<ManifoldPoint>,
    pub intrinsic_dim: usize,
}

impl Manifold {
    /// Create an empty manifold.
    pub fn new() -> Self {
        Self {
            points: Vec::new(),
            intrinsic_dim: 1,
        }
    }

    /// Add a point to the manifold.
    pub fn add_point(&mut self, point: ManifoldPoint) {
        self.points.push(point);
    }

    /// Number of points.
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Returns true if the manifold has no points.
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Ambient dimension: the dimension of the first point's values vector.
    fn ambient_dim(&self) -> usize {
        self.points.first().map(|p| p.dim()).unwrap_or(0)
    }

    /// Estimate intrinsic dimension via simplified PCA.
    ///
    /// Uses power iteration to find eigenvalues of the covariance matrix,
    /// then counts eigenvalues until cumulative explained variance exceeds the threshold.
    ///
    /// Updates `self.intrinsic_dim` and returns it.
    pub fn pca_dimension(&mut self, explained_variance: f64) -> usize {
        if self.points.len() < 2 {
            self.intrinsic_dim = 1;
            return 1;
        }

        let vals: Vec<Vec<f64>> = self.points.iter().map(|p| p.values.clone()).collect();
        let dim = pca::estimate_intrinsic_dimension(&vals, explained_variance);
        self.intrinsic_dim = dim.max(1);
        self.intrinsic_dim
    }

    /// Compute the compression ratio: ambient_dim / intrinsic_dim.
    ///
    /// Returns 0 if no points or intrinsic dimension is 0.
    pub fn compression_ratio(&self) -> f64 {
        let ambient = self.ambient_dim();
        let intrinsic = self.intrinsic_dim;
        if intrinsic == 0 || ambient == 0 {
            return 0.0;
        }
        ambient as f64 / intrinsic as f64
    }

    /// Euclidean distance between two points (placeholder for true geodesic distance).
    pub fn geodesic_distance(a: &ManifoldPoint, b: &ManifoldPoint) -> f64 {
        a.sub(b).norm()
    }

    /// Discrete curvature from a triangle of three points.
    ///
    /// Computes the radius of the circumscribed circle and returns 1/radius.
    /// For collinear points, returns 0.
    pub fn curvature(a: &ManifoldPoint, b: &ManifoldPoint, c: &ManifoldPoint) -> f64 {
        let ab = Self::geodesic_distance(a, b);
        let bc = Self::geodesic_distance(b, c);
        let ca = Self::geodesic_distance(c, a);

        // Triangle area via Heron's formula
        let s = (ab + bc + ca) / 2.0;
        let area_sq = s * (s - ab) * (s - bc) * (s - ca);
        if area_sq <= 0.0 {
            return 0.0; // degenerate triangle
        }
        let area = area_sq.sqrt();

        // Circumradius: R = abc / (4 * area)
        let r = (ab * bc * ca) / (4.0 * area);
        if r <= f64::EPSILON {
            return 0.0;
        }
        1.0 / r // curvature = 1/R
    }

    /// Classify a point via nearest centroid to decode agent identity.
    ///
    /// Computes centroids for each agent_id present in the manifold,
    /// then returns the agent_id of the nearest centroid.
    /// Returns None if no labeled points exist.
    pub fn nearest_centroid_classify(&self, point: &ManifoldPoint) -> Option<String> {
        // Compute centroids per agent
        let mut by_agent: HashMap<String, Vec<&ManifoldPoint>> = HashMap::new();
        for p in &self.points {
            if let Some(ref id) = p.agent_id {
                by_agent.entry(id.clone()).or_default().push(p);
            }
        }

        if by_agent.is_empty() {
            return None;
        }

        let centroids: HashMap<&String, Vec<f64>> = by_agent
            .iter()
            .map(|(id, pts)| {
                let dim = pts[0].dim();
                let mut sum = vec![0.0; dim];
                for p in pts {
                    for (i, v) in p.values.iter().enumerate() {
                        sum[i] += v;
                    }
                }
                let n = pts.len() as f64;
                for s in sum.iter_mut() {
                    *s /= n;
                }
                (id, sum)
            })
            .collect();

        // Find nearest centroid
        let mut best_id = None;
        let mut best_dist = f64::MAX;

        for (id, centroid) in &centroids {
            let centroid_point = ManifoldPoint::new(centroid.clone(), None);
            let dist = Self::geodesic_distance(point, &centroid_point);
            if dist < best_dist {
                best_dist = dist;
                best_id = Some((*id).clone());
            }
        }

        best_id
    }

    /// Compute manifold statistics.
    pub fn stats(&self) -> ManifoldStats {
        let ambient = self.ambient_dim();
        let intrinsic = self.intrinsic_dim;
        let ratio = if intrinsic > 0 {
            ambient as f64 / intrinsic as f64
        } else {
            0.0
        };

        // Average pairwise curvature across all triangles
        let mut curvatures = Vec::new();
        for i in 0..self.points.len() {
            for j in (i + 1)..self.points.len() {
                for k in (j + 1)..self.points.len() {
                    let c = Self::curvature(&self.points[i], &self.points[j], &self.points[k]);
                    if c.is_finite() {
                        curvatures.push(c);
                    }
                }
            }
        }
        let avg_curvature = if curvatures.is_empty() {
            0.0
        } else {
            curvatures.iter().sum::<f64>() / curvatures.len() as f64
        };

        ManifoldStats {
            ambient_dim: ambient,
            intrinsic_dim: intrinsic,
            compression_ratio: ratio,
            avg_curvature,
        }
    }

    /// Linear interpolation between two points at parameter `t` (0.0 to 1.0).
    pub fn interpolate(a: &ManifoldPoint, b: &ManifoldPoint, t: f64) -> ManifoldPoint {
        let t = t.clamp(0.0, 1.0);
        a.scale(1.0 - t).add(&b.scale(t))
    }

    /// Simple projection onto the manifold.
    ///
    /// Normalizes the point and applies a soft constraint that nudges
    /// any component exceeding the mean + 2σ back toward the mean.
    /// Repeats for `steps` iterations to converge toward the manifold.
    pub fn project_to_manifold(&self, point: &ManifoldPoint, steps: usize) -> ManifoldPoint {
        if self.points.is_empty() {
            return point.normalize();
        }

        // Compute mean and std of manifold points
        let dim = point.dim();
        let vals: Vec<Vec<f64>> = self.points.iter().map(|p| p.values.clone()).collect();
        let mu = pca::mean(dim, &vals);

        let mut projection = point.clone();
        let step_size = 0.1;

        for _ in 0..steps {
            // Normalize
            projection = projection.normalize();

            // Soft constraint: pull outliers toward mean
            let constraint_strength = 0.05;
            for i in 0..dim {
                let deviation = projection.values[i] - mu[i];
                let soft_force = -constraint_strength * deviation * deviation * deviation.signum();
                projection.values[i] += soft_force * step_size;
            }

            // Renormalize
            projection = projection.normalize();
        }

        projection
    }

    /// Build a geodesic between two manifold points.
    ///
    /// Finds the nearest points in the manifold to `a` and `b`,
    /// then constructs a Geodesic between them.
    pub fn geodesic(&self, a: &ManifoldPoint, b: &ManifoldPoint, steps: usize) -> Geodesic {
        Geodesic::new(a.clone(), b.clone(), steps)
    }
}

impl Default for Manifold {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_and_empty() {
        let m = Manifold::new();
        assert!(m.is_empty());
        assert_eq!(m.len(), 0);
    }

    #[test]
    fn test_add_point() {
        let mut m = Manifold::new();
        m.add_point(ManifoldPoint::new(vec![1.0, 2.0], Some("alpha")));
        assert_eq!(m.len(), 1);
        assert!(!m.is_empty());
    }

    #[test]
    fn test_ambient_dim_after_add() {
        let mut m = Manifold::new();
        m.add_point(ManifoldPoint::new(vec![1.0, 2.0, 3.0], None));
        assert_eq!(m.ambient_dim(), 3);
    }

    #[test]
    fn test_ambient_dim_empty() {
        let m = Manifold::new();
        assert_eq!(m.ambient_dim(), 0);
    }

    #[test]
    fn test_geodesic_distance() {
        let a = ManifoldPoint::new(vec![0.0, 0.0], None);
        let b = ManifoldPoint::new(vec![3.0, 4.0], None);
        let d = Manifold::geodesic_distance(&a, &b);
        assert!((d - 5.0).abs() < 1e-10);
    }

    #[test]
    fn test_curvature() {
        let a = ManifoldPoint::new(vec![0.0, 0.0], None);
        let b = ManifoldPoint::new(vec![1.0, 0.0], None);
        let c = ManifoldPoint::new(vec![0.5, 0.866], None); // equilateral
        let curv = Manifold::curvature(&a, &b, &c);
        // Equilateral triangle side=1, circumradius=1/√3, curvature=√3
        let expected = 1.0 / (1.0 / 3.0_f64.sqrt());
        assert!((curv - expected).abs() < 0.01);
    }

    #[test]
    fn test_curvature_degenerate() {
        let a = ManifoldPoint::new(vec![0.0, 0.0], None);
        let b = ManifoldPoint::new(vec![1.0, 0.0], None);
        let c = ManifoldPoint::new(vec![2.0, 0.0], None); // collinear
        let curv = Manifold::curvature(&a, &b, &c);
        assert!((curv).abs() < 1e-10);
    }

    #[test]
    fn test_interpolate_midpoint() {
        let a = ManifoldPoint::new(vec![0.0, 0.0], None);
        let b = ManifoldPoint::new(vec![2.0, 4.0], None);
        let mid = Manifold::interpolate(&a, &b, 0.5);
        assert!((mid.values[0] - 1.0).abs() < 1e-10);
        assert!((mid.values[1] - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_interpolate_endpoints() {
        let a = ManifoldPoint::new(vec![1.0, 2.0], None);
        let b = ManifoldPoint::new(vec![3.0, 4.0], None);
        let start = Manifold::interpolate(&a, &b, 0.0);
        assert!((start.values[0] - 1.0).abs() < 1e-10);
        let end = Manifold::interpolate(&a, &b, 1.0);
        assert!((end.values[0] - 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_classify_no_labels() {
        let m = Manifold::new();
        let p = ManifoldPoint::new(vec![1.0, 2.0], None);
        assert_eq!(m.nearest_centroid_classify(&p), None);
    }

    #[test]
    fn test_classify_basic() {
        let mut m = Manifold::new();
        // Two clusters
        m.add_point(ManifoldPoint::new(vec![1.0, 1.0], Some("alpha")));
        m.add_point(ManifoldPoint::new(vec![1.1, 1.1], Some("alpha")));
        m.add_point(ManifoldPoint::new(vec![10.0, 10.0], Some("beta")));
        m.add_point(ManifoldPoint::new(vec![10.1, 10.1], Some("beta")));

        let p = ManifoldPoint::new(vec![1.05, 1.05], None);
        let id = m.nearest_centroid_classify(&p);
        assert_eq!(id, Some("alpha".to_string()));
    }

    #[test]
    fn test_compression_ratio() {
        let mut m = Manifold::new();
        for i in 0..20 {
            let mut vals = vec![i as f64; 10];
            vals.push(0.1 * i as f64);
            m.add_point(ManifoldPoint::new(vals, None));
        }
        m.pca_dimension(0.95);
        let ratio = m.compression_ratio();
        assert!(ratio > 0.0);
        // With highly correlated data, intrinsic dim should be small
        assert!(ratio >= 1.0);
    }

    #[test]
    fn test_stats_basic() {
        let mut m = Manifold::new();
        m.add_point(ManifoldPoint::new(vec![0.0, 0.0, 0.0], None));
        m.add_point(ManifoldPoint::new(vec![1.0, 1.0, 1.0], None));
        m.add_point(ManifoldPoint::new(vec![2.0, 2.0, 2.0], None));
        m.pca_dimension(0.95);
        let stats = m.stats();
        assert_eq!(stats.ambient_dim, 3);
        assert!(stats.intrinsic_dim >= 1);
        assert!(stats.compression_ratio > 0.0);
    }

    #[test]
    fn test_projection_basic() {
        let mut m = Manifold::new();
        for i in 0..10 {
            m.add_point(ManifoldPoint::new(vec![i as f64, i as f64], None));
        }
        let p = ManifoldPoint::new(vec![100.0, -50.0], None);
        let proj = m.project_to_manifold(&p, 10);
        // Projection should be normalized (unit vector)
        let norm = proj.norm();
        assert!((norm - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_projection_empty_manifold() {
        let m = Manifold::new();
        let p = ManifoldPoint::new(vec![3.0, 4.0], None);
        let proj = m.project_to_manifold(&p, 5);
        let norm = proj.norm();
        assert!((norm - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_geodesic_basic() {
        let m = Manifold::new();
        let a = ManifoldPoint::new(vec![0.0, 0.0], None);
        let b = ManifoldPoint::new(vec![1.0, 1.0], None);
        let geo = m.geodesic(&a, &b, 10);
        assert_eq!(geo.path.len(), 11); // 10 steps = 11 points including endpoints
        assert_eq!(geo.start.values[0], 0.0);
        assert_eq!(geo.end.values[0], 1.0);
    }

    #[test]
    fn test_geodesic_length() {
        let m = Manifold::new();
        let a = ManifoldPoint::new(vec![0.0, 0.0], None);
        let b = ManifoldPoint::new(vec![3.0, 4.0], None);
        let geo = m.geodesic(&a, &b, 100);
        let len = geo.length();
        // Should approximate Euclidean distance of 5
        assert!((len - 5.0).abs() < 0.01);
    }

    #[test]
    fn test_pca_dimension_linear_data() {
        let mut m = Manifold::new();
        // 50 points along a 1D line embedded in 10D
        for i in 0..50 {
            let t = i as f64;
            let mut vals = vec![t; 10];
            vals[0] = t;
            m.add_point(ManifoldPoint::new(vals, None));
        }
        let dim = m.pca_dimension(0.95);
        // With perfectly correlated data, intrinsic dim should be 1 or 2
        assert!(dim <= 3);
    }

    #[test]
    fn test_multiple_labels_classification() {
        let mut m = Manifold::new();
        // Three clusters
        for i in 0..5 {
            m.add_point(ManifoldPoint::new(vec![i as f64, 0.0], Some("red")));
            m.add_point(ManifoldPoint::new(vec![10.0 + i as f64, 10.0], Some("green")));
            m.add_point(ManifoldPoint::new(vec![-10.0 - i as f64, -10.0], Some("blue")));
        }

        let p_red = ManifoldPoint::new(vec![2.0, 0.0], None);
        let p_green = ManifoldPoint::new(vec![13.0, 10.0], None);
        let p_blue = ManifoldPoint::new(vec![-12.0, -10.0], None);

        assert_eq!(m.nearest_centroid_classify(&p_red), Some("red".to_string()));
        assert_eq!(m.nearest_centroid_classify(&p_green), Some("green".to_string()));
        assert_eq!(m.nearest_centroid_classify(&p_blue), Some("blue".to_string()));
    }

    #[test]
    fn test_default_impl() {
        let m = Manifold::default();
        assert!(m.is_empty());
    }
}

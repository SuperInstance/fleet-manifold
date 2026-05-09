use crate::ManifoldPoint;

/// A geodesic connecting two manifold points, with path interpolation and curvature.
#[derive(Debug, Clone)]
pub struct Geodesic {
    pub start: ManifoldPoint,
    pub end: ManifoldPoint,
    pub path: Vec<ManifoldPoint>,
    pub curvature: f64,
}

impl Geodesic {
    pub fn new(start: ManifoldPoint, end: ManifoldPoint, steps: usize) -> Self {
        let path = Self::interpolate_path(&start, &end, steps);
        let curvature = Self::compute_curvature(&start, &end, &path);
        Self {
            start,
            end,
            path,
            curvature,
        }
    }

    /// Linear interpolation between start and end, producing `steps` intermediate points.
    fn interpolate_path(start: &ManifoldPoint, end: &ManifoldPoint, steps: usize) -> Vec<ManifoldPoint> {
        (0..=steps)
            .map(|i| {
                let t = i as f64 / steps as f64;
                start.scale(1.0 - t).add(&end.scale(t))
            })
            .collect()
    }

    /// Approximate curvature as sum of angular deviations along the path.
    fn compute_curvature(_start: &ManifoldPoint, _end: &ManifoldPoint, path: &[ManifoldPoint]) -> f64 {
        if path.len() < 3 {
            return 0.0;
        }
        let mut total_angle = 0.0;
        for i in 1..path.len() - 1 {
            let v1 = path[i].sub(&path[i - 1]).normalize();
            let v2 = path[i + 1].sub(&path[i]).normalize();
            let dot = v1.dot(&v2).clamp(-1.0, 1.0);
            let angle = dot.acos();
            if angle.is_finite() {
                total_angle += angle;
            }
        }
        total_angle / (path.len() as f64)
    }

    pub fn length(&self) -> f64 {
        self.path
            .windows(2)
            .map(|w| crate::Manifold::geodesic_distance(&w[0], &w[1]))
            .sum()
    }
}

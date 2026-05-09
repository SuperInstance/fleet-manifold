/// Simplified PCA: estimate intrinsic dimension via eigenvalue power iteration.
///
/// Computes the covariance matrix of points, finds eigenvalues via power iteration,
/// then counts how many are needed to reach `explained_variance` cumulative threshold.

/// Compute the mean of a set of vectors.
pub(crate) fn mean(ambient_dim: usize, points: &[Vec<f64>]) -> Vec<f64> {
    let n = points.len();
    if n == 0 {
        return vec![0.0; ambient_dim];
    }
    let mut sum = vec![0.0; ambient_dim];
    for p in points {
        for (i, v) in p.iter().enumerate() {
            sum[i] += v;
        }
    }
    for s in sum.iter_mut() {
        *s /= n as f64;
    }
    sum
}

/// Center the points by subtracting the mean.
pub(crate) fn center_points(points: &[Vec<f64>]) -> (Vec<Vec<f64>>, Vec<f64>) {
    if points.is_empty() {
        return (vec![], vec![]);
    }
    let ambient_dim = points[0].len();
    let mu = mean(ambient_dim, points);
    let centered: Vec<Vec<f64>> = points
        .iter()
        .map(|p| p.iter().zip(mu.iter()).map(|(a, b)| a - b).collect())
        .collect();
    (centered, mu)
}

/// Dot product of two vectors.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Norm of a vector (L2).
fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Multiply matrix (rows × cols) by vector.
fn mat_vec_mul(mat: &[Vec<f64>], v: &[f64]) -> Vec<f64> {
    mat.iter()
        .map(|row| dot(row, v))
        .collect()
}

/// Power iteration to find the dominant eigenvalue and eigenvector of a matrix.
///
/// Matrix is `dim × dim`. Returns (eigenvalue, eigenvector).
fn power_iteration(mat: &[Vec<f64>], dim: usize, max_iter: usize, tol: f64) -> (f64, Vec<f64>) {
    // Random initial vector
    let mut v: Vec<f64> = (0..dim)
        .map(|i| {
            let x = (i as f64 * 7.0 + 3.0).sin() * 1000.0;
            x - x.floor() - 0.5 // pseudo-random in (-0.5, 0.5)
        })
        .collect();
    let n = norm(&v);
    for vi in v.iter_mut() {
        *vi /= n;
    }

    let mut prev_eigenvalue = 0.0;
    for _ in 0..max_iter {
        let v_new = mat_vec_mul(mat, &v);
        let eigenvalue = dot(&v_new, &v);
        let n = norm(&v_new);
        if n < f64::EPSILON {
            return (0.0, v);
        }
        for (vi, vni) in v.iter_mut().zip(v_new.iter()) {
            *vi = vni / n;
        }
        if (eigenvalue - prev_eigenvalue).abs() < tol {
            return (eigenvalue, v);
        }
        prev_eigenvalue = eigenvalue;
    }
    // Return whatever we converged to
    let v_final = mat_vec_mul(mat, &v);
    let eigenvalue = dot(&v_final, &v);
    (eigenvalue, v)
}

/// Deflate the matrix by removing the contribution of a known eigenpair.
/// Returns a new matrix `dim × dim`.
fn deflate(mat: &[Vec<f64>], eigenvalue: f64, eigenvector: &[f64]) -> Vec<Vec<f64>> {
    let dim = mat.len();
    let mut result = vec![vec![0.0; dim]; dim];
    for i in 0..dim {
        for j in 0..dim {
            result[i][j] = mat[i][j] - eigenvalue * eigenvector[i] * eigenvector[j];
        }
    }
    result
}

/// Compute the top-k eigenvalues of a symmetric matrix via power iteration + deflation.
/// Returns eigenvalues sorted in descending order.
fn top_eigenvalues(mat: &[Vec<f64>], dim: usize, k: usize) -> Vec<f64> {
    let mut values = Vec::new();
    let mut current = mat.to_vec();

    for _ in 0..k.min(dim) {
        let (ev, vec) = power_iteration(&current, dim, 200, 1e-8);
        if ev.abs() < 1e-12 {
            break;
        }
        values.push(ev);
        current = deflate(&current, ev, &vec);
    }

    values.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    values
}

/// Estimate intrinsic dimension via PCA.
///
/// Computes the covariance matrix of centered points, finds eigenvalues,
/// then counts the number of eigenvalues needed to exceed `explained_variance` (0.0–1.0)
/// fraction of total variance.
pub(crate) fn estimate_intrinsic_dimension(
    points: &[Vec<f64>],
    explained_variance: f64,
) -> usize {
    if points.len() < 2 {
        return 0;
    }

    let ambient_dim = points[0].len();
    let (centered, _mu) = center_points(points);
    let n = centered.len() as f64;

    // Build covariance matrix (ambient_dim × ambient_dim)
    let mut cov = vec![vec![0.0; ambient_dim]; ambient_dim];
    for p in &centered {
        for i in 0..ambient_dim {
            for j in 0..ambient_dim {
                cov[i][j] += p[i] * p[j];
            }
        }
    }
    for row in cov.iter_mut() {
        for val in row.iter_mut() {
            *val /= n;
        }
    }

    // Find eigenvalues
    let k = ambient_dim.min(points.len() - 1); // at most rank
    let eigenvalues = top_eigenvalues(&cov, ambient_dim, k);

    if eigenvalues.is_empty() {
        return 1;
    }

    // Only positive eigenvalues
    let positive: Vec<f64> = eigenvalues.into_iter().filter(|v| *v > 0.0).collect();
    if positive.is_empty() {
        return 1;
    }

    let total: f64 = positive.iter().sum();
    let mut cumulative = 0.0;
    for (i, val) in positive.iter().enumerate() {
        cumulative += val / total;
        if cumulative >= explained_variance {
            return (i + 1).max(1);
        }
    }

    positive.len().max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mean_basic() {
        let points = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        let mu = mean(2, &points);
        assert!((mu[0] - 2.0).abs() < 1e-10);
        assert!((mu[1] - 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_mean_empty() {
        let mu = mean(3, &[]);
        assert_eq!(mu, vec![0.0, 0.0, 0.0]);
    }

    #[test]
    fn test_center_points() {
        let points = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        let (centered, _mu) = center_points(&points);
        assert!((centered[0][0] - (-1.0)).abs() < 1e-10);
        assert!((centered[0][1] - (-1.0)).abs() < 1e-10);
        assert!((centered[1][0] - 1.0).abs() < 1e-10);
        assert!((centered[1][1] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_top_eigenvalues_identity() {
        let dim = 3;
        let mut mat = vec![vec![0.0; dim]; dim];
        for i in 0..dim {
            mat[i][i] = 1.0;
        }
        let evals = top_eigenvalues(&mat, dim, dim);
        // With degenerate equal eigenvalues, power iteration may only recover some
        // But at least 1 eigenvalue should be found and should be ~1.0
        assert!(!evals.is_empty());
        for v in &evals {
            assert!((*v - 1.0).abs() < 0.2); // approximate due to power iteration
        }
    }

    #[test]
    fn test_top_eigenvalues_diagonal() {
        let dim = 3;
        let mut mat = vec![vec![0.0; dim]; dim];
        mat[0][0] = 5.0;
        mat[1][1] = 3.0;
        mat[2][2] = 1.0;
        let evals = top_eigenvalues(&mat, dim, dim);
        assert!(!evals.is_empty());
        assert!((evals[0] - 5.0).abs() < 0.2);
    }
}

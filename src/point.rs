/// A point on the constraint manifold, optionally labeled with an agent identity.
#[derive(Debug, Clone, PartialEq)]
pub struct ManifoldPoint {
    pub values: Vec<f64>,
    pub agent_id: Option<String>,
}

impl ManifoldPoint {
    pub fn new(values: Vec<f64>, agent_id: Option<&str>) -> Self {
        Self {
            values,
            agent_id: agent_id.map(|s| s.to_string()),
        }
    }

    pub fn dim(&self) -> usize {
        self.values.len()
    }

    /// Euclidean norm (L2).
    pub fn norm(&self) -> f64 {
        self.values.iter().map(|x| x * x).sum::<f64>().sqrt()
    }

    /// Normalize to unit vector.
    pub fn normalize(&self) -> Self {
        let n = self.norm();
        if n < f64::EPSILON {
            return self.clone();
        }
        Self {
            values: self.values.iter().map(|x| x / n).collect(),
            agent_id: self.agent_id.clone(),
        }
    }

    /// Dot product.
    pub fn dot(&self, other: &Self) -> f64 {
        self.values
            .iter()
            .zip(other.values.iter())
            .map(|(a, b)| a * b)
            .sum()
    }

    /// Subtract another point.
    pub fn sub(&self, other: &Self) -> Self {
        Self {
            values: self
                .values
                .iter()
                .zip(other.values.iter())
                .map(|(a, b)| a - b)
                .collect(),
            agent_id: None,
        }
    }

    /// Multiply by scalar.
    pub fn scale(&self, s: f64) -> Self {
        Self {
            values: self.values.iter().map(|x| x * s).collect(),
            agent_id: self.agent_id.clone(),
        }
    }

    /// Add another point.
    pub fn add(&self, other: &Self) -> Self {
        Self {
            values: self
                .values
                .iter()
                .zip(other.values.iter())
                .map(|(a, b)| a + b)
                .collect(),
            agent_id: None,
        }
    }
}

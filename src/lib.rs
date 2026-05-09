//! # fleet-manifold
//!
//! Constraint manifold geometry for fleet state analysis.
//!
//! Built from 162 GPU experiments that proved the fleet constraint manifold
//! is **curved** (44.7% larger than flat space), has **33× compression**
//! (intrinsic dim 24 vs 800 ambient), and encodes **agent identity at 99.4% accuracy**.

mod manifold;
mod point;
mod geodesic;
mod stats;
mod pca;

pub use manifold::Manifold;
pub use point::ManifoldPoint;
pub use geodesic::Geodesic;
pub use stats::ManifoldStats;

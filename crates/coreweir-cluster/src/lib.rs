//! `[SIMULATED]` Cross-layer fabric routing, GPU State-of-Health (`SoH`) modeling,
//! joint waste placement, deterministic Safety-Twin verification, and 4-tier
//! (`L3 -> L2 -> L1 -> L0`) hierarchical cluster simulation for CoreWeir.
//!
//! All cluster, fabric, and fleet models in this crate use deterministic synthetic
//! topologies and seeded `ChaCha8Rng` simulations (`is_simulated = true`). For the
//! hardware SM-slicing runtime (`L0`), see the `coreweir` crate.

pub mod hierarchy;
pub mod impact;
pub mod placement;
pub mod routing;
pub mod soh;
pub mod twin;

//! Zoom pyramids: tiles of per-texel statistics for every power-of-two zoom level of a tensor.

pub mod build;
pub mod disk;
pub mod round;
pub mod sorted;
pub mod spiral;
pub mod stats;
pub mod store;
pub mod tile;

pub use build::{Activations, Reference, Scale};
pub use stats::{Aggregate, TensorStats};
pub use store::{BuildState, TileStore};
pub use tile::{
    ALL, DISC, Geom, ROUND, ROUND_BACK, SPIRAL, SPIRAL_BACK, STORED_LEVEL, TILE, Texel, Tile, TileData, TileKey, View,
    ViewMode, WHOLE, disc, disc_of, wound,
};

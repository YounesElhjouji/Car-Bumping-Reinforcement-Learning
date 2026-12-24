//! bump-sim: the deterministic arena simulation shared by the browser (WASM)
//! and the headless trainer (native).

pub mod bots;
pub mod brain;
pub mod math;
pub mod rng;
pub mod world;

mod ffi;

#[cfg(not(target_arch = "wasm32"))]
pub mod evo;

pub use world::{Brain, Car, Input, World};

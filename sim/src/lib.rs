//! bump-sim: the deterministic arena simulation shared by the browser (WASM)
//! and the headless trainer (native).

pub mod arena;
pub mod attn;
pub mod body;
pub mod rig;
pub mod bots;
pub mod brain;
pub mod hattn;
pub mod heist;
pub mod math;
pub mod rng;
pub mod world;

mod ffi;

#[cfg(not(target_arch = "wasm32"))]
pub mod evo;
#[cfg(not(target_arch = "wasm32"))]
pub mod league;

pub use world::{Brain, Car, Input, World};

/// Fingerprint for the native-vs-WASM check of the body physics.
#[unsafe(no_mangle)]
pub extern "C" fn body_selftest(seed: u32) -> u32 {
    body::selftest(seed)
}

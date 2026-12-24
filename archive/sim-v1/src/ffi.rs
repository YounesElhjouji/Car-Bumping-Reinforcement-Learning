//! Plain C ABI used by the browser. No wasm-bindgen: JS reads car state and
//! events straight out of linear memory as Float32Arrays.

use crate::world::{CAR_STRIDE, EVENT_STRIDE, Input, World};

#[inline]
fn w<'a>(p: *mut World) -> &'a mut World {
    // SAFETY: the JS side only passes pointers returned by `bump_new` and not yet freed.
    unsafe { &mut *p }
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_new(seed: u32, n_cars: u32, with_player: u32) -> *mut World {
    Box::into_raw(Box::new(World::new(seed as u64, n_cars.clamp(2, 64) as usize, with_player != 0)))
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_free(p: *mut World) {
    if !p.is_null() {
        // SAFETY: see `w`.
        drop(unsafe { Box::from_raw(p) });
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_step(p: *mut World) {
    w(p).step();
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_set_input(p: *mut World, car: u32, throttle: f32, steer: f32, turbo: u32) {
    if let Some(c) = w(p).cars.get_mut(car as usize) {
        c.input = Input { throttle, steer, turbo: turbo != 0 };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_n_cars(p: *mut World) -> u32 {
    w(p).cars.len() as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_car_stride() -> u32 {
    CAR_STRIDE as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_event_stride() -> u32 {
    EVENT_STRIDE as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_cars_ptr(p: *mut World) -> *const f32 {
    w(p).render.as_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_events_ptr(p: *mut World) -> *const f32 {
    w(p).event_buf.as_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_events_len(p: *mut World) -> u32 {
    (w(p).event_buf.len() / EVENT_STRIDE) as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_time(p: *mut World) -> f32 {
    w(p).time
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_tick(p: *mut World) -> u32 {
    w(p).tick
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_arena_r(p: *mut World) -> f32 {
    w(p).arena_r
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_arena_r0(p: *mut World) -> f32 {
    w(p).arena_r0
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_alive(p: *mut World) -> u32 {
    w(p).alive_count() as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_round_over(p: *mut World) -> u32 {
    w(p).round_over as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_winner(p: *mut World) -> i32 {
    w(p).winner
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_hash(p: *mut World) -> u32 {
    w(p).hash()
}

/// Scratch buffer the JS side fills with genome weights before `bump_set_net`.
#[unsafe(no_mangle)]
pub extern "C" fn bump_alloc_f32(len: u32) -> *mut f32 {
    let mut v = vec![0f32; len as usize];
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_free_f32(ptr: *mut f32, len: u32) {
    // SAFETY: ptr/len come from bump_alloc_f32.
    drop(unsafe { Vec::from_raw_parts(ptr, len as usize, len as usize) });
}

/// Copies `len` weights from `ptr` into car `car`'s brain. Returns 0 if the length is wrong.
#[unsafe(no_mangle)]
pub extern "C" fn bump_set_net(p: *mut World, car: u32, ptr: *const f32, len: u32) -> u32 {
    if len as usize != crate::brain::N_PARAMS || car as usize >= w(p).cars.len() {
        return 0;
    }
    // SAFETY: ptr/len come from bump_alloc_f32 and were filled by JS.
    let weights = unsafe { std::slice::from_raw_parts(ptr, len as usize) }.to_vec();
    w(p).set_net(car as usize, weights);
    1
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_net_params() -> u32 {
    crate::brain::N_PARAMS as u32
}

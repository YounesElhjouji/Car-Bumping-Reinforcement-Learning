//! Plain C ABI used by the browser. No wasm-bindgen: JS reads car state and
//! events straight out of linear memory as Float32Arrays.

use crate::world::{CAR_STRIDE, EVENT_STRIDE, GAP_STRIDE, Input, OBST_STRIDE, PICKUP_STRIDE, PUCK_STRIDE, SIM_VERSION, World};

#[inline]
fn w<'a>(p: *mut World) -> &'a mut World {
    // SAFETY: the JS side only passes pointers returned by `bump_new` and not yet freed.
    unsafe { &mut *p }
}

#[unsafe(no_mangle)]
/// `flags`: bit 0 = seat 0 is a human player; bits 8-15 = arena revision.
pub extern "C" fn bump_new(seed: u32, n_cars: u32, flags: u32) -> *mut World {
    let rev = ((flags >> 8) & 0xff) as u8;
    Box::into_raw(Box::new(World::new(seed as u64, n_cars.clamp(2, 64) as usize, flags & 1 != 0, rev.min(crate::world::ARENA_REV))))
}

/// Car `car`'s brain input vector as it would sense the world right now (memory
/// cells zeroed), written to `out` (N_IN floats from bump_alloc_f32). Read-only:
/// the viewer uses it to show what a car sees. Returns N_IN, or 0 if unavailable.
#[unsafe(no_mangle)]
pub extern "C" fn bump_features(p: *mut World, car: u32, out: *mut f32) -> u32 {
    let w = w(p);
    let i = car as usize;
    if i >= w.cars.len() || out.is_null() {
        return 0;
    }
    let mut x = [0f32; crate::brain::N_IN];
    crate::brain::features(w, i, &[0.0; crate::brain::N_MEM], &mut x);
    // SAFETY: the caller passes a buffer of N_IN floats from bump_alloc_f32.
    unsafe { core::ptr::copy_nonoverlapping(x.as_ptr(), out, crate::brain::N_IN) };
    crate::brain::N_IN as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_n_in() -> u32 {
    crate::brain::N_IN as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_arena_rev() -> u32 {
    crate::world::ARENA_REV as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_rev(p: *mut World) -> u32 {
    w(p).rev as u32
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

/// `buttons`: bit 0 turbo, bit 1 use item, bit 2 blast.
#[unsafe(no_mangle)]
pub extern "C" fn bump_set_input(p: *mut World, car: u32, throttle: f32, steer: f32, buttons: u32) {
    if let Some(c) = w(p).cars.get_mut(car as usize) {
        // bit 3: roof light on (HEIST); bits 4 and 5: the arm switches.
        let signal = if buttons & 8 != 0 { 1.0 } else { 0.0 };
        c.input = Input { throttle, steer, turbo: buttons & 1 != 0, use_item: buttons & 2 != 0, blast: buttons & 4 != 0, signal, sw: [buttons & 16 != 0, buttons & 32 != 0] };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_version() -> u32 {
    SIM_VERSION
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_layout(p: *mut World) -> u32 {
    w(p).layout as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_obstacles_ptr(p: *mut World) -> *const f32 {
    w(p).obst_buf.as_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_obstacles_len(p: *mut World) -> u32 {
    (w(p).obst_buf.len() / OBST_STRIDE) as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_pickups_ptr(p: *mut World) -> *const f32 {
    w(p).pickup_buf.as_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_pickups_len(p: *mut World) -> u32 {
    (w(p).pickup_buf.len() / PICKUP_STRIDE) as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_pucks_ptr(p: *mut World) -> *const f32 {
    w(p).puck_buf.as_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_pucks_len(p: *mut World) -> u32 {
    (w(p).puck_buf.len() / PUCK_STRIDE) as u32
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

/// Parameter count of the attention brain.
#[unsafe(no_mangle)]
pub extern "C" fn bump_attn_params() -> u32 {
    crate::attn::N_PARAMS as u32
}

/// Hand a car to an attention brain (weights from `bump_alloc_f32`). Returns 1 on success.
#[unsafe(no_mangle)]
pub extern "C" fn bump_set_attn(p: *mut World, car: u32, ptr: *const f32, len: u32) -> u32 {
    if len as usize != crate::attn::N_PARAMS || car as usize >= w(p).cars.len() {
        return 0;
    }
    // SAFETY: ptr/len describe a live buffer from bump_alloc_f32.
    let weights = unsafe { core::slice::from_raw_parts(ptr, len as usize) }.to_vec();
    w(p).set_attn(car as usize, weights);
    1
}

/// What car `car`'s attention brain looked at in its last decision: 5 floats per item,
/// [kind (0 car, 1 puck, 2 pickup), id, weight, x, y], positions as of now. The weights
/// sum to at most 1: the rest went to "nothing". Returns the item count (0 for other brains).
#[unsafe(no_mangle)]
pub extern "C" fn bump_attn_focus(p: *mut World, car: u32, out: *mut f32, max: u32) -> u32 {
    let w = w(p);
    // SAFETY: out holds max * 5 floats from bump_alloc_f32.
    let o = unsafe { core::slice::from_raw_parts_mut(out, max as usize * 5) };
    let mut n = 0usize;
    if let (Some(h), Some(Some(b))) = (w.heist.as_ref(), w.hbrains.get(car as usize)) {
        // HEIST: kind 0 car, 1 loot, 2 vault (its mouth).
        for &(kind, id, a) in &b.focus {
            if n >= max as usize {
                break;
            }
            let k = id as usize;
            let pos = match kind {
                0 => w.cars.get(k).map(|c| c.pos),
                1 => h.loot.get(k).map(|l| l.pos),
                _ => h.vaults.get(k).map(|v| v.mouth),
            };
            let Some(pos) = pos else { continue };
            o[n * 5..n * 5 + 5].copy_from_slice(&[kind as f32, id as f32, a, pos.x, pos.y]);
            n += 1;
        }
        return n as u32;
    }
    let Some(Some(b)) = w.attn.get(car as usize) else {
        return 0;
    };
    for &(kind, id, a) in &b.focus {
        if n >= max as usize {
            break;
        }
        let k = id as usize;
        let pos = match kind {
            0 => w.cars.get(k).map(|c| c.pos),
            1 => w.pucks.get(k).map(|q| q.pos),
            _ => w.pickups.get(k).map(|q| q.pos),
        };
        let Some(pos) = pos else { continue };
        o[n * 5..n * 5 + 5].copy_from_slice(&[kind as f32, id as f32, a, pos.x, pos.y]);
        n += 1;
    }
    n as u32
}

/// Hand a car to an untrained attention brain built from `seed` (parity tests).
#[unsafe(no_mangle)]
pub extern "C" fn bump_set_attn_seeded(p: *mut World, car: u32, seed: u32) -> u32 {
    if car as usize >= w(p).cars.len() {
        return 0;
    }
    w(p).set_attn(car as usize, crate::attn::random_weights(seed as u64));
    1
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

/// [angle, half-width] per opening in the wall (fixed for the match).
#[unsafe(no_mangle)]
pub extern "C" fn bump_gaps_ptr(p: *mut World) -> *const f32 {
    w(p).gap_buf.as_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_gaps_len(p: *mut World) -> u32 {
    (w(p).gap_buf.len() / GAP_STRIDE) as u32
}

// ---------------------------------------------------------------- HEIST

/// A HEIST match: `crews` crews of `per` cars (seat i is crew i / per). `flags` bit 0: seat 0 is a human.
#[unsafe(no_mangle)]
pub extern "C" fn bump_new_heist(seed: u32, crews: u32, per: u32, flags: u32) -> *mut World {
    Box::into_raw(Box::new(World::new_heist(seed as u64, crews as usize, per as usize, flags & 1 != 0)))
}

/// A HEIST match on a given map (index into heist::MAPS; out of range: the seed picks).
#[unsafe(no_mangle)]
pub extern "C" fn bump_new_heist_on(seed: u32, crews: u32, per: u32, flags: u32, map: i32) -> *mut World {
    Box::into_raw(Box::new(World::new_heist_on(seed as u64, crews as usize, per as usize, flags & 1 != 0, map)))
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_heist_map(p: *mut World) -> i32 {
    w(p).heist.as_ref().map(|h| h.map as i32).unwrap_or(-1)
}

/// Hazards, 6 floats each: [1 pit, x, y, r, 0, 0] / [2 turnstile, 0, 0, angle, half length, bar radius]
/// / [3 bumper, x, y, r, flash, 0].
#[unsafe(no_mangle)]
pub extern "C" fn bump_hazards_ptr(p: *mut World) -> *const f32 {
    w(p).hazard_buf.as_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_hazards_len(p: *mut World) -> u32 {
    (w(p).hazard_buf.len() / crate::heist::HAZARD_STRIDE) as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_is_heist(p: *mut World) -> u32 {
    w(p).heist.is_some() as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_heist_crews(p: *mut World) -> u32 {
    w(p).heist.as_ref().map(|h| h.crews as u32).unwrap_or(0)
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_heist_per(p: *mut World) -> u32 {
    w(p).heist.as_ref().map(|h| h.per as u32).unwrap_or(0)
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_heist_time() -> f32 {
    crate::heist::TIME
}

/// Loot: [x, y, vx, vy, r, value, vault (-1 none), last crew to touch (-1)] per piece.
#[unsafe(no_mangle)]
pub extern "C" fn bump_loot_ptr(p: *mut World) -> *const f32 {
    w(p).loot_buf.as_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_loot_len(p: *mut World) -> u32 {
    (w(p).loot_buf.len() / crate::heist::LOOT_STRIDE) as u32
}

/// Vaults: [mouth x, y, inner x, y, angle (outward), depth, width, mouth width, score, crew] per crew.
#[unsafe(no_mangle)]
pub extern "C" fn bump_vaults_ptr(p: *mut World) -> *const f32 {
    w(p).vault_buf.as_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_vaults_len(p: *mut World) -> u32 {
    (w(p).vault_buf.len() / crate::heist::VAULT_STRIDE) as u32
}

/// Per crew, 12 floats: deposits, steals, lost, kos, deaths, co-push s, plug (loot) s,
/// plug (car) s, raid s, guard s, gifts, blasts (seconds from 60 Hz ticks).
#[unsafe(no_mangle)]
pub extern "C" fn bump_heist_stats(p: *mut World, out: *mut f32, max: u32) -> u32 {
    let Some(h) = w(p).heist.as_ref() else { return 0 };
    let n = h.crews.min(max as usize);
    // SAFETY: out holds max * 12 floats from bump_alloc_f32.
    let o = unsafe { core::slice::from_raw_parts_mut(out, max as usize * 12) };
    let s = |t: u32| t as f32 / 60.0;
    for k in 0..n {
        let c = &h.stats[k];
        o[k * 12..k * 12 + 12].copy_from_slice(&[
            c.deposits as f32, c.steals as f32, c.lost as f32, c.kos as f32, c.deaths as f32,
            s(c.copush_ticks), s(c.plug_loot_ticks), s(c.plug_car_ticks), s(c.raid_ticks), s(c.guard_ticks),
            c.gifts as f32, c.blasts as f32,
        ]);
    }
    n as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_heist_params() -> u32 {
    crate::hattn::N_PARAMS as u32
}

/// Hand a HEIST car to an evolved crew brain (weights from `bump_alloc_f32`). Returns 1 on success.
#[unsafe(no_mangle)]
pub extern "C" fn bump_set_heist(p: *mut World, car: u32, ptr: *const f32, len: u32) -> u32 {
    let w = w(p);
    if (len as usize != crate::hattn::N_PARAMS && len as usize != crate::hattn::N_ARMS) || car as usize >= w.cars.len() || w.heist.is_none() {
        return 0;
    }
    // SAFETY: ptr/len describe a live buffer from bump_alloc_f32.
    let weights = unsafe { core::slice::from_raw_parts(ptr, len as usize) }.to_vec();
    w.set_heist(car as usize, weights);
    1
}

/// Hand a HEIST car to an untrained crew brain built from `seed` (parity tests).
#[unsafe(no_mangle)]
pub extern "C" fn bump_set_heist_seeded(p: *mut World, car: u32, seed: u32) -> u32 {
    let w = w(p);
    if car as usize >= w.cars.len() || w.heist.is_none() {
        return 0;
    }
    w.set_heist(car as usize, crate::hattn::random_weights(seed as u64));
    1
}

/// Give car `car` a body: `len` floats, ten per part (body::Genome::from_f32). Turns arms on.
#[unsafe(no_mangle)]
pub extern "C" fn bump_set_body(p: *mut World, car: u32, ptr: *const f32, len: u32) -> u32 {
    let w = w(p);
    if car as usize >= w.cars.len() || w.heist.is_none() {
        return 0;
    }
    let v = if len == 0 { &[][..] } else { unsafe { core::slice::from_raw_parts(ptr, len as usize) } };
    w.set_body(car as usize, &crate::body::Genome::from_f32(v));
    1
}

/// A random body from `seed` (tests).
#[unsafe(no_mangle)]
pub extern "C" fn bump_set_body_seeded(p: *mut World, car: u32, seed: u32) -> u32 {
    let w = w(p);
    if car as usize >= w.cars.len() || w.heist.is_none() {
        return 0;
    }
    w.set_body(car as usize, &crate::body::Genome::random(&mut crate::rng::Rng::new(seed as u64, 0xb0d)));
    1
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_arms(p: *mut World) -> *const f32 {
    w(p).arm_buf.as_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn bump_arm_count(p: *mut World) -> u32 {
    (w(p).arm_buf.len() / crate::rig::ARM_STRIDE) as u32
}

/// Weights of a crew brain that also senses and swings arms.
#[unsafe(no_mangle)]
pub extern "C" fn bump_heist_arm_params() -> u32 {
    crate::hattn::N_ARMS as u32
}

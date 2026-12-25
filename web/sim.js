// Thin wrapper around the Rust/WASM sim. State is read straight out of WASM
// memory as Float32Arrays; no copies until the caller asks for one.
//
// Two sims exist: season 2 (sim.wasm, the live one) and the frozen season 1
// (sim-v1.wasm), kept so every old match still replays exactly. A small adapter
// makes season 1 look like season 2 to the rest of the page.

export const CAR_STRIDE = 28;
export const EVENT_STRIDE = 8;
export const OBST_STRIDE = 6;
/** Layout of a brain's input vector (sim/src/brain.rs `features`). */
export const SENSE = { N_SELF: 18, N_RAYS: 8, RAY_RANGE: 16, K: 4, PER_ENEMY: 14, N_PICKUP: 7, N_GAP: 4, SIGHT: 34 };
export const PICKUP_STRIDE = 4;
export const PUCK_STRIDE = 5;
const V1_STRIDE = 16;

// Car buffer layout (see sim/src/world.rs write_buffers).
export const F = {
  X: 0, Y: 1, A: 2, VX: 3, VY: 4, W: 5, HP: 6, ALIVE: 7,
  /** Turbo not ready: 0 = ready, 1 = empty. */
  TCD: 8, TACT: 9, SLIP: 10, SPIN: 11, SCORE: 12, KOS: 13, BRAIN: 14, THR: 15,
  ENERGY: 16, ITEM: 17, SHIELD: 18, STUN: 19, REGEN: 20, BLASTS: 21, PULL: 22, SINCE: 23,
  /** Rev 2: side-shot reload progress while the item slot is empty (0..1). */
  RELOAD: 24,
  /** HEIST: crew index, roof light (-1..1), seconds until a knocked-out car is back. */
  CREW: 25, SIGNAL: 26, RESPAWN: 27,
};

export const EV = {
  RAM: 1, CLASH: 2, SOFT: 3, WALL: 4, KO: 5, TURBO: 6,
  OBSTACLE: 7, PICKUP: 8, THROW: 9, PUCK: 10, SHIELD: 11, BLOCK: 12, BLAST: 13,
  /** HEIST: loot entered a vault (a = last car on it, b = vault's crew, dmg = value) / left one / a car is back. */
  DEPOSIT: 14, STEAL: 15, RESPAWN: 16,
  /** HEIST remix: loot appeared (a = loot, b = 1 Jackpot / 0 re-drop) / fell into a sinkhole (b = crew that pushed it). */
  DROP: 17, SINK: 18,
};

// HEIST (season 3).
/** [x, y, vx, vy, r, value, vault (-1), last crew to touch (-1)] per piece of loot. */
export const LOOT_STRIDE = 8;
/** [throat x, y, inner x, y, angle (outward), depth, width, mouth, score, crew] per vault. */
export const VAULT_STRIDE = 10;
export const HEIST = { ARENA_R: 30, FUNNEL: 1.6 };
/** Hazards: [1 pit, x, y, r, 0, 0] / [2 turnstile, 0, 0, angle, half length, bar r] / [3 bumper, x, y, r, flash, 0]. */
export const HAZARD_STRIDE = 6;
/** Per beam of a car's body: car, x0, y0, x1, y1, skin, joint, thrown, inventor, radius. */
export const ARM_STRIDE = 10;
/** Per part of a body: root, at, length, angle A, angle B, joint, skin, switch, mirrored, inventor. */
export const PART = 10;
/** The remix map pool (sim/src/heist.rs MAPS), with a one-line hint for the title card. */
export const MAPS = [
  { id: 'classic', name: 'CLASSIC', hint: 'the original vaults' },
  { id: 'turnstile', name: 'TURNSTILE', hint: 'a cross of bars sweeps the middle' },
  { id: 'sinkholes', name: 'SINKHOLES', hint: 'fall in and you are out for a while' },
  { id: 'fortress', name: 'FORTRESS', hint: 'all the loot sits in the keep; gates are shared' },
  { id: 'pinball', name: 'PINBALL', hint: 'bumpers fire whatever touches them' },
];
export const CREWS = [
  { name: 'VIPERS', color: '#ff4d5e' },
  { name: 'JACKALS', color: '#ffb23d' },
  { name: 'GHOSTS', color: '#4da3ff' },
  { name: 'MANTIS', color: '#3ddc97' },
];

export const ITEM = { PUCK: 1, SHIELD: 2, REPAIR: 3 };
export const TURBO_COST = 0.4;
export const BLASTS = 2;
export const BLAST_R = 6.5;
export const SHIELD_TIME = 4;
export const STUN_TIME = 1.6;

export const LAYOUTS = ['open', 'pillars', 'bunkers', 'spokes', 'scatter', 'ring'];

export const BRAINS = [
  { name: 'YOU', color: '#ffe14d' },
  { name: 'RAMMER', color: '#ff4d5e' },
  { name: 'HUNTER', color: '#b36bff' },
  { name: 'FLANKER', color: '#3ddc97' },
  { name: 'COUNTER', color: '#4da3ff' },
  { name: 'WANDERER', color: '#ff7ad9' },
];

export const CAR = { HALF_SEG: 0.8, RADIUS: 0.95, MAX_HP: 100 };

// Evolution tribes (islands), in trainer order.
export const TRIBES = [
  { name: 'EMBER', color: '#ff6b4a' },
  { name: 'TIDE', color: '#4da3ff' },
  { name: 'MOSS', color: '#3ddc97' },
  { name: 'VIOLET', color: '#b36bff' },
  { name: 'GOLD', color: '#ffd23f' },
  { name: 'FROST', color: '#9ff0ff' },
  // The attention + GRU brain (season 3), not an island of the MLP runs.
  { name: 'NOVA', color: '#ff3fa4' },
];
export const NOVA_TRIBE = 6;
/** NOVA cars each get their own body colour (none a tribe's); the striped livery marks them as NOVA. */
export const NOVA_COLORS = ['#ff3fa4', '#eef0f6', '#ffc23d', '#646d82', '#c4f23a'];

/** Genome weights arrive as base64 of little-endian f32s (bit-exact). */
export function decodeWeights(b64) {
  const bin = atob(b64);
  const u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return new Float32Array(u8.buffer);
}

const EMPTY = new Float32Array(0);

export async function loadSim(url) {
  const bytes = await (await fetch(url)).arrayBuffer();
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const x = instance.exports;
  const version = x.bump_version ? x.bump_version() : 1;
  const stride = version >= 2 ? CAR_STRIDE : V1_STRIDE;
  if (x.bump_car_stride() !== stride || x.bump_event_stride() !== EVENT_STRIDE) {
    throw new Error(`${url} layout does not match sim.js; rebuild with \`make web\``);
  }
  return {
    version,
    netParams: x.bump_net_params(),
    /** Latest arena revision this build knows (0 for builds without revisions). */
    arenaRev: x.bump_arena_rev ? x.bump_arena_rev() : 0,
    /** `rev`: arena revision (replays pass the one their generation used; default latest). */
    create(seed, nCars, withPlayer, rev) {
      const r = x.bump_arena_rev ? Math.min(rev ?? x.bump_arena_rev(), x.bump_arena_rev()) : 0;
      const ptr = x.bump_new(seed >>> 0, nCars, (withPlayer ? 1 : 0) | (r << 8));
      return version >= 2 ? new World(x, ptr) : new WorldV1(x, ptr);
    },
    /** HEIST: `crews` crews of `per` cars; seat i is crew floor(i / per); seat 0 is you when withPlayer.
     *  `map`: index into MAPS (-1 or missing: the seed picks). */
    createHeist(seed, crews, per, withPlayer, map = -1) {
      if (!x.bump_new_heist) throw new Error('this sim build has no HEIST; rebuild with `make web`');
      const ptr = x.bump_new_heist_on
        ? x.bump_new_heist_on(seed >>> 0, crews, per, withPlayer ? 1 : 0, map | 0)
        : x.bump_new_heist(seed >>> 0, crews, per, withPlayer ? 1 : 0);
      return new World(x, ptr);
    },
    heistParams: x.bump_heist_params ? x.bump_heist_params() : 0,
  };
}

class World {
  constructor(x, ptr) {
    this.x = x;
    this.ptr = ptr;
    this.n = x.bump_n_cars(ptr);
    this.version = 2;
    /** Rules revision this match runs under (2+: side shot). */
    this.rev = x.bump_rev ? x.bump_rev(ptr) : 0;
    this.heist = x.bump_is_heist ? x.bump_is_heist(ptr) !== 0 : false;
    if (this.heist) {
      this.crews = x.bump_heist_crews(ptr);
      this.per = x.bump_heist_per(ptr);
      this.heistTime = x.bump_heist_time();
      this.map = x.bump_heist_map ? x.bump_heist_map(ptr) : 0;
    }
  }
  /** HEIST hazards (HAZARD_STRIDE per hazard). */
  hazards() { return this.heist && this.x.bump_hazards_ptr ? this.view(this.x.bump_hazards_ptr(this.ptr), this.x.bump_hazards_len(this.ptr) * HAZARD_STRIDE) : EMPTY; }
  step() { this.x.bump_step(this.ptr); }
  /** Buttons: turbo, use item, blast, roof light (HEIST). */
  setInput(i, throttle, steer, turbo, item = false, blast = false, light = false) {
    this.x.bump_set_input(this.ptr, i, throttle, steer, (turbo ? 1 : 0) | (item ? 2 : 0) | (blast ? 4 : 0) | (light ? 8 : 0));
  }
  view(ptr, len) { return len ? new Float32Array(this.x.memory.buffer, ptr, len) : EMPTY; }
  cars() { return this.view(this.x.bump_cars_ptr(this.ptr), this.n * CAR_STRIDE); }
  events() { return this.view(this.x.bump_events_ptr(this.ptr), this.x.bump_events_len(this.ptr) * EVENT_STRIDE); }
  /** [ax, ay, bx, by, r, reach] per obstacle: fixed for the match (whether it has sunk is up to arenaR). */
  obstacles() { return this.view(this.x.bump_obstacles_ptr(this.ptr), this.x.bump_obstacles_len(this.ptr) * OBST_STRIDE); }
  /** [x, y, kind, age] */
  pickups() { return this.view(this.x.bump_pickups_ptr(this.ptr), this.x.bump_pickups_len(this.ptr) * PICKUP_STRIDE); }
  /** [x, y, vx, vy, owner] */
  pucks() { return this.view(this.x.bump_pucks_ptr(this.ptr), this.x.bump_pucks_len(this.ptr) * PUCK_STRIDE); }
  /** [angle, half-width] per opening in the wall. */
  gaps() { return this.x.bump_gaps_ptr ? this.view(this.x.bump_gaps_ptr(this.ptr), this.x.bump_gaps_len(this.ptr) * 2) : EMPTY; }
  get layout() { return LAYOUTS[this.x.bump_layout(this.ptr)] ?? 'open'; }
  /** HEIST loot (LOOT_STRIDE per piece) and vaults (VAULT_STRIDE per crew). */
  loot() { return this.heist ? this.view(this.x.bump_loot_ptr(this.ptr), this.x.bump_loot_len(this.ptr) * LOOT_STRIDE) : EMPTY; }
  vaults() { return this.heist ? this.view(this.x.bump_vaults_ptr(this.ptr), this.x.bump_vaults_len(this.ptr) * VAULT_STRIDE) : EMPTY; }
  /** Per crew, 12 numbers: deposits, steals, lost, kos, deaths, co-push s, plug (loot) s, plug (car) s, raid s, guard s, gifts, blasts. */
  heistStats() {
    if (!this.heist) return EMPTY;
    if (!this.statsPtr) this.statsPtr = this.x.bump_alloc_f32(48);
    const n = this.x.bump_heist_stats(this.ptr, this.statsPtr, 4);
    return new Float32Array(this.x.memory.buffer, this.statsPtr, n * 12).slice();
  }
  /** Hand a HEIST car to an evolved crew brain. */
  setHeist(i, weights) {
    const np = this.x.bump_heist_params();
    const len = weights.length; // the plain brain, or one that also senses and swings arms
    if (len !== np && len !== this.x.bump_heist_arm_params?.()) throw new Error(`crew brain: ${len} weights, sim expects ${np}`);
    const ptr = this.x.bump_alloc_f32(len);
    new Float32Array(this.x.memory.buffer, ptr, len).set(weights);
    const ok = this.x.bump_set_heist(this.ptr, i, ptr, len);
    this.x.bump_free_f32(ptr, len);
    if (!ok) throw new Error('bump_set_heist rejected the weights');
  }
  /** Bolt a body onto car i: PART numbers per part (none: the bare hull). Call before the first step. */
  setBody(i, parts) {
    const len = parts.length;
    const ptr = this.x.bump_alloc_f32(Math.max(1, len));
    new Float32Array(this.x.memory.buffer, ptr, len).set(parts);
    const ok = this.x.bump_set_body(this.ptr, i, ptr, len);
    this.x.bump_free_f32(ptr, Math.max(1, len));
    if (!ok) throw new Error('bump_set_body rejected the body');
  }
  /** Every arm in the arena (ARM_STRIDE each). */
  arms() { return this.x.bump_arms ? this.view(this.x.bump_arms(this.ptr), this.x.bump_arm_count(this.ptr) * ARM_STRIDE) : EMPTY; }
  /** Hand car i to an evolved brain. */
  setNet(i, weights) {
    const np = this.x.bump_net_params();
    if (weights.length !== np) throw new Error(`genome has ${weights.length} weights, sim expects ${np}`);
    const ptr = this.x.bump_alloc_f32(np);
    new Float32Array(this.x.memory.buffer, ptr, np).set(weights);
    const ok = this.x.bump_set_net(this.ptr, i, ptr, np);
    this.x.bump_free_f32(ptr, np);
    if (!ok) throw new Error('bump_set_net rejected the genome');
  }
  /** Hand car i to an attention + GRU brain (NOVA). */
  setAttn(i, weights) {
    const np = this.x.bump_attn_params ? this.x.bump_attn_params() : 0;
    if (!np) throw new Error('this sim build has no attention brain; rebuild with `make web`');
    if (weights.length !== np) throw new Error(`NOVA weights: ${weights.length}, sim expects ${np}`);
    const ptr = this.x.bump_alloc_f32(np);
    new Float32Array(this.x.memory.buffer, ptr, np).set(weights);
    const ok = this.x.bump_set_attn(this.ptr, i, ptr, np);
    this.x.bump_free_f32(ptr, np);
    if (!ok) throw new Error('bump_set_attn rejected the weights');
  }
  /** What car i's attention brain looked at in its last decision: [kind, id, weight, x, y]
   *  per item (kind 0 car, 1 puck, 2 pickup; in HEIST 0 car, 1 loot, 2 vault mouth);
   *  the rest of its attention went to nothing. Every token it could see is listed. */
  focus(i) {
    const x = this.x;
    if (!x.bump_attn_focus) return null;
    if (!this.focusPtr) this.focusPtr = x.bump_alloc_f32(160);
    const n = x.bump_attn_focus(this.ptr, i, this.focusPtr, 32);
    return new Float32Array(x.memory.buffer, this.focusPtr, n * 5);
  }
  get time() { return this.x.bump_time(this.ptr); }
  get tick() { return this.x.bump_tick(this.ptr); }
  get arenaR() { return this.x.bump_arena_r(this.ptr); }
  get arenaR0() { return this.x.bump_arena_r0(this.ptr); }
  get alive() { return this.x.bump_alive(this.ptr); }
  get roundOver() { return this.x.bump_round_over(this.ptr) !== 0; }
  get winner() { return this.x.bump_winner(this.ptr); }
  get hash() { return this.x.bump_hash(this.ptr) >>> 0; }
  /** What car i's brain senses right now (its input vector; see SENSE), or null if this build can't say. */
  features(i) {
    const x = this.x;
    if (!x.bump_features) return null;
    if (!this.featPtr) {
      this.nIn = x.bump_n_in();
      this.featPtr = x.bump_alloc_f32(this.nIn);
    }
    if (!x.bump_features(this.ptr, i, this.featPtr)) return null;
    return new Float32Array(x.memory.buffer, this.featPtr, this.nIn);
  }
  free() {
    if (this.featPtr) this.x.bump_free_f32(this.featPtr, this.nIn);
    if (this.focusPtr) this.x.bump_free_f32(this.focusPtr, 160);
    if (this.statsPtr) this.x.bump_free_f32(this.statsPtr, 48);
    this.featPtr = 0;
    this.focusPtr = 0;
    this.statsPtr = 0;
    this.x.bump_free(this.ptr);
    this.ptr = 0;
  }
}

/** Season 1: open arena, no items. Cars are widened to the season-2 layout. */
class WorldV1 extends World {
  constructor(x, ptr) {
    super(x, ptr);
    this.version = 1;
    this.buf = new Float32Array(this.n * CAR_STRIDE);
  }
  setInput(i, throttle, steer, turbo) { this.x.bump_set_input(this.ptr, i, throttle, steer, turbo ? 1 : 0); }
  cars() {
    const src = this.view(this.x.bump_cars_ptr(this.ptr), this.n * V1_STRIDE);
    const b = this.buf;
    for (let i = 0; i < this.n; i++) {
      const s = i * V1_STRIDE, d = i * CAR_STRIDE;
      for (let k = 0; k < V1_STRIDE; k++) b[d + k] = src[s + k];
      const cd = src[s + 8]; // v1 already writes cooldown / TURBO_COOLDOWN
      b[d + F.ENERGY] = cd > 0 ? TURBO_COST * (1 - cd) : 1;
      b[d + F.SINCE] = 0;
    }
    return b;
  }
  obstacles() { return EMPTY; }
  pickups() { return EMPTY; }
  pucks() { return EMPTY; }
  gaps() { return EMPTY; }
  get layout() { return 'classic'; }
}

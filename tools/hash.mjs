// Plays one match in the WASM build and prints its state hash.
// Compare with: sim/target/release/bench --hash SEED [--player] [--cars N] [--rev R] [--attn]
// Args: SEED CARS PLAYER(0|1) REV [attn]
import { readFileSync } from 'node:fs';
const [seed = '1', cars = '12', player = '0', revArg, brains, mapArg = '-1'] = process.argv.slice(2);
const bytes = readFileSync(new URL('../web/sim.wasm', import.meta.url));
const { instance } = await WebAssembly.instantiate(bytes, {});
const x = instance.exports;
const rev = revArg === undefined ? x.bump_arena_rev() : Number(revArg);
if (brains?.startsWith('heist')) {
  // HEIST: CARS is "crews x per", e.g. 3x3. Compare with: heist hash SEED [--evolved].
  const [crews, per] = cars.split('x').map(Number);
  // Optional 6th arg: map index (heist::MAPS); -1 lets the seed pick.
  const w = x.bump_new_heist_on(Number(seed) >>> 0, crews, per, 0, Number(mapArg));
  if (brains !== 'heist') {
    for (let i = 0; i < crews * per; i++) x.bump_set_heist_seeded(w, i, Number(BigInt(seed) * 1000n + BigInt(i)));
  }
  if (brains === 'heist-bodies') for (let i = 0; i < crews * per; i++) x.bump_set_body_seeded(w, i, Number(seed) * 100 + i);
  while (!x.bump_round_over(w)) x.bump_step(w);
  console.log(`heist seed=${seed} crews=${crews}x${per} ticks=${x.bump_tick(w)} winner=${x.bump_winner(w)} hash=${(x.bump_hash(w) >>> 0).toString(16).padStart(8, '0')}`);
  process.exit(0);
}
const w = x.bump_new(Number(seed) >>> 0, Number(cars), (Number(player) & 1) | (rev << 8));
if (brains === 'attn') {
  // Untrained attention brains, the same weights bench --attn builds natively.
  for (let i = 0; i < Number(cars); i++) {
    const s = BigInt(seed) * 1000n + BigInt(i);
    if (s > 0xffffffffn) throw new Error('seed too large for the u32 FFI');
    x.bump_set_attn_seeded(w, i, Number(s));
  }
}
while (!x.bump_round_over(w)) x.bump_step(w);
console.log(`seed=${seed} cars=${cars} player=${player === '1'} rev=${rev} ticks=${x.bump_tick(w)} winner=${x.bump_winner(w)} hash=${(x.bump_hash(w) >>> 0).toString(16).padStart(8, '0')}`);

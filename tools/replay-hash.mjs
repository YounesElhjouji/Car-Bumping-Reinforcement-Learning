// Replays a match exported by `train match` (JSON on stdin) in the WASM build; prints its hash.
import { readFileSync } from 'node:fs';
const m = JSON.parse(readFileSync(0, 'utf8'));
const { instance } = await WebAssembly.instantiate(readFileSync(new URL('../web/sim.wasm', import.meta.url)), {});
const x = instance.exports;
const w = x.bump_new(m.seed >>> 0, m.cars.length, (m.rev ?? 0) << 8);
const np = x.bump_net_params();
m.cars.forEach((c, i) => {
  if (c.bot) return; // scripted bot: keeps the brain World::new gave that seat
  const bytes = Buffer.from(c.w, 'base64');
  const f = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4);
  const ptr = x.bump_alloc_f32(np);
  new Float32Array(x.memory.buffer, ptr, np).set(f);
  if (!x.bump_set_net(w, i, ptr, np)) throw new Error('set_net failed');
  x.bump_free_f32(ptr, np);
});
while (!x.bump_round_over(w)) x.bump_step(w);
console.log(`gen=${m.gen} k=${m.k} ticks=${x.bump_tick(w)} winner=${x.bump_winner(w)} hash=${(x.bump_hash(w) >>> 0).toString(16).padStart(8, '0')}`);

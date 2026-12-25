// Draws modular bodies: crew paint on the hull only, everything else scrap neutrals.
const BR = 0.17;
const INK = '#14110f';
export function pose(rb, th) {
  const g = rb.car, out = [], line = [];
  rb.beams.forEach(([gi, par, px, py, base, side], k) => {
    const x = g.genes[gi];
    const p0 = par < 0 ? [px, py] : out[par].p1, b = par < 0 ? base : line[par];
    line[k] = b + side * th[k];
    const p1 = [p0[0] + Math.cos(line[k]) * x.len, p0[1] + Math.sin(line[k]) * x.len];
    out.push({ p0, p1, x, side, dir: line[k] });
  });
  return out;
}
function beam(c, q) {
  const { p0, p1, x, side, dir } = q, L = x.len;
  c.save(); c.translate(p0[0], p0[1]); c.rotate(dir);
  if (x.skin === 'Barb') {
    c.fillStyle = '#b9b2a4'; c.strokeStyle = INK; c.lineWidth = 0.05;
    for (const s of [1, -1]) { c.beginPath(); for (let t = 0.28; t < L - 0.02; t += 0.3) { c.moveTo(t + 0.27, s * 0.12); c.lineTo(t - 0.06, s * 0.36); c.lineTo(t, s * 0.12); } c.fill(); c.stroke(); }
  }
  c.beginPath(); c.roundRect(-BR, -BR, L + 2 * BR, 2 * BR, BR);
  c.fillStyle = { Steel: '#8d939c', Rubber: '#38363a', Barb: '#7d756a', Slick: '#d9dde2' }[x.skin]; c.fill();
  c.save(); c.clip();
  if (x.skin === 'Rubber') { c.strokeStyle = '#59565c'; c.lineWidth = 0.07; for (let t = 0; t < L + 0.2; t += 0.2) { c.beginPath(); c.moveTo(t, -BR); c.lineTo(t + 0.1, 0); c.lineTo(t, BR); c.stroke(); } }
  if (x.skin === 'Slick') { c.fillStyle = '#ffffffb0'; c.fillRect(0, -BR * 0.65, L, BR * 0.4); }
  if (x.skin === 'Steel') { c.fillStyle = '#5c626b'; for (let t = 0.3; t < L; t += 0.36) { c.beginPath(); c.arc(t, 0, 0.045, 0, 7); c.fill(); } c.fillStyle = '#ffffff30'; c.fillRect(0, -BR, L, 0.09); }
  c.restore();
  if (x.band) { c.fillStyle = x.band; c.fillRect(L * 0.38, -BR, 0.42, 2 * BR); }
  c.strokeStyle = INK; c.lineWidth = 0.06; c.beginPath(); c.roundRect(-BR, -BR, L + 2 * BR, 2 * BR, BR); c.stroke();
  c.restore();
}
function joint(c, q) {
  const { p0, x, dir } = q;
  c.save(); c.translate(p0[0], p0[1]); c.rotate(dir); c.strokeStyle = INK; c.lineWidth = 0.05;
  if (x.joint === 'Weld') { c.fillStyle = '#6b6258'; c.fillRect(-0.17, -0.17, 0.34, 0.34); c.strokeRect(-0.17, -0.17, 0.34, 0.34); }
  else if (x.joint === 'Motor') { c.fillStyle = '#c9cdd3'; c.beginPath(); for (let i = 0; i < 16; i++) { const r = i % 2 ? 0.2 : 0.28, a = (i / 16) * 6.2832; c.lineTo(Math.cos(a) * r, Math.sin(a) * r); } c.closePath(); c.fill(); c.stroke(); c.fillStyle = INK; c.beginPath(); c.arc(0, 0, 0.08, 0, 7); c.fill(); }
  else { c.fillStyle = '#efe9dc'; c.beginPath(); c.arc(0, 0, 0.25, 0, 7); c.fill(); c.stroke(); c.beginPath(); for (let a = 0; a < 12; a += 0.3) c.lineTo(Math.cos(a) * a * 0.016, Math.sin(a) * a * 0.016); c.stroke(); }
  c.restore();
}
export function car(c, rb, x, y, a, th, color) {
  const g = rb.car, H = g.half, R = g.r, ps = pose(rb, th);
  c.save(); c.translate(x, y); c.rotate(a);
  c.save(); c.translate(0.12, 0.16); c.fillStyle = '#00000038'; c.beginPath(); c.roundRect(-H - R, -R, 2 * (H + R), 2 * R, R); c.fill(); c.strokeStyle = '#00000030'; c.lineCap = 'round'; c.lineWidth = 2 * BR; for (const q of ps) { c.beginPath(); c.moveTo(...q.p0); c.lineTo(...q.p1); c.stroke(); } c.restore();
  // wheels
  c.fillStyle = '#1d1b1e'; for (const sx of [-1, 1]) for (const sy of [-1, 1]) { c.beginPath(); c.roundRect(sx * (H + R * 0.25) - 0.36, sy * (R - 0.02) - 0.17, 0.72, 0.34, 0.1); c.fill(); }
  // hull
  c.beginPath(); c.roundRect(-H - R, -R, 2 * (H + R), 2 * R, [R * 0.6, R * 0.85, R * 0.85, R * 0.6]); c.fillStyle = color; c.fill(); c.strokeStyle = INK; c.lineWidth = 0.09; c.stroke();
  c.fillStyle = '#00000026'; c.beginPath(); c.roundRect(-H - R * 0.75, -R * 0.72, H * 2 + R * 0.4, R * 1.44, 0.3); c.fill();
  c.fillStyle = color; c.beginPath(); c.roundRect(-H * 0.75 - 0.15, -R * 0.6, H * 1.1 + 0.4, R * 1.2, 0.22); c.fill(); c.lineWidth = 0.05; c.stroke();
  c.fillStyle = '#10161f'; c.beginPath(); c.roundRect(H * 0.35 + 0.02, -R * 0.5, 0.32, R, 0.1); c.fill();
  c.fillStyle = '#fff0c4'; for (const s of [-1, 1]) { c.beginPath(); c.arc(H + R * 0.62, s * R * 0.5, 0.11, 0, 7); c.fill(); }
  for (const q of ps) beam(c, q); for (const q of ps) joint(c, q);
  c.restore();
}
export function scene(c, film, f, colors, k) {
  const movers = film.rbs.filter((b) => !b.wall), fr = film.frames[Math.max(0, Math.min(film.frames.length - 1, f | 0))];
  for (const b of film.rbs) if (b.wall) for (const [ax, ay, bx, by, r] of b.fixed) { c.strokeStyle = '#3b4252'; c.lineCap = 'round'; c.lineWidth = 2 * r; c.beginPath(); c.moveTo(ax, ay); c.lineTo(bx, by); c.stroke(); }
  let ci = 0;
  movers.forEach((b, i) => {
    const s = fr[i];
    if (b.car) car(c, b, s[0], s[1], s[2], s.slice(3), colors[Math.min(ci++, colors.length - 1)]);
    else { const r = b.fixed[0][4]; c.save(); c.translate(s[0], s[1]); c.beginPath(); for (let j = 0; j < 6; j++) c.lineTo(Math.cos(j * 1.0472) * r * 1.03, Math.sin(j * 1.0472) * r * 1.03); c.closePath(); c.fillStyle = r > 1 ? '#a45cf0' : '#e8b93c'; c.fill(); c.strokeStyle = INK; c.lineWidth = 0.07; c.stroke(); c.fillStyle = '#ffffff40'; c.beginPath(); c.moveTo(-r * 0.5, -r * 0.8); c.lineTo(r * 0.5, -r * 0.8); c.lineTo(0, 0); c.fill(); c.restore(); }
  });
}

// The same body builder as sim/src/body.rs: a hull, and beams on it or on each other.
function rim(H, R, at) {
  const dx = Math.cos(at), dy = Math.sin(at), k = (H + R) * dx;
  if (Math.abs(k) <= H && dy) return [k, R * Math.sign(dy), Math.sign(dy) * Math.PI / 2];
  const cx = H * Math.sign(dx), y = Math.max(-R, Math.min(R, dy * R)), x = cx + Math.sqrt(Math.max(0, R * R - y * y)) * Math.sign(dx);
  return [x, y, Math.atan2(y, x - cx)];
}
export function build(g) {
  const beams = [], ix = [];
  g.genes.forEach((x, gi) => {
    const mine = [-1, -1];
    if (x.root < 0) {
      const [px, py, n] = rim(g.half, g.r, x.at);
      mine[0] = beams.push([gi, -1, px, py, n, 1]) - 1;
      if (x.mirror) mine[1] = beams.push([gi, -1, px, -py, -n, -1]) - 1;
    } else {
      const par = ix[x.root];
      par.forEach((pi, s) => { if (pi >= 0) mine[s] = beams.push([gi, pi, 0, 0, 0, beams[pi][5]]) - 1; });
      if (x.mirror && par[1] < 0) mine[1] = beams.push([gi, par[0], 0, 0, 0, -1]) - 1;
    }
    ix.push(mine);
  });
  return { car: g, beams };
}
/** Joint angles with the body `u` of the way from rest (0) to switched (1). */
export const angles = (rb, u) => rb.beams.map(([gi]) => { const x = rb.car.genes[gi]; return x.joint === 'Weld' ? x.a : x.a + (x.b - x.a) * u; });
export function randomGenome() {
  const r = (a, b) => a + (b - a) * Math.random(), pick = (l) => l[Math.floor(Math.random() * l.length)], n = 1 + Math.floor(Math.random() * 4), g = { half: r(0.45, 1.3), r: r(0.7, 1.15), genes: [] };
  for (let i = 0; i < n; i++) g.genes.push({ root: i && Math.random() < 0.5 ? Math.floor(Math.random() * i) : -1, at: Math.PI * Math.random() ** 1.5, len: r(0.5, 2.4), a: r(-1.9, 1.9), b: r(-1.9, 1.9), joint: pick(['Weld', 'Motor', 'Motor', 'Snap']), skin: pick(['Steel', 'Rubber', 'Barb', 'Slick']), mirror: Math.random() < 0.7 });
  return g;
}

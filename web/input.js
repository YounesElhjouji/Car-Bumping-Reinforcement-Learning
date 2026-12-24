// Keyboard + gamepad. Driving keys are read continuously; menu keys are edge-triggered.

const BLOCK = new Set(['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Space']);

export class Input {
  constructor() {
    this.keys = new Set();
    this.pressed = new Set();
    addEventListener('keydown', (e) => {
      if (e.target instanceof HTMLInputElement) return; // typing in the evolution panel
      if (BLOCK.has(e.code)) e.preventDefault();
      if (!e.repeat) this.pressed.add(e.code);
      this.keys.add(e.code);
    });
    addEventListener('keyup', (e) => this.keys.delete(e.code));
    addEventListener('blur', () => this.keys.clear());
  }

  /** True once per key press. */
  hit(...codes) {
    for (const c of codes) {
      if (this.pressed.has(c)) { this.pressed.delete(c); return true; }
    }
    return false;
  }

  endFrame() { this.pressed.clear(); }

  drive() {
    const k = this.keys;
    let throttle = (k.has('KeyW') || k.has('ArrowUp') ? 1 : 0) - (k.has('KeyS') || k.has('ArrowDown') ? 1 : 0);
    let steer = (k.has('KeyD') || k.has('ArrowRight') ? 1 : 0) - (k.has('KeyA') || k.has('ArrowLeft') ? 1 : 0);
    let turbo = k.has('Space') || k.has('ShiftLeft') || k.has('ShiftRight');
    let item = k.has('KeyE') || k.has('KeyJ') || k.has('Enter');
    let blast = k.has('KeyQ') || k.has('KeyK');

    const pads = navigator.getGamepads ? navigator.getGamepads() : [];
    for (const gp of pads) {
      if (!gp) continue;
      const ax = gp.axes[0] ?? 0;
      const gSteer = Math.abs(ax) > 0.15 ? Math.sign(ax) * (Math.abs(ax) - 0.15) / 0.85 : 0;
      const gThrottle = (gp.buttons[7]?.value ?? 0) - (gp.buttons[6]?.value ?? 0);
      if (steer === 0) steer = gSteer;
      if (throttle === 0) throttle = gThrottle;
      turbo = turbo || !!gp.buttons[0]?.pressed || !!gp.buttons[5]?.pressed;
      item = item || !!gp.buttons[2]?.pressed || !!gp.buttons[4]?.pressed;
      blast = blast || !!gp.buttons[1]?.pressed || !!gp.buttons[3]?.pressed;
      break;
    }
    return { throttle, steer, turbo, item, blast };
  }
}

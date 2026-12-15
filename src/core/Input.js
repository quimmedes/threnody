// Input: keyboard + mouse (pointer lock) + gamepad (standard mapping), mapped to actions.
export class Input {
  constructor(dom) {
    this.dom = dom;
    this.keys = new Set();
    this.pressed = new Set();   // keys pressed this frame (edge)
    this.mouse = { dx: 0, dy: 0, buttons: 0, pressed: 0, released: 0, wheel: 0 };
    this.sensitivity = 0.0022;
    this.invertY = false;
    this.locked = false;
    this.enabled = true;
    this.gamepad = null;
    this.padPrev = {};
    this.synthetic = null; // scripted input for automated tests: {move:[x,y], look:[dx,dy], aim, fire, ...}
    addEventListener('keydown', (e) => {
      if (e.repeat) return;
      this.keys.add(e.code); this.pressed.add(e.code);
      if (['Space', 'Tab', 'ArrowUp', 'ArrowDown'].includes(e.code)) e.preventDefault();
    });
    addEventListener('keyup', (e) => this.keys.delete(e.code));
    addEventListener('blur', () => { this.keys.clear(); this.mouse.buttons = 0; });
    dom.addEventListener('mousedown', (e) => { this.mouse.buttons |= 1 << e.button; this.mouse.pressed |= 1 << e.button; });
    addEventListener('mouseup', (e) => { this.mouse.buttons &= ~(1 << e.button); this.mouse.released |= 1 << e.button; });
    addEventListener('mousemove', (e) => { if (this.locked) { this.mouse.dx += e.movementX; this.mouse.dy += e.movementY; } });
    addEventListener('wheel', (e) => { this.mouse.wheel += Math.sign(e.deltaY); }, { passive: true });
    dom.addEventListener('contextmenu', (e) => e.preventDefault());
    document.addEventListener('pointerlockchange', () => { this.locked = document.pointerLockElement === this.dom; });
  }

  requestLock() { if (!this.locked && this.dom.requestPointerLock) { try { const p = this.dom.requestPointerLock({ unadjustedMovement: true }); if (p && p.catch) p.catch(() => this.dom.requestPointerLock()); } catch (e) { this.dom.requestPointerLock(); } } }
  exitLock() { if (document.exitPointerLock) document.exitPointerLock(); }

  pollGamepad() {
    const pads = navigator.getGamepads ? navigator.getGamepads() : [];
    this.gamepad = null;
    for (const p of pads) if (p && p.connected && p.mapping === 'standard') { this.gamepad = p; break; }
  }

  /** Build an action snapshot for this frame. */
  sample() {
    this.pollGamepad();
    const k = this.keys, s = this.synthetic;
    const a = {
      moveX: (k.has('KeyD') ? 1 : 0) - (k.has('KeyA') ? 1 : 0),
      moveY: (k.has('KeyW') ? 1 : 0) - (k.has('KeyS') ? 1 : 0),
      lookX: this.mouse.dx * this.sensitivity,
      lookY: this.mouse.dy * this.sensitivity * (this.invertY ? -1 : 1),
      aim: !!(this.mouse.buttons & 4),
      fire: !!(this.mouse.buttons & 1),
      firePressed: !!(this.mouse.pressed & 1),
      sprint: k.has('ShiftLeft') || k.has('ShiftRight'),
      reload: this.pressed.has('KeyR'),
      interact: this.pressed.has('KeyE'),
      stomp: this.pressed.has('Space'),
      melee: this.pressed.has('KeyF'),
      flashlight: this.pressed.has('KeyT'),
      pause: this.pressed.has('Escape') || this.pressed.has('KeyP'),
      anyKey: this.pressed.size > 0 || !!this.mouse.pressed,
      gamepad: false,
    };
    const g = this.gamepad;
    if (g) {
      const dz = (v) => (Math.abs(v) < 0.15 ? 0 : (v - Math.sign(v) * 0.15) / 0.85);
      const btn = (i) => !!(g.buttons[i] && g.buttons[i].pressed);
      const edge = (i) => { const now = btn(i); const was = this.padPrev[i]; this.padPrev[i] = now; return now && !was; };
      const lx = dz(g.axes[0]), ly = dz(g.axes[1]), rx = dz(g.axes[2]), ry = dz(g.axes[3]);
      if (lx || ly) { a.moveX = lx; a.moveY = -ly; }
      a.lookX += rx * 0.045; a.lookY += ry * 0.035 * (this.invertY ? -1 : 1);
      a.aim = a.aim || (g.buttons[6] && g.buttons[6].value > 0.3);
      const rt = g.buttons[7] && g.buttons[7].value > 0.3;
      a.fire = a.fire || rt;
      a.firePressed = a.firePressed || (rt && !this.padPrev.rt); this.padPrev.rt = rt;
      a.sprint = a.sprint || btn(10);
      a.reload = a.reload || edge(2);
      a.interact = a.interact || edge(0);
      a.stomp = a.stomp || edge(1);
      a.melee = a.melee || edge(5);
      a.flashlight = a.flashlight || edge(12);
      a.pause = a.pause || edge(9);
      a.anyKey = a.anyKey || g.buttons.some((b) => b.pressed);
      a.gamepad = true;
    }
    if (s) Object.assign(a, s);
    if (!this.enabled) { a.moveX = a.moveY = a.lookX = a.lookY = 0; a.fire = a.aim = a.sprint = false; a.reload = a.interact = a.stomp = a.melee = false; }
    return a;
  }

  endFrame() {
    this.pressed.clear();
    this.mouse.dx = this.mouse.dy = 0; this.mouse.pressed = 0; this.mouse.released = 0; this.mouse.wheel = 0;
  }
}

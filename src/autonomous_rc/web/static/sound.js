"use strict";
/* Every sound is synthesized with Web Audio. Nothing here is ever awaited by a control request. */
const Sound = (() => {
  let ctx = null, master = null, muted = false, live = [];
  try { muted = localStorage.getItem("rc-mute") === "1"; } catch { /* private mode */ }

  function unlock() {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!ctx && AC) {
      ctx = new AC();
      master = ctx.createGain();
      master.gain.value = muted ? 0 : 0.5;
      master.connect(ctx.destination);
    }
    if (ctx && ctx.state !== "running") ctx.resume().catch(() => {});
  }
  function ready() { return ctx && ctx.state !== "closed" && !muted; }

  function voice(peak, t0, dur, attack = 0.01) {
    const g = ctx.createGain();
    g.gain.setValueAtTime(0.0001, t0);
    g.gain.exponentialRampToValueAtTime(peak, t0 + attack);
    g.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
    g.connect(master);
    live.push(g);
    setTimeout(() => { live = live.filter(x => x !== g); g.disconnect(); }, (t0 - ctx.currentTime + dur) * 1000 + 100);
    return g;
  }
  function tone(freq, t0, dur, peak, type = "sine") {
    const o = ctx.createOscillator();
    o.type = type; o.frequency.value = freq;
    o.connect(voice(peak, t0, dur));
    o.start(t0); o.stop(t0 + dur);
  }
  function silence() {
    for (const g of live) { try { g.disconnect(); } catch { /* already gone */ } }
    live = [];
  }

  function launch() { // 1.2 s: two blips of throttle, then the launch
    unlock(); if (!ready()) return;
    silence();
    const t = ctx.currentTime, out = voice(0.5, t, 1.22, 0.03);
    const lp = ctx.createBiquadFilter();
    lp.type = "lowpass"; lp.Q.value = 5;
    lp.frequency.setValueAtTime(600, t); lp.frequency.linearRampToValueAtTime(4200, t + 1.0);
    const drive = ctx.createWaveShaper();
    drive.curve = Float32Array.from({ length: 257 }, (_, i) => Math.tanh((i / 128 - 1) * 3));
    lp.connect(drive); drive.connect(out);
    for (const [mul, type, vol] of [[1, "sawtooth", 0.5], [1.505, "sawtooth", 0.3], [0.5, "square", 0.25]]) {
      const o = ctx.createOscillator(), g = ctx.createGain();
      o.type = type; g.gain.value = vol;
      const f = o.frequency;
      f.setValueAtTime(95 * mul, t);
      f.exponentialRampToValueAtTime(330 * mul, t + 0.16);
      f.exponentialRampToValueAtTime(150 * mul, t + 0.30);
      f.exponentialRampToValueAtTime(420 * mul, t + 0.48);
      f.exponentialRampToValueAtTime(190 * mul, t + 0.62);
      f.exponentialRampToValueAtTime(840 * mul, t + 1.18);
      o.connect(g); g.connect(lp); o.start(t); o.stop(t + 1.25);
    }
  }
  function lap(delay = 0) { unlock(); if (ready()) { const t = ctx.currentTime + delay; tone(988, t, 0.1, 0.4, "triangle"); tone(1480, t + 0.08, 0.26, 0.45, "triangle"); } }
  function test() { launch(); lap(1.35); } // engine, then the lap chime; both are cancelled by silence()
  function estop() { unlock(); silence(); if (ready()) { const t = ctx.currentTime; tone(440, t, 0.22, 0.3); tone(294, t + 0.17, 0.4, 0.3); } }
  function lost() { unlock(); if (ready()) { const t = ctx.currentTime; tone(587, t, 0.14, 0.2); tone(494, t + 0.13, 0.24, 0.2); } }
  function setMuted(value) {
    muted = value;
    try { localStorage.setItem("rc-mute", value ? "1" : "0"); } catch { /* private mode */ }
    if (value) silence();
    if (master) master.gain.value = value ? 0 : 0.5;
  }
  for (const ev of ["pointerdown", "keydown"]) document.addEventListener(ev, unlock, { capture: true, passive: true });
  return { launch, lap, test, estop, lost, silence, setMuted, get muted() { return muted; }, get voices() { return live.length; } };
})();

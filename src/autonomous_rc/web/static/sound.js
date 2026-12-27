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
      master.gain.value = muted ? 0 : 0.6;
      const limit = ctx.createDynamicsCompressor(); // several voices at once must not crackle
      limit.threshold.value = -8; limit.ratio.value = 12; limit.attack.value = 0.002;
      master.connect(limit); limit.connect(ctx.destination);
    }
    if (ctx && ctx.state !== "running") ctx.resume().catch(() => {});
  }
  function ready() { return ctx && ctx.state !== "closed" && !muted; }

  function voice(peak, t0, dur, attack = 0.01) {
    const g = ctx.createGain();
    g.gain.setValueAtTime(0.0001, t0);
    g.gain.exponentialRampToValueAtTime(peak, t0 + attack);
    g.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
    g.connect(master); keep(g, t0 + dur);
    return g;
  }
  function keep(node, until) { // until then silence() can cut it off
    live.push(node);
    setTimeout(() => { live = live.filter(x => x !== node); node.disconnect(); }, (until - ctx.currentTime) * 1000 + 100);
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

  let noiseBuffer = null;
  function noise(t0, dur) {
    if (!noiseBuffer) {
      noiseBuffer = ctx.createBuffer(1, ctx.sampleRate * 2, ctx.sampleRate);
      const d = noiseBuffer.getChannelData(0);
      for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
    }
    const n = ctx.createBufferSource();
    n.buffer = noiseBuffer; n.loop = true; n.start(t0, Math.random()); n.stop(t0 + dur);
    return n;
  }
  function filter(type, freq, q) { const f = ctx.createBiquadFilter(); f.type = type; f.frequency.value = freq; f.Q.value = q; return f; }
  function shaper(amount) {
    const w = ctx.createWaveShaper();
    w.curve = Float32Array.from({ length: 257 }, (_, i) => Math.tanh((i / 128 - 1) * amount));
    return w;
  }

  /* A big V8 wakes up: starter motor, the first loud breath, then a deep uneven idle that fades out. */
  function engine() {
    unlock(); if (!ready() || ctx.state !== "running") return; // a locked page would play it much later
    silence();
    const t = ctx.currentTime + 0.02, fire = t + 0.62, end = fire + 2.9;
    const starter = voice(0.16, t, 0.72, 0.04), whirr = ctx.createOscillator(), teeth = ctx.createOscillator(), depth = ctx.createGain(), body = ctx.createGain();
    whirr.type = "sawtooth"; whirr.frequency.setValueAtTime(150, t); whirr.frequency.linearRampToValueAtTime(215, fire);
    teeth.type = "sine"; teeth.frequency.value = 11; depth.gain.value = 0.5; body.gain.value = 0.55; // compression strokes
    teeth.connect(depth); depth.connect(body.gain);
    whirr.connect(filterInto("bandpass", 900, 0.8, body)); noise(t, 0.7).connect(filterInto("bandpass", 1700, 2, body)); body.connect(starter);
    whirr.start(t); teeth.start(t); whirr.stop(fire + 0.08); teeth.stop(fire + 0.08);

    const out = ctx.createGain(), lp = filter("lowpass", 300, 1.2), drive = shaper(2.6);
    out.gain.setValueAtTime(0.0001, fire); out.gain.exponentialRampToValueAtTime(0.75, fire + 0.09);
    out.gain.setValueAtTime(0.75, fire + 0.45); out.gain.exponentialRampToValueAtTime(0.42, fire + 1.2);
    out.gain.setValueAtTime(0.42, fire + 1.9); out.gain.exponentialRampToValueAtTime(0.0001, end);
    out.connect(master); keep(out, end);
    lp.frequency.setValueAtTime(260, fire); lp.frequency.exponentialRampToValueAtTime(1500, fire + 0.22); lp.frequency.exponentialRampToValueAtTime(420, fire + 1.2);
    lp.connect(drive); drive.connect(out);
    // Firing frequency of a V8 is 4 per turn; the half and quarter orders are its burble.
    for (const [order, type, vol] of [[1, "sawtooth", 0.42], [0.5, "sawtooth", 0.5], [0.25, "square", 0.2], [0.753, "triangle", 0.3], [2.01, "sawtooth", 0.12]]) {
      const o = ctx.createOscillator(), g = ctx.createGain(), f = o.frequency;
      o.type = type; g.gain.value = vol;
      f.setValueAtTime(60 * order, fire); f.exponentialRampToValueAtTime(168 * order, fire + 0.24);
      f.exponentialRampToValueAtTime(74 * order, fire + 0.95); f.linearRampToValueAtTime(62 * order, fire + 1.5); f.linearRampToValueAtTime(60 * order, end);
      o.connect(g); g.connect(lp); o.start(fire); o.stop(end);
    }
    const breath = ctx.createGain();
    breath.gain.setValueAtTime(0.35, fire); breath.gain.exponentialRampToValueAtTime(0.03, fire + 0.9);
    noise(fire, end - fire).connect(filterInto("lowpass", 700, 0.7, breath)); breath.connect(out);
  }
  function filterInto(type, freq, q, target) { const f = filter(type, freq, q); f.connect(target); return f; }

  function screech(t, dur = 1.0) {
    const out = voice(0.3, t, dur, 0.03);
    const hiss = filter("bandpass", 1500, 3.5);
    hiss.frequency.setValueAtTime(1150, t); hiss.frequency.linearRampToValueAtTime(1750, t + 0.2); hiss.frequency.linearRampToValueAtTime(1250, t + dur);
    noise(t, dur).connect(hiss); hiss.connect(out);
    for (const [f0, vol] of [[980, 0.35], [1237, 0.28], [1590, 0.16]]) { // rubber sings in several unsteady tones
      const o = ctx.createOscillator(), wobble = ctx.createOscillator(), depth = ctx.createGain(), g = ctx.createGain();
      o.type = "sawtooth"; g.gain.value = vol; wobble.frequency.value = 23 + f0 / 100; depth.gain.value = f0 * 0.035;
      o.frequency.setValueAtTime(f0 * 0.8, t); o.frequency.linearRampToValueAtTime(f0 * 1.08, t + 0.14); o.frequency.linearRampToValueAtTime(f0 * 0.86, t + dur);
      wobble.connect(depth); depth.connect(o.frequency); o.connect(g); g.connect(filterInto("bandpass", f0 * 1.2, 1.5, out));
      o.start(t); wobble.start(t); o.stop(t + dur); wobble.stop(t + dur);
    }
  }
  function trumpet(freq, t, dur, peak) {
    const g = ctx.createGain(), lp = filter("lowpass", freq * 2, 1);
    g.gain.setValueAtTime(0.0001, t); g.gain.exponentialRampToValueAtTime(peak, t + 0.025);
    g.gain.exponentialRampToValueAtTime(peak * 0.7, t + 0.09); g.gain.setValueAtTime(peak * 0.7, t + Math.max(0.1, dur - 0.05)); g.gain.exponentialRampToValueAtTime(0.0001, t + dur + 0.05);
    lp.frequency.setValueAtTime(freq * 1.5, t); lp.frequency.exponentialRampToValueAtTime(freq * 7, t + 0.045); lp.frequency.exponentialRampToValueAtTime(freq * 4.5, t + dur);
    lp.connect(g); g.connect(master); keep(g, t + dur + 0.1);
    for (const detune of [-5, 6]) {
      const o = ctx.createOscillator();
      o.type = "sawtooth"; o.frequency.value = freq; o.detune.setValueAtTime(detune - 45, t); o.detune.linearRampToValueAtTime(detune, t + 0.04);
      o.connect(lp); o.start(t); o.stop(t + dur + 0.08);
    }
  }
  const chord = (t, dur, ...notes) => notes.forEach((f, i) => trumpet(f, t, dur, i ? 0.13 : 0.2));

  function launch() { // green light: tyres and a fanfare
    unlock(); if (!ready()) return;
    silence();
    const t = ctx.currentTime + 0.01;
    screech(t);
    [0, 0.13, 0.26].forEach(d => chord(t + 0.12 + d, 0.09, 523.3, 392));
    chord(t + 0.51, 0.24, 659.3, 523.3, 392); chord(t + 0.79, 0.11, 523.3, 392); chord(t + 0.93, 0.75, 784, 659.3, 523.3);
  }
  function light(green) { unlock(); if (ready()) { const t = ctx.currentTime + 0.02; tone(green ? 1047 : 523, t, green ? 0.7 : 0.35, 0.7, "triangle"); tone(green ? 2093 : 1047, t, green ? 0.5 : 0.2, 0.2); } }
  function lap(best = false, delay = 0) {
    unlock(); if (!ready()) return;
    const t = ctx.currentTime + 0.02 + delay, notes = best ? [784, 988, 1175, 1568] : [784, 1175];
    notes.forEach((f, i) => { tone(f, t + i * 0.09, i === notes.length - 1 ? 0.8 : 0.22, 0.6, "triangle"); tone(f * 2, t + i * 0.09, 0.2, 0.16); });
  }
  function finish() {
    unlock(); if (!ready()) return;
    silence();
    const t = ctx.currentTime + 0.01;
    chord(t, 0.16, 523.3, 392); chord(t + 0.2, 0.16, 659.3, 523.3); chord(t + 0.4, 0.16, 784, 659.3); chord(t + 0.62, 0.95, 1046.5, 784, 659.3);
  }
  function test() { engine(); lap(true, 3.6); } // both are cancelled by silence()
  function estop() { unlock(); silence(); if (ready()) { const t = ctx.currentTime; tone(440, t, 0.22, 0.3); tone(294, t + 0.17, 0.4, 0.3); } }
  function lost() { unlock(); if (ready()) { const t = ctx.currentTime; tone(587, t, 0.14, 0.2); tone(494, t + 0.13, 0.24, 0.2); } }
  function setMuted(value) {
    muted = value;
    try { localStorage.setItem("rc-mute", value ? "1" : "0"); } catch { /* private mode */ }
    if (value) silence();
    if (master) master.gain.value = value ? 0 : 0.6;
  }
  for (const ev of ["pointerdown", "keydown"]) document.addEventListener(ev, unlock, { capture: true, passive: true });
  return { engine, light, launch, lap, finish, test, estop, lost, silence, setMuted, get muted() { return muted; }, get voices() { return live.length; } };
})();

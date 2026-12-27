"use strict";
/* Live picture with the marks drawn on top by the browser, at the full sharpness of the screen.
   Every picture arrives together with its own marks, so the two never drift apart. */
const LiveView = (() => {
  const C = { yellow: "#f5c518", orange: "#ff7a2f", ink: "#f1f5f9", dark: "rgba(11,14,20,.75)", dim: "#9aa7bb", green: "#46d17f", red: "#e5202b" };
  const MAP_STATE = { LEARNING: ["לומד את המסלול", C.yellow], LOCKED: ["המפה מוכנה", C.green], RELOCKING: ["מחפש מיקום", C.orange] };
  const canvas = document.getElementById("live"), pen = canvas.getContext("2d");
  let abort = null, image = null, marks = null, map = null, shown = true;

  /* onLost: the stream ended or never began. */
  async function open(url, onFirst, onLost) {
    close();
    const mine = abort = new AbortController();
    try {
      const res = await fetch(url, { signal: mine.signal, cache: "no-store" });
      if (!res.ok) throw new Error("no stream");
      const reader = res.body.getReader();
      let buf = new Uint8Array(0), first = true;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        const joined = new Uint8Array(buf.length + value.length);
        joined.set(buf); joined.set(value, buf.length); buf = joined;
        let newest = null; // a slow device skips pictures instead of falling behind
        while (buf.length >= 8) {
          const head = new DataView(buf.buffer, buf.byteOffset), text = head.getUint32(0), jpeg = head.getUint32(4);
          if (buf.length < 8 + text + jpeg) break;
          if (jpeg) {
            const m = JSON.parse(new TextDecoder().decode(buf.subarray(8, 8 + text)));
            if (m.map && m.map.left) map = m.map; // the lines come only when they changed
            newest = [m, buf.slice(8 + text, 8 + text + jpeg)];
          }
          buf = buf.slice(8 + text + jpeg);
        }
        if (!newest) continue;
        const next = await createImageBitmap(new Blob([newest[1]], { type: "image/jpeg" }));
        if (mine !== abort) { next.close(); return; }
        if (image) image.close();
        [marks, image] = [newest[0], next];
        if (first) { first = false; onFirst(); }
        draw();
      }
    } catch (err) { if (err.name === "AbortError") return; }
    if (mine === abort) onLost();
  }
  function close() {
    if (abort) abort.abort();
    abort = null; map = null;
    if (image) image.close();
    image = null;
  }

  function path(points, s, closed) {
    pen.beginPath();
    const last = points.length - 1;
    points.forEach(([x, y], i) => {
      if (!i) pen.moveTo(x * s, y * s);
      else if (i === last || closed) pen.lineTo(x * s, y * s);
      else pen.quadraticCurveTo(x * s, y * s, (x + points[i + 1][0]) / 2 * s, (y + points[i + 1][1]) / 2 * s); // rounded corners
    });
    if (closed) pen.closePath();
  }
  function stroke(points, s, width, color, closed) {
    if (points.length < 2) return;
    path(points, s, closed);
    pen.lineWidth = width + Math.max(2, width * 0.5); pen.strokeStyle = C.dark; pen.stroke();
    pen.lineWidth = width; pen.strokeStyle = color; pen.stroke();
  }
  function dot(x, y, r, color) {
    pen.beginPath(); pen.arc(x, y, r, 0, 7); pen.fillStyle = color; pen.fill();
    pen.lineWidth = r * 0.35; pen.strokeStyle = C.dark; pen.stroke();
  }

  function draw() {
    if (!image || !canvas.clientWidth) return;
    const ratio = Math.min(2, devicePixelRatio || 1), W = Math.round(canvas.clientWidth * ratio), H = Math.round(canvas.clientHeight * ratio);
    if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
    const [fw, fh] = marks.size, s = Math.min(W / fw, H / fh), w = fw * s, h = fh * s;
    pen.setTransform(1, 0, 0, 1, 0, 0);
    pen.fillStyle = "#05070a"; pen.fillRect(0, 0, W, H);
    pen.translate((W - w) / 2, (H - h) / 2);
    pen.imageSmoothingEnabled = true; pen.imageSmoothingQuality = "high";
    pen.drawImage(image, 0, 0, w, h);
    if (!shown) return;
    pen.save();
    pen.beginPath(); pen.rect(0, 0, w, h); pen.clip();
    pen.lineCap = pen.lineJoin = "round";
    const unit = w / 900;
    stroke(marks.left, s, 3 * unit, C.ink); stroke(marks.right, s, 3 * unit, C.ink);
    stroke(marks.center, s, 7 * unit, C.yellow);
    if (marks.preview.length) dot(marks.preview[0][0] * s, marks.preview[0][1] * s, 5 * unit, C.orange);
    if (marks.look.length) {
      const [x, y] = marks.look[0].map(v => v * s);
      stroke([[w / 2, y - 14 * unit], [w / 2, y + 14 * unit]], 1, 2.5 * unit, C.ink);
      stroke([[w / 2, y], [x, y]], 1, 3 * unit, C.orange);
      dot(x, y, 9 * unit, C.yellow);
    }
    if (marks.map && map) miniMap({ ...map, ...marks.map }, w, h, unit);
    pen.restore();
  }

  function miniMap(m, w, h, unit) {
    const size = Math.min(0.25 * w, 0.44 * h), pad = 10 * unit, head = Math.max(11 * unit, size * 0.13), x0 = w - size - pad, y0 = pad;
    pen.save(); pen.translate(x0, y0);
    pen.beginPath(); pen.roundRect(0, 0, size, size, 10 * unit); pen.fillStyle = "rgba(11,14,20,.72)"; pen.fill();
    pen.lineWidth = Math.max(1, unit); pen.strokeStyle = "rgba(241,245,249,.22)"; pen.stroke(); pen.clip();
    // Up is where the car looked at START: map x goes up, map y goes left.
    const [px, py, yaw] = m.pose, pts = [...m.left, ...m.right, [px, py]];
    if (!m.left.length) pts.push([-0.2, -0.2], [0.2, 0.2]);
    let x1 = Infinity, x2 = -Infinity, y1 = Infinity, y2 = -Infinity;
    for (const [x, y] of pts) { x1 = Math.min(x1, x); x2 = Math.max(x2, x); y1 = Math.min(y1, y); y2 = Math.max(y2, y); }
    const k = Math.min((size - head - 16 * unit) / Math.max(x2 - x1, 0.25), (size - 16 * unit) / Math.max(y2 - y1, 0.25));
    const at = ([x, y]) => [size / 2 - k * (y - (y1 + y2) / 2), (size + head) / 2 - k * (x - (x1 + x2) / 2)];
    const width = Math.max(1.5, 2.2 * unit);
    for (const side of [m.left, m.right]) stroke(side.map(at), 1, width, C.ink, m.closed);
    if (m.line.length) { pen.setLineDash([6 * unit, 5 * unit]); path(m.line.map(at), 1, m.closed); pen.lineWidth = width; pen.strokeStyle = C.yellow; pen.stroke(); pen.setLineDash([]); }
    const [cx, cy] = at([px, py]), r = Math.max(6 * unit, size * 0.05);
    pen.save(); pen.translate(cx, cy); pen.rotate(-yaw);
    path([[0, -r], [r * 0.7, r * 0.8], [0, r * 0.4], [-r * 0.7, r * 0.8]], 1, true);
    pen.fillStyle = C.orange; pen.fill(); pen.lineWidth = unit; pen.strokeStyle = C.dark; pen.stroke();
    pen.restore();
    const [label, color] = MAP_STATE[m.state] || [m.state, C.dim];
    pen.font = `600 ${head * 0.68}px "Segoe UI", Arial, sans-serif`; pen.textAlign = "right"; pen.textBaseline = "middle"; pen.direction = "rtl";
    dot(size - head * 0.6, head * 0.62, head * 0.17, color);
    pen.fillStyle = C.ink; pen.fillText(label, size - head * 1.0, head * 0.64);
    pen.restore();
  }

  new ResizeObserver(draw).observe(canvas);
  return { open, close, draw, get marksShown() { return shown; }, set marksShown(v) { shown = v; draw(); } };
})();

/* Two chequered flags of cloth beside the traffic light. They wave only while the car is still standing. */
const RaceFlags = (() => {
  const COLS = 8, ROWS = 6, STRIPS = 4, still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let timer = 0;
  // u: from the pole (0) to the free edge (1), v: down the cloth. Units: the flag is 100 wide and 115 high.
  function point(u, v, t) {
    const wave = Math.sin(u * 13 - t * 7 + v * 0.8) * 2.6 * Math.min(1, u * 3);
    return [66 - u * 62 + v * 18 + wave * 0.35, 13 + u * 15 + v * (52 - u * 4) + wave];
  }
  function draw(canvas, t) {
    const w = Math.round(canvas.clientWidth * devicePixelRatio), g = canvas.getContext("2d");
    if (!w) return;
    canvas.width = w; canvas.height = Math.round(w * 1.15);
    g.scale(w / 100, w / 100);
    const pole = g.createLinearGradient(74, 60, 79, 58);
    pole.addColorStop(0, "#6f7278"); pole.addColorStop(0.45, "#ffffff"); pole.addColorStop(1, "#5a5d63");
    g.strokeStyle = pole; g.lineWidth = 3.4; g.lineCap = "round";
    g.beginPath(); g.moveTo(65, 9); g.lineTo(98, 111); g.stroke();
    for (let c = 0; c < COLS; c++) for (let s = 0; s < STRIPS; s++) {
      const a = (c + s / STRIPS) / COLS, b = (c + (s + 1) / STRIPS) / COLS + 0.004;
      for (let r = 0; r < ROWS; r++) {
        const v0 = r / ROWS, v1 = (r + 1) / ROWS + 0.004, fold = Math.cos((a + b) / 2 * 13 - t * 7 + v0 * 0.8);
        const light = (c + r) % 2 ? 24 + 20 * Math.max(0, fold) : 196 + 58 * fold;
        g.fillStyle = `rgb(${light},${light},${light + 3})`;
        g.beginPath(); g.moveTo(...point(a, v0, t)); g.lineTo(...point(b, v0, t)); g.lineTo(...point(b, v1, t)); g.lineTo(...point(a, v1, t)); g.fill();
      }
    }
    const ball = g.createRadialGradient(63, 6, 0.5, 64, 7, 4.5);
    ball.addColorStop(0, "#ffffff"); ball.addColorStop(1, "#6f7278");
    g.fillStyle = ball; g.beginPath(); g.arc(64, 7, 4.2, 0, 7); g.fill();
  }
  function frame(now) {
    for (const canvas of document.querySelectorAll(".raceflag")) draw(canvas, now / 1000);
    timer = still ? 0 : requestAnimationFrame(frame);
  }
  function stop() { cancelAnimationFrame(timer); timer = 0; }
  return { wave() { stop(); frame(performance.now()); }, stop };
})();

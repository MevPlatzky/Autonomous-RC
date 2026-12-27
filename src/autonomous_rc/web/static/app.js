"use strict";
const $ = id => document.getElementById(id);
const store = {
  get(k) { try { return sessionStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { sessionStorage.setItem(k, v); } catch { /* private mode */ } },
};
// crypto.randomUUID() needs HTTPS, which a LAN address does not have.
const CLIENT = store.get("rc-client") || [...crypto.getRandomValues(new Uint8Array(12))].map(b => b.toString(16).padStart(2, "0")).join("");
store.set("rc-client", CLIENT);

// The numbers are the ones written on the boards, in this order; the long white board has none.
const TRACKS = {
  white_70x100_b: ["מסלול 1, לבן", "70×100 ס״מ"], white_70x100_a: ["מסלול 2, לבן", "70×100 ס״מ"],
  pink_70x100: ["מסלול 4, ורוד", "70×100 ס״מ"], white_45x130: ["לבן ארוך", "45×130 ס״מ"],
};
const STATUS = {
  connecting: "מתחבר", ready: "מוכן", tracking: "עוקב", holding: "מחזיק פנייה", lost: "אבד קו", waiting: "ממתין לווידאו / שיהוק רשת",
  estop: "עצירת חירום", disconnected: "מנותק",
};
const ERRORS = {
  not_owner: "מכשיר אחר נוהג עכשיו. אפשר לעצור מכאן, אבל לא לשנות.", estop: "עצירת חירום פעילה.",
  rearm_first: "קודם צריך לשחרר את העצירה.", rearm_failed: "השחרור לא הצליח: אין תמונה מהרכב. נסו שוב.",
  stop_first: "קודם עוצרים את הרכב.", session_active: "כבר יש נסיעה פתוחה.", no_session: "הנסיעה נסגרה.",
  still_closing: "החיבור הקודם עדיין נסגר. נסו שוב בעוד כמה שניות.", busy: "אין תגובה מלולאת הנהיגה. נסו שוב.",
  no_video: "אין כרגע תמונה או קשר לרכב. נסו שוב כשהם חוזרים.",
  not_connected: "אין חיבור לרכב.", track_missing: "תמונת המסלול חסרה בתיקייה reference/images.",
  stale_start: "לחיצת START התיישנה, כי בינתיים נשלחה עצירה. לחצו שוב.", shutting_down: "התוכנה נסגרת.",
  car_is_driving: "אי אפשר לנגן הקלטות בזמן שהרכב האמיתי נוסע.", lap_unavailable: "אפשר לסמן הקפה רק בזמן נסיעה.",
  bad_config: "הקונפיג הזה לא נמצא במחשב.",
  bad_extension: "סוג הקובץ לא נתמך. אפשר MP4, MOV, M4V, AVI, MKV או WebM.", empty_file: "הקובץ ריק.",
  file_too_large: "הקובץ גדול מדי. אפשר עד 1GB.", no_run: "ההקלטה לא נמצאה.",
  overhead_exists: "לנסיעה הזאת כבר יש צילום מלמעלה, והוא לא נדרס.", upload_busy: "סרטון אחר עולה עכשיו. נסו שוב כשיסתיים.",
  upload_truncated: "ההעלאה נקטעה באמצע. נסו שוב.", unreadable_video: "אי אפשר לפתוח את הקובץ כסרטון. הוא לא נשמר.",
  disk_full: "אין מספיק מקום פנוי בדיסק של המחשב.", upload_failed: "שמירת הסרטון במחשב נכשלה.",
};

async function api(path, body, extra = {}) {
  const res = await fetch(path, body === undefined ? { cache: "no-store" } : {
    method: "POST", headers: { "Content-Type": "application/json", "X-RC-Client": CLIENT }, body: JSON.stringify(body), ...extra,
  });
  const data = await res.json();
  if (!res.ok) throw Object.assign(new Error(data.error), { code: data.error });
  return data;
}
const explain = err => ERRORS[err.code] || (err.code ? `הפעולה נכשלה (${err.code}).` : "אין קשר לשרת. בדקו שהתוכנה עדיין רצה במחשב.");
const el = (tag, props = {}, ...kids) => { const n = Object.assign(document.createElement(tag), props); n.append(...kids); return n; };
const mmss = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

/* ---------------------------------------------------------------- routing */
let info = null, route = "";
const SCREENS = ["home", "setup", "drive", "runs", "run"];
async function go() {
  const [name, arg] = location.hash.slice(1).split("/");
  const next = SCREENS.includes(name) ? name : "home";
  const previous = route;
  route = next;
  if (previous === "drive" && next !== "drive") leaveDrive();
  if (previous === "run") Player.stop();
  for (const s of SCREENS) $(s).hidden = s !== next;
  window.scrollTo(0, 0);
  if (next === "home") showHome();
  if (next === "setup") showSetup();
  if (next === "drive") enterDrive();
  if (next === "runs") showRuns();
  if (next === "run") Player.open(decodeURIComponent(arg || ""));
}
window.addEventListener("hashchange", go);

async function getInfo() { return info || (info = await api("/api/info")); }

// Wheels and dust are placed on the pixels of the photo that belongs to this page, so another photo gets none.
const HERO_RATIO = 1344 / 756;
$("heroPic").addEventListener("load", () => {
  $("heroScene").hidden = false;
  if (Math.abs($("heroPic").naturalWidth / $("heroPic").naturalHeight - HERO_RATIO) > 0.01) $("heroScene").classList.add("still");
});
if ($("heroPic").complete && $("heroPic").naturalWidth) $("heroPic").dispatchEvent(new Event("load"));
{
  const puff = (x, y, size, delay, far) => `<circle class="puff${far ? " far" : ""}" cx="${x}" cy="${y}" r="${size}" fill="url(#puff)" style="animation-delay:-${delay}s"/>`;
  $("dust").innerHTML = Array.from({ length: 9 }, (_, i) => puff(118 + (i * 37) % 60, 500 - (i * 13) % 26, 26 + (i * 7) % 18, (i * 0.31).toFixed(2), true)).join("") +
    Array.from({ length: 6 }, (_, i) => puff(322 + (i * 29) % 50, 584 - (i * 7) % 16, 18 + (i * 5) % 12, (i * 0.41).toFixed(2), false)).join("");
}

async function showHome() {
  try {
    const [i, s] = await Promise.all([getInfo(), api("/api/state")]);
    $("join").hidden = !["open", "connecting"].includes(s.phase);
    const local = ["localhost", "127.0.0.1"].includes(location.hostname);
    $("phoneHint").hidden = !(local && i.urls.length);
    $("phoneUrl").textContent = i.urls[0] || "";
  } catch { /* the buttons still work once the server is back */ }
}

/* ---------------------------------------------------------------- setup */
const form = $("setupForm");
function trackIcon(t) {
  const h = 46, w = Math.round(h * t.width_cm / t.height_cm), x = (46 - w) / 2, c = t.color === "pink" ? "var(--pink)" : "var(--white)";
  return `<svg viewBox="0 0 46 52" aria-hidden="true"><rect x="${x}" y="3" width="${w}" height="${h}" rx="2" fill="${c}"/>` +
    `<rect x="${x + 5}" y="8" width="${w - 10}" height="${h - 10}" rx="6" fill="none" stroke="#14110a" stroke-width="1.6" stroke-dasharray="4 3"/></svg>`;
}
async function showSetup() {
  $("setupErr").textContent = "";
  try {
    const i = await getInfo();
    if (!$("trackList").children.length) {
      const order = Object.keys(TRACKS), place = t => (order.indexOf(t.name) + order.length + 1) % (order.length + 1);  // unknown: last
      [...i.tracks].sort((a, b) => place(a) - place(b)).forEach(t => {
        const [title, size] = TRACKS[t.name] || [t.name, `${t.width_cm}×${t.height_cm} ס״מ`];
        const label = el("label");
        label.innerHTML = `<input type="radio" name="track"><span>${trackIcon(t)}<div><b></b><small></small></div></span>`;
        Object.assign(label.firstChild, { value: t.name, checked: t.name === i.tracks[0].name, disabled: !t.available });
        label.querySelector("b").textContent = title;
        label.querySelector("small").textContent = t.available ? size : "תמונת המסלול חסרה";
        $("trackList").append(label);
      });
    }
  } catch (err) { $("setupErr").textContent = explain(err); }
  syncSetup(true);
}
function syncSetup(modeChanged) {
  const real = form.mode.value === "real";
  $("trackSet").hidden = $("dirSet").hidden = real;
  $("resumeRow").hidden = $("realWarn").hidden = !real;
  if (modeChanged) $("cap").value = real && info ? realCap(chosenConfig()) : real ? 35 : 100;
  const cap = +$("cap").value, config = info ? chosenConfig() : "", least = turnNeeds(config), byte = throttleByte(config, cap);
  $("capOut").textContent = `${cap}%`;
  $("capOut").title = byte ? `byte ${byte}` : "";
  $("capHint").textContent = (byte ? `עד byte ${byte}. ` : "") + (real ? (cap < least ? `מתחת ל-${least}% הרכב עלול להיתקע בפניות.` : "אפשר להעלות ולהוריד גם בזמן הנסיעה.") : "אפשר להעלות ולהוריד גם בזמן הנסיעה.");
}
form.addEventListener("change", e => {
  syncSetup(e.target.name === "mode");
});
$("cap").addEventListener("input", () => syncSetup(false));

// The choice lasts as long as this browser tab. Without one, the server default is used.
// The live config is slow by itself and needs extra throttle in turns, which a low cap would cut off.
// The older configs drive the straights at full throttle, so on a real car they start capped.
// A config that reaches beyond byte 155, the fastest tried on a track with the real car, starts capped at 155.
const PROVEN_BYTE = 155;
const range = config => info?.throttle?.[config];
const realCap = config => {
  if (!config.startsWith("config.live")) return 35;
  const r = range(config);
  return r && r.max_byte > PROVEN_BYTE ? Math.floor(100 * (PROVEN_BYTE - r.min_byte) / (r.max_byte - r.min_byte)) : 100;
};
// The cap cuts the throttle off, it does not scale it: a cap above what turns need leaves them as they are.
// Version 6 turns at full lock with byte 152 on the real car, so more than that is never needed to keep moving.
const TURN_BYTE = 152;
const turnNeeds = config => {
  const r = config.startsWith("config.live") && range(config);
  return r ? Math.ceil(Math.min(r.turn_pct, 100 * (TURN_BYTE - r.min_byte) / (r.max_byte - r.min_byte))) : 60;
};
const throttleByte = (config, pct) => {
  const r = range(config);
  if (!r) return 0;
  const byte = r.min_byte + pct / 100 * (r.max_byte - r.min_byte);
  return byte % 1 === 0.5 ? 2 * Math.round(byte / 2) : Math.round(byte);  // halves as Python's round() in protocol.py
};
function chosenConfig() {
  const saved = store.get("rc-config");
  return info.configs.some(c => c.name === saved) ? saved : info.config;
}
const CONFIG_NOTES = { 7: "הכי מהירה", 6: "מהירה וחלקה", 5: "פנייה מאוחרת" };
const versionOf = name => /^config\.live_v(\d+)\.yaml$/.exec(name)?.[1];
function configLabel(name) {
  const version = versionOf(name);
  const notes = [CONFIG_NOTES[version], name === info.config && "ברירת מחדל", info.configs.find(c => c.name === name)?.experimental && "ניסיונית"].filter(Boolean);
  return (version ? `גרסה ${version}` : name) + (notes.length ? ` – ${notes.join(", ")}` : "");
}
function fillConfigs(select) {
  if (!select.options.length) select.append(...info.configs.map(c => el("option", { value: c.name, textContent: configLabel(c.name) })));
}

let creating = false;
async function openSession(options) {
  if (creating) return;
  creating = true;
  try {
    await api("/api/session", options);
    store.set("rc-options", JSON.stringify(options));
    if (route === "drive") enterDrive(); else location.hash = "#drive";
  } finally { creating = false; }
}
form.addEventListener("submit", async e => {
  e.preventDefault();
  const f = new FormData(form);
  try {
    await getInfo();
    await openSession({
      config: chosenConfig(), mode: f.get("mode"), track: f.get("track"), direction: f.get("direction"),
      speed_cap: +$("cap").value, auto_stop: $("autoStop").checked, record: $("record").checked, pause_on_lost: !$("autoResume").checked,
    });
  } catch (err) {
    $("setupErr").textContent = explain(err);
    if (err.code === "session_active") $("setupErr").append(" ", el("a", { href: "#drive", textContent: "מעבר לנסיעה הפתוחה", className: "join" }));
  }
});

/* ---------------------------------------------------------------- cockpit */
let state = null, events = null, lastEvent = 0, localEstop = false, pending = null, launchTimer = 0;
const LEDS = 20, DASHES = 24;
for (let i = 0; i < LEDS; i++) {
  const led = el("i");
  led.style.setProperty("--c", i < 12 ? "var(--yellow)" : i < 16 ? "#fba324" : "var(--orange)");
  $("leds").append(led);
}
const isOwner = () => state && state.owner === CLIENT;
const ACTIVE = ["RUNNING", "WAITING"]; // WAITING: video or network stalled, the drive goes on by itself
const running = () => state && state.phase === "open" && ACTIVE.includes(state.state);

function toast(text, ms = 3500) {
  $("toast").textContent = text; $("toast").hidden = !text;
  clearTimeout(toast.timer);
  if (text) toast.timer = setTimeout(() => { $("toast").hidden = true; }, ms);
}
async function action(name, extra) {
  try { await api("/api/action", { action: name, ...extra }); return true; } catch (err) { toast(explain(err)); return false; }
}
/* A new race starts with a traffic light. It only lives in this page: until green nothing has been sent, so a
   closed tab, any stop, or a second press simply means that no START ever leaves. */
const LIGHT_MS = 1000;
let lightTimer = 0, lightEpoch = 0;
const counting = () => pending === "lights";
function startLights() {
  pending = "lights"; lightEpoch = state.epoch;
  const step = left => {
    $("lights").dataset.left = left;
    text("lightsNum", left ? String(left) : "GO");
    text("lightsSub", left ? "לחיצה נוספת מבטלת" : "");
    if (!left) { pending = null; start(); lightTimer = setTimeout(() => { $("lights").hidden = true; }, 700); return; }
    Sound.light(false);
    lightTimer = setTimeout(step, LIGHT_MS, left - 1);
  };
  $("lights").hidden = false;
  step(3); render(state);
}
function cancelLights() {
  if (!counting()) return;
  pending = null;
  clearTimeout(lightTimer); $("lights").hidden = true;
  if (state) render(state);
}
function pressStart() {
  // Going on after a pause is not a new race: the car may continue at once.
  if (state.race.elapsed && !state.race.finished) start(); else startLights();
}
function start() {
  if (pending === "start") return;
  const fresh = !state.race.elapsed || state.race.finished;
  pending = "start";
  // The request leaves first; the sound is decoration and nothing waits for it.
  // epoch: the server refuses this START if any stop was requested after the state we are looking at.
  action("start", { epoch: state.epoch }).then(ok => { pending = null; if (!ok) { Sound.silence(); $("lights").hidden = true; } });
  if (fresh) Sound.launch(); else Sound.light(true);
}
function pause() {
  pending = null;
  action("pause");
  Sound.silence();
}
function estop() {
  localEstop = true;
  cancelLights();
  const send = tries => api("/api/estop", {}, { keepalive: true }).then(() => { if (tries < 8 && !state?.dry_run) toast("פקודת העצירה נשלחה. ודאו בעיניים שהרכב עצר."); }, err => {
    if (err.code === "no_session") return;
    toast("פקודת העצירה לא יצאה! ודאו בעיניים שהרכב עצר, ואם לא, כבו אותו ידנית.", 10000);
    if (tries > 0) setTimeout(send, 150, tries - 1);
  });
  send(8);
  Sound.estop();
  setTimeout(() => { localEstop = false; }, 1500);
}
function startPause() { if (counting()) cancelLights(); else if (running() || pending === "start") pause(); else if (state && state.state === "PAUSED" && state.phase === "open") pressStart(); }

function enterDrive() {
  lastEvent = performance.now();
  if (events) events.close();
  events = new EventSource("/api/events");
  greeted = false;
  events.onmessage = e => { lastEvent = performance.now(); onState(JSON.parse(e.data)); };
  showVideo();
  document.activeElement?.blur();
}
function leaveDrive() {
  cancelLights(); clearTimeout(lightTimer); $("lights").hidden = true;
  document.body.classList.remove("driving");
  if (events) events.close();
  events = null;
  clearTimeout(showVideo.timer);
  LiveView.close(); $("live").hidden = true;
  Sound.silence();
  // Leaving the cockpit stops the car. A second device that only watched just leaves.
  if (state && (isOwner() || state.phase !== "open")) api("/api/session/close", {}, { keepalive: true }).catch(() => {});
  state = null;
  $("adv").hidden = true;
}
function showVideo() {
  clearTimeout(showVideo.timer);
  const half = state && state.mode === "real" && Math.min(innerWidth, innerHeight) < 500 ? "?half=1" : "";
  LiveView.open(`/stream/drive${half}`, () => { $("live").hidden = false; LiveView.draw(); }, () => {
    $("live").hidden = true;
    showVideo.timer = setTimeout(() => { if (route === "drive" && state && ["open", "connecting"].includes(state.phase)) showVideo(); }, 700);
  });
}

let greeted = false; // the engine starts once per visit, when the car is there
function onState(s) {
  const old = state;
  if (route !== "drive") return;
  if (reopening) return; // between two sessions
  if (s.phase === "none") { location.replace("#setup"); return; }
  state = s;
  if (old && old.phase !== "open" && s.phase === "open") showVideo();
  if (old && old.phase === "open") {
    if (s.status === "lost" && old.status !== "lost" && old.state === "RUNNING") Sound.lost();
    if (s.status === "estop" && old.status !== "estop" && !localEstop) Sound.estop();
    if (s.race.laps > old.race.laps) celebrateLap(s.race);
    if (s.reason === "finish" && old.reason !== "finish") Sound.finish();
    if (counting() && (s.epoch !== lightEpoch || s.state !== "PAUSED")) cancelLights(); // someone stopped or started it elsewhere
  }
  if (counting() && s.phase !== "open") cancelLights();
  if (!greeted && s.phase === "open") { greeted = true; if (s.state === "PAUSED" && isOwner()) Sound.engine(); }
  render(s);
}
const text = (id, value) => { const n = $(id); if (n.textContent !== value) n.textContent = value; };

function celebrateLap(race) {
  const times = race.lap_times, best = times.length > 1 && times.at(-1) <= Math.min(...times);
  Sound.lap(best);
  const box = $("laps").parentElement;
  box.classList.remove("pop", "best"); void box.offsetWidth; // restart the animation
  box.classList.add("pop"); box.classList.toggle("best", best);
}

function arc(steer, offset) {
  const steps = 14, len = 60, turn = steer / 100 * 1.25;
  let x = 0, y = -46, d = "";
  for (let i = 0; i <= steps; i++) {
    const a = turn * i / steps;
    d += `${i ? "L" : "M"}${(x + Math.cos(a) * offset).toFixed(1)} ${(y + Math.sin(a) * offset).toFixed(1)}`;
    x += Math.sin(a) * len / steps; y -= Math.cos(a) * len / steps;
  }
  return d;
}
function render(s) {
  const real = s.mode === "real", isRunning = ACTIVE.includes(s.state) && s.phase === "open", race = s.race;
  document.body.classList.toggle("driving", isRunning);
  $("status").dataset.s = s.status;
  text("statusText", (s.reconnecting ? "מתחבר מחדש…" : STATUS[s.status] || s.status) + (s.adv.record_error ? ", ההקלטה נכשלה" : ""));
  $("dryChip").hidden = !s.dry_run;
  text("trackChip", real ? "רכב אמיתי" : `${(TRACKS[s.track] || [s.track]).join(" ")}, ${s.direction.toUpperCase()}`);
  const version = versionOf(s.adv.config);
  text("verChip", version ? `גרסה ${version}` : s.adv.config);
  $("recChip").hidden = !s.recording;
  $("link").className = `chip link ${s.phase === "open" && s.state !== "FAULT" ? "ok" : "bad"}`;
  text("fps", `${Math.round(s.fps)} FPS`);

  text("speed", String(Math.round(s.speed)));
  const on = Math.round(s.speed / 100 * LEDS), cap = Math.round(s.cap / 100 * LEDS) - 1;
  [...$("leds").children].forEach((n, i) => { n.className = (i < on ? "on" : "") + (i === cap ? " cap" : ""); });
  text("capNow", `${Math.round(s.cap)}%`);
  text("capByte", range(s.adv.config) ? `מרבית, byte ${throttleByte(s.adv.config, s.cap)}` : "מרבית");

  const steer = Math.round(s.steer), angle = s.steer * 0.3;
  $("wl").setAttribute("transform", `translate(-26.5 -21) rotate(${angle})`);
  $("wr").setAttribute("transform", `translate(26.5 -21) rotate(${angle})`);
  $("arcL").setAttribute("d", arc(s.steer, -24)); $("arcR").setAttribute("d", arc(s.steer, 24)); $("arcC").setAttribute("d", arc(s.steer, 0));
  text("lrSide", steer < 0 ? "L" : steer > 0 ? "R" : "");
  text("lrVal", `${Math.abs(steer)}%`);
  $("steerFill").style.cssText = `left:${50 + Math.min(0, s.steer) / 2}%;width:${Math.abs(s.steer) / 2}%`;

  const left = Math.max(0, race.limit - race.elapsed);
  text("clock", (race.auto_stop ? left : race.elapsed).toFixed(1));
  $("clock").className = race.auto_stop && left <= 10 ? "last" : "";
  text("laps", String(race.laps));
  const measured = race.progress !== null, dashes = $("dashes");
  if (dashes.dataset.m !== String(measured)) {
    dashes.dataset.m = measured; dashes.classList.toggle("off", !measured);
    dashes.replaceChildren(...(measured ? Array.from({ length: DASHES }, () => el("i")) : [el("span", { id: "lapHow" })]));
  }
  if (!measured) text("lapHow", s.adv.map ? "ההקפות נספרות מהמצלמה" : "המפה כבויה: סימון הקפות ידני");
  if (measured) [...dashes.children].forEach((n, i) => { n.className = i < Math.floor(race.progress * DASHES) ? "on" : ""; });
  text("lapNow", race.elapsed ? `הקפה ${race.lap_elapsed.toFixed(1)}` : "");
  const best = Math.min(...race.lap_times);
  text("lapLast", race.lap_times.length ? `אחרונה ${race.lap_times.at(-1).toFixed(1)}` : "");
  text("lapBest", race.lap_times.length ? `שיא ${best.toFixed(1)}` : "");
  $("lapBtn").hidden = !real; $("lapBtn").disabled = s.state !== "RUNNING";
  $("newRace").hidden = isRunning || s.state !== "PAUSED" || s.phase !== "open" || !race.elapsed;

  $("startBtn").firstElementChild.textContent = isRunning ? "PAUSE" : counting() ? "ביטול" : "START";
  $("startBtn").disabled = !(s.phase === "open" && (isRunning || s.state === "PAUSED"));
  $("startBtn").classList.toggle("go", !isRunning);
  veil(s);
  if (isRunning && s.status === "lost" && s.speed === 0) toast(real ? "הקו אבד ונשלחה פקודת עצירה. הרכב ימשיך כשהקו יחזור." : "הקו אבד והרכב עצר. PAUSE ואז מרוץ חדש יחזירו אותו לזינוק.", 1500);
  if (!$("adv").hidden) advanced(s);
}

// UDP gives no receipt, so the page never states that a real car has stopped, only what was sent.
const stopText = s => s.dry_run ? "מצב DRY-RUN: שום פקודה לא נשלחת לרכב." : s.link_ok ? "פקודת עצירה נשלחת שוב ושוב. ודאו בעיניים שהרכב עצר."
  : "פקודת העצירה לא יוצאת מהמחשב! ודאו שהרכב עצר, ואם לא, כבו אותו ידנית.";
let veilAction = null, veilKey = "";
function veil(s) {
  const real = s.mode === "real", laps = s.race.laps;
  const lapWord = laps === 1 ? "הקפה אחת" : `${laps} הקפות`;
  let main = "", sub = "", button = "START", act = startPause;
  $("flag").hidden = !(s.reason === "finish" && s.state === "PAUSED" && s.phase === "open") || counting();
  $("lapCards").hidden = $("flag").hidden || !s.race.lap_times.length;
  if (!$("lapCards").hidden && $("lapCards").childElementCount !== s.race.lap_times.length) {
    const best = Math.min(...s.race.lap_times);
    $("lapCards").replaceChildren(...s.race.lap_times.map((t, i) => el("li", { className: t === best ? "best" : "", style: `--i:${i}` },
      el("small", { textContent: i + 1 }), el("b", { className: "num", textContent: t.toFixed(1) }))));
  } else if ($("lapCards").hidden) $("lapCards").replaceChildren();
  if (counting()) { veilKey = ""; $("veil").hidden = true; return; }
  if (s.reconnecting) {
    [main, button] = ["מתחבר מחדש…", ""];
  } else if (s.phase === "connecting") {
    [main, button] = [real ? "מתחבר למצלמה של הרכב…" : "בונה את המסלול…", ""];
  } else if (s.phase !== "open") {
    [button, act] = ["לנסות שוב", retry];
    main = s.phase === "error" ? "התרחשה תקלה והנסיעה הופסקה" : real ? "אין חיבור לרכב" : "הנסיעה נסגרה";
    if (s.phase === "unreachable") sub = "ודאו שהרכב דלוק ושהמחשב מחובר ל-Wi-Fi שלו (רשת בשם FPV).";
    else if (s.phase === "error") sub = (real ? `${stopText(s)}\n` : "") + "הפרטים במצב מתקדם.";
  } else if (s.state === "WAITING") {
    [main, button] = [STATUS.waiting, ""];
    sub = s.link_ok ? "נשלחת פקודת עצירה. הנסיעה תמשיך לבד כשהתמונה תחזור." : "פקודות לא יוצאות מהמחשב. הנסיעה תמשיך לבד כשהקשר יחזור.";
  } else if (s.state === "RUNNING") {
    button = "";
  } else if (s.state === "ESTOP") {
    [main, button, act] = ["עצירת חירום", "לשחרר את העצירה", () => action("rearm")];
    sub = (real ? `${stopText(s)}\n` : "") + "השחרור לא מזיז את הרכב. אחריו צריך ללחוץ START.";
  } else if (s.state === "FAULT") {
    [main, button, act] = real ? [s.link_ok ? "הקשר עם הרכב נקטע" : "אין קשר עם הרכב", "להתחבר מחדש", () => action("rearm")]
      : ["הרכב יצא מהלוח", "לחזור לקו הזינוק", () => action("rearm")];
    if (real) sub = stopText(s);
  } else if (s.reason === "finish") {
    main = laps || !real ? `נגמר הזמן: ${lapWord} ב-60 שניות` : "נגמר הזמן: 60 שניות";
    if (s.race.lap_times.length) sub = `ההקפה המהירה: ${Math.min(...s.race.lap_times).toFixed(1)} שניות`;
    if (s.race.off_track) sub += `${sub ? "\n" : ""}יציאות מהנתיב: ${s.race.off_track}`;
  } else if (s.reason === "lost" || s.reason === "lost_found") {
    main = real ? "הקו אבד ונשלחה פקודת עצירה" : "הקו אבד והרכב נעצר";
    sub = s.reason === "lost" ? "החזירו את הרכב למסלול. כשהקו ייראה שוב, לחצו START." : "הקו נראה שוב. אפשר ללחוץ START.";
  } else if (s.reason === "deadman") {
    main = "הקשר עם הדפדפן נקטע ונשלחה פקודת עצירה";
    if (real) sub = stopText(s);
  } else if (s.race.elapsed) {
    main = "בהשהיה";
  } else {
    sub = real ? "הניחו את הרכב על המסלול, על הקו המקווקו." : "";
  }
  const key = [main, sub, button].join("|");
  veilAction = act;
  if (key === veilKey) return;
  veilKey = key;
  $("veil").hidden = !(main || button);
  $("veil").style.background = main && !["בהשהיה"].includes(main) ? "" : "rgba(5,7,10,.3)";
  text("veilText", main); text("veilSub", sub);
  $("veilBtn").hidden = !button; text("veilBtn", button);
  $("veilBtn").classList.toggle("he", button !== "START");
}
async function retry() {
  const saved = store.get("rc-options");
  if (!saved) { location.hash = "#setup"; return; }
  await reopen(JSON.parse(saved));
}
let reopening = false;
async function reopen(options) {
  if (reopening) return false;
  reopening = true;
  try {
    await api("/api/session/close", {});
    for (let tries = 8; ; tries--) { // the camera may need a few seconds to let go
      try { await openSession(options); return true; } catch (err) {
        if (err.code !== "still_closing" || !tries || route !== "drive") throw err;
        await new Promise(done => setTimeout(done, 500));
      }
    }
  } catch (err) { toast(explain(err)); return false; } finally { reopening = false; }
}

/* A config is loaded when a session opens, so switching reopens the session (stopped, at START). */
async function showConfigs() {
  try { await getInfo(); } catch { return; }
  fillConfigs($("cfgSel"));
  if (state) syncConfig(state);
}
function syncConfig(s) {
  const sel = $("cfgSel");
  sel.disabled = reopening || counting() || s.phase === "connecting" || ACTIVE.includes(s.state) || !isOwner();
  if (!info || reopening) return;
  if (sel.value !== s.adv.config) sel.value = s.adv.config;
  text("cfgNow", configLabel(s.adv.config));
}
$("cfgSel").addEventListener("change", async () => {
  const name = $("cfgSel").value, s = state;
  $("cfgSel").blur();
  if (!s || running() || pending || !isOwner()) { if (s) syncConfig(s); return; }
  const before = store.get("rc-config");
  store.set("rc-config", name);
  const ok = await reopen({
    ...JSON.parse(store.get("rc-options") || "{}"), config: name, mode: s.mode, track: s.track, direction: s.direction,
    speed_cap: s.mode === "real" ? realCap(name) : s.cap, auto_stop: s.race.auto_stop,
    map: s.adv.map ? undefined : "off",  // undefined is not sent: the server's default
  });
  if (!ok) store.set("rc-config", before || "");
});
const ADV = [["config", "config"], ["send failures in a row / total", "send_failures"], ["PID", null], ["lane", "lane"], ["confidence", "confidence"], ["lateral error", "lateral_error"],
  ["curvature", "curvature"], ["preview turn", "preview_turn"], ["edge bias", "edge_bias"], ["detect+PID+send ms", "detect_ms"], ["grab / convert / queue ms", ["grab_ms", "convert_ms", "queue_ms"]], ["detect / PID / send ms", ["perceive_ms", "control_ms", "send_ms"]], ["frame age ms", "frame_age_ms"],
  ["bytes steer/throttle", "bytes"], ["battery (estimate)", "battery"], ["rec. frames dropped", "record_dropped"], ["rec. error", "record_error"], ["message", "message"]];
/* Read-only: the car decides by itself what it is driving on. */
function showSurface(f) {
  const known = !!f && f.road_is_dark !== null;
  text("surfaceText", !known ? "עוד לא זוהה" : f.road_is_dark ? "משטח כהה, סימון בהיר" : "לוח בהיר, סימון כהה");
  $("surface").title = f ? `ביטחון ${Math.round(f.confidence * 100)}%` : "";
  $("surfaceSw").style.background = f && f.road_rgb ? `rgb(${f.road_rgb.join(",")})` : "transparent";
}
function advanced(s) {
  syncConfig(s);
  showSurface(s.adv.surface);
  text("mapBtn", s.adv.map ? "מוצגת – לחיצה מכבה" : "כבויה – לחיצה מדליקה");
  $("mapBtn").setAttribute("aria-pressed", s.adv.map);
  $("mapBtn").disabled = s.phase !== "open" || !isOwner();
  const a = s.adv, ms = key => a.timing[key] === null ? "–" : a.timing[key].toFixed(1);
  const rows = ADV.map(([label, key]) => [label, Array.isArray(key) ? key.map(ms) : key ? a[key] : [a.kp, a.ki, a.kd].join(" / ")]);
  rows.push(["wheel raw", s.wheel], ["off track", s.race.off_track], ["shortcuts", s.race.shortcuts], ["error", s.error]);
  $("advList").replaceChildren(...rows.filter(r => r[1] !== undefined && r[1] !== null && r[1] !== "")
    .flatMap(([k, v]) => [el("dt", { textContent: k }), el("dd", { textContent: Array.isArray(v) ? v.join(" / ") : String(v) })]));
}

const onClick = (id, fn) => $(id).addEventListener("click", e => { e.currentTarget.blur(); fn(); });
onClick("startBtn", startPause);
onClick("veilBtn", () => veilAction && veilAction());
onClick("faster", () => action("faster"));
onClick("slower", () => action("slower"));
onClick("lapBtn", () => action("lap"));
onClick("newRace", () => action("new_race"));
$("estopBtn").addEventListener("pointerdown", e => { e.preventDefault(); estop(); }); // on touch, not on release
$("estopBtn").addEventListener("click", e => { if (e.detail === 0) estop(); }); // keyboard / assistive tech
onClick("viewBtn", () => { LiveView.marksShown = !LiveView.marksShown; $("viewBtn").setAttribute("aria-pressed", LiveView.marksShown); text("viewBtn", LiveView.marksShown ? "סימונים" : "בלי סימונים"); });
const muteButtons = document.querySelectorAll(".mute"); // home and cockpit, always in step
function syncMute() { muteButtons.forEach(b => { b.textContent = Sound.muted ? "UNMUTE" : "MUTE"; b.setAttribute("aria-pressed", Sound.muted); }); }
muteButtons.forEach(b => b.addEventListener("click", () => { b.blur(); Sound.setMuted(!Sound.muted); syncMute(); }));
onClick("advBtn", () => { $("adv").hidden = !$("adv").hidden; $("advBtn").setAttribute("aria-expanded", !$("adv").hidden); showConfigs(); if (state) advanced(state); });
onClick("mapBtn", () => state && action(state.adv.map ? "map_off" : "map_on"));
onClick("soundTest", () => { if (Sound.muted) toast("הצלילים מושתקים. לחצו UNMUTE."); else Sound.test(); });
onClick("advClose", () => { $("adv").hidden = true; $("advBtn").setAttribute("aria-expanded", "false"); });

// SPACE is handled here only: cancelling both events keeps a focused button from firing as well.
document.addEventListener("keydown", e => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (route === "drive") {
    if (e.code === "Space") { e.preventDefault(); if (!e.repeat) startPause(); }
    else if (e.code === "KeyX") { e.preventDefault(); if (!e.repeat) estop(); }
    else if (["Equal", "NumpadAdd"].includes(e.code)) action("faster");
    else if (["Minus", "NumpadSubtract"].includes(e.code)) action("slower");
  } else if (route === "setup" && e.code === "Space") {
    e.preventDefault(); if (!e.repeat) form.requestSubmit();
  } else if (route === "run" && e.code === "Space") {
    e.preventDefault(); if (!e.repeat) Player.toggle();
  }
}, true);
document.addEventListener("keyup", e => { if (e.code === "Space" && ["drive", "setup", "run"].includes(route)) e.preventDefault(); }, true);

// Heartbeat: when it stops, the server pauses a real car within about 2 seconds.
setInterval(() => {
  if (route !== "drive" || !state) return;
  const watching = !(document.hidden && state.mode === "real"); // nobody sees the car: let the dead-man stop it
  if (watching && isOwner() && state.phase === "open") api("/api/heartbeat", {}).catch(() => {});
  if (performance.now() - lastEvent > 2500) {
    $("status").dataset.s = "disconnected"; text("statusText", STATUS.disconnected); $("link").className = "chip link bad";
    toast(state.mode === "real" ? "אין קשר לשרת. ודאו בעיניים שהרכב עצר, ואם לא, כבו אותו ידנית." : "אין קשר לשרת.", 1500);
    if (events && events.readyState === EventSource.CLOSED) enterDrive();
  }
}, 500);
// A locked phone or a hidden tab cannot supervise a real car.
document.addEventListener("visibilitychange", () => { if (document.hidden) cancelLights(); if (document.hidden && running() && isOwner() && state.mode === "real") pause(); });
window.addEventListener("pagehide", () => { if (running() && isOwner()) api("/api/action", { action: "pause" }, { keepalive: true }).catch(() => {}); });

/* ---------------------------------------------------------------- gallery */
const KIND = { sim: "סימולטור", real: "רכב אמיתי", check: "בדיקת מצלמה", video: "ניתוח סרטון" };
function runTitle(r) {
  if (r.kind === "sim") return `${(TRACKS[r.track] || [r.track])[0]}, ${r.direction.toUpperCase()}`;
  return r.kind === "video" ? `סרטון ${r.track}` : KIND[r.kind];
}
const runDate = r => r.date ? new Date(r.date).toLocaleString("he-IL", { day: "numeric", month: "long", hour: "2-digit", minute: "2-digit" }) : "ללא תאריך";
async function showRuns() {
  text("runsMsg", "טוען…");
  try {
    const { runs } = await api("/api/runs");
    text("runsMsg", runs.length ? "" : "אין עדיין הקלטות. הנסיעה הבאה שתוקלט תופיע כאן.");
    $("runList").replaceChildren(...runs.map(r => {
      const img = el("img", { alt: "", loading: "lazy", src: `/api/runs/${encodeURIComponent(r.name)}/thumb` });
      img.addEventListener("error", () => { img.removeAttribute("src"); }, { once: true });
      const facts = [r.kind === "sim" ? KIND.sim : null, r.duration_s ? (r.duration_s < 60 ? `${Math.max(1, Math.round(r.duration_s))} שניות` : `${mmss(r.duration_s)} דקות`) : null,
        r.laps !== null ? (r.laps === 1 ? "הקפה אחת" : `${r.laps} הקפות`) : null, r.views.includes("overhead") ? "צילום מלמעלה" : null].filter(Boolean).join(", ");
      return el("li", {}, el("a", { href: `#run/${encodeURIComponent(r.name)}` }, img, el("h3", { textContent: runTitle(r) }),
        el("p", { textContent: runDate(r) }), el("p", { textContent: facts })));
    }));
  } catch (err) { text("runsMsg", explain(err)); }
}

/* ---------------------------------------------------------------- replay */
const Player = (() => {
  const screens = [$("screen"), $("screen2")];
  let name = "", duration = 0, now = 0, playing = false, abort = null, data = null, charts = [], seekTimer = 0;
  let paired = false, offset = 0, nudge = 0, syncNote = "", upload = null;
  const rview = () => document.querySelector("input[name=rview]:checked")?.value || "overhead"; // a film without any recording

  async function stream(from, still) {
    if (abort) abort.abort();
    const mine = abort = new AbortController();
    try {
      const res = await fetch(`/api/runs/${encodeURIComponent(name)}/play?view=${rview()}&t=${from.toFixed(2)}${still ? "&still=1" : ""}${paired ? `&overhead=${(offset + nudge).toFixed(2)}` : ""}`, { signal: mine.signal });
      if (!res.ok) throw Object.assign(new Error("video"), { code: (await res.json()).error });
      const reader = res.body.getReader();
      let buf = new Uint8Array(0), shown = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        const joined = new Uint8Array(buf.length + value.length);
        joined.set(buf); joined.set(value, buf.length); buf = joined;
        while (buf.length >= 9) { // header: which picture, JPEG length, time in seconds
          const head = new DataView(buf.buffer, buf.byteOffset), which = head.getUint8(0), size = head.getUint32(1), t = head.getFloat32(5);
          if (buf.length < 9 + size) break;
          const image = await createImageBitmap(new Blob([buf.slice(9, 9 + size)], { type: "image/jpeg" }));
          buf = buf.slice(9 + size);
          if (mine !== abort) return;
          const canvas = screens[which];
          if (canvas.width !== image.width || canvas.height !== image.height) { canvas.width = image.width; canvas.height = image.height; }
          canvas.getContext("2d").drawImage(image, 0, 0); image.close();
          if (which === 0) { shown++; setTime(t); }
        }
      }
      if (mine === abort && !still) { setPlaying(false); if (shown) setTime(duration); }
      $("playMsg").hidden = shown > 0 || from > 0;
      text("playMsg", "אי אפשר לפתוח את הסרטון הזה.");
    } catch (err) {
      if (err.name === "AbortError") return;
      setPlaying(false); $("playMsg").hidden = false;
      text("playMsg", err.code === "car_is_driving" ? ERRORS.car_is_driving : "אי אפשר לפתוח את הסרטון הזה.");
    }
  }
  function setPlaying(v) { playing = v; text("playBtn", v ? "עצור" : "נגן"); }
  function setTime(t) { now = t; $("seek").value = t; text("playTime", `${mmss(t)} / ${mmss(duration)}`); charts.forEach(c => c.cursor(t)); }
  function seek(t) {
    setTime(Math.max(0, Math.min(duration, t)));
    clearTimeout(seekTimer);
    seekTimer = setTimeout(() => stream(now, !playing), 90);
  }
  function toggle() {
    if (playing) { setPlaying(false); if (abort) abort.abort(); return; }
    setPlaying(true); stream(now >= duration - 0.3 ? 0 : now, false);
  }
  function stop() {
    setPlaying(false); clearTimeout(seekTimer); if (abort) abort.abort(); abort = null;
    if (upload) upload.abort();
  }

  /* Overhead film: the server guesses the offset, the user may correct it (remembered per run). */
  const nudgeKey = () => `rc-sync:${name}`;
  function showSync() { const v = offset + nudge; text("syncNow", `${v < 0 ? "-" : "+"}${Math.abs(v).toFixed(1)} s`); text("syncNote", syncNote); }
  async function loadSync() {
    const mine = name;
    offset = 0; syncNote = "מחשב סנכרון…";
    try { nudge = +localStorage.getItem(nudgeKey()) || 0; } catch { nudge = 0; }
    showSync();
    let found = null;
    try { found = await api(`/api/runs/${encodeURIComponent(mine)}/sync`); } catch { /* stays at 0 */ }
    if (mine !== name || !paired) return;
    offset = found ? found.offset : 0;
    syncNote = found && found.estimated ? "" : "לא זוהה אוטומטית. כוונו ידנית.";
    showSync();
    if (route === "run" && offset) stream(now, !playing);
  }
  function shift(by) {
    nudge = Math.round((nudge + by) * 10) / 10;
    try { localStorage.setItem(nudgeKey(), nudge); } catch { /* private mode */ }
    showSync(); clearTimeout(seekTimer); seekTimer = setTimeout(() => stream(now, !playing), 90);
  }

  const TYPES = { "video/mp4": "mp4", "video/quicktime": "mov", "video/x-m4v": "m4v", "video/webm": "webm", "video/x-matroska": "mkv" };
  function attach(file) {
    const mine = name, dot = file.name.lastIndexOf("."), ext = dot > 0 ? file.name.slice(dot + 1).toLowerCase() : TYPES[file.type] || "";
    const fail = code => text("attachMsg", explain({ code }));
    if (!["mp4", "mov", "m4v", "avi", "mkv", "webm"].includes(ext)) return fail("bad_extension");
    if (!file.size || file.size > 1024 ** 3) return fail(file.size ? "file_too_large" : "empty_file");
    const xhr = upload = new XMLHttpRequest(), bar = $("attachProgress"); // fetch() cannot report upload progress
    const finish = () => { if (upload === xhr) upload = null; bar.hidden = true; $("attachBtn").disabled = false; };
    xhr.open("POST", `/api/runs/${encodeURIComponent(mine)}/overhead?ext=${ext}`);
    xhr.setRequestHeader("Content-Type", "application/octet-stream");
    xhr.setRequestHeader("X-RC-Client", CLIENT);
    xhr.upload.onprogress = e => {
      bar.value = e.loaded / e.total;
      text("attachMsg", e.loaded < e.total ? `${Math.floor(e.loaded / e.total * 100)}%. נשארים בעמוד עד הסיום.` : "בודק את הסרטון…");
    };
    xhr.onload = () => {
      finish();
      if (xhr.status === 201) { if (mine === name && route === "run") open(mine); return; }
      let code = "upload_failed";
      try { code = JSON.parse(xhr.responseText).error; } catch { /* not ours */ }
      fail(code);
    };
    xhr.onerror = () => { finish(); text("attachMsg", "ההעלאה נקטעה. ודאו שהרכב לא נוסע ושיש חיבור למחשב, ונסו שוב."); };
    xhr.onabort = () => { finish(); text("attachMsg", ""); };
    bar.value = 0; bar.hidden = false; $("attachBtn").disabled = true; text("attachMsg", "מתחיל להעלות…");
    xhr.send(file);
  }

  async function open(runName) {
    stop(); name = runName; charts = []; data = null; duration = 0;
    $("charts").replaceChildren(); $("runFacts").replaceChildren(); $("playMsg").hidden = true;
    paired = false; $("screen2").hidden = $("syncBar").hidden = $("attachBar").hidden = true;
    text("attachMsg", ""); $("attachFile").value = "";
    document.querySelector(".replay").classList.remove("pair");
    for (const c of screens) c.getContext("2d").clearRect(0, 0, c.width, c.height);
    let run;
    try { ({ run, telemetry: data } = await api(`/api/runs/${encodeURIComponent(name)}/telemetry`)); } catch {
      if (name === runName) text("runTitle", "ההקלטה לא נמצאה");
      return;
    }
    if (name !== runName) return; // another run was opened meanwhile
    text("runTitle", runTitle(run));
    for (const input of document.querySelectorAll("input[name=rview]")) { input.disabled = !run.views.includes(input.value); input.checked = run.views[0] === input.value; }
    const film = run.views.includes("overhead");
    paired = film && run.views.length > 1;
    $("screen2").hidden = $("syncBar").hidden = !paired; $("attachBar").hidden = film;
    $("viewSeg").hidden = run.views.length === 1 && film;
    document.querySelector(".replay").classList.toggle("pair", paired);
    duration = run.duration_s || 0;
    $("seek").max = duration || 1;
    const facts = [["תאריך", runDate(run)], ["סוג", KIND[run.kind]], ["משך", duration ? mmss(duration) : "לא ידוע"],
      ["הקפות", run.laps === null ? "לא נמדדו" : `${run.laps}${run.lap_source === "manual" ? " (סומנו ידנית)" : run.lap_source?.startsWith("camera") ? " (נספרו מהמצלמה)" : ""}`]];
    if (run.lap_times.length) facts.push(["זמני הקפה", run.lap_times.map(t => t.toFixed(1)).join(", ")]);
    if (run.avg_speed !== null) facts.push(["מהירות ממוצעת בתנועה", `${Math.round(run.avg_speed)}% (פקודה)`]);
    $("runFacts").replaceChildren(...facts.flatMap(([k, v]) => [el("dt", { textContent: k }), el("dd", { textContent: v })]));
    $("tableBox").hidden = !run.has_telemetry;
    if (run.has_telemetry) { draw(); table(); } else $("charts").append(el("p", { className: "empty", textContent: "אין נתוני מהירות והיגוי להקלטה הזאת." }));
    setTime(0);
    if (paired) loadSync(); // first: it forgets the offset of the previous run
    stream(0, true);
  }
  function draw() {
    if (!data || !data.t.length) return;
    $("charts").replaceChildren();
    charts = [
      chart("מהירות, אחוז מהפקודה המרבית", data.speed, 0, 100, "var(--orange)", [0, 50, 100], v => `${v}%`, v => `${Math.round(v)}%`),
      chart("היגוי", data.steer, -100, 100, "var(--yellow)", [-100, 0, 100], v => v ? `${v < 0 ? "L" : "R"}100` : "0", v => `${v < 0 ? "L " : v > 0 ? "R " : ""}${Math.abs(Math.round(v))}%`),
    ];
    charts.forEach(c => c.cursor(now));
  }
  function chart(title, values, lo, hi, color, ticks, tickText, valueText) {
    const readout = el("span", { className: "val" }), box = el("div", { className: "chart" }, el("h4", {}, title, readout));
    $("charts").append(box);
    const W = Math.max(240, box.clientWidth), H = 130, L = 40, R = 6, T = 8, B = 20, t0 = data.t[0], span = Math.max(0.1, data.t.at(-1) - t0);
    const x = t => L + (t - t0) / span * (W - L - R), y = v => T + (hi - v) / (hi - lo) * (H - T - B);
    const step = [1, 2, 5, 10, 20, 30, 60, 120, 300].find(s => span / s <= 7) || 600;
    let svg = "";
    for (const v of ticks) svg += `<line class="${v === 0 ? "zero" : "grid"}" x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"/><text x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${tickText(v)}</text>`;
    for (let s = 0; s <= span; s += step) svg += `<text x="${x(t0 + s)}" y="${H - 4}" text-anchor="middle">${mmss(s)}</text>`;
    svg += `<path stroke="${color}" d="${values.map((v, i) => `${i ? "L" : "M"}${x(data.t[i]).toFixed(1)} ${y(v).toFixed(1)}`).join("")}"/><line class="cur" y1="${T}" y2="${H - B}"/>`;
    box.insertAdjacentHTML("beforeend", `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${title}">${svg}</svg>`);
    const node = box.lastElementChild, line = node.querySelector(".cur");
    const timeAt = e => { const r = node.getBoundingClientRect(); return Math.max(0, Math.min(span, ((e.clientX - r.left) / r.width * W - L) / (W - L - R) * span)); };
    function cursor(s) {
      let i = data.t.findIndex(t => t - t0 >= s); if (i < 0) i = values.length - 1;
      const px = x(t0 + Math.min(s, span)); line.setAttribute("x1", px); line.setAttribute("x2", px);
      readout.textContent = `${valueText(values[i])}  ${mmss(s)}`;
    }
    node.addEventListener("pointermove", e => charts.forEach(c => c.cursor(timeAt(e))));
    node.addEventListener("pointerleave", () => charts.forEach(c => c.cursor(now)));
    node.addEventListener("click", e => seek(timeAt(e)));
    return { cursor };
  }
  function table() {
    let next = 0;
    const rows = [];
    data.t.forEach((t, i) => { if (t - data.t[0] >= next) { next = Math.floor(t - data.t[0]) + 1; rows.push(`<tr><td>${mmss(t - data.t[0])}</td><td>${data.speed[i]}</td><td>${data.steer[i]}</td></tr>`); } });
    $("runTable").innerHTML = `<thead><tr><th>time</th><th>speed %</th><th>steer % (L-, R+)</th></tr></thead><tbody>${rows.join("")}</tbody>`;
  }
  $("playBtn").addEventListener("click", e => { e.currentTarget.blur(); toggle(); });
  $("seek").addEventListener("input", () => seek(+$("seek").value));
  onClick("syncLess", () => shift(-0.2));
  onClick("syncMore", () => shift(0.2));
  onClick("attachBtn", () => $("attachFile").click());
  $("attachFile").addEventListener("change", () => { const file = $("attachFile").files[0]; if (file && !upload) attach(file); $("attachFile").value = ""; });
  $("viewSeg").addEventListener("change", () => stream(now, !playing));
  let resizeTimer = 0;
  window.addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(() => { if (route === "run") draw(); }, 150); });
  return { open, stop, toggle };
})();

syncMute();
go();

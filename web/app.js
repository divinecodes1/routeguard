/* PiCar OS - mobile client */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const ls = {
  get(k, d) { try { const v = localStorage.getItem("picar." + k); return v === null ? d : JSON.parse(v); } catch (_) { return d; } },
  set(k, v) { try { localStorage.setItem("picar." + k, JSON.stringify(v)); } catch (_) { /* private mode */ } },
};
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const icon = (name) => `<svg><use href="#i-${name}"/></svg>`;

const state = {
  view: "drive", info: null, settings: null, st: null, cal: null,
  eventsSince: 0, agentSince: 0, online: false, pin: ls.get("pin", ""), ar: ls.get("ar", true),
};

/* =================================================================== API */
/* timeoutMs aborts a request that hangs (phone walking out of Wi-Fi range): without it a
   stalled drive POST keeps drive.busy set and the stop on release could never be sent. */
async function api(path, body, method, timeoutMs = 0) {
  const opts = body === undefined && !method ? {} : {
    method: method || "POST",
    headers: { "Content-Type": "application/json", "X-Pin": state.pin },
    body: JSON.stringify(body ?? {}),
  };
  let timer = null;
  if (timeoutMs > 0 && window.AbortController) {
    const ctl = new AbortController();
    opts.signal = ctl.signal;
    timer = setTimeout(() => ctl.abort(), timeoutMs);
  }
  let res;
  try { res = await fetch(path, opts); } finally { clearTimeout(timer); }
  if (res.status === 401) {
    const pin = prompt("Enter the PiCar OS PIN");
    if (pin !== null) { state.pin = pin; ls.set("pin", pin); return api(path, body, method, timeoutMs); }
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}
const post = (path, body = {}) => api(path, body);

function toast(msg, err = false) {
  const t = $("#toast");
  t.textContent = msg;
  t.className = "toast show" + (err ? " err" : "");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => (t.className = "toast"), 2800);
}
const guard = (fn) => async (...a) => { try { return await fn(...a); } catch (e) { toast(e.message, true); } };
async function saveSetting(key, value) {
  state.settings = await post("/api/settings", { [key]: value });
  syncSettingInputs();
}

/* ================================================================= views */
function showView(name) {
  state.view = name;
  $$(".view").forEach((v) => v.classList.toggle("active", v.id === "v-" + name));
  $$(".dock button").forEach((b) => b.classList.toggle("active", b.dataset.view === name));
  Rear.update();
  if (name === "map") MapView.open();
  if (name === "agent") { Agent.scrollDown(); Team.load(); }
  if (name === "garage") Garage.refresh();
  ls.set("view", name);
}
$$(".dock button").forEach((b) => b.addEventListener("click", () => showView(b.dataset.view)));
document.addEventListener("visibilitychange", () => Rear.update());

/* ============================================================== joystick */
class Joystick {
  constructor(el, onMove) {
    this.el = el; this.knob = $(".knob", el); this.onMove = onMove;
    this.x = 0; this.y = 0; this.active = false; this.pointer = null;
    el.addEventListener("pointerdown", (e) => this.start(e));
    el.addEventListener("pointermove", (e) => this.move(e));
    ["pointerup", "pointercancel", "lostpointercapture"].forEach((ev) => el.addEventListener(ev, (e) => this.end(e)));
  }
  start(e) {
    if (this.active) return;
    this.active = true; this.pointer = e.pointerId;
    this.el.setPointerCapture(e.pointerId); this.el.classList.add("active"); this.move(e);
  }
  move(e) {
    if (!this.active || e.pointerId !== this.pointer) return;
    const r = this.el.getBoundingClientRect(), rad = r.width / 2;
    let dx = (e.clientX - (r.left + rad)) / rad, dy = (e.clientY - (r.top + rad)) / rad;
    const len = Math.hypot(dx, dy);
    if (len > 1) { dx /= len; dy /= len; }
    this.set(dx, dy);
  }
  end(e) {
    if (!this.active || (e.pointerId !== undefined && e.pointerId !== this.pointer)) return;
    this.active = false; this.pointer = null; this.el.classList.remove("active"); this.set(0, 0);
  }
  set(x, y) {
    this.x = x; this.y = y;
    const r = this.el.clientWidth / 2;
    this.knob.style.transform = `translate(${x * r * 0.72}px, ${y * r * 0.72}px)`;
    this.onMove(x, y);
  }
}
const dz = (v, d = 0.12) => (Math.abs(v) < d ? 0 : (v - Math.sign(v) * d) / (1 - d));

const drive = { speed: 0, steer: 0, held: false, busy: false, pending: false };
const keys = new Set();
const driveStick = new Joystick($("#pad-drive"), (x, y) => {
  drive.speed = +dz(-y).toFixed(2); drive.steer = +dz(x).toFixed(2);
  drive.held = driveStick.active;
  Rear.update();
  if (!driveStick.active) sendDrive();
});
/* One drive POST in flight at a time. A command that arrives meanwhile (above all the
   stop when the stick or a key is released) is not dropped: it is marked pending and
   the latest drive.speed/steer go out as soon as the in-flight request finishes. */
async function sendDrive() {
  if (drive.busy) { drive.pending = true; return; }
  drive.busy = true;
  try {
    do {
      drive.pending = false;
      try { await api("/api/drive", { speed: drive.speed, steer: drive.steer }, "POST", 1500); } catch (_) { /* conn chip shows it */ }
    } while (drive.pending);
  } finally { drive.busy = false; }
}
setInterval(() => { if (drive.held || keys.size) sendDrive(); }, 100);

const cam = { pan: 0, tilt: 0, vx: 0, vy: 0 };
new Joystick($("#pad-cam"), (x, y) => { cam.vx = dz(x); cam.vy = dz(-y); });
setInterval(() => {
  if (!cam.vx && !cam.vy) return;
  cam.pan = Math.max(-90, Math.min(90, cam.pan + cam.vx * 6));
  cam.tilt = Math.max(-35, Math.min(65, cam.tilt + cam.vy * 5));
  post("/api/look", { pan: cam.pan, tilt: cam.tilt }).catch(() => {});
}, 80);

const keyMap = { w: "f", arrowup: "f", s: "b", arrowdown: "b", a: "l", arrowleft: "l", d: "r", arrowright: "r" };
function keyDrive() {
  if (driveStick.active) return;
  drive.speed = (keys.has("f") ? 1 : 0) - (keys.has("b") ? 1 : 0);
  drive.steer = (keys.has("r") ? 1 : 0) - (keys.has("l") ? 1 : 0);
  Rear.update();
  sendDrive();
}
addEventListener("keydown", (e) => {
  if (e.target.matches("input, select, textarea")) return;
  if (e.key === " ") { e.preventDefault(); toggleEstop(true); return; }
  const k = keyMap[e.key.toLowerCase()];
  if (k && !keys.has(k)) { keys.add(k); keyDrive(); e.preventDefault(); }
});
addEventListener("keyup", (e) => { const k = keyMap[e.key.toLowerCase()]; if (k) { keys.delete(k); keyDrive(); } });

/* Switching app, locking the phone or alt-tabbing while a key or the stick is held never
   delivers keyup/pointerup: the held key would keep the car driving (timers still fire,
   throttled, in a hidden tab). Let go of every control and send a stop instead. */
function releaseControls() {
  keys.clear();
  if (driveStick.active) driveStick.end({});
  drive.speed = 0; drive.steer = 0; drive.held = false;
  cam.vx = 0; cam.vy = 0;
  sendDrive();
}
addEventListener("blur", releaseControls);
addEventListener("pagehide", releaseControls);
document.addEventListener("visibilitychange", () => { if (document.hidden) releaseControls(); });

/* ========================================================== drive extras */
const speedEl = $("#speed");
speedEl.addEventListener("input", () => ($("#speed-val").textContent = speedEl.value));
speedEl.addEventListener("change", guard(() => saveSetting("max_speed", +speedEl.value)));
$("#btn-photo").onclick = guard(async () => toast("Saved " + (await post("/api/photo", { cam: Rear.on ? "rear" : "front" })).name));
$("#btn-horn").onclick = guard(() => post("/api/speak", { text: "Beep beep!" }));
$("#btn-center").onclick = guard(async () => { cam.pan = 0; cam.tilt = 0; await post("/api/look", { pan: 0, tilt: 0 }); });
$("#btn-ar").onclick = () => { state.ar = !state.ar; ls.set("ar", state.ar); $("#btn-ar").classList.toggle("on", state.ar); };
$("#btn-ar").classList.toggle("on", state.ar);
$("#drive-explore").onclick = guard(async () => {
  const on = state.st?.mode === "avoid";
  await post("/api/mode", { mode: on ? "manual" : "avoid" });
});
$("#drive-talk").onclick = () => Voice.toggle($("#drive-talk"));

/* ======================================================== rear camera mode */
/* The Drive view shows the front (IMX500) or rear (OV5647) camera. Rear mode is
   switched on with the button, or automatically while you reverse. The rear
   camera only runs on the Pi while this view is watching it. */
const Rear = (() => {
  const HOLD_MS = 1500;                  // stay on the rear view briefly after reversing stops
  let manual = false, lastReverse = 0, showing = null, snapshotTimer = null;
  const available = () => !!state.info?.features?.rear_camera;
  // only your own reversing (joystick/keys) or an AI manoeuvre; autopilot backs up
  // in short bursts, and flipping the video every time would be distracting
  const reversing = () => drive.speed < 0 || (state.st?.mode === "agent" && state.st?.speed < 0);

  function update() {
    const now = Date.now();
    if (reversing()) lastReverse = now;
    const auto = !!state.settings?.rear_auto && now - lastReverse < HOLD_MS;
    const rear = available() && (manual || auto);
    const live = state.view === "drive" && !document.hidden;
    const src = live ? (rear ? "rear" : "front") : "";
    if (src !== showing) {
      if (snapshotTimer) clearInterval(snapshotTimer);
      snapshotTimer = null;
      showing = src;
      $("#video").src = src ? `/snapshot.jpg?cam=${src}&t=${now}` : "";
      if (src) {
        snapshotTimer = setInterval(() => {
          if (state.view === "drive" && !document.hidden) {
            $("#video").src = `/snapshot.jpg?cam=${src}&t=${Date.now()}`;
          }
        }, 250);
      }
    }
    const stage = $("#stage");
    stage.classList.toggle("rear", rear);
    stage.classList.toggle("mirror", rear && !!state.settings?.rear_mirror);
    const btn = $("#btn-rear");
    btn.hidden = !available();
    btn.classList.toggle("on", manual);
    $("#rear-badge").classList.toggle("hidden", !rear);
    $("#rear-badge span").textContent = manual ? "Rear camera" : "Rear camera · reversing";
  }
  $("#btn-rear").onclick = () => {
    manual = !manual;
    update();
    toast(manual ? "Rear camera" : "Front camera");
  };
  return { update, get on() { return showing === "rear"; } };
})();

async function toggleEstop(force) {
  const on = force ?? !state.st?.estop;
  try { await post("/api/estop", { on }); } catch (e) { toast(e.message, true); }
}
$("#estop").onclick = () => toggleEstop();

/* ============================================================ live state */
const MODE_LABEL = (name) => state.info?.modes.find((m) => m.name === name)?.label
  || { agent: "AI agent", calibrate: "Calibrate", vla: "VLA pilot", routeguard: "RouteGuard" }[name] || name;

function decisionOf(st) {
  if (st.estop) return ["bad", "Emergency stop - tap RESUME"];
  if (st.intervention) {
    const bad = ["estop", "edge", "stuck"].includes(st.intervention.layer);
    return [bad ? "bad" : "warn", cap(st.intervention.reason)];
  }
  if (st.cliff) return ["bad", "Edge detected"];
  const cls = st.mode === "agent" || st.mode === "vla" ? "ai" : "";
  return [cls, cap(st.status || "Ready")];
}
const cap = (s) => (s ? s[0].toUpperCase() + s.slice(1) : s);

function setDecision(el, [cls, text]) {
  el.className = "decision " + (el.id === "decision-big" ? "big " : "") + cls;
  el.querySelector("span").textContent = text;
  el.querySelector("use").setAttribute("href", cls === "ai" ? "#i-ai" : "#i-shield");
}

function renderState(st) {
  state.st = st;
  // top bar
  const pill = $("#ap-pill");
  const auto = !["manual", "calibrate", "agent"].includes(st.mode);
  pill.className = "ap-pill" + (st.estop ? " stop" : auto ? " auto" : st.mode === "agent" ? " ai" : "");
  $("#ap-text").textContent = st.estop ? "E-STOP" : auto ? "Autopilot · " + MODE_LABEL(st.mode) : MODE_LABEL(st.mode);
  setSI("#si-conn", "ok", st.simulated ? "Connected (simulation)" : "Connected");
  const g = st.gps || {};
  setSI("#si-gps", g.fix ? (g.accuracy && g.accuracy > 15 ? "warn" : "ok") : "", g.fix ? `GPS ±${Math.round(g.accuracy ?? 0)} m (${g.source})` : "No GPS fix");
  const ag = st.agent || {};
  setSI("#si-ai", ag.online ? "ai-on" : "", ag.online ? `AI online: ${ag.model}` : "Offline commands");
  Power.chip(st.power || {}, st.battery_off);
  const es = $("#estop");
  es.classList.toggle("active", !!st.estop);
  es.querySelector("span").textContent = st.estop ? "RESUME" : "STOP";

  // drive HUD
  const dec = decisionOf(st);
  setDecision($("#decision"), dec);
  $("#hud-speed").textContent = Math.abs(st.speed || 0);
  $("#hud-dist").textContent = st.distance != null ? Math.round(st.distance) : "—";
  $("#drive-explore").classList.toggle("on", st.mode === "avoid");
  Rear.update();
  // overlay badge (absolute HUD): no layout shift when the camera watchdog is reopening the front camera
  $("#cam-badge").classList.toggle("hidden", !st.camera?.stalled);
  if (st.mode !== "manual" && !drive.held) { cam.pan = st.pan; cam.tilt = st.tilt; }

  // autopilot view
  if (state.view === "auto") { renderAutopilot(st, dec); VLA.update(st.vla); Mission.update(); }
  $(".dock .ai-tab").classList.toggle("thinking", ["thinking", "acting"].includes(ag.state));

  for (const ev of st.events || []) {
    state.eventsSince = Math.max(state.eventsSince, ev.id);
    Garage.addEvent(ev);
    if (ev.level === "warn") toast(ev.text, true);
  }
  Agent.status(ag, st.voice, st.speaking);
  MapView.update(st);
  Power.update(st);
  Garage.liveFloor(st);
}
function setSI(sel, cls, title) { const el = $(sel); el.className = "si" + (sel === "#si-batt" ? " batt" : "") + (cls ? " " + cls : ""); if (title) el.title = title; }

/* =========================================================== render loop */
function frame() {
  const st = state.st;
  if (state.view === "drive") {
    Scene.drawAR($("#ar"), state.ar && !Rear.on ? st : null, state.settings);
    Scene.drawScene($("#mini-scene"), st, state.settings, { mini: true });
  } else if (state.view === "auto") {
    Scene.drawScene($("#scene"), st, state.settings);
  }
  requestAnimationFrame(frame);
}

/* PiCar OS restarted (service restart, fail-safe): its event and agent-log ids start again at 1,
   so the old "since" values would hide every new event and reply until the page is reloaded. */
function appRestarted() {
  state.eventsSince = 0; state.agentSince = 0;
  Promise.all([api("/api/info"), api("/api/settings")]).then(([info, settings]) => {
    state.info = info; state.settings = settings; renderModes(); syncSettingInputs();
  }).catch(() => { /* next poll */ });
}

async function poll() {
  try {
    const st = await api("/api/state?events_since=" + state.eventsSince, undefined, undefined, 5000);
    state.online = true;
    if (state.started && st.app_started && st.app_started !== state.started) appRestarted();
    state.started = st.app_started;
    renderState(st);
  } catch (_) {
    state.online = false;
    setSI("#si-conn", "bad", "Offline");
    $("#ap-text").textContent = "Offline";
  }
  setTimeout(poll, state.view === "drive" || state.view === "auto" ? 200 : 400);
}

/* ============================================================= autopilot */
function renderModes() {
  const grid = $("#mode-grid");
  grid.innerHTML = "";
  for (const m of state.info.modes) {
    const b = document.createElement("button");
    b.className = "mode-tile"; b.dataset.mode = m.name;
    b.innerHTML = `<div class="ic">${icon(m.icon)}</div><b>${esc(m.label)}</b><span>${esc(m.description)}</span>`;
    b.onclick = guard(async () => {
      const target = state.st?.mode === m.name && m.name !== "manual" ? "manual" : m.name;
      if (target === "navigate" && !(state.st?.mission?.waypoints?.length)) {
        toast("Add waypoints on the Map first"); showView("map"); return;
      }
      await post("/api/mode", { mode: target });
    });
    grid.append(b);
  }
  const sel = $("#auto-color");
  sel.innerHTML = state.info.colors.map((c) => `<option value="${c}">${c}</option>`).join("");
}

/* ============================================================= VLA pilot */
const VLA = (() => {
  const CHIPS = ["Drive to the door and stop in front of it", "Follow the hallway to the end",
    "Find the red ball and stop next to it", "Drive around the chair and come back",
    "Explore the room without touching anything", "Park next to the sofa"];
  let lastFetch = 0, lastState = null, busy = false;
  $("#vla-chips").innerHTML = CHIPS.map((c) => `<button type="button" class="chip-btn">${esc(c)}</button>`).join("");
  $("#vla-chips").onclick = (e) => { const b = e.target.closest(".chip-btn"); if (b) $("#vla-input").value = b.textContent; };
  $("#vla-form").onsubmit = guard(async (e) => {
    e.preventDefault();
    const instruction = $("#vla-input").value.trim();
    if (!instruction) { $("#vla-input").focus(); return toast("Tell me where to go first", true); }
    const r = await post("/api/vla", { action: "start", instruction });
    toast("VLA pilot: " + instruction);
    render(r);
  });
  $("#vla-stop").onclick = guard(async () => render(await post("/api/vla", { action: "stop" })));

  function stepLine(s) {
    const acts = s.actions.map((a) => `${a.speed > 0 ? "+" : ""}${a.speed}% ${a.steer > 0 ? "→" : a.steer < 0 ? "←" : "↑"}${Math.abs(a.steer)}° ${a.seconds}s`).join(" · ");
    const ovr = s.overrides.length ? ` · overridden: ${s.overrides.join("; ")}` : "";
    return `<li class="${s.overrides.length ? "ovr" : ""}"><time>#${s.n}</time><span>${esc(s.thought || "—")}` +
      `<small>${esc(acts || s.progress)} · ${s.latency}s${esc(ovr)}</small></span></li>`;
  }
  function render(v) {
    if (!v) { $("#vla-card").hidden = true; return; }
    const run = v.state === "running";
    const st = $("#vla-state");
    st.textContent = v.state; st.className = "vla-state " + v.state;
    $("#vla-stop").hidden = !run;
    $("#vla-go").lastChild.textContent = run ? "New goal" : "Go";
    $("#vla-live").hidden = !(run || v.result);
    $("#vla-thought").textContent = run ? (v.thought || "Looking…") : v.result;
    $("#vla-meta").textContent = run
      ? `“${v.instruction}” · step ${v.step} · ${v.latency}s per step · ${v.seconds_left}s left · ${v.backend || ""}${v.recording ? " · recording" : ""}`
      : v.instruction ? `“${v.instruction}”` : "";
    if (!v.available && !run) $("#vla-meta").textContent = "No model configured - set up Azure OpenAI in Garage › Cloud, or add an Anthropic key.";
    if (v.steps) $("#vla-steps").innerHTML = v.steps.slice().reverse().map(stepLine).join("");
  }
  async function update(v) {
    render(v);
    if (!v || busy) return;
    const changed = v.state !== lastState;
    if (!changed && (v.state !== "running" || Date.now() - lastFetch < 1000)) return;
    busy = true; lastFetch = Date.now(); lastState = v.state;
    try { render(await api("/api/vla")); } catch (_) { /* next poll */ } finally { busy = false; }
  }
  return { update };
})();

/* ===================================================== RouteGuard mission */
const Mission = (() => {
  const RUNNING = ["SELF_CHECK", "FOLLOW_ROUTE", "YIELD", "BLOCKED", "JUNCTION", "WAIT_FOR_AI"];
  const BADGE = { IDLE: "", SELF_CHECK: "wait", FOLLOW_ROUTE: "go", YIELD: "warn", BLOCKED: "warn", JUNCTION: "warn",
    WAIT_FOR_AI: "ai", ARRIVED: "done", REQUEST_HELP: "bad", FAULT: "bad" };
  let busy = false, last = null;

  const running = (r) => r && RUNNING.includes(r.state);
  $("#rg-modes").onclick = guard(async (e) => {
    const b = e.target.closest("button"); if (!b || b.disabled) return;
    render(await post("/api/routeguard/mode", { mode: b.dataset.m }));
  });
  $("#rg-start").onclick = guard(async () => {
    const r = await post("/api/routeguard/start", { target: $("#rg-target").value, mode: last?.selected_mode });
    toast(`Mission to ${r.target.replace("_", " ")} in mode ${r.mode}`);
    render(r);
  });
  $("#rg-stop").onclick = guard(async () => render(await post("/api/routeguard/stop")));
  $("#rg-token-save").onclick = guard(async () => {
    const r = await post("/api/routeguard/token", { token: $("#rg-token").value.trim() });
    $("#rg-token").value = "";
    toast(r.token_set ? "Device token saved on the car" : "Device token removed");
    refresh();
  });
  $("[data-setting=rg_gateway_url]").addEventListener("change", (e) => {
    const want = e.target.value.trim().replace(/\/+$/, "");
    setTimeout(() => { if (want && state.settings?.rg_gateway_url !== want) toast("Gateway URL must start with https://", true); }, 600);
  });

  function check(name, v) {
    const cls = v === true ? "ok" : v === false ? "bad" : "wait";
    return `<span class="rg-chip ${cls}">${esc(name)}${v === null || v === undefined ? " …" : ""}</span>`;
  }
  function render(r) {
    if (!r) return;
    last = r;
    const badge = $("#rg-state");
    badge.textContent = r.state.replace(/_/g, " ");
    badge.className = "rg-badge " + (BADGE[r.state] || "");
    $("#rg-status").textContent = r.state === "IDLE" ? "No mission running." : cap(r.status || r.reason || "");
    const run = running(r);
    $$("#rg-modes button").forEach((b) => {
      b.classList.toggle("active", b.dataset.m === r.selected_mode);
      b.disabled = run || r.moving;                // decision mode changes only while stopped
    });
    $("#rg-target").disabled = run;
    $("#rg-start").hidden = run;
    $("#rg-stop").hidden = !(run || r.active);
    const sc = r.self_check || {};
    const det = r.detector || {};
    const notes = [];
    if (sc.detail?.detector_note) notes.push(sc.detail.detector_note);
    if (sc.detail && !sc.detail.floor_sensors_calibrated) notes.push("Floor sensors not calibrated (Garage › Calibrate)");
    if (sc.detail && String(sc.detail.thresholds).startsWith("missing")) notes.push("Thresholds " + sc.detail.thresholds);
    $("#rg-checks").innerHTML = ["camera", "model", "calibration", "network"].filter((k) => k in sc)
      .map((k) => check(k, sc[k])).join("") + notes.map((n) => `<span class="rg-note">${esc(n)}</span>`).join("");
    $("#rg-tracks").innerHTML = (r.tracks || []).map((t) =>
      `<li><span class="grow">#${t.track_id} ${esc(t.label)} <span class="tag">· ${t.in_route ? "in route" : "aside"} · h ${Math.round((t.box[3] - t.box[1]) * 100)}%</span></span>` +
      `<span class="conf"><i style="width:${Math.round(t.score * 100)}%"></i></span><span class="tag">${Math.round(t.score * 100)}%</span></li>`).join("")
      || `<li class="muted">None${r.candidates ? ` (${r.candidates} unconfirmed)` : ""}</li>`;
    const d = r.last_decision, v = r.validator;
    let html = '<span class="muted">No decision yet</span>';
    if (d || (v && v !== "ok")) {
      html = d ? `<b>${esc(d.action_taken)}</b>${d.action_taken !== d.action ? ` <span class="tag">(suggested ${esc(d.action)})</span>` : ""}` +
        `<small>mode ${esc(d.mode)} · ${esc(d.event_type)} · ${esc(d.reason_code)} · ${Number(d.latency_s ?? 0).toFixed(2)} s` +
        `${d.confidence != null ? ` · conf ${Number(d.confidence).toFixed(2)}` : ""}${d.note ? " · " + esc(d.note) : ""}</small>` : "";
      html += `<small class="rg-val ${v === "ok" ? "ok" : "bad"}">validator: ${esc(v || "—")}</small>`;
    }
    $("#rg-decision").innerHTML = html;
    $("#rg-meta").innerHTML = `Detector: ${esc(det.source || "none")} ${esc(det.version || "")} · ${det.fps || 0} fps` +
      ` · thresholds ${esc(det.thresholds_version || "unknown")}` +
      (r.selected_mode !== "A" ? ` · gateway ${r.gateway?.url ? "set" : "not set"}, token ${r.gateway?.token_set ? "set" : "not set"}` : "") +
      (r.session ? ` · <a href="${esc(r.events_url)}" target="_blank" rel="noopener">session log ${esc(r.session)}</a>` : "");
    $("#rg-token-state").textContent = r.gateway?.token_set ? "(set)" : "(not set)";
  }
  async function refresh() {
    if (busy || !state.info?.features?.routeguard) return;
    busy = true;
    try { render(await api("/api/routeguard/status")); } catch (_) { /* next poll */ } finally { busy = false; }
  }
  function update() {
    const on = !!state.info?.features?.routeguard;
    $("#rg-card").hidden = !on;
    if (on) refresh();
  }
  return { update, refresh };
})();

const decisionLog = [];
function renderAutopilot(st, dec) {
  setDecision($("#decision-big"), dec);
  $("#st-dist").textContent = st.distance != null ? Math.round(st.distance) + " cm" : "clear";
  $("#st-stop").textContent = (st.stopping_distance ?? "—") + " cm";
  $("#st-close").textContent = st.closing_speed > 2 ? Math.round(st.closing_speed) + " cm/s" : "—";
  const th = st.perception?.thermal;
  $("#st-hz").textContent = (st.perception?.detector ? (st.perception.hz || 0) + " Hz" : "off") + (th && th !== "ok" ? " · " + th : "");
  $$(".mode-tile").forEach((t) => t.classList.toggle("active", t.dataset.mode === st.mode));

  const objs = st.perception?.objects || [];
  const t = st.perception?.target, lane = st.perception?.lane;
  const items = objs.map((o) => {
    const cx = o.box[0] + o.box[2] - 1;
    const side = cx < -0.33 ? "left" : cx > 0.33 ? "right" : "ahead";
    return `<li><span class="grow">${esc(o.label)} <span class="tag">· ${side}</span></span>` +
      `<span class="conf"><i style="width:${Math.round(o.score * 100)}%"></i></span><span class="tag">${Math.round(o.score * 100)}%</span></li>`;
  });
  if (t) items.push(`<li><span class="grow">Tracking ${esc(t.kind)}</span><span class="tag">${Math.round(t.size * 100)}% wide</span></li>`);
  if (lane) items.push(`<li><span class="grow">Lane line</span><span class="tag">offset ${lane.offset.toFixed(2)} · ${Math.round(lane.angle)}°</span></li>`);
  if (st.distance != null) items.push(`<li><span class="grow">Obstacle (ultrasonic)</span><span class="tag">${Math.round(st.distance)} cm</span></li>`);
  if (!st.perception?.detector) items.push(`<li class="muted">Object detector unavailable${st.simulated ? " in simulation" : ""}</li>`);
  $("#perception-list").innerHTML = items.join("") || '<li class="muted">Nothing detected - the way looks clear</li>';

  const iv = st.intervention;
  if (iv && (!decisionLog.length || decisionLog[0].reason !== iv.reason)) {
    decisionLog.unshift({ t: Date.now(), ...iv });
    decisionLog.length = Math.min(decisionLog.length, 25);
  }
  $("#decision-log").innerHTML = decisionLog.length
    ? decisionLog.map((d) => `<li class="layer-${esc(d.layer)}"><time>${fmtTime(d.t / 1000)}</time><span>${esc(d.layer)}: ${esc(d.reason)}</span></li>`).join("")
    : '<li class="muted"><span>No safety interventions yet</span></li>';
}
$("#auto-color").onchange = guard(() => saveSetting("target_color", $("#auto-color").value));

function fmtTime(sec) {
  return new Date(sec * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

/* settings bound to inputs anywhere in the UI via data-setting */
function syncSettingInputs() {
  if (!state.settings) return;
  $$("[data-setting]").forEach((el) => {
    const v = state.settings[el.dataset.setting];
    if (el.type === "checkbox") el.checked = !!v; else el.value = v;
  });
  speedEl.value = state.settings.max_speed; $("#speed-val").textContent = state.settings.max_speed;
  $("#auto-color").value = state.settings.target_color;
  $("#pw-low-v").textContent = state.settings.low_battery_pct + "%";
  $("#pw-crit-v").textContent = state.settings.critical_battery_pct + "%";
}
document.addEventListener("input", (e) => {
  const k = e.target.dataset?.setting;
  if (k === "low_battery_pct") $("#pw-low-v").textContent = e.target.value + "%";
  if (k === "critical_battery_pct") $("#pw-crit-v").textContent = e.target.value + "%";
});
document.addEventListener("change", guard(async (e) => {
  const el = e.target.closest("[data-setting]");
  if (!el || el.closest("#settings-form")) return;
  await saveSetting(el.dataset.setting, el.type === "checkbox" ? el.checked : el.value);
  if (el.dataset.setting === "phone_mounted") MapView.compass(el.checked);
}));

/* ================================================================ voice */
const Voice = (() => {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  let rec = null, btn = null;
  const supported = !!SR && window.isSecureContext;
  function toggle(button) {
    if (!supported) {
      carTalk();
      return;
    }
    if (rec) { rec.stop(); return; }
    btn = button;
    rec = new SR();
    rec.lang = navigator.language || "en-US"; rec.interimResults = true; rec.maxAlternatives = 1;
    btn.classList.add("listening");
    $("#orb").className = "orb listening";
    $("#agent-state").textContent = "Listening…";
    let final = "";
    rec.onresult = (e) => {
      let interim = "";
      for (const r of e.results) (r.isFinal ? (final = r[0].transcript) : (interim += r[0].transcript));
      $("#agent-state").textContent = "“" + (final || interim) + "”";
    };
    rec.onerror = (e) => { if (e.error !== "no-speech" && e.error !== "aborted") toast("Mic: " + e.error, true); };
    rec.onend = () => {
      btn.classList.remove("listening"); rec = null;
      if (final.trim()) Agent.send(final.trim(), "voice-phone");
    };
    rec.start();
  }
  return { toggle, supported };
})();

/* push-to-talk on the car's own microphone: it listens for one sentence, then stops */
async function carTalk() {
  try {
    await post("/api/voice/listen");
    $("#car-mic").classList.add("listening");
    toast("Speak now - the car is listening for one sentence");
  } catch (e) { toast(e.message, true); }
}
$("#car-mic").onclick = carTalk;
function speakOnPhone(text) {
  if (!state.settings?.voice_enabled || !ls.get("phoneTts", false) || !window.speechSynthesis) return;
  const u = new SpeechSynthesisUtterance(text);
  u.rate = 1.05;
  speechSynthesis.speak(u);
}

/* ================================================================ agent */
const Agent = (() => {
  const chat = $("#chat");
  const QUICK = ["What do you see?", "Explore the room", "Follow me", "Look left", "Drive forward a little",
    "Where am I?", "Take a photo", "How's your battery?", "Stop"];
  const TOOL = {
    look: ["eye", (a) => "Looked through the camera" + (a.pan != null ? ` (pan ${Math.round(a.pan)}°)` : "")],
    drive: ["car", (a) => `Drove ${a.speed > 0 ? "forward" : "backward"} ${Math.abs(Math.round(a.speed))}% · steer ${Math.round(a.steer)}° · ${(+a.seconds).toFixed(1)} s`],
    stop: ["power", () => "Stopped"],
    turn_camera: ["crosshair", (a) => `Aimed camera ${Math.round(a.pan)}°, ${Math.round(a.tilt)}°`],
    set_autopilot: ["autopilot", (a) => `Autopilot → ${a.mode.replace("_", " ")}${a.color ? " (" + a.color + ")" : ""}`],
    say: ["volume", (a) => `Said “${a.text}”`],
    take_photo: ["camera", () => "Took a photo"],
    get_location: ["gps", () => "Checked GPS"],
    navigate_to: ["nav", (a) => "Navigating to " + (a.place || `${(+a.lat).toFixed(5)}, ${(+a.lon).toFixed(5)}`)],
    save_place: ["pin", (a) => `Saved place “${a.name}”`],
    remember: ["ai", () => "Remembered a preference"],
    set_preference: ["garage", (a) => `Set ${a.setting} = ${a.value}`],
    get_status: ["shield", () => "Read sensors"],
    describe_scene: ["eye", () => "Perception agent described the scene"],
    find_place: ["search", (a) => `Navigator searched “${a.query}”`],
    route_to: ["nav", (a) => `Navigator planned a route to ${a.destination}`],
    scout: ["compass", (a) => ({ start: "Scout mission started", stop: "Scout stopped", report: "Scout report" }[a.action] || "Scout")],
    charging: ["bolt", (a) => ({ status: "Checked the battery", charge_mode_on: "Charge mode on",
      charge_mode_off: "Charge mode off", return_to_charger: "Heading back to the charger" }[a.action] || "Battery")],
  };
  let lastStatus = {};
  let empty = true;

  function bubble(e, live) {
    if (empty) { chat.innerHTML = ""; empty = false; }
    if (e.role === "tool") {
      const [ic, fmt] = TOOL[e.tool] || ["ai", () => e.tool];
      const div = document.createElement("div");
      div.className = "action" + (e.ok ? "" : " fail");
      let text = e.tool;
      try { text = fmt(e.args || {}); } catch (_) { /* keep name */ }
      div.innerHTML = `${icon(ic)}<span>${esc(text)}</span>`;
      div.title = e.text;
      chat.append(div);
    } else {
      const div = document.createElement("div");
      div.className = "msg " + e.role;
      div.textContent = e.text;
      if (e.role === "user" && e.source && e.source !== "chat") {
        div.insertAdjacentHTML("beforeend", `<small>${e.source === "voice" ? "via car microphone" : "spoken"}</small>`);
      }
      chat.append(div);
      if (e.role === "assistant" && live) speakOnPhone(e.text);
    }
  }
  function scrollDown() { chat.scrollTop = chat.scrollHeight; }

  let loaded = false;   // the first poll replays history: show it, but don't speak or toast it
  async function pollLog() {
    try {
      const { entries } = await api("/api/agent/log?since=" + state.agentSince);
      for (const e of entries) {
        if (e.id <= state.agentSince) continue;      // already shown
        bubble(e, loaded);
        state.agentSince = Math.max(state.agentSince, e.id);
        if (loaded && e.role === "assistant" && state.view !== "agent") toast("PiCar: " + e.text);
      }
      loaded = true;
      if (entries.length) scrollDown();
    } catch (_) { /* offline */ }
    setTimeout(pollLog, state.view === "agent" ? 400 : 1000);
  }

  async function send(text, source = "chat") {
    text = text.trim();
    if (!text) return;
    try { await post("/api/agent/message", { text, source }); } catch (e) { toast(e.message, true); }
  }

  function status(ag, voice, speaking) {
    lastStatus = ag || {};
    // while the phone mic is open, Voice owns the orb and the status line
    if (!document.querySelector("#mic.listening, #drive-talk.listening")) {
      const s = speaking ? "speaking" : ag?.state || "idle";
      const carHears = ["hearing", "awake", "ptt"].includes(voice?.state);
      $("#car-mic").classList.toggle("listening", voice?.state === "ptt");
      $("#orb").className = "orb " + (carHears ? "listening" : s);
      const labels = { idle: "Ready", thinking: "Thinking…", acting: "Acting…", speaking: "Speaking…" };
      let line = labels[s] || "Ready";
      if (voice?.state === "ptt") line = "Listening on the car mic… speak now" + (voice.partial ? ` (“${voice.partial}”)` : "");
      else if (voice?.state === "awake") line = "Yes? I'm listening…";
      else if (voice?.state === "hearing") line = "Hearing: “" + (voice.partial || "…") + "”";
      else if (s === "idle" && voice?.state === "listening") line = "Ready · say “Hey car…”";
      $("#agent-state").textContent = line;
    }
    $("#agent-model").textContent = ag?.backend === "claude" ? `Claude · ${ag.model}`
      : ag?.backend === "azure" ? ag.model : "Offline commands · set up an AI brain in Garage › Cloud";
    const hint = $("#agent-hint");
    if (ag?.error) { hint.innerHTML = "AI error: " + esc(ag.error); hint.classList.remove("hidden"); }
    else if (!window.isSecureContext && state.info?.https_port) {
      hint.innerHTML = `For voice on this phone open <a href="${httpsUrl()}">${esc(httpsUrl())}</a> (accept the certificate once).`;
      hint.classList.remove("hidden");
    } else hint.classList.add("hidden");
  }

  function setup() {
    chat.innerHTML = `<div class="chat-empty"><b>Hi, I'm PiCar.</b>Ask me what I see, tell me where to go,
      or say “Hey car” near me. I explain what I'm doing as I drive.</div>`;
    $("#quick").innerHTML = QUICK.map((q) => `<button class="chip-btn">${esc(q)}</button>`).join("");
    $("#quick").onclick = (e) => { const b = e.target.closest(".chip-btn"); if (b) send(b.textContent); };
    $("#composer").onsubmit = (e) => { e.preventDefault(); const i = $("#msg"); send(i.value); i.value = ""; };
    const voiceEnabled = !!state.settings?.voice_enabled;
    $("#mic").hidden = !voiceEnabled;
    $("#car-mic").hidden = !voiceEnabled;
    $("#phone-tts-row").hidden = !voiceEnabled;
    $("#mic").onclick = () => Voice.toggle($("#mic"));
    const dlg = $("#agent-dialog");
    $("#agent-settings-btn").onclick = () => { renderSetup(); dlg.showModal(); };
    $("#phone-tts").checked = ls.get("phoneTts", false);
    $("#phone-tts").onchange = (e) => ls.set("phoneTts", e.target.checked);
    $("#key-save").onclick = guard(async () => {
      const key = $("#api-key").value.trim();
      if (!key) return toast("Paste your key first", true);
      lastStatus = await post("/api/agent/key", { key });
      $("#api-key").value = "";
      renderSetup(); toast("API key saved - PiCar AI is online");
    });
    $("#key-remove").onclick = guard(async () => { lastStatus = await post("/api/agent/key", { key: "" }); renderSetup(); toast("Key removed"); });
    $("#agent-reset").onclick = guard(async () => { await post("/api/agent/reset"); toast("New conversation"); });
    $("#memory-clear").onclick = guard(async () => { lastStatus = await api("/api/agent/memory", {}, "DELETE"); renderSetup(); });
  }
  function renderSetup() {
    const s = lastStatus;
    $("#key-status").textContent = s.online
      ? `Online with ${s.model}${s.key_source === "env" ? " (key from environment)" : ""}.`
      : "No API key - using offline commands.";
    $("#memory-list").innerHTML = (s.memory || []).map((m) => `<li>${esc(m)}</li>`).join("") || '<li class="muted">Nothing remembered yet</li>';
  }
  return { setup, pollLog, send, status, scrollDown };
})();
const httpsUrl = () => `https://${location.hostname}:${state.info.https_port}/`;

/* ================================================================== map */
const MapView = (() => {
  let map = null, L = null, carMarker = null, accCircle = null, track = null, wpLayer = null, placeLayer = null, line = null;
  let followCar = true, loading = false, lastTrack = 0, gpsWatch = null, lastSent = 0;
  let search = null;            // GPS search panel: { t0, found } while it is open
  const mmss = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

  function loadLeaflet() {
    if (window.L) return Promise.resolve(window.L);
    if (loading) return loading;
    loading = new Promise((resolve, reject) => {
      const css = document.createElement("link");
      // Subresource Integrity: a tampered CDN copy could otherwise drive the car via this page
      css.rel = "stylesheet"; css.href = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.css";
      css.integrity = "sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY="; css.crossOrigin = "anonymous";
      document.head.append(css);
      const js = document.createElement("script");
      js.src = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.js";
      js.integrity = "sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo="; js.crossOrigin = "anonymous";
      js.onload = () => resolve(window.L);
      js.onerror = () => reject(new Error("offline"));
      document.head.append(js);
      setTimeout(() => reject(new Error("timeout")), 8000);   // Wi-Fi without internet can hang
    });
    loading.catch(() => { loading = false; });                 // allow a retry next time
    return loading;
  }

  async function open() {
    renderPanel();
    if (map) { setTimeout(() => map.invalidateSize(), 50); return; }
    try { L = await loadLeaflet(); } catch (_) {
      $("#map-fallback").textContent = "The map needs internet on this phone. GPS and missions still work - positions are listed below.";
      return;
    }
    $("#map-fallback").remove();
    const g = state.st?.gps;
    const start = g?.fix ? [g.lat, g.lon] : [state.settings?.sim_lat ?? 0, state.settings?.sim_lon ?? 0];
    map = L.map("map", { zoomControl: false, attributionControl: true }).setView(start, g?.fix ? 19 : 3);
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 21, maxNativeZoom: 19, attribution: "© OpenStreetMap contributors",
      // the page's Referrer-Policy: same-origin sends no Referer, and OSM blocks (403) referer-less tiles
      referrerPolicy: "strict-origin-when-cross-origin",
    }).addTo(map);
    L.control.zoom({ position: "topright" }).addTo(map);
    track = L.polyline([], { color: "#22d3ee", weight: 3, opacity: 0.7 }).addTo(map);
    line = L.polyline([], { color: "#a78bfa", weight: 2, dashArray: "6 6" }).addTo(map);
    wpLayer = L.layerGroup().addTo(map);
    placeLayer = L.layerGroup().addTo(map);
    map.on("click", guard(async (e) => {
      await post("/api/mission", { action: "add", lat: e.latlng.lat, lon: e.latlng.lng });
      toast("Waypoint added");
    }));
    map.on("dragstart", () => (followCar = false));
    loadPlaces().catch(() => {});
    setTimeout(() => map.invalidateSize(), 50);
  }

  function carIcon(heading) {
    return L.divIcon({
      className: "car-marker", iconSize: [34, 34], iconAnchor: [17, 17],
      html: `<svg viewBox="0 0 34 34" style="transform:rotate(${heading || 0}deg)"><circle cx="17" cy="17" r="15" fill="#22d3ee" fill-opacity=".18" stroke="none"/><path d="M17 5l8 22-8-5-8 5z" fill="#22d3ee" stroke="#fff" stroke-width="1.5" stroke-linejoin="round"/></svg>`,
    });
  }

  function update(st) {
    if (state.view !== "map") return;
    renderPanel();
    if (!map) return;
    const g = st.gps;
    if (g?.fix) {
      const ll = [g.lat, g.lon];
      if (!carMarker) { carMarker = L.marker(ll, { icon: carIcon(g.heading), zIndexOffset: 1000 }).addTo(map); accCircle = L.circle(ll, { radius: g.accuracy || 5, color: "#22d3ee", weight: 1, fillOpacity: 0.08 }).addTo(map); map.setView(ll, 19); }
      carMarker.setLatLng(ll); carMarker.setIcon(carIcon(g.heading));
      accCircle.setLatLng(ll); accCircle.setRadius(g.accuracy || 5);
      if (followCar) map.panTo(ll, { animate: true });
    }
    const wps = st.mission?.waypoints || [];
    wpLayer.clearLayers();
    wps.forEach((w, i) => L.marker([w.lat, w.lon], {
      icon: L.divIcon({ className: "", iconSize: [26, 26], iconAnchor: [13, 13], html: `<div class="wp-marker">${i + 1}</div>` }),
    }).bindTooltip(esc(w.name)).addTo(wpLayer));   // Leaflet sets tooltip strings as HTML
    const cur = wps.slice(st.mission?.index || 0);
    line.setLatLngs(g?.fix && cur.length ? [[g.lat, g.lon], ...cur.map((w) => [w.lat, w.lon])] : []);
    if (Date.now() - lastTrack > 3000) {
      lastTrack = Date.now();
      api("/api/gps/track").then((r) => track.setLatLngs(r.track)).catch(() => {});
    }
  }

  function renderPanel() {
    const st = state.st || {}, g = st.gps || {};
    renderSearch();
    const badge = $("#gps-badge");
    badge.className = "gps-badge" + (g.fix ? (g.accuracy > 15 ? " warn" : " ok") : "");
    badge.querySelector("span").textContent = g.fix ? `±${Math.round(g.accuracy ?? 0)} m` : "No fix";
    $("#gps-detail").innerHTML = g.fix
      ? `${g.lat.toFixed(6)}, ${g.lon.toFixed(6)}<br>${esc(g.source)}${g.sats != null ? ` · ${g.sats} sats` : ""}${g.heading != null
          ? ` · heading ${Math.round(g.heading)}° (${esc(g.heading_source)}${g.heading_source === "gps-track" && g.heading_learn?.sigma != null ? ` ±${Math.round(g.heading_learn.sigma)}°` : ""})`
          : g.heading_learn ? ` · learning heading: drive straight (${g.heading_learn.window_m} of ${g.heading_learn.need_m} m)` : " · heading unknown"}`
      : `Source: ${esc(g.source || "—")}${g.serial && g.serial !== "not connected" ? " · " + esc(g.serial) : ""}`;
    const hint = $("#map-hint");
    if (!window.isSecureContext && state.info?.https_port) {
      hint.innerHTML = `Phone GPS and compass need the secure address: <a href="${httpsUrl()}">${esc(httpsUrl())}</a> (accept the certificate warning once).`;
      hint.classList.remove("hidden");
    } else hint.classList.add("hidden");
    const nav = st.nav || {};
    $("#nav-status").innerHTML = st.mode === "navigate" && nav.name
      ? `Heading to <b>${esc(nav.name)}</b> · ${nav.distance} m · bearing ${nav.bearing}° (${nav.index + 1}/${nav.count})`
      : st.mode === "navigate" ? esc(cap(st.status)) : "";
    const wps = st.mission?.waypoints || [];
    $("#wp-list").innerHTML = wps.map((w, i) => `<li class="${i === st.mission.index && st.mode === "navigate" ? "current" : ""}"><span class="grow">${esc(w.name)}</span><span class="tag">${w.lat.toFixed(5)}, ${w.lon.toFixed(5)}</span></li>`).join("")
      || '<li class="muted">Tap the map to add waypoints</li>';
  }

  async function loadPlaces() {
    const { places } = await api("/api/places");
    $("#place-list").innerHTML = places.map((p) => `<li><span class="grow">${esc(p.name)}</span>
      <button class="btn" data-go="${esc(p.name)}">${icon("nav")}Go</button>
      <button class="btn icon" data-del="${esc(p.name)}">${icon("x")}</button></li>`).join("") || '<li class="muted">No saved places yet</li>';
    if (placeLayer) {
      placeLayer.clearLayers();
      places.forEach((p) => L.marker([p.lat, p.lon], { icon: L.divIcon({ className: "", iconSize: [14, 14], html: '<div class="place-marker"></div>' }) })
        .bindTooltip(esc(p.name), { permanent: false }).addTo(placeLayer));
    }
  }
  $("#place-list").onclick = guard(async (e) => {
    const go = e.target.closest("[data-go]"), del = e.target.closest("[data-del]");
    if (go) { await post("/api/agent/message", { text: `Navigate to ${go.dataset.go}`, source: "chat" }); toast("Asked PiCar to drive to " + go.dataset.go); }
    if (del) { await api("/api/places", { name: del.dataset.del }, "DELETE"); await loadPlaces(); }
  });
  $("#place-save").onclick = guard(async () => {
    const name = prompt("Name this spot (e.g. home)");
    if (!name) return;
    await post("/api/places", { name });
    toast("Saved " + name); await loadPlaces();
  });
  $("#mission-start").onclick = guard(async () => { await post("/api/mission", { action: "start" }); followCar = true; });
  $("#mission-stop").onclick = guard(() => post("/api/mission", { action: "stop" }));
  $("#mission-clear").onclick = guard(() => post("/api/mission", { action: "clear" }));
  $("#map-center").onclick = () => { followCar = true; const g = state.st?.gps; if (map && g?.fix) map.setView([g.lat, g.lon], 19); };

  // ---- GPS search: look for the module now, then show progress until there is a fix ----
  function renderSearch() {
    const panel = $("#gps-search-panel");
    if (!search) { panel.classList.add("hidden"); return; }
    const g = state.st?.gps || {}, setting = state.settings?.gps_source || "auto";
    const secs = (Date.now() - search.t0) / 1000;
    const serial = String(g.serial || "not connected");
    const connected = serial !== "not connected" && !serial.startsWith("pyserial");
    const used = g.sats ?? 0, view = g.sats_in_view ?? 0;
    if (g.fix && search.found == null) {
      search.found = secs;
      toast(`GPS fix (${g.source}) ±${Math.round(g.accuracy ?? 0)} m after ${mmss(secs)}`);
      followCar = true;
      if (map) map.setView([g.lat, g.lon], 19);
    }
    if (search.found != null && secs - search.found > 10) { search = null; panel.classList.add("hidden"); return; }
    panel.classList.remove("hidden");
    panel.classList.toggle("found", !!g.fix);
    $("#gps-search-time").textContent = mmss(search.found ?? secs);
    $("#gps-search-meter").style.width = `${Math.min(100, (g.fix ? 4 : used) * 25)}%`;
    const systems = Object.entries(g.sats_by_system || {}).map(([k, n]) => `${esc(k)} ${n}`).join(", ");
    $("#gps-search-sats").innerHTML = connected
      ? `${view} satellite${view === 1 ? "" : "s"} in view${systems ? ` (${systems})` : ""} · ${used} used, 4 needed` : "";
    let title, module, tip;
    if (g.fix) {
      title = "GPS fix found";
      module = `Position from ${esc(g.source)} · ±${Math.round(g.accuracy ?? 0)} m`;
      tip = g.source === "phone" && setting === "auto"
        ? "Using this phone's position. The GPS module keeps searching and takes over once it has a fix."
        : "Drive about 4 m in a straight line so the car learns which way it faces.";
    } else if (setting === "phone") {
      title = "Waiting for this phone's position";
      module = "GPS source is set to phone (Garage › Settings).";
      tip = $("#share-gps").checked ? "Waiting for the phone to report its location…" : "Turn on \"Share this phone's GPS\" below.";
    } else if (setting === "sim") {
      title = "Simulated GPS";
      module = "GPS source is set to sim (Garage › Settings): there is no real position.";
      tip = "Set the GPS source to auto to use the GPS module.";
    } else if (!connected) {
      title = "Looking for the GPS module…";
      module = `Module: ${esc(serial)}`;
      tip = secs < 15 ? "Scanning the serial ports…"
        : "No GPS module answers. Check that the battery is charged and switched on (the Robot HAT powers the module) and that its cable sits in the UART port.";
    } else {
      title = "Searching for satellites…";
      module = `Module: ${esc(serial.split(":")[0])}`;
      tip = secs > 600 ? "No fix after 10 min. Make sure the antenna faces up and is clear of the Pi, motors and cables."
        : view < 4 ? "Too few satellites in view. Take the car outside under open sky, away from walls and trees."
        : "Satellites in view - working out the position. Keep the car still under open sky (a first fix takes 1-5 min).";
    }
    $("#gps-search-title").textContent = title;
    $("#gps-search-module").innerHTML = module;
    $("#gps-search-tip").textContent = tip;
    $("#gps-search-phone").classList.toggle("hidden", !!g.fix || setting === "sim" || $("#share-gps").checked);
  }
  $("#gps-search").onclick = guard(async () => {
    search = { t0: Date.now(), found: null };
    renderSearch();
    const r = await post("/api/gps/search");
    if (state.st) { const { ok, setting, ...gps } = r; state.st.gps = gps; }
    renderSearch();
  });
  $("#gps-search-close").onclick = () => { search = null; renderSearch(); };
  $("#gps-search-phone").onclick = () => {
    if (!window.isSecureContext) { toast("Phone location needs the secure address: " + httpsUrl(), true); return; }
    $("#share-gps").checked = true;
    shareGps(true);
    renderSearch();
  };

  // ---- Azure Maps search & walking routes ----
  let routeLine = null;
  $("#map-search").onsubmit = guard(async (e) => {
    e.preventDefault();
    const q = $("#map-q").value.trim();
    if (!q) return;
    const { results } = await api("/api/maps/search?q=" + encodeURIComponent(q));
    $("#map-results").innerHTML = results.length ? results.map((r, i) => `<li><span class="grow" title="${esc(r.address)}">${esc(r.name)}<br><span class="tag">${esc(r.address)}</span></span>
      <span class="tag">${r.distance_m != null ? (r.distance_m >= 1000 ? (r.distance_m / 1000).toFixed(1) + " km" : r.distance_m + " m") : ""}</span>
      <button class="btn" data-route="${i}">${icon("route")}Route</button></li>`).join("") : '<li class="muted">No places found</li>';
    $("#map-results").dataset.results = JSON.stringify(results);
    if (map && results[0]) map.setView([results[0].lat, results[0].lon], 17);
  });
  $("#map-results").onclick = guard(async (e) => {
    const b = e.target.closest("[data-route]"); if (!b) return;
    const r = JSON.parse($("#map-results").dataset.results)[+b.dataset.route];
    const res = await post("/api/maps/route", { lat: r.lat, lon: r.lon, name: r.name });
    if (map) {
      if (routeLine) map.removeLayer(routeLine);
      routeLine = L.polyline(res.points, { color: "#a78bfa", weight: 4, opacity: 0.9 }).addTo(map);
      map.fitBounds(routeLine.getBounds(), { padding: [30, 30] });
    }
    toast(`Walking route: ${Math.round(res.distance_m)} m, ${res.waypoints} waypoints - tap Go to drive it`);
  });

  // ---- phone as GPS / compass ----
  let gpsWarned = false;
  function shareGps(on) {
    ls.set("shareGps", on);
    gpsWarned = false;
    if (gpsWatch !== null) { navigator.geolocation.clearWatch(gpsWatch); gpsWatch = null; }
    if (!on) return;
    if (!window.isSecureContext || !navigator.geolocation) {
      toast("GPS sharing needs the secure (https) address", true); $("#share-gps").checked = false; return;
    }
    gpsWatch = navigator.geolocation.watchPosition((p) => {
      if (Date.now() - lastSent < 900) return;
      lastSent = Date.now();
      const c = p.coords;
      post("/api/gps", { lat: c.latitude, lon: c.longitude, accuracy: c.accuracy, alt: c.altitude, speed: c.speed, course: c.heading })
        .then((r) => {
          // in auto mode the module's own fix wins - not an error; warn once, not on every update
          if (!r.accepted && state.settings?.gps_source !== "auto" && !gpsWarned) {
            gpsWarned = true;
            toast(`GPS source is set to "${r.source}" - change it in Garage › Settings`, true);
          }
        })
        .catch(() => {});
    }, (err) => { toast("GPS: " + err.message, true); $("#share-gps").checked = false; ls.set("shareGps", false); },
    { enableHighAccuracy: true, maximumAge: 1000, timeout: 15000 });
  }
  $("#share-gps").onchange = (e) => shareGps(e.target.checked);

  let compassOn = false, lastCompass = 0;
  function onOrientation(e) {
    let hdg = null;
    if (typeof e.webkitCompassHeading === "number") hdg = e.webkitCompassHeading;            // iOS
    else if (e.absolute && typeof e.alpha === "number") hdg = (360 - e.alpha) % 360;          // Android
    if (hdg == null || Date.now() - lastCompass < 200) return;
    lastCompass = Date.now();
    post("/api/compass", { heading: hdg }).catch(() => {});
  }
  async function compass(on) {
    if (on === compassOn) return;
    compassOn = on;
    if (on) {
      if (typeof DeviceOrientationEvent !== "undefined" && DeviceOrientationEvent.requestPermission) {
        try { if ((await DeviceOrientationEvent.requestPermission()) !== "granted") throw new Error("denied"); }
        catch (_) { toast("Compass permission denied", true); compassOn = false; return; }
      }
      addEventListener("deviceorientationabsolute", onOrientation);
      addEventListener("deviceorientation", onOrientation);
    } else {
      removeEventListener("deviceorientationabsolute", onOrientation);
      removeEventListener("deviceorientation", onOrientation);
    }
  }
  function restore() {
    if (ls.get("shareGps", false) && window.isSecureContext) { $("#share-gps").checked = true; shareGps(true); }
    if (state.settings?.phone_mounted && window.isSecureContext) compass(true);
  }
  return { open, update, compass, restore, loadPlaces };
})();

/* =============================================================== garage */
const Garage = (() => {
  $("#garage-tabs").onclick = (e) => {
    const b = e.target.closest("button"); if (!b) return;
    $$("#garage-tabs button").forEach((x) => x.classList.toggle("active", x === b));
    $$(".gpane").forEach((p) => p.classList.toggle("active", p.id === "g-" + b.dataset.g));
    refresh();
  };
  const pane = () => $("#garage-tabs .active").dataset.g;
  function refresh() {
    if (state.view !== "garage") return;
    if (pane() === "cal") loadCalibration();
    if (pane() === "settings") renderSettings();
    if (pane() === "sys") { loadSystem(); loadPhotos(); }
    if (pane() === "power") Power.load();
    if (pane() === "cloud") Cloud.load();
  }

  // ---- calibration ----
  async function loadCalibration() {
    try { state.cal = await api("/api/calibration"); renderCalibration(); } catch (e) { toast(e.message, true); }
  }
  function renderCalibration() {
    const c = state.cal;
    $$(".cal-row").forEach((row) => {
      const v = c[row.dataset.servo];
      $(".cal-val", row).textContent = (v >= 0 ? "+" : "") + v.toFixed(1) + "°";
    });
    $("#m1").textContent = `(${c.motors[0]})`; $("#m2").textContent = `(${c.motors[1]})`;
    const s = c.samples || {}, fmt = (a) => (a ? a.map((v) => Math.round(v)).join(" · ") : "—");
    const age = (t) => { const m = Math.round((Date.now() / 1000 - t) / 60); return m < 1 ? "just now" : m < 90 ? m + " min ago" : Math.round(m / 60) + " h ago"; };
    const row = (k, label) => [label + (s[k] ? ` <small>×${s[k].n}, ${age(s[k].t)}</small>` : ""), fmt(s[k]?.values)];
    $("#gs-table").innerHTML = [row("floor", "Floor sample"), row("dark", "Dark ground sample"), row("air", "Air sample"), row("line", "Line sample"),
      ["Edge threshold (saved)", fmt(c.cliff_reference)], ["Line threshold (saved)", fmt(c.line_reference)]]
      .map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("");
    $$(".gs-n").forEach((el) => (el.textContent = s[el.dataset.n] ? "×" + s[el.dataset.n].n : ""));
    $("#gs-undo").disabled = !c.can_undo;
    if (state.st) liveFloor(state.st);
  }
  // live floor sensor readings, judged against the saved thresholds
  function liveFloor(st) {
    const c = state.cal, g = st.grayscale;
    if (!c || !g || state.view !== "garage" || pane() !== "cal") return;
    const lineCal = c.line_reference.some((v) => v !== 1000);      // 1000 = picarx default, never calibrated
    $$("#gs-live > div").forEach((el, i) => {
      const v = g[i], edge = v <= c.cliff_reference[i], line = lineCal && !edge && v <= c.line_reference[i];
      $("b", el).textContent = Math.round(v);
      $("span", el).textContent = edge ? "EDGE" : line ? "line" : "ground";
      el.className = edge ? "edge" : line ? "line" : "";
    });
  }
  function notes(list, err = false) {
    $("#gs-notes").innerHTML = (list || []).map((t) => `<p class="${err ? "err" : "warn"}">${esc(t)}</p>`).join("");
  }
  async function gray(action, extra = {}) {
    const btns = $$("#g-cal [data-sample], #gs-save, #gs-undo, #gs-clear");
    btns.forEach((b) => (b.disabled = true));
    try { return await post("/api/calibration/grayscale", { action, ...extra }); }
    catch (e) { notes([e.message], true); throw e; }
    finally { btns.forEach((b) => (b.disabled = false)); $("#gs-undo").disabled = !state.cal?.can_undo; }
  }
  $("#cal-start").onclick = guard(async () => { await post("/api/calibration/start"); await loadCalibration(); toast("Servos held at 0° - trim them now"); });
  $$(".cal-row").forEach((row) => {
    const servo = row.dataset.servo;
    $$("[data-d]", row).forEach((b) => (b.onclick = guard(async () => {
      const value = Math.round((state.cal[servo] + 0.4 * +b.dataset.d) * 100) / 100;
      state.cal = { ...state.cal, ...(await post("/api/calibration/servo", { servo, offset: value, save: false })) };
      row.classList.add("dirty"); renderCalibration();
    })));
    $(".save", row).onclick = guard(async () => {
      state.cal = { ...state.cal, ...(await post("/api/calibration/servo", { servo, offset: state.cal[servo], save: true })) };
      row.classList.remove("dirty"); renderCalibration(); toast("Saved " + servo);
    });
  });
  $("#cal-motor-test").onclick = guard(() => post("/api/calibration/motor_test", { seconds: 2 }));
  $$("[data-motor]").forEach((b) => (b.onclick = guard(async () => {
    const motor = +b.dataset.motor, value = -state.cal.motors[motor - 1];
    state.cal = { ...state.cal, ...(await post("/api/calibration/motor", { motor, value })) };
    renderCalibration(); toast(`${motor === 1 ? "Left" : "Right"} motor reversed - tap Test`);
  })));
  $$("[data-sample]").forEach((b) => (b.onclick = guard(async () => {
    toast("Sampling - hold the car still");
    const r = await gray("sample_" + b.dataset.sample);
    state.cal.samples = r.samples; renderCalibration(); notes(r.warnings);
    toast(r.warnings.length ? "Sample taken - check the note below" : `${b.dataset.sample[0].toUpperCase() + b.dataset.sample.slice(1)} sample taken`, r.warnings.length > 0);
  })));
  $("#gs-save").onclick = guard(async () => {
    const r = await gray("save");
    notes([...r.warnings, ...r.skipped.map((t) => "Not saved - " + t)]);
    toast("Saved " + r.saved.map((k) => (k === "cliff" ? "edge" : k) + " threshold").join(" + ") + " - check the live readings", r.warnings.length > 0);
    await loadCalibration();
  });
  $("#gs-undo").onclick = guard(async () => { await gray("undo"); notes([]); toast("Previous thresholds restored"); await loadCalibration(); });
  $("#gs-clear").onclick = guard(async () => { const r = await gray("clear"); state.cal.samples = r.samples; notes([]); renderCalibration(); });

  // ---- settings ----
  const GROUPS = [
    ["Driving", "joystick", [
      ["max_speed", "Manual & AI top speed", "range", 10, 100, 5, "%"],
      ["auto_speed", "Explore / follow speed", "range", 10, 80, 5, "%"],
      ["line_speed", "Line-follow speed", "range", 5, 50, 1, "%"],
      ["line_steer", "Line-follow steering", "range", 5, 30, 1, "°"],
      ["lane_speed", "Lane-keep speed", "range", 5, 60, 1, "%"],
    ]],
    ["Safety", "shield", [
      ["safe_distance", "Avoid obstacles below", "range", 10, 150, 5, " cm"],
      ["danger_distance", "Minimum stopping gap", "range", 5, 100, 1, " cm", "Grows with speed (RSS-style)."],
      ["obstacle_brake", "Collision guard for manual & AI", "bool"],
      ["ttc_brake", "Time-to-collision brake", "bool"],
      ["cliff_guard", "Edge guard", "bool", "Calibrate the 'Dark' and 'Air' samples first."],
      ["traffic_rules", "Stop signs & pedestrians", "bool"],
      ["low_battery_pct", "Low-battery warning", "range", 5, 60, 1, "%"],
      ["critical_battery_pct", "Critical battery (autopilot off)", "range", 3, 30, 1, "%"],
      ["auto_charge_mode", "Charge mode when plugged in", "bool"],
    ]],
    ["Perception", "eye", [
      ["object_detection", "Object detection (SSD-MobileNet)", "bool"],
      ["target_color", "Colour to follow", "color"],
      ["follow_size", "Follow distance", "range", 0.1, 0.8, 0.05, "", "Stop approaching when the target fills this much of the view."],
      ["cam_hflip", "Mirror camera", "bool", "Restart PiCar OS to apply."],
      ["cam_vflip", "Flip camera", "bool", "Restart PiCar OS to apply."],
    ]],
    ["Rear camera", "rear", [
      ["rear_auto", "Switch to it while reversing", "bool", "The Drive view shows the rear camera while you back up."],
      ["rear_mirror", "Mirror the picture", "bool", "Like a car's rear-view mirror: things on your left appear on the left."],
      ["rear_auto_wb", "Automatic white balance", "bool", "Off: the fixed colour gains below. The stock tuning makes this camera look blue."],
      ["rear_red_gain", "Red gain", "range", 0.5, 4, 0.05, ""],
      ["rear_blue_gain", "Blue gain", "range", 0.5, 4, 0.05, ""],
      ["rear_hflip", "Flip sensor left-right", "bool", "For the way it is mounted. Restart PiCar OS to apply."],
      ["rear_vflip", "Flip sensor upside down", "bool", "Restart PiCar OS to apply."],
      ["rear_camera", "Use the rear camera", "bool", "Restart PiCar OS to apply."],
    ]],
    ["Navigation", "nav", [
      ["gps_source", "GPS source", "select", ["auto", "phone", "serial", "sim"], "auto = GPS module while it has a fix, otherwise this phone's shared position."],
      ["gps_all_systems", "GPS module: all satellite systems", "bool", "GPS + BeiDou + GLONASS (+ Galileo on an Air530) - more satellites, a faster fix."],
      ["nav_speed", "Navigation speed", "range", 10, 80, 5, "%"],
      ["arrive_radius", "Arrival radius", "range", 1, 15, 0.5, " m"],
      ["phone_mounted", "Phone mounted on car (compass)", "bool"],
      ["heading_offset", "Phone mounting offset", "range", -180, 180, 5, "°"],
    ]],
    ["AI & voice", "ai", [
      ["agent_effort", "Thinking effort", "select", ["low", "medium", "high"], "Low answers fastest."],
      ["wake_word", "Always listen for “Hey car”", "bool", "Off: the car only listens when you press Talk (car icon in the AI tab)."],
      ["mic_gain", "Microphone gain", "range", 0, 16, 1, "", "Raise it if PiCar doesn't hear you from a distance; lower it if it reacts to noise."],
      ["narrate", "Narrate autopilot decisions", "bool"],
      ["speak_on_car", "Speak through the car speaker", "bool"],
      ["voice", "Voice", "select", ["piper", "espeak"]],
    ]],
  ];
  function renderSettings() {
    const root = $("#settings-form");
    if (!state.settings) return;
    root.innerHTML = "";
    for (const [title, ic, rows] of GROUPS) {
      const card = document.createElement("div");
      card.className = "card set-group";
      card.innerHTML = `<h3>${icon(ic)}${esc(title)}</h3>`;
      for (const [key, label, type, ...rest] of rows) {
        const row = document.createElement("div");
        row.className = "set-row";
        const v = state.settings[key];
        let input, help, out = null;
        if (type === "bool") {
          input = Object.assign(document.createElement("input"), { type: "checkbox", className: "switch", checked: !!v });
          help = rest[0];
        } else if (type === "select" || type === "color") {
          const opts = type === "color" ? state.info.colors : rest[0];
          input = document.createElement("select");
          input.innerHTML = opts.map((o) => `<option>${esc(o)}</option>`).join("");
          input.value = v; help = type === "select" ? rest[1] : null;
        } else {
          const [min, max, step, unit, h] = rest;
          input = Object.assign(document.createElement("input"), { type: "range", min, max, step, value: v });
          out = document.createElement("b"); out.textContent = v + unit; help = h;
          input.addEventListener("input", () => (out.textContent = input.value + unit));
        }
        const lab = document.createElement("label"); lab.textContent = label;
        row.append(lab, out || input);
        if (out) row.append(input);
        if (help) row.append(Object.assign(document.createElement("small"), { textContent: help }));
        input.addEventListener("change", guard(async () => {
          const val = type === "bool" ? input.checked : type === "range" ? +input.value : input.value;
          await saveSetting(key, val);
          if (key === "phone_mounted") MapView.compass(val);
          toast("Saved");
        }));
        card.append(row);
      }
      root.append(card);
    }
  }

  // ---- system ----
  const fmtUp = (s) => s == null ? "—" : `${Math.floor(s / 86400) ? Math.floor(s / 86400) + "d " : ""}${Math.floor((s % 86400) / 3600)}h ${Math.floor((s % 3600) / 60)}m`;
  async function loadSystem() {
    try {
      const s = await api("/api/system");
      const yes = (v) => (v == null ? "—" : v ? "⚠ yes" : "no");
      $("#sys-table").innerHTML = [
        ["Hostname", s.hostname], ["IP address", s.ips.join(", ") || "—"],
        ["Secure address", state.info?.https_port ? `https://${s.ips[0] || location.hostname}:${state.info.https_port}` : "disabled"],
        ["CPU temperature", s.cpu_temp != null ? s.cpu_temp + " °C" : "—"], ["CPU load (1 min)", s.load ?? "—"],
        ["Memory free", s.mem_avail_mb != null ? `${s.mem_avail_mb} / ${s.mem_total_mb} MB` : "—"],
        ["Disk free", s.disk_free_gb + " GB"],
        ["Under-voltage now", yes(s.undervoltage_now)], ["Throttled now", yes(s.throttled_now)],
        ["Control loop", s.loop_hz + " Hz"], ["Perception", (s.perception_hz ?? "—") + " Hz"],
        ["Pi uptime", fmtUp(s.uptime_s)], ["PiCar OS uptime", fmtUp(s.app_uptime_s)], ["Version", state.info?.version ?? "—"],
      ].map(([k, v]) => `<tr><td>${k}</td><td>${esc(v)}</td></tr>`).join("");
    } catch (e) { toast(e.message, true); }
    if (state.view === "garage" && pane() === "sys") setTimeout(loadSystem, 3000);
  }
  async function loadPhotos() {
    try {
      const { photos } = await api("/api/photos");
      $("#photos").innerHTML = photos.length
        ? photos.map((p) => `<a href="/photos/${encodeURIComponent(p)}" target="_blank"><img loading="lazy" src="/photos/${encodeURIComponent(p)}" alt=""></a>`).join("")
        : '<p class="hint">No photos yet.</p>';
    } catch (_) { /* ignore */ }
  }
  function addEvent(ev) {
    const li = document.createElement("li");
    li.className = ev.level;
    li.innerHTML = `<time>${fmtTime(ev.t)}</time><span></span>`;
    li.lastChild.textContent = ev.text;
    const log = $("#event-log");
    log.prepend(li);
    while (log.children.length > 80) log.lastChild.remove();
  }
  $$("[data-power]").forEach((b) => (b.onclick = guard(async () => {
    const action = b.dataset.power;
    if (!confirm(`Really ${action} the Raspberry Pi?`)) return;
    await post("/api/power", { action });
    toast(action === "shutdown" ? "Shutting down - wait for the green LED to stop" : "Rebooting…");
  })));
  function open(name) {
    showView("garage");
    $(`#garage-tabs [data-g="${name}"]`).click();
  }
  return { refresh, addEvent, open, liveFloor };
})();

/* ================================================================ agent team */
const Team = (() => {
  let busy = false;
  async function load() {
    if (busy) return;
    busy = true;
    try {
      const { agents } = await api("/api/agents");
      const cls = (a) => (!a.ok ? "err" : /thinking|acting|exploring|navigating|intervening|hearing|awake/.test(a.state) ? "busy" : "");
      $("#team-dots").innerHTML = agents.map((a) => `<i class="${cls(a) || "on"}" title="${esc(a.name)}"></i>`).join("");
      $("#team-grid").innerHTML = agents.map((a) => `<div class="agent-card ${cls(a)}"><header><span class="dot"></span><b>${esc(a.name)}</b><span class="st">${esc(a.state)}</span></header>
        <span class="role">${esc(a.role)}</span><span class="eng">${esc(a.engine)}</span>
        ${a.detail ? `<span class="det">${esc(a.detail)}</span>` : ""}
        ${a.id === "scout" ? (a.state.startsWith("exploring") ? '<button class="btn" data-scout="stop">Stop exploring</button>'
          : '<button class="btn primary" data-scout="start">Explore &amp; report (3 min)</button>') : ""}</div>`).join("");
    } catch (_) { /* offline */ } finally { busy = false; }
  }
  $("#team-grid").onclick = guard(async (e) => {
    const b = e.target.closest("[data-scout]"); if (!b) return;
    await post("/api/scout", { action: b.dataset.scout });
    load();
  });
  $("#team").addEventListener("toggle", () => { if ($("#team").open) load(); });
  setInterval(() => { if (state.view === "agent") load(); }, 2500);
  return { load };
})();

/* ================================================================ cloud */
const Cloud = (() => {
  function chip(name, svc) {
    const cls = !svc.configured ? "" : svc.ok === false ? "err" : svc.ok ? "ok" : "set";
    const label = !svc.configured ? "not set up" : svc.ok === false ? "error" : svc.ok ? "working" : "saved - test it";
    return `<span class="svc ${cls}" title="${esc(svc.error || "")}"><i></i>${name}: ${label}</span>`;
  }
  async function load() {
    try { render(await api("/api/cloud")); } catch (e) { toast(e.message, true); }
  }
  function render(c) {
    $("#svc-row").innerHTML = chip("Speech", c.speech) + chip("Vision", c.vision) + chip("Maps", c.maps);
    $("#brain-row").innerHTML = `<span class="svc ${c.brain?.configured ? "ok" : ""}"><i></i>Azure brain: ${c.brain?.configured ? "configured" : "not set up"}</span>`
      + `<span class="svc ${c.brain?.backend && c.brain.backend !== "offline" ? "ok" : ""}"><i></i>Answering now: ${c.brain?.backend || "offline"}</span>`;
    const st = c.settings;
    $("#ai-brain").value = st.ai_brain;
    $("#aoai-endpoint").value = st.azure_openai_endpoint || "";
    $("#aoai-deployment").value = st.azure_openai_deployment || "";
    $("#aoai-effort").value = st.azure_brain_effort;
    $("#az-region").value = st.azure_region || "";
    $("#az-endpoint").value = st.azure_vision_endpoint || "";
    $("#k-ai").textContent = c.keys.azure_ai_key ? "✓ saved" : "";
    $("#k-vision").textContent = c.keys.azure_vision_key ? "✓ saved" : "";
    $("#k-maps").textContent = c.keys.azure_maps_key ? "✓ saved" : "";
    $("#az-voice").innerHTML = c.voices.map((v) => `<option>${esc(v)}</option>`).join("");
    $("#az-voice").value = st.azure_voice;
    $("#az-use-voice").checked = state.settings?.voice === "azure";
    const err = [c.speech, c.vision, c.maps].map((x) => x.error).filter(Boolean);
    if (err.length) $("#test-result").textContent = err[0];
  }
  $("#cloud-form").onsubmit = guard(async (e) => {
    e.preventDefault();
    const b = { azure_region: $("#az-region").value.trim(), azure_vision_endpoint: $("#az-endpoint").value.trim() };
    for (const [id, k] of [["#az-key", "azure_ai_key"], ["#az-vkey", "azure_vision_key"], ["#az-mkey", "azure_maps_key"]]) {
      const v = $(id).value.trim();
      if (v) b[k] = v;
    }
    render(await post("/api/cloud", b));
    ["#az-key", "#az-vkey", "#az-mkey"].forEach((id) => ($(id).value = ""));
    toast("Saved - now press the Test buttons");
  });
  $("#az-voice").onchange = guard(async () => render(await post("/api/cloud", { azure_voice: $("#az-voice").value })));
  $("#brain-save").onclick = guard(async () => {
    render(await post("/api/cloud", { ai_brain: $("#ai-brain").value, azure_openai_endpoint: $("#aoai-endpoint").value.trim(),
      azure_openai_deployment: $("#aoai-deployment").value.trim(), azure_brain_effort: $("#aoai-effort").value }));
    toast("Brain saved - press Test brain");
  });
  $("#az-use-voice").onchange = guard(async (e) => {
    await saveSetting("voice", e.target.checked ? "azure" : "piper");
    toast(e.target.checked ? "PiCar now speaks with the Azure voice" : "Back to the offline voice");
  });
  $$("[data-test]").forEach((b) => (b.onclick = async () => {
    const out = $("#test-result");
    out.textContent = "Testing " + b.dataset.test + "…";
    try {
      const r = await post("/api/cloud/test", { service: b.dataset.test });
      out.textContent = "✓ " + r.detail;
    } catch (e) { out.textContent = "✗ " + e.message; }
    load();
  }));
  return { load };
})();

/* ================================================================ power */
const Power = (() => {
  const CIRC = 2 * Math.PI * 52, CO_CIRC = 2 * Math.PI * 88;
  let hours = 2, history = [], lastLoad = 0, overlayHidden = false, last = {};

  const colorFor = (soc, p) => p.charging || p.state === "full" ? "#34d399"
    : soc == null ? "#5b6675" : soc <= (state.settings?.critical_battery_pct ?? 8) ? "#f43f5e"
    : soc <= (state.settings?.low_battery_pct ?? 20) ? "#fbbf24" : "#34d399";
  const fmtMin = (m) => m == null ? "—" : m >= 60 ? `${Math.floor(m / 60)} h ${String(m % 60).padStart(2, "0")} min` : `${m} min`;
  const stateText = (p) => ({ charging: "Charging", full: "Fully charged", off: "Switch off",
    discharging: "On battery", unknown: "Measuring…" }[p.state] || "—");

  function glyph(soc, p) {
    const w = soc == null ? 0 : Math.max(1.5, (soc / 100) * 18);
    const c = colorFor(soc, p);
    const bolt = p.charging || p.state === "full"
      ? '<path d="M12.6 2.2 8.4 7.6h3l-.9 4.2 4.3-5.6h-3z" fill="#07090c" stroke="#07090c" stroke-width=".6" stroke-linejoin="round"/>' : "";
    return `<svg viewBox="0 0 26 14"><rect x=".75" y=".75" width="21.5" height="12.5" rx="3" fill="none" stroke="currentColor" stroke-width="1.5"/>
      <rect x="23.2" y="4.5" width="2" height="5" rx="1" fill="currentColor"/><rect x="2.5" y="2.5" width="${w}" height="9" rx="1.5" fill="${c}"/>${bolt}</svg>`;
  }

  function chip(p, off) {
    const el = $("#si-batt");
    const soc = p.soc;
    $("#batt-glyph").innerHTML = glyph(off ? null : soc, p);
    $("#batt-v").textContent = off ? "OFF" : soc != null ? soc + "%" : "—";
    el.className = "si batt " + (off ? "bad" : p.critical ? "bad crit" : p.low ? "warn" : soc != null ? "ok" : "");
    el.title = off ? "Battery switch is off - motors won't move"
      : soc != null ? `${stateText(p)} · ${p.voltage?.toFixed(2)} V` : "Battery";
  }

  function update(st) {
    const p = st.power || {};
    last = p;
    // charge overlay
    const ov = $("#charge-overlay");
    const inCharge = st.mode === "charge";
    if (!inCharge) overlayHidden = false;
    ov.classList.toggle("hidden", !inCharge || overlayHidden);
    if (inCharge) {
      ov.classList.toggle("charging", !!p.charging);
      const soc = p.soc ?? 0;
      $("#co-soc").textContent = p.soc != null ? soc + "%" : "—";
      $("#co-state").textContent = stateText(p);
      const arc = $("#co-arc");
      arc.style.strokeDasharray = CO_CIRC;
      arc.style.strokeDashoffset = CO_CIRC * (1 - soc / 100);
      arc.style.stroke = colorFor(p.soc, p);
      $("#co-eta").textContent = p.state === "full" ? "Full - you can unplug me"
        : p.charging ? (p.to_full_min != null ? `About ${fmtMin(p.to_full_min)} to full` : "Charging…")
        : "No charger detected yet - plug in USB-C on the Robot HAT";
    }
    if (state.view === "garage" && $("#garage-tabs .active")?.dataset.g === "power") render(p, st);
  }

  function render(p, st) {
    const soc = p.soc;
    $("#pw-soc").textContent = soc != null ? soc + "%" : st.battery_off ? "OFF" : "—";
    $("#pw-state").textContent = stateText(p);
    const arc = $("#pw-arc");
    arc.style.strokeDasharray = CIRC;
    arc.style.strokeDashoffset = CIRC * (1 - (soc ?? 0) / 100);
    arc.style.stroke = colorFor(soc, p);
    $("#pw-ring").classList.toggle("charging", !!p.charging);
    const charging = p.charging && p.state !== "full";
    $("#pw-eta-label").textContent = charging ? "Time to full" : "Time left";
    const eta = charging ? p.to_full_min : p.to_empty_min;
    $("#pw-eta").textContent = p.state === "full" ? "Full" : (eta != null ? (p.basis === "estimated" ? "≈ " : "") + fmtMin(eta) : "—");
    $("#pw-volt").textContent = p.voltage != null ? p.voltage.toFixed(2) + " V" : "—";
    $("#pw-rate").textContent = p.rate_pct_h != null ? (p.rate_pct_h > 0 ? "+" : "") + p.rate_pct_h + " %/h" : "measuring…";
    $("#pw-sessions").textContent = p.sessions ?? "—";
    const cm = $("#pw-charge-mode");
    cm.querySelector("span").textContent = st.mode === "charge" ? "Exit charge mode" : "Charge mode";
    cm.classList.toggle("primary", st.mode !== "charge");
    $("#pw-health").innerHTML = [
      ["Measured now", p.measured != null ? p.measured.toFixed(2) + " V" : "—"],
      ["Voltage sag under load", p.sag_mv_per_pct != null ? p.sag_mv_per_pct + " mV per % speed" : "—"],
      ["Pack internal resistance (est.)", p.internal_resistance_mohm != null ? p.internal_resistance_mohm + " mΩ" : "—"],
      ["Pack", "2S Li-ion · 2000 mAh · 14.8 Wh · 8.4 V full · 6.0 V cut-off"],
    ].map(([k, v]) => `<tr><td>${k}</td><td>${esc(v)}</td></tr>`).join("");
    if (Date.now() - lastLoad > 60000) load();
    drawChart();
  }

  async function load() {
    lastLoad = Date.now();
    try {
      const r = await api("/api/battery?points=1440");
      history = r.history || [];
      $("#pw-sim").classList.toggle("hidden", !r.simulated);
      $("#pw-sim span").textContent = r.sim_charger ? "Unplug charger (sim)" : "Plug in charger (sim)";
      $("#pw-sim").dataset.on = r.sim_charger ? "1" : "";
      render(r, state.st || {});
    } catch (_) { /* not available */ }
  }

  function drawChart() {
    const c = $("#pw-chart");
    if (!c || !c.clientWidth) return;
    const dpr = Math.min(devicePixelRatio || 1, 2);
    c.width = c.clientWidth * dpr; c.height = c.clientHeight * dpr;
    const ctx = c.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const W = c.clientWidth, H = c.clientHeight, L = 30, B = 18;
    ctx.clearRect(0, 0, W, H);
    const now = Date.now() / 1000, from = now - hours * 3600;
    const pts = history.filter((h) => h.t >= from);
    ctx.font = "10px system-ui"; ctx.fillStyle = "#5b6675"; ctx.strokeStyle = "rgba(255,255,255,.07)";
    for (const y of [0, 25, 50, 75, 100]) {
      const py = 6 + (H - B - 6) * (1 - y / 100);
      ctx.beginPath(); ctx.moveTo(L, py); ctx.lineTo(W, py); ctx.stroke();
      ctx.fillText(y + "%", 2, py + 3);
    }
    const X = (t) => L + (W - L) * (t - from) / (hours * 3600), Y = (v) => 6 + (H - B - 6) * (1 - v / 100);
    ctx.fillText(hours === 2 ? "-2 h" : "-24 h", L, H - 4); ctx.fillText("now", W - 22, H - 4);
    $("#pw-chart-note").textContent = pts.length < 2 ? "History builds up while PiCar OS runs (one point per minute)." : "Green bands: charging.";
    if (pts.length < 2) return;
    ctx.fillStyle = "rgba(52,211,153,.12)";                    // charging bands
    for (let i = 0; i < pts.length - 1; i++) if (pts[i].c) ctx.fillRect(X(pts[i].t), 6, X(pts[i + 1].t) - X(pts[i].t), H - B - 6);
    const grad = ctx.createLinearGradient(0, 6, 0, H - B);
    grad.addColorStop(0, "rgba(34,211,238,.35)"); grad.addColorStop(1, "rgba(34,211,238,0)");
    ctx.beginPath(); ctx.moveTo(X(pts[0].t), Y(pts[0].soc));
    pts.forEach((h) => ctx.lineTo(X(h.t), Y(h.soc)));
    ctx.strokeStyle = "#22d3ee"; ctx.lineWidth = 2; ctx.stroke();
    ctx.lineTo(X(pts[pts.length - 1].t), H - B); ctx.lineTo(X(pts[0].t), H - B); ctx.closePath();
    ctx.fillStyle = grad; ctx.fill();
  }

  $("#si-batt").onclick = () => Garage.open("power");
  $("#pw-range").onclick = (e) => {
    const b = e.target.closest("button"); if (!b) return;
    hours = +b.dataset.h; $$("#pw-range button").forEach((x) => x.classList.toggle("active", x === b)); drawChart();
  };
  $("#pw-charge-mode").onclick = guard(async () => {
    await post("/api/battery/charge_mode", { on: state.st?.mode !== "charge" });
  });
  $("#pw-return").onclick = guard(async () => toast("Driving to " + (await post("/api/battery/return_home")).destination));
  $("#pw-sim").onclick = guard(async () => { await post("/api/battery/sim_charger", { on: !$("#pw-sim").dataset.on }); load(); });
  $("#co-exit").onclick = guard(() => post("/api/battery/charge_mode", { on: false }));
  $("#co-min").onclick = () => { overlayHidden = true; $("#charge-overlay").classList.add("hidden"); };
  return { chip, update, load };
})();

/* ================================================================= boot */
(async function boot() {
  try {
    [state.info, state.settings] = await Promise.all([api("/api/info"), api("/api/settings")]);
  } catch (e) {
    toast("Cannot reach PiCar OS: " + e.message, true);
    setTimeout(boot, 2000);
    return;
  }
  renderModes();
  syncSettingInputs();
  Agent.setup();
  if (document.readyState !== "complete") await new Promise((r) => addEventListener("load", r, { once: true }));
  showView(ls.get("view", "drive"));
  poll();
  Agent.pollLog();
  MapView.restore();
  requestAnimationFrame(frame);
})();

/* ============================================================= teleop dataset recorder */
// Drive by hand while the car records both cameras, ultrasonic, grayscale, GPS and the executed
// command for VLA training (picar_os/teleop_recorder.py, training/vla/README.md).
const Rec = {
  on: false,
  async refresh() {
    try { this.render(await api("/api/teleop/status")); } catch (_) { /* offline: poll() reports it */ }
  },
  render(st) {
    this.on = !!st.recording;
    $("#btn-rec").classList.toggle("rec-on", this.on);
    $("#rec-bar").hidden = !this.on;
    const stale = (this.on && st.stale_cameras) || [];
    if (this.on) {
      $("#rec-info").textContent = `REC ${Math.round(st.seconds)} s · ${st.steps} steps` +
        (st.rear_camera ? ` · rear ${st.rear_frames}` : "") +
        (stale.length ? ` · ⚠ ${stale.join(" + ")} camera frozen` : "") + (st.error ? " · ⚠ " + st.error : "");
      $("#rec-info").title = st.task;
    }
    $("#rec-bar").classList.toggle("rec-warn", stale.length > 0);
    // A frozen camera raises no error: without this the episode silently records one image for every step.
    const added = stale.filter((c) => !this.stale.includes(c));
    if (added.length) toast(`⚠ ${added.join(" + ")} camera frozen - no new frames. Stop and check it (Discard or Fail).`);
    this.stale = stale;
  },
  stale: [],
  async start() {
    const task = (prompt("Task for this episode (keep the wording identical across episodes):",
                         ls.get("rec.task", "drive to the red box")) || "").trim();
    if (!task) return;
    ls.set("rec.task", task);
    const st = await post("/api/teleop/start", { task, operator: ls.get("rec.operator", ""), scene: ls.get("rec.scene", "") });
    this.render(st);
    toast("Recording: " + task + " - drive smoothly");
  },
  async stop(result) {
    if (result === "discard" && !confirm("Delete this episode?")) return;
    const r = await post("/api/teleop/stop", { result });
    this.render(r);
    toast(result === "discard" ? "Episode discarded" : `Saved as ${result}: ${r.steps} steps`);
    if (result !== "discard") {
      const eps = await api("/api/teleop/episodes");
      const n = eps.success_per_task[ls.get("rec.task", "")] || 0;
      if (result === "success") toast(`Saved · ${n} successful episode${n === 1 ? "" : "s"} for this task (aim for ~50)`);
    }
  },
};
$("#btn-rec").onclick = guard(() => (Rec.on ? Rec.stop("success") : Rec.start()));
$("#rec-ok").onclick = guard(() => Rec.stop("success"));
$("#rec-fail").onclick = guard(() => Rec.stop("failure"));
$("#rec-discard").onclick = guard(() => Rec.stop("discard"));
$("#rec-erase").onclick = guard(async () => {
  const r = await post("/api/teleop/erase", { seconds: 5 });
  Rec.render(r);
  toast(`Erased ${r.erased} steps`);
});
setInterval(() => { if (state.view === "drive" || Rec.on) Rec.refresh(); }, 1000);
Rec.refresh();

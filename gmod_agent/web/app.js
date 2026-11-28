"use strict";
const $ = (s, r = document) => r.querySelector(s);
const SVG = "http://www.w3.org/2000/svg";
const KINDS = ["note", "action", "intent", "sound", "heard", "said", "callout", "instinct", "hit", "status", "system"];
const LABEL = { note: "note", action: "input", intent: "body", sound: "sound", heard: "heard", said: "said", callout: "callout", instinct: "instinct", hit: "hit", status: "status", system: "system" };

// pure helpers (tests/test_core.py runs this block in node) ---------------------------
// Colour of a sound by its classes; labels name several ("gunshot: Deagle + footsteps"), the
// first class listed here that is among them wins.
const CLASS_COLOR = { gunshot: "var(--danger)", explosion: "var(--danger)", scream: "var(--danger)", footsteps: "var(--warning)", speech: "var(--success)" };
function soundColor(label, fallback) {
  const names = String(label || "").split("+").map(p => p.split(":")[0].trim().toLowerCase());
  const hit = Object.keys(CLASS_COLOR).find(k => names.includes(k));
  return hit ? CLASS_COLOR[hit] : fallback;
}
// Add a batch from /api/events. After a reconnect the server sends its recent events again:
// only ids past the newest one seen are new. Ids that go backwards mean the server restarted.
function mergeEvents(events, items, lastId) {
  if (items.length && items[items.length - 1].id < lastId) { events = []; lastId = 0; }
  const fresh = items.filter(e => e.id > lastId);
  events = events.concat(fresh);
  if (events.length > 1500) events = events.slice(events.length - 1500);
  return { events, lastId: fresh.length ? fresh[fresh.length - 1].id : lastId };
}
// end of pure helpers --------------------------------------------------------------------
const qsLayout = location.pathname.endsWith("/gmod-agent-overlay") ? "overlay"
  : new URLSearchParams(location.search).get("layout");
const state = { events: [], lastId: 0, filters: new Set(KINDS), s: null, layout: qsLayout || localStorage.layout || "console", modelId: -1, modelAt: 0 };
if (matchMedia("(max-width: 900px)").matches && !qsLayout) state.layout = "console";  // stacked on phones
if (state.layout === "overlay" && !qsLayout) state.layout = "console";
const els = {};

function el(tag, attrs = {}, ...kids) {
  const n = tag.startsWith("svg:") ? document.createElementNS(SVG, tag.slice(4)) : document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  for (const k of kids) n.append(k);
  return n;
}

// layout ---------------------------------------------------------------------------
function mount() {
  const app = $("#app");
  app.replaceChildren($(`#tpl-${state.layout}`).content.cloneNode(true));
  for (const b of document.querySelectorAll("[data-layout]")) b.setAttribute("aria-pressed", b.dataset.layout === state.layout);
  document.body.classList.toggle("mode-overlay", state.layout === "overlay");
  document.title = state.layout === "overlay" ? "gmod-agent overlay" : "gmod-agent";
  for (const k of Object.keys(els)) delete els[k];
  for (const slot of app.querySelectorAll("[data-slot]")) els[slot.dataset.slot] = slot;

  const view = els.view;
  if (view) {  // the overlay floats over the game itself, so it has no video
    els.live = el("img", { class: "live", alt: "Live game view" });
    const small = matchMedia("(max-width: 900px)").matches;  // phones: lighter stream over Wi-Fi
    els.live.src = small ? "/stream.mjpg?fps=12&w=960" : "/stream.mjpg?fps=20&w=1280";
    els.overlay = el("svg:svg", { class: "overlay", viewBox: "0 0 1000 562.5", preserveAspectRatio: "xMidYMid meet" });
    const veil = el("div", { class: "paused-veil" }, "Input paused");
    view.append(els.live, els.overlay, veil);
  }

  els.thumbImg = el("img", { alt: "Last frame sent to the model" });
  els.thumbSvg = el("svg:svg", { viewBox: "0 0 1024 576", preserveAspectRatio: "none" });
  els.thumb.replaceChildren(el("div", { class: "model-thumb" }, els.thumbImg, els.thumbSvg));
  els.thumbImg.hidden = true;
  state.modelId = -1;

  els.filters.replaceChildren(...["note", "action", "intent", "sound", "heard", "instinct"].map(k => {
    const b = el("button", { "aria-pressed": state.filters.has(k), title: `Show ${LABEL[k]} events` }, LABEL[k]);
    b.onclick = () => {
      state.filters.has(k) ? state.filters.delete(k) : state.filters.add(k);
      b.setAttribute("aria-pressed", state.filters.has(k));
      renderTimeline();
    };
    return b;
  }));
  buildRadar();
  renderTimeline();
}

document.querySelectorAll("[data-layout]").forEach(b => b.onclick = async () => {
  if (b.dataset.layout === "overlay") {
    // a separate always-on-top window; the game gets focus back
    const r = await fetch("/api/overlay", { method: "POST" });
    if (!r.ok) alert((await r.json()).error || "Could not open the overlay");
    return;
  }
  state.layout = localStorage.layout = b.dataset.layout;
  mount();
});

// pause ----------------------------------------------------------------------------
async function togglePause() {
  await fetch("/api/pause", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ paused: !state.s?.paused }) });
  poll();
}
$("#pause").onclick = togglePause;

// radar: front hemisphere is where the bearing points; the mirrored ghost behind shows
// the other position the same stereo pan could mean.
function buildRadar() {
  const s = el("svg:svg", { class: "radar", viewBox: "-114 -118 228 236", width: "100%", role: "img", "aria-label": "Sound directions" });
  const fov = state.s?.hfov || 115;
  const a = (fov / 2) * Math.PI / 180;
  s.append(el("svg:path", { class: "fov", d: `M0 0 L${-100 * Math.sin(a)} ${-100 * Math.cos(a)} A100 100 0 0 1 ${100 * Math.sin(a)} ${-100 * Math.cos(a)} Z` }));
  for (const r of [33, 66, 100]) s.append(el("svg:circle", { class: "ring", r }));
  s.append(el("svg:line", { class: "ring", x1: -100, y1: 0, x2: 100, y2: 0, "stroke-dasharray": "2 3" }));
  for (const [t, x, y] of [["ahead", 0, -103], ["L", -106, 4], ["R", 106, 4], ["behind", 0, 109]]) s.append(el("svg:text", { x, y, "text-anchor": "middle" }, t));
  s.append(el("svg:circle", { r: 3, fill: "var(--accent)" }));
  els.blips = el("svg:g");
  s.append(els.blips);
  els.radar.replaceChildren(s);
}
function renderRadar(s) {
  if (!els.blips) return;
  const now = performance.now();
  const recent = state.events.filter(e => e.kind === "sound" && (Date.now() / 1000 - e.wall) < 6);
  const live = (s.live_sounds || []).map(x => ({ ...x, live: true }));
  const items = [...live, ...recent.map(e => ({ ...e.data, age: Date.now() / 1000 - e.wall }))];
  els.blips.replaceChildren(...items.flatMap(x => {
    const rad = x.bearing * Math.PI / 180;
    const r = Math.max(18, Math.min(96, 100 - (x.level_db + 60) * 1.4));
    const fade = x.live ? 1 : Math.max(0.15, 1 - x.age / 6);
    const color = soundColor(x.label, "var(--accent)");
    const size = x.live ? 6 : 4.5;
    const front = el("svg:circle", { cx: r * Math.sin(rad), cy: -r * Math.cos(rad), r: size, fill: color, opacity: fade });
    const ghost = el("svg:circle", { cx: r * Math.sin(rad), cy: r * Math.cos(rad), r: size, fill: "none", stroke: color, "stroke-dasharray": "2 2", opacity: fade * 0.6 });
    const title = el("svg:title", {}, `${x.label || "sound"} ${x.bearing > 0 ? "+" : ""}${x.bearing}° ${x.level_db} dB`);
    front.append(title);
    return [ghost, front];
  }));
  if (els.level) els.level.textContent = s.level_db != null ? `${s.level_db} dB` : "off";
}

// live view overlay: compass of live sounds along the top edge
function renderOverlay(s) {
  const o = els.overlay;
  if (!o) return;
  const kids = [];
  const hfov = s.hfov || 115;
  const toX = b => 500 + 500 * Math.tan(b * Math.PI / 180) / Math.tan(hfov / 2 * Math.PI / 180);
  for (const x of s.live_sounds || []) {
    const off = Math.abs(x.bearing) > hfov / 2;
    const px = off ? (x.bearing > 0 ? 985 : 15) : toX(x.bearing);
    const color = soundColor(x.label, "#7fb2ff");
    kids.push(el("svg:path", { d: `M${px - 9} 8 L${px + 9} 8 L${px} 22 Z`, fill: color, opacity: 0.9 }));
    kids.push(el("svg:text", { x: px, y: 36, "text-anchor": "middle", fill: "white", "font-size": 13, "paint-order": "stroke", stroke: "black", "stroke-width": 3 }, `${x.label === "unknown" ? "" : x.label} ${off ? (x.bearing > 0 ? "→" : "←") : ""}`));
  }
  o.replaceChildren(...kids);
}

// model view thumbnail with aim markers
function renderThumb(s) {
  if (!els.thumbImg) return;
  if (s.model_image_id && s.model_image_id !== state.modelId) {
    state.modelId = s.model_image_id;
    state.modelAt = Date.now();
    els.thumbImg.src = `/api/model.jpg?id=${s.model_image_id}`;
    els.thumbImg.hidden = false;
  }
  if (s.model_size) els.thumbSvg.setAttribute("viewBox", `0 0 ${s.model_size[0]} ${s.model_size[1]}`);
  els.thumbSvg.replaceChildren(...(s.markers || []).map(m => {
    const c = m.click ? "var(--accent)" : "var(--danger)";  // blue = menu click, red = aim
    return el("svg:g", {},
      el("svg:circle", { cx: m.x, cy: m.y, r: 14, fill: "none", stroke: c, "stroke-width": 3 }),
      el("svg:circle", { cx: m.x, cy: m.y, r: 2.5, fill: c }));
  }));
  if (els["seen-age"]) els["seen-age"].textContent = state.modelAt ? `${((Date.now() - state.modelAt) / 1000).toFixed(0)}s ago` : "nothing yet";
}

function renderState(s) {
  const rows = [
    ["Window", (s.active_window || "?").replace(/ \(64-bit\)$/, "")], ["Pitch", `${s.pitch}°`], ["Held", s.held],
    ["Acting", s.acting ? "yes" : "no"], ["Speaking", s.speaking ? "yes" : "no"],
    ["Last model call", `${s.last_call_ago}s ago`], ["Audio links", Object.values(s.links || {}).join(" / ") || "none"],
  ];
  if (els.state) els.state.replaceChildren(el("dl", { class: "kv" }, ...rows.flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, String(v))])));
  if (els.body) {
    const h = s.hud || {};
    const role = h.role && h.role !== "none" ? h.role : (h.role === "none" ? "between rounds" : "unknown");
    const rows = [
      ["Role", role], ["Health", h.hp ?? "?"], ["Clip", h.ammo == null ? "none" : `${Math.round(h.ammo * 100)}%`],
      ["Moving", s.walking.length ? s.walking.join("+") : "no"], ["Shooting", s.shooting ? "yes" : "no"],
      ["Instincts", s.instincts ? "on" : "off"], ["Where", s.where || "unknown"],
      ["Doing", s.doing || "nothing"], ["Knows", s.known || "nobody yet"],
    ];
    els.body.replaceChildren(el("dl", { class: "kv" }, ...rows.flatMap(([k, v]) => [el("dt", {}, k), el("dd", { class: k === "Role" ? `role-${h.role}` : "" }, String(v))])));
  }
}

function chips(s) {
  const set = (id, cls, text) => { const c = $(id); c.className = `chip ${cls}`; c.lastElementChild.textContent = text; };
  set("#chip-focus", s.paused ? "bad" : s.focused ? "ok" : "warn", s.paused ? "paused" : s.focused ? "game focused" : "not focused");
  const idle = s.last_call_ago;
  set("#chip-model", s.acting ? "live" : idle < 15 ? "ok" : "", s.acting ? "acting" : idle < 15 ? `thinking ${idle.toFixed(0)}s` : "idle");
  set("#chip-ears", s.listening ? (s.speaking ? "live" : "ok") : "warn", s.speaking ? "speaking" : s.listening ? "listening" : "no speech model");
  document.body.classList.toggle("paused", s.paused);
  $("#pause").textContent = s.paused ? "Resume input" : "Pause input";
  $("#pause").className = s.paused ? "suggested" : "danger";
}

// timeline -------------------------------------------------------------------------
function fmtTime(wall) { return new Date(wall * 1000).toLocaleTimeString([], { hour12: false, minute: "2-digit", second: "2-digit" }); }
function row(e) {
  return el("div", { class: `row k-${e.kind}` }, el("span", { class: "t" }, fmtTime(e.wall)),
    el("span", { class: "body" }, el("span", { class: "tag" }, LABEL[e.kind] || e.kind),
      e.kind === "heard" && e.data?.speakers?.length ? `${e.data.speakers.join(" or ")}: ${e.text}` : e.text));
}
function renderTimeline() {
  if (!els.timeline) return;
  const always = new Set(["said", "callout", "system", "hit", "status"]);
  const shown = state.events.filter(e => state.filters.has(e.kind) || always.has(e.kind)).slice(-300).reverse();
  els.timeline.replaceChildren(...shown.map(row));
}

const es = new EventSource("/api/events");
es.onmessage = m => {
  ({ events: state.events, lastId: state.lastId } = mergeEvents(state.events, JSON.parse(m.data), state.lastId));
  renderTimeline();
};

// polling --------------------------------------------------------------------------
async function poll() {
  try {
    const s = await (await fetch("/api/state")).json();
    state.s = s;
    chips(s); renderRadar(s); renderOverlay(s); renderThumb(s); renderState(s);
  } catch { /* server restarting */ }
}
mount();
setInterval(poll, 100);

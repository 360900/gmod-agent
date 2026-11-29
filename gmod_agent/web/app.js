"use strict";
const $ = (s, r = document) => r.querySelector(s);
const SVG = "http://www.w3.org/2000/svg";
const KINDS = ["note", "action", "intent", "sound", "heard", "said", "chat", "game", "instinct", "hit", "status", "system"];
const LABEL = { note: "goal", action: "actor", intent: "body", sound: "sound", heard: "heard", said: "said", chat: "chat", game: "round", instinct: "instinct", hit: "hit", status: "status", system: "system" };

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
// A settings control's text as the value to send: numbers as numbers, empty as null where the
// option means "automatic" then; undefined when the text is no number at all.
function settingValue(opt, raw) {
  if (opt.kind === "bool") return Boolean(raw);
  const text = String(raw ?? "").trim();
  if (text === "") return opt.nullable ? null : (opt.kind === "str" ? "" : undefined);
  if (opt.kind === "int" || opt.kind === "float") {
    const n = Number(text);
    return Number.isFinite(n) ? n : undefined;
  }
  return text;
}
// How an option's state reads in the panel.
function settingNote(opt) {
  const show = v => v === true ? "on" : v === false ? "off" : v == null || v === "" ? "automatic" : String(v);
  if (opt.live && opt.live_now) return opt.pending ? `now ${show(opt.value)}; next start ${show(opt.saved)}` : "";
  const note = opt.note || "applies on next start";
  return opt.pending ? `${note}: ${show(opt.saved)} (now ${show(opt.value)})` : note;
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

  els.thumbImg = el("img", { alt: "Last frame the actor saw" });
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

// settings -------------------------------------------------------------------------
const settingsPanel = { open: false, options: [], status: {} };
async function loadSettings() {
  try {
    const r = await fetch("/api/settings", { cache: "no-store" });
    renderSettings(await r.json());
  } catch { $("#settings-body").replaceChildren(el("div", { class: "empty" }, "The daemon isn't answering.")); }
}
async function saveSetting(opt, value, input) {
  if (value === undefined) {
    settingsPanel.status[opt.key] = { error: "must be a number" };
    return renderSettings();
  }
  settingsPanel.status[opt.key] = { busy: true };
  if (input) input.disabled = true;
  try {
    const r = await fetch("/api/settings", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ [opt.key]: value }) });
    const data = await r.json();
    if (!r.ok) settingsPanel.status[opt.key] = { error: data.errors?.[opt.key] || data.error || `error ${r.status}` };
    else settingsPanel.status[opt.key] = { done: data.applied.includes(opt.key) ? "applied" : "saved" };
    renderSettings(r.ok ? data : null);
  } catch {
    settingsPanel.status[opt.key] = { error: "the daemon isn't answering" };
    renderSettings();
  }
}
function settingControl(opt) {
  const id = `set-${opt.key}`;
  const value = opt.live && opt.live_now ? opt.value : opt.saved;
  if (opt.kind === "bool") {
    const box = el("input", { type: "checkbox", id, role: "switch" });
    box.checked = Boolean(value);
    box.onchange = () => saveSetting(opt, box.checked, box);
    return box;
  }
  const attrs = { id, type: opt.kind === "str" ? "text" : "number", autocomplete: "off", spellcheck: "false" };
  if (opt.kind === "int") attrs.step = 1;
  if (opt.kind === "float") attrs.step = "any";
  if (opt.min != null) attrs.min = opt.min;
  if (opt.max != null) attrs.max = opt.max;
  if (opt.nullable) attrs.placeholder = "automatic";
  if (opt.suggestions.length) attrs.list = `${id}-list`;
  const input = el("input", attrs);
  input.value = value ?? "";
  const send = () => {
    const v = settingValue(opt, input.value);
    if (v !== (value ?? (opt.nullable ? null : ""))) saveSetting(opt, v, input);
  };
  input.onchange = send;
  input.onkeydown = e => {
    if (e.key === "Enter") input.blur();
    if (e.key === "Escape") { input.value = value ?? ""; input.blur(); }
  };
  if (!opt.suggestions.length) return input;
  return el("span", { class: "with-list" }, input, el("datalist", { id: `${id}-list` }, ...opt.suggestions.map(v => el("option", { value: v }))));
}
function renderSettings(data) {
  if (data) {
    settingsPanel.options = data.options;
    $("#settings-file").textContent = data.file ? `Saved in ${data.file}` : "";
  }
  const focused = document.activeElement?.id;
  const groups = new Map();
  for (const opt of settingsPanel.options) {
    if (!groups.has(opt.group)) groups.set(opt.group, []);
    const st = settingsPanel.status[opt.key] || {};
    const note = settingNote(opt);
    const badge = opt.live && opt.live_now ? el("span", { class: "badge live", title: "Changes the running bot at once" }, "live")
      : el("span", { class: "badge", title: "Saved now, used from the next start" }, "next start");
    const status = st.error ? el("span", { class: "set-status bad", role: "alert" }, st.error)
      : st.busy ? el("span", { class: "set-status" }, "saving…")
      : st.done ? el("span", { class: "set-status ok" }, st.done === "applied" ? "applied" : "saved, applies on next start") : "";
    groups.get(opt.group).push(el("div", { class: `set-row kind-${opt.kind}` + (opt.pending ? " pending" : "") },
      el("label", { for: `set-${opt.key}`, class: "set-label" }, opt.label, " ", badge),
      settingControl(opt),
      el("div", { class: "set-help caption" }, opt.help, note ? el("span", { class: "set-note" }, note) : "", status)));
  }
  $("#settings-body").replaceChildren(...[...groups].map(([name, rows]) =>
    el("section", { class: "set-group" }, el("h3", {}, name), ...rows)));
  if (focused && $(`#${focused}`)) $(`#${focused}`).focus();
}
function toggleSettings(open = !settingsPanel.open) {
  settingsPanel.open = open;
  $("#settings").hidden = !open;
  $("#open-settings").setAttribute("aria-expanded", open);
  if (open) { settingsPanel.status = {}; loadSettings(); $("#close-settings").focus(); }
  else $("#open-settings").focus();
}
$("#open-settings").onclick = () => toggleSettings();
$("#close-settings").onclick = () => toggleSettings(false);
document.addEventListener("keydown", e => {
  if (e.key === "Escape" && settingsPanel.open && e.target.tagName !== "INPUT") toggleSettings(false);
});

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

// what the actor saw, with its marks
function renderThumb(s) {
  if (!els.thumbImg) return;
  if (s.actor_looks && s.actor_looks !== state.modelId) {
    state.modelId = s.actor_looks;
    state.modelAt = Date.now();
    els.thumbImg.src = `/api/actor.jpg?id=${s.actor_looks}`;
    els.thumbImg.hidden = false;
  }
  if (s.actor_size) els.thumbSvg.setAttribute("viewBox", `0 0 ${s.actor_size[0]} ${s.actor_size[1]}`);
  if (els["seen-age"]) els["seen-age"].textContent = state.modelAt ? `${((Date.now() - state.modelAt) / 1000).toFixed(0)}s ago` : "nothing yet";
}

function renderState(s) {
  const rows = [
    ["Window", (s.active_window || "?").replace(/ \(64-bit\)$/, "")], ["Pitch", `${s.pitch}°`], ["Held", s.held],
    ["Speaking", s.speaking ? "yes" : "no"],
    ["Actor", s.actor_on ? (s.actor_age == null ? "starting" : `${s.actor_age}s ago, ${s.actor_latency}s a look`) : "off"],
    ["Planner", s.planner_on ? `${s.planner_latency}s a turn` : "off (Claude Code missing)"],
    ["Audio links", Object.values(s.links || {}).join(" / ") || "none"],
  ];
  if (els.state) els.state.replaceChildren(el("dl", { class: "kv" }, ...rows.flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, String(v))])));
  if (els.body) {
    const h = s.hud || {};
    const role = h.role && h.role !== "none" ? h.role : (h.role === "none" ? "between rounds" : "unknown");
    const rows = [
      ["Role", role], ["Health", h.hp ?? "?"], ["Clip", h.ammo == null ? "none" : `${Math.round(h.ammo * 100)}%`],
      ["Moving", s.walking.length ? s.walking.join("+") : "no"], ["Shooting", s.shooting ? "yes" : "no"],
      ["Instincts", s.instincts ? "on" : "off"], ["Where", s.where || "unknown"],
      ["Goal", s.goal || "none yet"],
      ["Answer", s.answer ? `${s.answer.see} | go ${s.answer.go}, look ${s.answer.look}, shoot ${s.answer.shoot}, key ${s.answer.key}` : "none yet"],
      ["Doing", s.doing || "nothing"], ["Knows", s.known || "nobody yet"],
    ];
    els.body.replaceChildren(el("dl", { class: "kv" }, ...rows.flatMap(([k, v]) => [el("dt", {}, k), el("dd", { class: k === "Role" ? `role-${h.role}` : "" }, String(v))])));
  }
}

function chips(s) {
  const set = (id, cls, text) => { const c = $(id); c.className = `chip ${cls}`; c.lastElementChild.textContent = text; };
  set("#chip-focus", s.paused ? "bad" : s.focused ? "ok" : "warn", s.paused ? "paused" : s.focused ? "game focused" : "not focused");
  set("#chip-model", s.watch ? "warn" : s.acting ? "live" : s.actor_on ? "ok" : "", s.watch ? "watching only" : s.acting ? "playing" : s.actor_on ? "waiting" : "actor off");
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
  const always = new Set(["said", "system", "hit", "status"]);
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

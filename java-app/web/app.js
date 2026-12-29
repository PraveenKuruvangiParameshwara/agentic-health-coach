"use strict";
const $ = (id) => document.getElementById(id);
const METRICS = {sleep_score:"Sleep score",hours_asleep:"Hours asleep",hrv:"HRV (ms)",resting_hr:"Resting HR",
  readiness:"Readiness",steps:"Steps",activity_score:"Activity score",stress:"Stress",mindful_minutes:"Mindful minutes"};

// All DOM output uses textContent (never innerHTML) so API/LLM text cannot inject markup.
function el(tag, props = {}, ...kids) {
  const n = Object.assign(document.createElement(tag), props);
  kids.forEach((k) => n.append(k));
  return n;
}
async function api(path, opts) {
  let r;
  try { r = await fetch(path, opts); } catch { throw new Error("Cannot reach the Java UI server."); }
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.detail || `Request failed (${r.status})`);
  return data;
}
function banner(msg) { $("banner").hidden = !msg; $("banner").textContent = msg || ""; }
const user = () => $("user").value;

async function loadUsers() {
  const {users} = await api("/api/v1/users");
  users.forEach((u) => $("user").append(el("option", {value: u.user_id, textContent: `${u.user_id} — ${u.primary_goal.replace(/_/g, " ")}`})));
}
async function loadSummary() {
  const s = await api(`/api/v1/users/${encodeURIComponent(user())}/summary`);
  const items = [["Readiness", s.readiness], ["Sleep score", s.sleep_score], ["Hours asleep", s.hours_asleep],
    ["HRV (ms)", s.hrv_ms], ["Resting HR", s.resting_hr], ["Steps", s.steps.toLocaleString()], ["Stress", s.stress]];
  $("cards").replaceChildren(...items.map(([l, v]) => el("div", {className: "card"}, el("div", {className: "v", textContent: String(v)}), el("div", {className: "l", textContent: l}))));
  const a = s.stress_assessment;
  $("stress").replaceChildren(
    el("p", {}, el("span", {className: `lvl ${a.level}`, textContent: a.level.toUpperCase()}), ` 7-day stress ${a.stress_7d_avg}/100 · HRV ${a.hrv_today} ms (${a.hrv_vs_baseline_pct > 0 ? "+" : ""}${a.hrv_vs_baseline_pct}% vs 30-day baseline) · mindful ${a.mindful_min_7d}/70 min`),
    el("p", {textContent: "Suggested action: " + a.action}),
    el("p", {className: "muted", textContent: `As of ${s.as_of}`}));
}
async function loadChart() {
  const m = $("metric").value;
  const {points} = await api(`/api/v1/users/${encodeURIComponent(user())}/timeseries?metric=${m}&days=${$("days").value}`);
  const svg = $("chart"), W = 640, H = 220, P = 32, ns = "http://www.w3.org/2000/svg";
  svg.replaceChildren();
  if (points.length < 2) { $("chartNote").textContent = "Not enough data."; return; }
  const ys = points.map((p) => p.value), min = Math.min(...ys), max = Math.max(...ys), span = max - min || 1;
  const x = (i) => P + (i * (W - 2 * P)) / (points.length - 1), y = (v) => H - P - ((v - min) / span) * (H - 2 * P);
  const mk = (t, a) => { const n = document.createElementNS(ns, t); Object.entries(a).forEach(([k, v]) => n.setAttribute(k, v)); return n; };
  [min, (min + max) / 2, max].forEach((v) => {
    svg.append(mk("line", {x1: P, x2: W - P, y1: y(v), y2: y(v), stroke: "currentColor", "stroke-opacity": .12}));
    const t = mk("text", {x: 4, y: y(v) + 4, "font-size": 11, fill: "currentColor", "fill-opacity": .6}); t.textContent = v.toFixed(1); svg.append(t);
  });
  svg.append(mk("polyline", {fill: "none", stroke: "#6ea8fe", "stroke-width": 2.5, points: points.map((p, i) => `${x(i)},${y(p.value)}`).join(" ")}));
  const mean = ys.reduce((a, b) => a + b, 0) / ys.length;
  svg.append(mk("line", {x1: P, x2: W - P, y1: y(mean), y2: y(mean), stroke: "#f0b23c", "stroke-dasharray": "4 4"}));
  $("chartNote").textContent = `${METRICS[m]} · ${points[0].date} → ${points.at(-1).date} · mean ${mean.toFixed(1)} (dashed) · latest ${ys.at(-1)}`;
}
async function refresh() {
  try { banner(""); await Promise.all([loadSummary(), loadChart()]); }
  catch (e) { banner(e.message); }
}
$("kbForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    const {results} = await api(`/api/v1/knowledge/search?q=${encodeURIComponent($("kbQ").value)}`);
    $("kbOut").replaceChildren(...(results.length ? results.map((r) => el("div", {className: "hit"},
      el("div", {textContent: r.text}), el("small", {textContent: `[${r.id}] ${r.source}`}))) : [el("p", {className: "muted", textContent: "No relevant knowledge found."})]));
  } catch (err) { banner(err.message); }
});
$("chatForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const q = $("chatQ").value.trim(); if (!q) return;
  const log = $("chatLog"), btn = e.target.querySelector("button");
  log.append(el("div", {className: "msg u", textContent: q})); $("chatQ").value = ""; btn.disabled = true;
  try {
    const r = await api("/api/v1/chat", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({user_id: user(), message: q})});
    log.append(el("div", {className: "msg a", textContent: `${r.message}\n(agent: ${r.agent_used})`}));
  } catch (err) { log.append(el("div", {className: "msg a", textContent: err.message})); }
  btn.disabled = false; log.scrollTop = log.scrollHeight;
});
$("user").addEventListener("change", refresh); $("metric").addEventListener("change", () => loadChart().catch((e) => banner(e.message)));
$("days").addEventListener("change", () => loadChart().catch((e) => banner(e.message)));
Object.entries(METRICS).forEach(([k, v]) => $("metric").append(el("option", {value: k, textContent: v})));
loadUsers().then(refresh).catch((e) => banner(e.message));

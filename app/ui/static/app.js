/* =====================================================================
   UAV AI Rescue — Command Center (giao diện web, không cần build)
   - Dữ liệu thời gian thực: WebSocket /ws/ui (tự kết nối lại; nếu mất kết nối
     thì chuyển sang polling /api/status).
   - 8 trang: Dashboard, Live Monitoring, Victim Detection, Rescue Map,
     Rescue Missions, Flight History, AI Model Performance, System Settings.
   - Mọi chuỗi động đều qua esc() để chống chèn HTML (XSS).
   ===================================================================== */
"use strict";

// ------------------------------------------------------------------ tiện ích
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const num = (v, d = 1, dash = "—") => (v === null || v === undefined || Number.isNaN(Number(v)) ? dash : Number(v).toFixed(d));
const pct = (v, d = 0) => (v === null || v === undefined ? "—" : (Number(v) * 100).toFixed(d) + "%");
const fmtTime = (ts) => (ts ? new Date(ts * 1000).toLocaleTimeString("vi-VN") : "—");
const fmtDateTime = (ts) => (ts ? new Date(ts * 1000).toLocaleString("vi-VN") : "—");
const fmtDur = (s) => {
  if (s === null || s === undefined || s < 0) return "—";
  s = Math.round(s);
  return s >= 3600 ? `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m` : s >= 60 ? `${Math.floor(s / 60)}m ${s % 60}s` : `${s}s`;
};
const coord = (lat, lon) => (lat === null || lat === undefined ? "—" : `${Number(lat).toFixed(6)}, ${Number(lon).toFixed(6)}`);
const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
const store = {
  get(k, d) { try { const v = localStorage.getItem(k); return v === null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* bỏ qua */ } },
};

const STATUS_VI = { detected: "Mới phát hiện", confirmed: "Đã xác nhận", false_positive: "Báo nhầm", rescued: "Đã cứu" };
const STATUS_PILL = { detected: "orange", confirmed: "blue", false_positive: "", rescued: "green" };
const PRIO_VI = { low: "Thấp", medium: "Trung bình", high: "Cao", critical: "Khẩn cấp" };
const PRIO_PILL = { low: "", medium: "blue", high: "orange", critical: "red" };
const MISSION_VI = { created: "Đã tạo", en_route: "Đang bay tới", dropping: "Đang thả", delivered: "Đã thả", completed: "Hoàn thành", cancelled: "Đã hủy", failed: "Thất bại" };
const MISSION_PILL = { created: "", en_route: "blue", dropping: "orange", delivered: "green", completed: "green", cancelled: "", failed: "red" };
const MISSION_FLOW = ["created", "en_route", "dropping", "delivered", "completed"];
const LOC_METHOD_VI = { ground_projection: "Chiếu mặt đất", ground_projection_fused: "Chiếu mặt đất (gộp nhiều frame)", uav_footprint: "Vùng phủ UAV (kém chính xác)" };
const pill = (cls, text) => `<span class="pill ${cls || ""}">${esc(text)}</span>`;

// ------------------------------------------------------------------ trạng thái
const S = {
  page: "dashboard",
  state: null,          // live_state từ server
  stats: null,          // /api/stats (khi không có phiên hoạt động)
  alerts: [],           // mới nhất ở đầu
  victims: [],
  victimScope: "session",
  victimFilter: "all",
  missions: [],
  payloads: [],
  maxPayloadKg: 2,
  config: null,
  flightPath: [],
  flightPathSession: null,
  ws: "down",           // ok | poll | down
};
const activeSession = () => (S.state ? S.state.session_id : null);
const sessionActive = () => activeSession() !== null && activeSession() !== undefined;

// ------------------------------------------------------------------ toast / API
function toast(message, level = "info", ms = 4500) {
  const box = $("#toasts");
  if (!box) return;
  const el = document.createElement("div");
  el.className = `toast ${level}`;
  el.textContent = message;
  box.appendChild(el);
  while (box.children.length > 5) box.firstChild.remove();
  setTimeout(() => el.remove(), ms);
}

async function api(method, path, body, opts = {}) {
  try {
    const r = await fetch("/api" + path, {
      method,
      headers: body !== undefined ? { "Content-Type": "application/json" } : undefined,
      body: body !== undefined ? JSON.stringify(body) : undefined,
    });
    if (!r.ok) {
      let msg = `${r.status} ${r.statusText}`;
      try {
        const j = await r.json();
        msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail ?? j);
      } catch { /* không phải JSON */ }
      throw new Error(msg);
    }
    return (r.headers.get("content-type") || "").includes("json") ? await r.json() : r;
  } catch (e) {
    if (!opts.quiet) toast(e.message === "Failed to fetch" ? "Không kết nối được trung tâm chỉ huy" : e.message, "warning");
    throw e;
  }
}
const get = (p, o) => api("GET", p, undefined, o);

// ------------------------------------------------------------------ truyền dữ liệu
let socket = null, reconnectDelay = 1000, pollTimer = null, pingTimer = null;

function setWs(state) {
  S.ws = state;
  const el = $("#ws-state");
  if (!el) return;
  el.className = `ws-state ${state}`;
  el.textContent = state === "ok" ? "● REALTIME" : state === "poll" ? "● POLLING" : "● MẤT KẾT NỐI";
  el.title = { ok: "WebSocket đang hoạt động", poll: "WebSocket lỗi — đang cập nhật bằng polling", down: "Không kết nối được trung tâm chỉ huy" }[state];
}

function connectWs() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  try { socket = new WebSocket(`${proto}://${location.host}/ws/ui`); } catch { scheduleReconnect(); return; }
  socket.onopen = () => {
    reconnectDelay = 1000;
    setWs("ok");
    stopPolling();
    clearInterval(pingTimer);
    pingTimer = setInterval(() => { if (socket && socket.readyState === 1) socket.send("ping"); }, 10000);
  };
  socket.onmessage = (e) => { try { onMessage(JSON.parse(e.data)); } catch (err) { console.error("WS message lỗi", err); } };
  socket.onclose = () => { clearInterval(pingTimer); setWs("poll"); startPolling(); scheduleReconnect(); };
  socket.onerror = () => { try { socket.close(); } catch { /* đã đóng */ } };
}
function scheduleReconnect() {
  setTimeout(connectWs, reconnectDelay);
  reconnectDelay = Math.min(reconnectDelay * 1.7, 10000);
}
function startPolling() {
  if (pollTimer) return;
  const tick = async () => {
    try { S.state = await get("/status", { quiet: true }); onState(); } catch { if (S.ws !== "ok") setWs("down"); }
  };
  tick();
  pollTimer = setInterval(tick, 2000);
}
function stopPolling() { clearInterval(pollTimer); pollTimer = null; }

function onMessage(msg) {
  if (msg.type === "hello") {
    S.state = msg.state;
    S.alerts = (msg.alerts || []).slice().reverse().map((e) => ({ ts: e.ts, level: e.alert.level, message: e.alert.message, type: e.type }));
    onState();
    refreshAll();
  } else if (msg.type === "state") {
    S.state = msg.data;
    onState();
  } else if (msg.type === "pong") {
    /* heartbeat */
  } else {
    onEvent(msg);
  }
}

function onEvent(ev) {
  if (ev.alert) {
    S.alerts.unshift({ ts: ev.ts, level: ev.alert.level, message: ev.alert.message, type: ev.type });
    S.alerts.length = Math.min(S.alerts.length, 100);
    if (ev.alert.level !== "info" || ev.type === "victim_new") toast(ev.alert.message, ev.alert.level);
    if (ev.alert.level === "critical") showEmergency(ev.alert.message);
    renderAlertFeed();
  }
  switch (ev.type) {
    case "victim_new": case "victim_update": case "victim_reacquired":
      scheduleRefresh("victims"); break;
    case "mission":
      scheduleRefresh("missions"); scheduleRefresh("victims"); break;
    case "session":
      scheduleRefresh("sessions"); scheduleRefresh("victims"); scheduleRefresh("missions");
      if (ev.data && ev.data.action === "started") { S.flightPathSession = null; }
      break;
    default: break;
  }
}

const refreshQueue = new Set();
const flushRefresh = debounce(async () => {
  const kinds = Array.from(refreshQueue); refreshQueue.clear();
  for (const k of kinds) {
    try {
      if (k === "victims") await loadVictims();
      else if (k === "missions") await loadMissions();
      else if (k === "sessions") await loadStats();
    } catch { /* đã báo toast */ }
  }
  renderPage(false);
}, 300);
function scheduleRefresh(kind) { refreshQueue.add(kind); flushRefresh(); }

async function loadVictims() {
  const q = S.victimScope === "all" ? "?all_sessions=true" : "";
  S.victims = await get("/victims" + q, { quiet: true });
  const n = S.victims.filter((v) => v.status === "detected" || v.status === "confirmed").length;
  setBadge("nav-victims", n, n ? "red" : "");
}
async function loadMissions() {
  S.missions = await get("/missions", { quiet: true });
  const n = S.missions.filter((m) => ["created", "en_route", "dropping", "delivered"].includes(m.status)).length;
  setBadge("nav-missions", n);
}
async function loadStats() { S.stats = await get("/stats", { quiet: true }); }
async function loadFlightPath() {
  const sid = activeSession();
  if (S.flightPathSession === sid && S.flightPath.length) return;
  try { S.flightPath = await get("/flight-path", { quiet: true }); S.flightPathSession = sid; } catch { /* bỏ qua */ }
}
function setBadge(id, n, extra = "") {
  const el = $("#" + id);
  if (!el) return;
  el.textContent = n;
  el.classList.toggle("red", extra === "red");
}
async function refreshAll() {
  await Promise.allSettled([loadVictims(), loadMissions(), loadStats(), loadFlightPath()]);
  renderPage(false);
}

// ------------------------------------------------------------------ thanh trên cùng
function onState() {
  const st = S.state || {};
  const node = st.node || {};
  const perf = node.perf || {};
  const pose = st.pose || {};
  const active = sessionActive();
  const vstate = node.video && node.video.state;

  $("#session-label").textContent = active ? `Phiên #${st.session_id}` : "Chưa bắt đầu";
  const dot = $("#session-dot");
  dot.className = "dot" + (active ? (vstate === "paused" ? " paused" : " on") : "");
  $("#btn-start").classList.toggle("hidden", !!active);
  $("#btn-stop").classList.toggle("hidden", !active);

  const link = $("#tm-link");
  link.textContent = st.node_connected ? `${Math.round(st.link_quality || 0)}%` : "NGẮT";
  link.style.color = st.node_connected ? "" : "var(--red)";
  $("#tm-battery").textContent = active && pose.battery_pct !== undefined ? `${num(pose.battery_pct, 0)}%` : "—";
  $("#tm-alt").textContent = active && pose.altitude_m !== undefined ? `${num(pose.altitude_m, 0)} m` : "—";
  $("#tm-fps").textContent = active && perf.fps ? num(perf.fps, 1) : "—";
  const lat = perf.latency_ms && perf.latency_ms.total;
  $("#tm-lat").textContent = active && lat ? `${num(lat, 0)} ms` : "—";
  const det = node.detector;
  $("#tm-backend").textContent = det ? det.backend.toUpperCase() : "—";

  const sim = $("#sim-flag");
  const isSim = pose.is_simulated !== false;
  sim.textContent = isSim ? "● DỮ LIỆU GPS MÔ PHỎNG" : "● GPS TỪ UAV";
  sim.style.color = isSim ? "" : "var(--green)";

  // dải cảnh báo của phiên (vd đang dùng HOG thay vì YOLO, thiếu UAV...)
  const warns = [...(st.warnings || [])];
  if (node.last_error) warns.push(node.last_error);
  if (node.video && node.video.error) warns.push("Video: " + node.video.error);
  const strip = $("#warn-strip");
  strip.classList.toggle("hidden", warns.length === 0);
  strip.innerHTML = Array.from(new Set(warns)).map((w) => `<div>⚠ ${esc(w)}</div>`).join("");

  if (active) loadFlightPath();
  updatePage();
}

function showEmergency(text) {
  $("#emergency-text").textContent = text;
  const box = $("#emergency");
  box.classList.remove("hidden");
  box.style.animation = "none"; void box.offsetWidth; box.style.animation = "";
}

// ------------------------------------------------------------------ điều hướng
const pages = {};   // name → { render(el), update?() }
function showPage(name) {
  if (!pages[name]) name = "dashboard";
  S.page = name;
  store.set("page", name);
  refreshAll();   // dữ liệu mới nhất cho trang vừa mở
  $$("#nav a").forEach((a) => a.classList.toggle("active", a.dataset.page === name));
  $$(".page").forEach((p) => {
    const isCur = p.id === "page-" + name;
    p.classList.toggle("hidden", !isCur);
    if (!isCur) { p.innerHTML = ""; }    // giải phóng luồng video / bản đồ của trang cũ
  });
  renderPage(true);
}
function destroyMaps() {
  mapViews.forEach((m) => { try { m.destroy(); } catch { /* đã hủy */ } });
  mapViews.length = 0;
}
function renderPage(force) {
  const el = $("#page-" + S.page);
  if (!el || !pages[S.page]) return;
  // Trang có video/bản đồ trực tiếp: chỉ cập nhật phần tử, không dựng lại (tránh nối lại luồng MJPEG)
  if (!force && pages[S.page].noRedraw) { updatePage(); return; }
  // Không vẽ lại khi người dùng đang gõ / chọn trong ô nhập (tránh mất dữ liệu đang nhập)
  const ae = document.activeElement;
  if (!force && ae && el.contains(ae) && /^(INPUT|SELECT|TEXTAREA)$/.test(ae.tagName) && !pages[S.page].alwaysRedraw) return;
  destroyMaps();
  pages[S.page].render(el);
  updatePage();
}
function updatePage() {
  const p = pages[S.page];
  if (p && p.update) p.update();
  mapViews.forEach((m) => m.update());
}

// ------------------------------------------------------------------ thành phần dùng chung
function kpi(id, cls, label, val, sub) {
  return `<div class="panel kpi ${cls}"><div class="label">${esc(label)}</div><div class="k-val" id="${id}">${esc(val)}</div><div class="k-sub" id="${id}-sub">${esc(sub || "")}</div></div>`;
}
function videoPanel(withControls) {
  return `<div class="panel">
    <div class="panel-head"><h3>Video UAV</h3><span class="spacer"></span><span id="vid-meta" class="small muted mono"></span></div>
    <div class="video-wrap"><img id="vid" alt="Luồng video UAV" src="/api/video/stream"><span class="video-tag" id="vid-tag">NO SIGNAL</span></div>
    ${withControls ? `<div class="video-controls">
      <button class="btn small" data-act="play">▶ Phát</button>
      <button class="btn small" data-act="pause">❚❚ Tạm dừng</button>
      <span class="spacer"></span><span class="small muted" id="vid-state"></span></div>` : ""}
  </div>`;
}
function bindVideoControls(root) {
  $$("[data-act]", root).forEach((b) => b.addEventListener("click", async () => {
    try { await api("POST", `/video/${b.dataset.act}`); } catch { /* toast */ }
  }));
}
function updateVideoMeta() {
  const node = (S.state && S.state.node) || {};
  const v = node.video || {};
  const tag = $("#vid-tag");
  if (tag) {
    const live = sessionActive() && v.state === "connected";
    tag.className = "video-tag" + (live ? " live" : "");
    tag.textContent = !sessionActive() ? "NO SIGNAL" : live ? "● LIVE" : String(v.state || "—").toUpperCase();
  }
  const meta = $("#vid-meta");
  if (meta) meta.textContent = v.width ? `${v.width}×${v.height} · ${num(v.fps, 0)} fps · frame ${v.frame_index}${v.frame_count ? "/" + v.frame_count : ""}` : "";
  const vs = $("#vid-state");
  if (vs) vs.textContent = v.state ? `Nguồn: ${v.state}${v.dropped_frames ? ` · bỏ ${v.dropped_frames} frame` : ""}` : "";
}
function latencyBars(lat) {
  const rows = [["Tiền xử lý", "preprocess", "var(--purple)"], ["Suy luận AI", "inference", "var(--blue)"], ["Tracking", "tracking", "var(--green)"], ["Định vị", "localization", "var(--orange)"]];
  const max = Math.max(1, ...rows.map((r) => (lat && lat[r[1]]) || 0));
  return `<div class="lat-bars">${rows.map(([name, key, color]) => {
    const v = (lat && lat[key]) || 0;
    return `<div class="lat-row"><span>${name}</span><div class="bar"><i style="width:${(v / max) * 100}%;background:${color}"></i></div><span class="mono right">${num(v, 1)} ms</span></div>`;
  }).join("")}
  <div class="lat-row"><b>Tổng</b><span></span><span class="mono right"><b>${num(lat && lat.total, 1)} ms</b></span></div>
  <div class="small dim">p95: ${num(lat && lat.total_p95, 1)} ms</div></div>`;
}
function renderAlertFeed() {
  const el = $("#alert-feed");
  if (!el) return;
  el.innerHTML = S.alerts.length
    ? S.alerts.slice(0, 40).map((a) => `<div class="feed-item ${esc(a.level)}"><span class="t">${fmtTime(a.ts)}</span><span>${esc(a.message)}</span></div>`).join("")
    : `<div class="empty">Chưa có cảnh báo</div>`;
}
function victimColor(v) {
  if (v.status === "false_positive") return "#5d6b7d";
  if (v.status === "rescued") return "#33d17a";
  if (v.priority === "critical" || v.priority === "high") return "#ff4d57";
  if (v.status === "confirmed") return "#3d9cff";
  return "#ffa53d";
}
function confBar(c) { return `<span class="conf-bar"><i style="width:${Math.round((c || 0) * 100)}%"></i></span>${pct(c)}`; }
function snapshotImg(v, cls = "thumb") {
  return v.snapshot_path ? `<img class="${cls}" loading="lazy" alt="Ảnh nạn nhân #${v.id}" src="/api/victims/${v.id}/snapshot?t=${Math.floor(v.last_seen || 0)}" onerror="this.style.visibility='hidden'">` : `<div class="${cls}"></div>`;
}
function currentStats() {
  const s = S.state && S.state.stats;
  return s || S.stats || { victims: {}, missions: {} };
}

// ------------------------------------------------------------------ bản đồ (Leaflet / canvas)
const mapViews = [];
function createMap(container, opts = {}) {
  const view = window.L ? createLeafletMap(container, opts) : createCanvasMap(container, opts);
  mapViews.push(view);
  return view;
}
function mapData() {
  const pose = S.state && S.state.pose;
  const live = new Set(((S.state && S.state.live_victims) || []).map((v) => v.victim_id));
  const victims = S.victims.filter((v) => v.est_lat !== null && v.status !== "false_positive").map((v) => ({ ...v, live: live.has(v.id) }));
  return { pose: sessionActive() ? pose : null, path: S.flightPath || [], victims };
}
const mapSig = (d) => JSON.stringify([d.victims.map((v) => [v.id, v.status, v.priority, v.est_lat, v.est_lon, v.verified_lat, v.live]), d.path.length]);

function createLeafletMap(container, opts) {
  const L = window.L;
  const map = L.map(container, { zoomControl: true, attributionControl: true }).setView([16.4637, 107.5909], 17);
  const tiles = L.tileLayer("https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png", { maxZoom: 20, subdomains: "abcd", attribution: "© OpenStreetMap · © CARTO" }).addTo(map);
  let offlineNote = null;
  tiles.on("tileerror", () => {
    if (offlineNote) return;
    offlineNote = document.createElement("div");
    offlineNote.className = "map-offline";
    offlineNote.textContent = "Không tải được nền bản đồ (offline) — vị trí vẫn hiển thị chính xác";
    container.appendChild(offlineNote);
  });
  const pathLine = L.polyline([], { color: "#3d9cff", weight: 2, opacity: 0.6, dashArray: "6 6" }).addTo(map);
  const victimLayer = L.layerGroup().addTo(map);
  let uav = null, fitted = false, lastSig = "";
  return {
    kind: "leaflet", map,
    fit() {
      const pts = [];
      const d = mapData();
      d.victims.forEach((v) => pts.push([v.est_lat, v.est_lon]));
      if (d.pose) pts.push([d.pose.lat, d.pose.lon]);
      d.path.forEach((p) => pts.push(p));
      if (pts.length) { map.fitBounds(L.latLngBounds(pts).pad(0.15), { maxZoom: 19 }); fitted = true; }
    },
    update() {
      const d = mapData();
      if (d.pose) {
        const icon = L.divIcon({ className: "", html: `<div class="uav-icon" style="transform:rotate(${d.pose.heading_deg || 0}deg)">▲</div>`, iconSize: [22, 22], iconAnchor: [11, 11] });
        if (!uav) uav = L.marker([d.pose.lat, d.pose.lon], { icon, zIndexOffset: 1000 }).addTo(map).bindTooltip("UAV (vị trí UAV, không phải nạn nhân)");
        else { uav.setLatLng([d.pose.lat, d.pose.lon]); uav.setIcon(icon); }
      } else if (uav) { map.removeLayer(uav); uav = null; }
      const sig = mapSig(d);
      if (sig !== lastSig) {
        lastSig = sig;
        pathLine.setLatLngs(d.path);
        victimLayer.clearLayers();
        d.victims.forEach((v) => {
          const c = victimColor(v);
          L.circle([v.est_lat, v.est_lon], { radius: Math.max(v.est_uncertainty_m || 3, 1), color: c, weight: 1, fillOpacity: 0.08, interactive: false }).addTo(victimLayer);
          L.circleMarker([v.est_lat, v.est_lon], { radius: v.live ? 9 : 7, color: "#fff", weight: v.live ? 2 : 1, fillColor: c, fillOpacity: 0.95 })
            .addTo(victimLayer).bindTooltip(`Nạn nhân #${v.id} · ƯỚC LƯỢNG ±${num(v.est_uncertainty_m, 1)} m`).on("click", () => openVictim(v.id));
          if (v.verified_lat !== null && v.verified_lat !== undefined) {
            L.circleMarker([v.verified_lat, v.verified_lon], { radius: 6, color: "#33d17a", weight: 3, fillColor: "#0a0e14", fillOpacity: 1 })
              .addTo(victimLayer).bindTooltip(`Nạn nhân #${v.id} · ĐÃ XÁC MINH`).on("click", () => openVictim(v.id));
          }
        });
      }
      if (!fitted) this.fit();
    },
    destroy() { map.remove(); },
  };
}

function createCanvasMap(container, opts) {
  // Bản đồ dự phòng khi không tải được Leaflet (không có Internet): vẽ trực tiếp bằng canvas.
  const canvas = document.createElement("canvas");
  container.appendChild(canvas);
  const note = document.createElement("div");
  note.className = "map-offline";
  note.textContent = "Bản đồ offline (canvas) — lưới 10 m";
  container.appendChild(note);
  let hits = [];
  const ctx = canvas.getContext("2d");
  function draw() {
    const dpr = window.devicePixelRatio || 1;
    const w = container.clientWidth, h = container.clientHeight;
    if (!w || !h) return;
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) { canvas.width = w * dpr; canvas.height = h * dpr; }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#0b1118"; ctx.fillRect(0, 0, w, h);
    const d = mapData();
    const pts = d.victims.map((v) => [v.est_lat, v.est_lon]).concat(d.path);
    if (d.pose) pts.push([d.pose.lat, d.pose.lon]);
    hits = [];
    if (!pts.length) {
      ctx.fillStyle = "#5d6b7d"; ctx.font = "13px sans-serif"; ctx.textAlign = "center";
      ctx.fillText("Chưa có dữ liệu vị trí — hãy bắt đầu phiên trinh sát", w / 2, h / 2);
      return;
    }
    const lat0 = pts.reduce((a, p) => a + p[0], 0) / pts.length, lon0 = pts.reduce((a, p) => a + p[1], 0) / pts.length;
    const kx = 111320 * Math.cos((lat0 * Math.PI) / 180), ky = 110540;
    const xy = (lat, lon) => [(lon - lon0) * kx, -(lat - lat0) * ky];   // mét, y hướng xuống
    const m = pts.map((p) => xy(p[0], p[1]));
    const minX = Math.min(...m.map((p) => p[0])) - 8, maxX = Math.max(...m.map((p) => p[0])) + 8;
    const minY = Math.min(...m.map((p) => p[1])) - 8, maxY = Math.max(...m.map((p) => p[1])) + 8;
    const scale = Math.min((w - 40) / (maxX - minX), (h - 40) / (maxY - minY));
    const ox = (w - (maxX - minX) * scale) / 2 - minX * scale, oy = (h - (maxY - minY) * scale) / 2 - minY * scale;
    const P = (lat, lon) => { const [x, y] = xy(lat, lon); return [x * scale + ox, y * scale + oy]; };
    // lưới 10 m
    ctx.strokeStyle = "rgba(120,140,170,.12)"; ctx.lineWidth = 1;
    for (let x = Math.ceil(minX / 10) * 10; x <= maxX; x += 10) { ctx.beginPath(); ctx.moveTo(x * scale + ox, 0); ctx.lineTo(x * scale + ox, h); ctx.stroke(); }
    for (let y = Math.ceil(minY / 10) * 10; y <= maxY; y += 10) { ctx.beginPath(); ctx.moveTo(0, y * scale + oy); ctx.lineTo(w, y * scale + oy); ctx.stroke(); }
    if (d.path.length > 1) {
      ctx.strokeStyle = "rgba(61,156,255,.55)"; ctx.setLineDash([6, 6]); ctx.lineWidth = 2; ctx.beginPath();
      d.path.forEach((p, i) => { const [x, y] = P(p[0], p[1]); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
      ctx.stroke(); ctx.setLineDash([]);
    }
    d.victims.forEach((v) => {
      const [x, y] = P(v.est_lat, v.est_lon), c = victimColor(v);
      const r = Math.max((v.est_uncertainty_m || 3) * scale, 4);
      ctx.fillStyle = c + "22"; ctx.strokeStyle = c + "88"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fill(); ctx.stroke();
      ctx.fillStyle = c; ctx.strokeStyle = "#fff"; ctx.lineWidth = v.live ? 2 : 1;
      ctx.beginPath(); ctx.arc(x, y, v.live ? 8 : 6, 0, 7); ctx.fill(); ctx.stroke();
      ctx.fillStyle = "#e3e9f1"; ctx.font = "11px sans-serif"; ctx.textAlign = "left"; ctx.fillText("#" + v.id, x + 10, y + 4);
      hits.push({ x, y, id: v.id });
      if (v.verified_lat !== null && v.verified_lat !== undefined) {
        const [vx, vy] = P(v.verified_lat, v.verified_lon);
        ctx.strokeStyle = "#33d17a"; ctx.lineWidth = 3; ctx.beginPath(); ctx.arc(vx, vy, 5, 0, 7); ctx.stroke();
        hits.push({ x: vx, y: vy, id: v.id });
      }
    });
    if (d.pose) {
      const [x, y] = P(d.pose.lat, d.pose.lon);
      ctx.save(); ctx.translate(x, y); ctx.rotate(((d.pose.heading_deg || 0) * Math.PI) / 180);
      ctx.fillStyle = "#3d9cff"; ctx.shadowColor = "#3d9cff"; ctx.shadowBlur = 10;
      ctx.beginPath(); ctx.moveTo(0, -11); ctx.lineTo(8, 9); ctx.lineTo(0, 5); ctx.lineTo(-8, 9); ctx.closePath(); ctx.fill();
      ctx.restore();
    }
  }
  canvas.addEventListener("click", (e) => {
    const r = canvas.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    const hit = hits.find((p) => Math.hypot(p.x - x, p.y - y) < 14);
    if (hit) openVictim(hit.id);
  });
  const ro = new ResizeObserver(draw);
  ro.observe(container);
  return { kind: "canvas", fit() { draw(); }, update: draw, destroy() { ro.disconnect(); } };
}
function mapLegend() {
  return `<div class="map-legend">
    <span><i style="background:#3d9cff"></i>UAV (▲ hướng bay)</span>
    <span><i style="background:#ffa53d"></i>Mới phát hiện</span><span><i style="background:#3d9cff"></i>Đã xác nhận</span>
    <span><i style="background:#ff4d57"></i>Ưu tiên cao</span><span><i style="background:#33d17a"></i>Đã cứu</span>
    <span><i style="background:transparent;border:3px solid #33d17a;width:6px;height:6px"></i>Tọa độ đã xác minh</span>
    <span class="dim">Vòng mờ = bán kính sai số của tọa độ ƯỚC LƯỢNG</span></div>`;
}

// ================================================================== TRANG 1: Dashboard
pages.dashboard = {
  noRedraw: true,
  render(el) {
    el.innerHTML = `
      <div class="page-head"><div><h2>Tổng quan trinh sát</h2><p class="muted small">Theo dõi thời gian thực toàn bộ phiên bay và nhiệm vụ cứu hộ</p></div></div>
      <div class="grid g-kpi">
        ${kpi("k-total", "blue", "Nạn nhân phát hiện", "0", "")}
        ${kpi("k-urgent", "red", "Cần ưu tiên", "0", "mức cao / khẩn cấp")}
        ${kpi("k-live", "orange", "Đang theo dõi", "0", "trong khung hình")}
        ${kpi("k-missions", "blue", "Nhiệm vụ đang chạy", "0", "")}
        ${kpi("k-rescued", "green", "Đã cứu", "0", "")}
        ${kpi("k-conf", "", "Độ tin cậy AI TB", "—", "trung bình độ tin cậy tốt nhất")}
      </div>
      <div class="grid g-main">
        ${videoPanel(false)}
        <div class="stack">
          <div class="panel"><div class="panel-head"><h3>Nạn nhân đang theo dõi</h3></div><div id="live-list" class="stack" style="gap:8px"></div></div>
          <div class="panel"><div class="panel-head"><h3>Hiệu năng AI (đo thực tế)</h3></div><div id="dash-perf"></div></div>
        </div>
      </div>
      <div class="grid g-2">
        <div class="panel"><div class="panel-head"><h3>Bản đồ tác chiến</h3><span class="spacer"></span><a data-go="map" class="small">Mở rộng →</a></div><div id="dash-map" class="map mini"></div></div>
        <div class="panel"><div class="panel-head"><h3>Cảnh báo &amp; sự kiện</h3></div><div class="feed" id="alert-feed"></div></div>
      </div>
      <div class="panel"><div class="panel-head"><h3>Trạng thái UAV</h3></div><div id="uav-status"></div></div>`;
    $$("[data-go]", el).forEach((a) => a.addEventListener("click", () => showPage(a.dataset.go)));
    createMap($("#dash-map", el), {});
    renderAlertFeed();
  },
  update() {
    const st = S.state || {}, node = st.node || {}, stats = currentStats();
    const set = (id, v, sub) => { const e = $("#" + id); if (e) e.textContent = v; if (sub !== undefined) { const s = $("#" + id + "-sub"); if (s) s.textContent = sub; } };
    const v = stats.victims || {}, m = stats.missions || {};
    set("k-total", v.total || 0, `${v.detected || 0} mới · ${v.confirmed || 0} đã xác nhận`);
    set("k-urgent", v.urgent || 0);
    set("k-live", (st.live_victims || []).length);
    set("k-missions", m.active || 0, `${m.completed || 0} hoàn thành`);
    set("k-rescued", v.rescued || 0);
    set("k-conf", v.avg_conf ? pct(v.avg_conf) : "—");
    updateVideoMeta();
    const live = $("#live-list");
    if (live) {
      const lv = st.live_victims || [];
      live.innerHTML = lv.length ? lv.map((x) => `<div class="live-card ${x.priority_flag ? "prio" : ""}" data-vid="${x.victim_id}">
          <span class="id">#${x.victim_id}</span><div style="flex:1"><div>${confBar(x.confidence)}</div>
          <div class="small muted mono">${coord(x.est_lat, x.est_lon)} · ±${num(x.uncertainty_m, 1)} m</div></div></div>`).join("")
        : `<div class="empty">${sessionActive() ? "Chưa thấy ai trong khung hình" : "Bắt đầu phiên để nhận video từ UAV"}</div>`;
      $$("[data-vid]", live).forEach((c) => c.addEventListener("click", () => openVictim(+c.dataset.vid)));
    }
    const dp = $("#dash-perf");
    if (dp) {
      const p = node.perf || {};
      dp.innerHTML = `<div class="row" style="gap:24px;margin-bottom:10px">
        <div><div class="label">FPS</div><div class="mono" style="font-size:22px;font-weight:700">${p.fps ? num(p.fps, 1) : "—"}</div></div>
        <div><div class="label">Độ trễ</div><div class="mono" style="font-size:22px;font-weight:700">${p.latency_ms ? num(p.latency_ms.total, 0) + " ms" : "—"}</div></div>
        <div><div class="label">Backend</div><div class="mono" style="font-size:14px;font-weight:700;margin-top:6px">${node.detector ? esc(node.detector.backend) + " · " + esc(node.detector.device) : "—"}</div></div></div>
        ${node.detector && !node.detector.is_ai_model ? `<div class="note orange" style="margin-bottom:8px">Đang dùng backend KHÔNG phải mô hình học sâu (${esc(node.detector.backend)}).</div>` : ""}
        ${latencyBars(p.latency_ms)}`;
    }
    const us = $("#uav-status");
    if (us) {
      const pose = st.pose;
      us.innerHTML = pose ? `<dl class="kv" style="grid-template-columns:repeat(4,auto 1fr)">
        <dt>Vị trí UAV</dt><dd>${coord(pose.lat, pose.lon)}</dd><dt>Độ cao</dt><dd>${num(pose.altitude_m, 0)} m</dd>
        <dt>Hướng</dt><dd>${num(pose.heading_deg, 0)}°</dd><dt>Tốc độ</dt><dd>${num(pose.speed_mps, 1)} m/s</dd>
        <dt>Pin</dt><dd>${num(pose.battery_pct, 0)}%</dd><dt>Liên kết</dt><dd>${st.node_connected ? "Tốt " + Math.round(st.link_quality || 0) + "%" : "NGẮT"}</dd>
        <dt>Nguồn dữ liệu</dt><dd>${pose.is_simulated ? "MÔ PHỎNG" : "GPS thật"}</dd><dt>Chế độ</dt><dd>${esc(st.node_mode)}</dd></dl>`
        : `<div class="empty">UAV chưa gửi dữ liệu</div>`;
    }
  },
};

// ================================================================== TRANG 2: Live Monitoring
const PRE_SPEC = [
  { key: "resize", label: "Resize (giảm kích thước → tăng FPS)", params: [["max_side", "Cạnh dài", 160, 1920, 80, 0]] },
  { key: "denoise", label: "Giảm nhiễu", select: ["denoise_method", ["gaussian", "bilateral", "nlm"]], params: [["denoise_strength", "Cường độ", 1, 15, 2, 0]] },
  { key: "brightness_contrast", label: "Độ sáng / tương phản", params: [["contrast_alpha", "Tương phản", 0.5, 2, 0.05, 2], ["brightness_beta", "Độ sáng", -100, 100, 5, 0]] },
  { key: "gamma", label: "Gamma (làm sáng vùng tối)", params: [["gamma", "Gamma", 0.3, 3, 0.05, 2]] },
  { key: "clahe", label: "CLAHE (tăng tương phản cục bộ)", params: [["clahe_clip_limit", "Clip limit", 0.5, 6, 0.5, 1], ["clahe_tile_grid", "Tile grid", 2, 16, 1, 0]] },
  { key: "sharpen", label: "Làm nét nhẹ", params: [["sharpen_amount", "Mức độ", 0, 2, 0.1, 1]] },
];
let preCfg = {};     // cấu hình tiền xử lý đang chỉnh trên giao diện
const pushConfigDebounced = debounce(async (payload) => {
  try {
    const r = await api("PUT", "/config", payload);
    if (!r.applied_live && sessionActive()) toast("UAV chưa nhận lệnh — sẽ áp dụng ở phiên kế tiếp", "warning");
  } catch { /* toast */ }
}, 350);

function sliderRow(id, label, min, max, step, value, dec) {
  return `<div class="slider-row"><span class="small muted">${esc(label)}</span>
    <input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${value}" data-dec="${dec}">
    <span class="val" id="${id}-v">${Number(value).toFixed(dec)}</span></div>`;
}

pages.live = {
  noRedraw: true,
  render(el) {
    const node = (S.state && S.state.node) || {};
    const conf = node.conf_threshold ?? (S.config && S.config.runtime.conf_threshold) ?? 0.35;
    const iou = node.iou_threshold ?? (S.config && S.config.runtime.iou_threshold) ?? 0.5;
    const skip = node.frame_skip ?? (S.config && S.config.runtime.frame_skip) ?? 1;
    preCfg = { ...((S.config && S.config.preprocessing_defaults) || {}), ...(node.preprocessing || (S.config && S.config.runtime.preprocessing) || {}) };
    el.innerHTML = `
      <div class="page-head"><div><h2>Giám sát trực tiếp</h2><p class="muted small">Video UAV đã qua tiền xử lý OpenCV và phát hiện bằng AI. Thay đổi áp dụng ngay cho phiên đang chạy.</p></div></div>
      <div class="grid g-main">
        ${videoPanel(true)}
        <div class="stack">
          <div class="panel"><div class="panel-head"><h3>Ngưỡng phát hiện</h3></div>
            ${sliderRow("p-conf", "Confidence", 0.05, 0.95, 0.01, conf, 2)}
            ${sliderRow("p-iou", "IoU (NMS)", 0.1, 0.9, 0.01, iou, 2)}
            ${sliderRow("p-skip", "Xử lý 1/N frame", 1, 10, 1, skip, 0)}
            <div class="note">Confidence thấp → bắt được nhiều người hơn nhưng dễ báo nhầm. Tăng "1/N frame" để giảm tải trên máy yếu.</div></div>
          <div class="panel"><div class="panel-head"><h3>Độ trễ từng giai đoạn</h3></div><div id="live-lat"></div></div>
          <div class="panel"><div class="panel-head"><h3>Detector</h3></div><div id="live-det"></div></div>
        </div>
      </div>
      <div class="panel"><div class="panel-head"><h3>Tiền xử lý hình ảnh (OpenCV)</h3><span class="spacer"></span><span class="small dim">Chỉ bật khi cần — lọc quá mạnh có thể làm mất đặc điểm người</span></div>
        <div class="grid g-3" id="pre-grid">${PRE_SPEC.map(preBlock).join("")}</div></div>`;
    bindVideoControls(el);
    const sendThr = () => pushConfigDebounced({
      conf_threshold: +$("#p-conf").value, iou_threshold: +$("#p-iou").value, frame_skip: +$("#p-skip").value,
    });
    ["p-conf", "p-iou", "p-skip"].forEach((id) => $("#" + id).addEventListener("input", (e) => {
      $("#" + id + "-v").textContent = (+e.target.value).toFixed(+e.target.dataset.dec);
      sendThr();
    }));
    bindPreprocessing(el);
  },
  update() {
    updateVideoMeta();
    const node = (S.state && S.state.node) || {};
    const lat = $("#live-lat");
    if (lat) lat.innerHTML = latencyBars(node.perf && node.perf.latency_ms);
    const d = $("#live-det");
    if (d) {
      const det = node.detector;
      d.innerHTML = det ? `<dl class="kv"><dt>Backend</dt><dd>${esc(det.backend)} ${det.is_ai_model ? "" : "(không phải AI)"}</dd><dt>Model</dt><dd>${esc(det.model_name)}</dd>
        <dt>Thiết bị</dt><dd>${esc(det.device)}</dd><dt>FPS xử lý</dt><dd>${num(node.perf && node.perf.fps, 1)}</dd><dt>Frame đã xử lý</dt><dd>${(node.perf && node.perf.frames) || 0}</dd></dl>
        ${det.warning ? `<div class="note orange" style="margin-top:8px">${esc(det.warning)}</div>` : ""}` : `<div class="empty">Chưa có phiên</div>`;
    }
  },
};

function preBlock(spec) {
  const on = !!preCfg[spec.key + "_enabled"];
  const params = spec.params.map(([k, label, min, max, step, dec]) => sliderRow("pre-" + k, label, min, max, step, preCfg[k] ?? min, dec)).join("");
  const select = spec.select ? `<select id="pre-${spec.select[0]}">${spec.select[1].map((o) => `<option ${preCfg[spec.select[0]] === o ? "selected" : ""}>${o}</option>`).join("")}</select>` : "";
  return `<div class="filter-block ${on ? "on" : ""}" data-pre="${spec.key}">
    <label class="toggle"><input type="checkbox" id="pre-${spec.key}_enabled" ${on ? "checked" : ""}> <b>${esc(spec.label)}</b></label>${select}${params}</div>`;
}
function bindPreprocessing(root) {
  const collect = () => {
    const cfg = {};
    PRE_SPEC.forEach((spec) => {
      cfg[spec.key + "_enabled"] = $("#pre-" + spec.key + "_enabled").checked;
      spec.params.forEach(([k]) => { cfg[k] = +$("#pre-" + k).value; });
      if (spec.select) cfg[spec.select[0]] = $("#pre-" + spec.select[0]).value;
    });
    return cfg;
  };
  $$("#pre-grid input, #pre-grid select", root).forEach((inp) => inp.addEventListener("input", () => {
    if (inp.type === "range") $("#" + inp.id + "-v").textContent = (+inp.value).toFixed(+inp.dataset.dec);
    $$(".filter-block", root).forEach((b) => b.classList.toggle("on", $("input[type=checkbox]", b).checked));
    pushConfigDebounced({ preprocessing: collect() });
  }));
}

// ================================================================== TRANG 3: Victim Detection
function victimRows(list) {
  if (!list.length) return `<div class="empty">Chưa có nạn nhân nào. ${sessionActive() ? "Đang trinh sát…" : "Bấm “Bắt đầu phiên” để chạy trinh sát với video mô phỏng."}</div>`;
  return `<div class="table-wrap"><table><thead><tr><th></th><th>ID</th><th>Trạng thái</th><th>Ưu tiên</th><th>Độ tin cậy</th><th>Tọa độ ước lượng</th><th>Sai số</th><th>Lần thấy cuối</th><th>Số lần</th></tr></thead><tbody>
    ${list.map((v) => `<tr class="click" data-vid="${v.id}">
      <td>${snapshotImg(v)}</td><td class="mono"><b>#${v.id}</b> ${v.is_live ? pill("green live", "LIVE") : ""}</td>
      <td>${pill(STATUS_PILL[v.status], STATUS_VI[v.status] || v.status)}</td><td>${pill(PRIO_PILL[v.priority], PRIO_VI[v.priority] || v.priority)}</td>
      <td>${confBar(v.best_confidence)}</td><td class="mono">${coord(v.est_lat, v.est_lon)}</td>
      <td class="mono">±${num(v.est_uncertainty_m, 1)} m</td><td>${fmtTime(v.last_seen)}</td><td class="num">${v.detection_count}</td></tr>`).join("")}
    </tbody></table></div>`;
}
pages.victims = {
  render(el) {
    const f = S.victimFilter;
    const list = S.victims.filter((v) => f === "all" || v.status === f);
    el.innerHTML = `
      <div class="page-head"><div><h2>Phát hiện nạn nhân</h2><p class="muted small">Một bản ghi cho mỗi người (đã loại trùng lặp giữa các frame). Bấm vào hàng để xem chi tiết và hành động.</p></div>
        <span class="spacer"></span>
        <label class="toggle"><input type="checkbox" id="scope-all" ${S.victimScope === "all" ? "checked" : ""}> Tất cả phiên</label>
        <select id="vf" style="width:auto">${["all", "detected", "confirmed", "rescued", "false_positive"].map((s) => `<option value="${s}" ${f === s ? "selected" : ""}>${s === "all" ? "Mọi trạng thái" : STATUS_VI[s]}</option>`).join("")}</select></div>
      <div class="note blue">Tọa độ hiển thị là <b>ƯỚC LƯỢNG</b> bằng chiếu tia camera xuống mặt đất (kèm sai số). Chỉ tọa độ do người vận hành <b>xác minh</b> mới được coi là chính xác.</div>
      <div class="panel flush">${victimRows(list)}</div>`;
    $$("[data-vid]", el).forEach((r) => r.addEventListener("click", () => openVictim(+r.dataset.vid)));
    $("#vf", el).addEventListener("change", (e) => { S.victimFilter = e.target.value; renderPage(true); });
    $("#scope-all", el).addEventListener("change", async (e) => { S.victimScope = e.target.checked ? "all" : "session"; await loadVictims(); renderPage(true); });
  },
};

// ---- ngăn kéo chi tiết nạn nhân
async function openVictim(id) {
  const dr = $("#drawer"), inner = $("#drawer-inner");
  dr.classList.remove("hidden");
  inner.innerHTML = `<div class="empty">Đang tải…</div>`;
  let v, dets = [];
  try { [v, dets] = await Promise.all([get(`/victims/${id}`), get(`/victims/${id}/detections?limit=12`, { quiet: true }).catch(() => [])]); }
  catch { closeDrawer(); return; }
  const missions = S.missions.filter((m) => m.victim_id === id);
  inner.innerHTML = `
    <div class="drawer-head"><h2>Nạn nhân #${v.id}</h2>${pill(STATUS_PILL[v.status], STATUS_VI[v.status])}${pill(PRIO_PILL[v.priority], "Ưu tiên: " + PRIO_VI[v.priority])}
      <span class="spacer"></span><button class="btn small ghost" id="dr-close">✕ Đóng</button></div>
    ${v.snapshot_path ? snapshotImg(v, "snapshot-lg") : `<div class="note">Chưa có ảnh chụp</div>`}
    <div class="panel"><h3>Tọa độ — phân biệt rõ 3 loại</h3><dl class="kv">
      <dt>UAV (vị trí máy bay)</dt><dd>${S.state && S.state.pose ? coord(S.state.pose.lat, S.state.pose.lon) : "—"}</dd>
      <dt>Nạn nhân — ƯỚC LƯỢNG</dt><dd>${coord(v.est_lat, v.est_lon)}<br><span class="dim">±${num(v.est_uncertainty_m, 1)} m · ${esc(LOC_METHOD_VI[v.loc_method] || v.loc_method || "—")}${v.is_simulated_location ? " · MÔ PHỎNG" : ""}</span></dd>
      <dt>Nạn nhân — ĐÃ XÁC MINH</dt><dd>${v.verified_lat !== null ? coord(v.verified_lat, v.verified_lon) + `<br><span class="dim">${fmtDateTime(v.verified_at)}</span>` : `<span class="dim">chưa xác minh</span>`}</dd></dl>
      <div class="form-grid"><label class="field"><span>Vĩ độ xác minh</span><input type="number" step="0.000001" id="dr-vlat" value="${v.verified_lat ?? ""}"></label>
        <label class="field"><span>Kinh độ xác minh</span><input type="number" step="0.000001" id="dr-vlon" value="${v.verified_lon ?? ""}"></label></div>
      <div class="row wrap"><button class="btn small" id="dr-fill">Điền từ ước lượng</button><button class="btn small primary" id="dr-verify">Lưu tọa độ xác minh</button></div></div>
    <div class="panel"><h3>Thông tin</h3><dl class="kv"><dt>Track ID (phiên #${v.session_id})</dt><dd>${v.track_id}</dd><dt>Độ tin cậy tốt nhất</dt><dd>${pct(v.best_confidence)}</dd>
      <dt>Lần đầu / cuối</dt><dd>${fmtTime(v.first_seen)} / ${fmtTime(v.last_seen)}</dd><dt>Số lần ghi nhận</dt><dd>${v.detection_count}</dd></dl>
      <label class="field"><span>Ghi chú của người vận hành</span><textarea id="dr-notes" rows="2" maxlength="1000">${esc(v.notes || "")}</textarea></label>
      <button class="btn small" id="dr-save-notes">Lưu ghi chú</button></div>
    <div class="panel"><h3>Hành động</h3><div class="row wrap">
      <button class="btn success" data-set="confirmed" ${v.status === "confirmed" ? "disabled" : ""}>✔ Xác nhận nạn nhân</button>
      <button class="btn warn" data-set="false_positive" ${v.status === "false_positive" ? "disabled" : ""}>Báo nhầm</button>
      <button class="btn ghost" data-set="detected" ${v.status === "detected" ? "disabled" : ""}>↺ Về “mới phát hiện”</button></div>
      <label class="field"><span>Mức ưu tiên cứu hộ (high/critical → khung đỏ trên video)</span><select id="dr-prio">${["low", "medium", "high", "critical"].map((p) => `<option value="${p}" ${v.priority === p ? "selected" : ""}>${PRIO_VI[p]}</option>`).join("")}</select></label>
      <button class="btn primary" id="dr-mission" ${["false_positive", "rescued"].includes(v.status) ? "disabled" : ""}>⬈ Tạo nhiệm vụ thả vật phẩm (mô phỏng)</button></div>
    ${missions.length ? `<div class="panel"><h3>Nhiệm vụ liên quan</h3>${missions.map((m) => `<div class="row">#${m.id} ${pill(MISSION_PILL[m.status], MISSION_VI[m.status])}<span class="small muted">${m.payload.map((c) => payloadName(c)).join(", ")}</span></div>`).join("")}</div>` : ""}
    <div class="panel"><h3>Lịch sử phát hiện (12 bản ghi gần nhất)</h3>${dets.length ? `<div class="table-wrap"><table><thead><tr><th>Giờ</th><th>Frame</th><th>Tin cậy</th><th>Vị trí ước lượng</th></tr></thead><tbody>
      ${dets.map((d) => `<tr><td>${fmtTime(d.timestamp)}</td><td class="num">${d.frame_index}</td><td>${pct(d.confidence)}</td><td class="mono">${coord(d.est_lat, d.est_lon)}</td></tr>`).join("")}</tbody></table></div>` : `<div class="empty">Không có</div>`}</div>`;
  $("#dr-close").onclick = closeDrawer;
  $("#dr-fill").onclick = () => { $("#dr-vlat").value = v.est_lat ?? ""; $("#dr-vlon").value = v.est_lon ?? ""; };
  $("#dr-verify").onclick = async () => {
    const lat = parseFloat($("#dr-vlat").value), lon = parseFloat($("#dr-vlon").value);
    if (Number.isNaN(lat) || Number.isNaN(lon)) return toast("Nhập đủ vĩ độ và kinh độ", "warning");
    await patchVictim(id, { verified_lat: lat, verified_lon: lon });
  };
  $("#dr-save-notes").onclick = () => patchVictim(id, { notes: $("#dr-notes").value });
  $$("[data-set]", inner).forEach((b) => b.onclick = () => patchVictim(id, { status: b.dataset.set }));
  $("#dr-prio").onchange = (e) => patchVictim(id, { priority: e.target.value });
  $("#dr-mission").onclick = () => { closeDrawer(); S.missionPreselect = id; showPage("missions"); };
}
async function patchVictim(id, body) {
  try { await api("PATCH", `/victims/${id}`, body); toast("Đã cập nhật nạn nhân #" + id, "success", 2000); await loadVictims(); renderPage(true); openVictim(id); } catch { /* toast */ }
}
function closeDrawer() { $("#drawer").classList.add("hidden"); $("#drawer-inner").innerHTML = ""; }
const payloadName = (code) => ((S.payloads.find((p) => p.code === code) || {}).name) || code;

// ================================================================== TRANG 4: Rescue Map
pages.map = {
  noRedraw: true,
  render(el) {
    el.innerHTML = `
      <div class="page-head"><div><h2>Bản đồ cứu hộ</h2><p class="muted small">Vị trí UAV, quỹ đạo bay và nạn nhân. Bấm vào nạn nhân để xem chi tiết.</p></div><span class="spacer"></span>
        <button class="btn small" id="map-fit">⌖ Căn lại bản đồ</button></div>
      ${mapLegend()}
      <div id="big-map" class="map"></div>
      <div class="note orange">Vị trí UAV và nạn nhân đang là dữ liệu <b>mô phỏng</b> nếu không có UAV thật. Tọa độ nạn nhân là <b>ước lượng</b> (có sai số), không phải tọa độ UAV.</div>`;
    const view = createMap($("#big-map", el), {});
    $("#map-fit", el).addEventListener("click", () => view.fit());
  },
};

// ================================================================== TRANG 5: Rescue Missions
const missionForm = { payload: new Set(), note: "", confirm: false };
function missionCard(m) {
  const idx = MISSION_FLOW.indexOf(m.status);
  const terminal = ["completed", "cancelled", "failed"].includes(m.status);
  const names = m.payload.map(payloadName).join(", ");
  const steps = m.events || [];
  const act = [];
  if (m.status === "created") act.push(`<button class="btn small primary" data-m="${m.id}" data-do="launch">▶ Xuất phát</button><button class="btn small ghost" data-m="${m.id}" data-do="cancelled">Hủy</button>`);
  if (["en_route", "dropping"].includes(m.status)) act.push(`<button class="btn small ghost" data-m="${m.id}" data-do="cancelled">Hủy</button><button class="btn small warn" data-m="${m.id}" data-do="failed">Báo lỗi</button>`);
  if (m.status === "delivered") act.push(`<button class="btn small success" data-m="${m.id}" data-do="completed">✔ Đội cứu hộ đã tiếp cận</button><button class="btn small warn" data-m="${m.id}" data-do="failed">Báo lỗi</button>`);
  return `<div class="panel"><div class="panel-head"><b class="mono">Nhiệm vụ #${m.id}</b>${pill(MISSION_PILL[m.status], MISSION_VI[m.status])}
      <span class="small muted">→ nạn nhân <a data-vid="${m.victim_id}">#${m.victim_id}</a></span><span class="spacer"></span><span class="small dim">Tạo lúc ${fmtTime(m.created_at)}</span></div>
    <div class="small">${esc(names)} · ${num(m.payload_kg, 1)} kg · cách ${num(m.distance_m, 0)} m · bay dự kiến ${num(m.planned_flight_s, 0)} s (mô phỏng)</div>
    <div class="progress ${m.status === "completed" || m.status === "delivered" ? "done" : ""}"><i style="width:${Math.round((m.progress || 0) * 100)}%"></i></div>
    <div class="small muted">Chuỗi: ${MISSION_FLOW.map((s, i) => `<span style="color:${terminal && idx < 0 ? "var(--dim)" : i <= idx ? "var(--green)" : "var(--dim)"}">${MISSION_VI[s]}</span>`).join(" → ")}</div>
    ${m.operator_note ? `<div class="small dim">${esc(m.operator_note)}</div>` : ""}
    ${steps.length ? `<div class="timeline">${steps.map((e, i) => `<div class="ev ${i === steps.length - 1 && !terminal ? "cur" : "done"}"><span class="mono dim">${fmtTime(e.timestamp)}</span> ${esc(MISSION_VI[e.status] || e.status)} — ${esc(e.message || "")}</div>`).join("")}</div>` : ""}
    ${act.length ? `<div class="row wrap">${act.join("")}</div>` : ""}</div>`;
}
function missionVictimOptions(selected) {
  const eligible = S.victims.filter((v) => !["false_positive", "rescued"].includes(v.status));
  return eligible.length ? eligible.map((v) => `<option value="${v.id}" ${String(selected) === String(v.id) ? "selected" : ""}>#${v.id} · ${STATUS_VI[v.status]} · ${PRIO_VI[v.priority]} · ${pct(v.best_confidence)}</option>`).join("")
    : `<option value="">— Chưa có nạn nhân khả dụng —</option>`;
}
pages.missions = {
  alwaysRedraw: false,
  render(el) {
    if (S.missionPreselect) { missionForm.victim = S.missionPreselect; S.missionPreselect = null; }
    el.innerHTML = `
      <div class="page-head"><div><h2>Nhiệm vụ cứu hộ</h2><p class="muted small">Mô phỏng thả vật phẩm bằng phần mềm. <b>Không có lệnh điều khiển phần cứng nào được gửi đi.</b></p></div></div>
      <div class="grid g-main" style="align-items:start">
        <div class="panel" id="m-form-panel"><div class="panel-head"><h3>Tạo nhiệm vụ mới</h3></div>
          <label class="field"><span>1. Chọn nạn nhân</span><select id="m-victim">${missionVictimOptions(missionForm.victim)}</select></label>
          <div class="field"><span>2. Chọn vật phẩm (tối đa ${S.maxPayloadKg} kg)</span>
            <div class="stack" style="gap:8px">${S.payloads.map((p) => `<label class="payload-opt ${missionForm.payload.has(p.code) ? "sel" : ""}"><input type="checkbox" value="${esc(p.code)}" ${missionForm.payload.has(p.code) ? "checked" : ""}>
              <span class="p-ico">${esc(p.icon)}</span><div style="flex:1"><b>${esc(p.name)}</b><div class="small muted">${esc(p.description)}</div></div><span class="mono small">${p.weight_kg} kg</span></label>`).join("")}</div>
            <div class="small" id="m-weight"></div></div>
          <label class="field"><span>Ghi chú</span><input type="text" id="m-note" maxlength="500" value="${esc(missionForm.note)}" placeholder="Vd: nạn nhân trên mái nhà, cần phao"></label>
          <label class="toggle"><input type="checkbox" id="m-confirm" ${missionForm.confirm ? "checked" : ""}> Tôi đã xác nhận đây là người cần cứu hộ (tự chuyển trạng thái “Đã xác nhận”)</label>
          <button class="btn primary" id="m-create">Tạo nhiệm vụ</button></div>
        <div class="stack" id="m-list"></div></div>`;
    const sel = $("#m-victim", el);
    const syncWeight = () => {
      const w = S.payloads.filter((p) => missionForm.payload.has(p.code)).reduce((a, p) => a + p.weight_kg, 0);
      const w$ = $("#m-weight", el);
      w$.innerHTML = `Tổng: <b class="mono">${w.toFixed(1)} kg</b> / ${S.maxPayloadKg} kg ${w > S.maxPayloadKg ? pill("red", "VƯỢT TẢI") : ""}`;
      $("#m-create", el).disabled = !sel.value || missionForm.payload.size === 0 || w > S.maxPayloadKg;
    };
    sel.addEventListener("change", () => { missionForm.victim = sel.value; syncWeight(); });
    $$(".payload-opt input", el).forEach((cb) => cb.addEventListener("change", () => {
      cb.checked ? missionForm.payload.add(cb.value) : missionForm.payload.delete(cb.value);
      cb.closest(".payload-opt").classList.toggle("sel", cb.checked);
      syncWeight();
    }));
    $("#m-note", el).addEventListener("input", (e) => { missionForm.note = e.target.value; });
    $("#m-confirm", el).addEventListener("change", (e) => { missionForm.confirm = e.target.checked; });
    $("#m-create", el).addEventListener("click", async () => {
      try {
        await api("POST", "/missions", { victim_id: +sel.value, payload: Array.from(missionForm.payload), note: missionForm.note || null, confirm_victim: missionForm.confirm });
        toast("Đã tạo nhiệm vụ", "success", 2500);
        missionForm.payload.clear(); missionForm.note = "";
        await Promise.all([loadMissions(), loadVictims()]);
        renderPage(true);
      } catch { /* toast hiển thị lý do (vd chưa xác nhận, vượt tải) */ }
    });
    syncWeight();
    this.renderList(el);
  },
  renderList(el) {
    const box = $("#m-list", el || document);
    if (!box) return;
    box.innerHTML = S.missions.length ? S.missions.map(missionCard).join("") : `<div class="panel"><div class="empty">Chưa có nhiệm vụ nào</div></div>`;
    $$("[data-do]", box).forEach((b) => b.addEventListener("click", async () => {
      const id = b.dataset.m, d = b.dataset.do;
      try { await api("POST", d === "launch" ? `/missions/${id}/launch` : `/missions/${id}/status`, d === "launch" ? undefined : { status: d }); await loadMissions(); renderPage(true); } catch { /* toast */ }
    }));
    $$("[data-vid]", box).forEach((a) => a.addEventListener("click", () => openVictim(+a.dataset.vid)));
  },
  update() {
    // tiến độ nhiệm vụ cập nhật mỗi 0.5s theo state; chỉ vẽ lại danh sách (không đụng tới form)
    if (S.missions.some((m) => ["en_route", "dropping"].includes(m.status))) {
      loadMissions().then(() => { if (S.page === "missions") this.renderList($("#page-missions")); }).catch(() => {});
    }
  },
};

// ================================================================== TRANG 6: Flight History
pages.history = {
  async render(el) {
    el.innerHTML = `<div class="page-head"><div><h2>Lịch sử bay</h2><p class="muted small">Mọi phiên trinh sát đã lưu trong cơ sở dữ liệu SQLite</p></div></div><div class="panel flush" id="hist"><div class="empty">Đang tải…</div></div>`;
    let sessions = [];
    try { sessions = await get("/sessions?limit=100"); } catch { return; }
    if (S.page !== "history") return;
    $("#hist").innerHTML = sessions.length ? `<div class="table-wrap"><table><thead><tr><th>#</th><th>Tên</th><th>Bắt đầu</th><th>Thời lượng</th><th>Trạng thái</th><th>Detector</th><th>Frame</th><th>FPS TB</th><th>Độ trễ TB</th><th>Dữ liệu</th></tr></thead><tbody>
      ${sessions.map((s) => `<tr class="click" data-sid="${s.id}"><td class="mono">${s.id}</td><td>${esc(s.name)}</td><td>${fmtDateTime(s.started_at)}</td>
        <td>${fmtDur((s.ended_at || Date.now() / 1000) - s.started_at)}</td><td>${pill(s.status === "active" ? "blue live" : s.status === "completed" ? "green" : "red", s.status)}</td>
        <td class="small">${esc(s.detector_backend || "—")}</td><td class="num">${s.frames_processed}</td><td class="num">${num(s.avg_fps, 1)}</td><td class="num">${s.avg_latency_ms ? num(s.avg_latency_ms, 1) + " ms" : "—"}</td>
        <td>${s.is_simulated ? pill("orange", "MÔ PHỎNG") : pill("green", "THẬT")}</td></tr>`).join("")}</tbody></table></div>` : `<div class="empty">Chưa có phiên nào</div>`;
    $$("[data-sid]", el).forEach((r) => r.addEventListener("click", () => openSession(+r.dataset.sid)));
  },
};
async function openSession(id) {
  const dr = $("#drawer"), inner = $("#drawer-inner");
  dr.classList.remove("hidden"); inner.innerHTML = `<div class="empty">Đang tải…</div>`;
  let s, victims, tele;
  try { [s, victims, tele] = await Promise.all([get(`/sessions/${id}`), get(`/victims?session_id=${id}`), get(`/sessions/${id}/telemetry?limit=600`, { quiet: true }).catch(() => [])]); }
  catch { closeDrawer(); return; }
  const st = s.stats || { victims: {}, missions: {} };
  inner.innerHTML = `<div class="drawer-head"><h2>Phiên #${s.id}</h2>${pill(s.status === "completed" ? "green" : "blue", s.status)}<span class="spacer"></span><button class="btn small ghost" id="dr-close">✕ Đóng</button></div>
    <div class="panel"><dl class="kv"><dt>Tên</dt><dd>${esc(s.name)}</dd><dt>Nguồn video</dt><dd>${esc(s.video_source)}</dd><dt>Detector / model</dt><dd>${esc(s.detector_backend)} · ${esc(s.model_name)}</dd>
      <dt>Telemetry</dt><dd>${esc(s.telemetry_source || "—")} ${s.is_simulated ? "(MÔ PHỎNG)" : ""}</dd><dt>Thời gian</dt><dd>${fmtDateTime(s.started_at)} → ${s.ended_at ? fmtDateTime(s.ended_at) : "đang chạy"}</dd>
      <dt>Nạn nhân</dt><dd>${st.victims.total || 0} (đã cứu ${st.victims.rescued || 0}, báo nhầm ${st.victims.false_positive || 0})</dd><dt>Nhiệm vụ</dt><dd>${st.missions.total || 0} (hoàn thành ${st.missions.completed || 0})</dd></dl>
      <a class="btn small" href="/api/sessions/${s.id}/export.csv" download>⬇ Xuất CSV nạn nhân</a></div>
    <div class="panel"><h3>Telemetry UAV (${tele.length} điểm${s.is_simulated ? ", mô phỏng" : ""})</h3><canvas class="chart" id="tele-chart"></canvas>
      <div class="map-legend"><span><i style="background:#3d9cff"></i>Độ cao (m)</span><span><i style="background:#33d17a"></i>Pin (%)</span></div></div>
    <div class="panel"><h3>Nạn nhân trong phiên</h3>${victims.length ? victims.map((v) => `<div class="live-card" data-vid="${v.id}"><span class="id">#${v.id}</span>${pill(STATUS_PILL[v.status], STATUS_VI[v.status])}<span class="small muted mono">${coord(v.est_lat, v.est_lon)}</span><span class="spacer"></span>${pct(v.best_confidence)}</div>`).join("") : `<div class="empty">Không có</div>`}</div>`;
  $("#dr-close").onclick = closeDrawer;
  $$("[data-vid]", inner).forEach((c) => c.addEventListener("click", () => openVictim(+c.dataset.vid)));
  lineChart($("#tele-chart"), [{ color: "#3d9cff", data: tele.map((t) => t.alt) }, { color: "#33d17a", data: tele.map((t) => t.battery) }]);
}
function lineChart(canvas, series) {
  if (!canvas) return;
  const dpr = window.devicePixelRatio || 1, w = canvas.clientWidth || 400, h = canvas.clientHeight || 180;
  canvas.width = w * dpr; canvas.height = h * dpr;
  const ctx = canvas.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = "rgba(120,140,170,.15)";
  for (let i = 1; i < 4; i++) { ctx.beginPath(); ctx.moveTo(0, (h * i) / 4); ctx.lineTo(w, (h * i) / 4); ctx.stroke(); }
  series.forEach((s) => {
    const d = s.data.filter((v) => v !== null && v !== undefined);
    if (d.length < 2) return;
    const mn = Math.min(...d), mx = Math.max(...d), span = mx - mn || 1;
    ctx.strokeStyle = s.color; ctx.lineWidth = 2; ctx.beginPath();
    d.forEach((v, i) => { const x = (i / (d.length - 1)) * (w - 4) + 2, y = h - 6 - ((v - mn) / span) * (h - 12); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
    ctx.stroke();
  });
}

// ================================================================== TRANG 7: AI Model Performance
pages.performance = {
  async render(el) {
    el.innerHTML = `<div class="page-head"><div><h2>Hiệu năng mô hình AI</h2><p class="muted small">Chỉ hiển thị số liệu ĐÃ ĐO. Không có con số nào được điền sẵn.</p></div></div><div id="perf-body" class="stack"><div class="empty">Đang tải…</div></div>`;
    let rows = [];
    try { rows = await get("/performance?limit=300"); } catch { return; }
    if (S.page !== "performance") return;
    this.rows = rows;
    this.draw();
  },
  draw() {
    const body = $("#perf-body");
    if (!body) return;
    const rows = this.rows || [];
    const isAi = (r) => !(r.notes || "").includes("KHÔNG phải AI");
    const evals = rows.filter((r) => r.kind === "evaluation" && isAi(r) && r.map50 !== null);
    const bestMap = evals.length ? evals.reduce((a, b) => (b.map50 > a.map50 ? b : a)) : null;
    const fpsRows = rows.filter((r) => ["benchmark", "export"].includes(r.kind) && isAi(r) && r.fps);
    const bestFps = fpsRows.length ? fpsRows.reduce((a, b) => (b.fps > a.fps ? b : a)) : null;
    const node = (S.state && S.state.node) || {};
    const liveFps = node.perf && node.perf.fps;
    const maxFps = Math.max(30, ...rows.filter((r) => r.fps).map((r) => r.fps));
    body.innerHTML = `
      <div class="grid g-3">
        <div class="panel kpi ${bestMap ? (bestMap.map50 >= 0.85 ? "green" : "orange") : ""}"><div class="label">mAP50 đã đo (mô hình AI) — mục tiêu thiết kế 85%</div>
          <div class="k-val">${bestMap ? pct(bestMap.map50, 1) : "Chưa đo"}</div><div class="k-sub">${bestMap ? `${esc(bestMap.model_name)} · tập: ${esc(bestMap.dataset)}` : "Chạy scripts/evaluate.py với dataset có nhãn"}</div></div>
        <div class="panel kpi ${bestFps ? (bestFps.fps >= 30 ? "green" : "orange") : ""}"><div class="label">FPS cao nhất đã đo (AI) — mục tiêu &gt; 30</div>
          <div class="k-val">${bestFps ? num(bestFps.fps, 1) : "Chưa đo"}</div><div class="k-sub">${bestFps ? `${esc(bestFps.backend)} · ${esc(bestFps.device || "")} · imgsz ${bestFps.imgsz || "—"}` : "Chạy scripts/benchmark.py"}</div></div>
        <div class="panel kpi blue"><div class="label">FPS phiên đang chạy</div><div class="k-val">${liveFps ? num(liveFps, 1) : "—"}</div>
          <div class="k-sub">${node.detector ? esc(node.detector.backend) + (node.detector.is_ai_model ? "" : " (không phải AI)") : "Không có phiên"}</div></div>
      </div>
      <div class="note">Mục tiêu mAP50 85% và FPS &gt; 30 là <b>mục tiêu thiết kế</b>, không phải kết quả. mAP của YOLOv8 pretrained trên ảnh UAV nhìn từ trên cao thường thấp hơn nhiều so với trên COCO — cần tinh chỉnh (fine-tune) bằng dữ liệu phù hợp.</div>
      <div class="panel"><div class="panel-head"><h3>FPS theo cấu hình đã đo</h3></div>${rows.filter((r) => r.fps).slice(0, 14).map((r) => `<div class="lat-row" style="grid-template-columns:260px 1fr 80px">
        <span class="small">${esc(r.kind)} · ${esc(r.backend || "")} ${esc((r.model_name || "").slice(0, 26))}${isAi(r) ? "" : " ⚠ không phải AI"}</span><div class="bar"><i style="width:${(r.fps / maxFps) * 100}%;background:${r.fps >= 30 ? "var(--green)" : "var(--blue)"}"></i></div><span class="mono right">${num(r.fps, 1)}</span></div>`).join("") || `<div class="empty">Chưa có số liệu FPS</div>`}
        <div class="small dim">Vạch tham chiếu: thanh dài nhất = ${num(maxFps, 0)} FPS</div></div>
      <div class="panel flush"><div class="panel-head"><h3>Toàn bộ số liệu đã lưu</h3></div>${rows.length ? `<div class="table-wrap"><table><thead><tr><th>Thời gian</th><th>Loại</th><th>Backend</th><th>Model</th><th>Thiết bị</th><th>imgsz</th><th>FPS</th><th>Trễ TB</th><th>Trễ p95</th><th>Size MB</th><th>mAP50</th><th>mAP50-95</th><th>Tập dữ liệu</th></tr></thead><tbody>
        ${rows.map((r) => `<tr><td>${fmtDateTime(r.created_at)}</td><td>${pill(r.kind === "evaluation" ? "purple" : r.kind === "benchmark" ? "blue" : "", r.kind)}</td><td>${esc(r.backend || "—")}</td><td class="small">${esc((r.model_name || "—").slice(0, 34))}</td>
        <td>${esc(r.device || "—")}</td><td class="num">${r.imgsz || "—"}</td><td class="num">${num(r.fps, 1)}</td><td class="num">${num(r.latency_mean_ms, 1)}</td><td class="num">${num(r.latency_p95_ms, 1)}</td><td class="num">${num(r.model_size_mb, 1)}</td>
        <td class="num">${r.map50 === null ? "n/a" : pct(r.map50, 1)}</td><td class="num">${r.map50_95 === null ? "n/a" : pct(r.map50_95, 1)}</td><td class="small">${esc(r.dataset || "—")}${isAi(r) ? "" : " ⚠"}</td></tr>`).join("")}</tbody></table></div>` : `<div class="empty">Chưa có số liệu. Chạy <span class="mono">python scripts/benchmark.py</span> hoặc kết thúc một phiên trinh sát.</div>`}</div>`;
  },
};

// ================================================================== TRANG 8: System Settings
pages.settings = {
  render(el) {
    const c = S.config;
    if (!c) { el.innerHTML = `<div class="empty">Đang tải cấu hình…</div>`; loadConfig().then(() => { if (S.page === "settings") renderPage(true); }); return; }
    const r = c.runtime, b = c.backends;
    const videos = c.videos.includes(r.video_source) ? c.videos : [r.video_source, ...c.videos];
    el.innerHTML = `
      <div class="page-head"><div><h2>Cài đặt hệ thống</h2><p class="muted small">Cấu hình nguồn video và mô hình áp dụng cho phiên TRINH SÁT KẾ TIẾP. Ngưỡng &amp; tiền xử lý chỉnh ở trang Live Monitoring.</p></div></div>
      <div class="grid g-2" style="align-items:start">
        <div class="panel"><div class="panel-head"><h3>Nguồn video (Module 1)</h3></div>
          <label class="field"><span>Video có sẵn trong data/videos</span><select id="s-video-sel">${videos.map((v) => `<option ${v === r.video_source ? "selected" : ""}>${esc(v)}</option>`).join("")}<option value="__custom">Khác (nhập bên dưới)…</option></select></label>
          <label class="field"><span>Hoặc: đường dẫn file / số webcam (0, 1…) / URL RTSP-HTTP của UAV</span><input type="text" id="s-video" value="${esc(r.video_source)}" maxlength="500"></label>
          <label class="toggle"><input type="checkbox" id="s-loop" ${r.loop ? "checked" : ""}> Lặp lại video khi hết</label></div>
        <div class="panel"><div class="panel-head"><h3>Mô hình AI (Module 3)</h3></div>
          <label class="field"><span>Backend</span><select id="s-backend">${["auto", "yolo", "onnx", "hog", "simulated"].map((k) => `<option value="${k}" ${r.detector_backend === k ? "selected" : ""}>${k}${k in b ? (b[k] ? "" : " (chưa cài)") : ""}</option>`).join("")}</select>
            <span class="hint">auto: yolo → onnx → hog. “simulated” đọc ground truth của video mô phỏng, KHÔNG phải AI.</span></label>
          <label class="field"><span>File model (.pt / .onnx)</span><input type="text" id="s-model" value="${esc(r.model_path)}" maxlength="500"></label>
          <div class="form-grid"><label class="field"><span>Kích thước ảnh vào (imgsz)</span><input type="number" id="s-imgsz" min="160" max="1920" step="32" value="${r.imgsz}"></label>
            <label class="field"><span>Thiết bị</span><select id="s-device">${["auto", "cpu", "cuda:0", "mps"].map((d) => `<option ${r.device === d ? "selected" : ""}>${d}</option>`).join("")}</select></label></div>
          <label class="toggle"><input type="checkbox" id="s-half" ${r.half ? "checked" : ""}> FP16 (chỉ có lợi trên GPU NVIDIA)</label>
          <div class="small dim">Thư viện: ultralytics ${b.yolo ? "✔" : "✘"} · onnxruntime ${b.onnx ? "✔" : "✘"} · torch ${b.torch ? "✔" : "✘"}</div></div>
      </div>
      <div class="row"><button class="btn primary" id="s-save">Lưu cấu hình</button><span class="small muted" id="s-msg"></span></div>
      <div class="panel"><div class="panel-head"><h3>UAV mô phỏng &amp; camera (chỉ đọc — đổi trong file .env)</h3></div>
        <dl class="kv" style="grid-template-columns:repeat(3,auto 1fr)">${Object.entries(c.settings).map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("")}</dl>
        <div class="note orange">Tọa độ xuất phát là dữ liệu <b>demo</b>. Với UAV thật cần telemetry GPS/độ cao/gimbal và hiệu chỉnh camera để định vị nạn nhân chính xác.</div></div>`;
    const sel = $("#s-video-sel", el), txt = $("#s-video", el);
    sel.addEventListener("change", () => { if (sel.value !== "__custom") txt.value = sel.value; else txt.focus(); });
    $("#s-save", el).addEventListener("click", async () => {
      try {
        const res = await api("PUT", "/config", {
          video_source: txt.value.trim(), loop: $("#s-loop").checked, detector_backend: $("#s-backend").value,
          model_path: $("#s-model").value.trim(), imgsz: +$("#s-imgsz").value, device: $("#s-device").value, half: $("#s-half").checked,
        });
        S.config.runtime = res.runtime;
        $("#s-msg").textContent = "Đã lưu — áp dụng cho phiên kế tiếp.";
        toast("Đã lưu cấu hình", "success", 2500);
      } catch { /* toast */ }
    });
  },
};
async function loadConfig() { try { S.config = await get("/config", { quiet: true }); S.payloads = S.config.payloads; S.maxPayloadKg = S.config.max_payload_kg; } catch { /* thử lại sau */ } }

// ------------------------------------------------------------------ nút phiên trinh sát
async function startSession() {
  const btn = $("#btn-start");
  btn.disabled = true;
  try {
    S.flightPath = []; S.flightPathSession = null;
    await api("POST", "/sessions/start", {});
    toast("Đã bắt đầu phiên trinh sát", "success", 2500);
    await refreshAll();
  } catch { /* toast */ } finally { btn.disabled = false; }
}
async function stopSession() {
  if (!confirm("Kết thúc phiên trinh sát hiện tại?")) return;
  try { await api("POST", "/sessions/stop"); toast("Đã kết thúc phiên", "info", 2500); await refreshAll(); } catch { /* toast */ }
}

// Làm mới định kỳ: số lần thấy / độ tin cậy / tọa độ hợp nhất thay đổi liên tục nhưng không có sự kiện riêng,
// và ở chế độ polling (không có WebSocket) cũng không có sự kiện nào cả.
setInterval(() => {
  if (document.hidden || !S.state) return;
  if (sessionActive() || S.ws !== "ok") refreshAll();
}, 4000);

// ------------------------------------------------------------------ khởi động
async function init() {
  $$("#nav a").forEach((a) => a.addEventListener("click", () => showPage(a.dataset.page)));
  $("#btn-start").addEventListener("click", startSession);
  $("#btn-stop").addEventListener("click", stopSession);
  $("#emergency-ack").addEventListener("click", () => $("#emergency").classList.add("hidden"));
  $("#drawer").addEventListener("click", (e) => { if (e.target.id === "drawer") closeDrawer(); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeDrawer(); });
  setWs("down");
  await loadConfig();
  showPage(store.get("page", "dashboard"));
  connectWs();
  refreshAll();
}
document.addEventListener("DOMContentLoaded", init);

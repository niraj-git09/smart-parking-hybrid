// Frontend controller for the Smart Parking Dashboard.
// Communicates with FastAPI REST endpoints and receives live updates over WebSocket (/ws).

let ws = null;

const FEATURE_LABELS = {
  occ_lag_30m: "Occupancy 30 min ago",
  occ_lag_60m: "Occupancy 60 min ago",
  sin_hour: "Time of day (sine)",
  cos_hour: "Time of day (cosine)",
  sin_dow: "Day of week (sine)",
  cos_dow: "Day of week (cosine)",
  weather_code: "Weather (Clear / Overcast / Rain)",
};

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");

    if (btn.dataset.tab === "events") loadEvents();
    if (btn.dataset.tab === "forecast") loadForecast();
    if (btn.dataset.tab === "kaggle") loadKaggle();
  });
});

function connectWebSocket() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  const pill = document.getElementById("ws-pill");

  ws.onopen = () => {
    pill.textContent = "Live Sync: Connected";
    pill.className = "pill pill-green";
  };

  ws.onclose = () => {
    pill.textContent = "Live Sync: Reconnecting…";
    pill.className = "pill pill-warn";
    setTimeout(connectWebSocket, 1500);
  };

  ws.onmessage = (evt) => {
    const msg = JSON.parse(evt.data);
    if (msg.server_ts_ms) {
      const latency = Math.max(0.1, Date.now() - msg.server_ts_ms).toFixed(1);
      document.getElementById("latency-pill").textContent = `Local Update: ${latency} ms`;
    }
    if (msg.lot) {
      renderLot(msg.lot);
      loadForecast();
    }
  };
}

async function loadInitialLot() {
  const res = await fetch("/api/bays");
  const data = await res.json();
  renderLot(data);
}

function renderLot(lot) {
  const s = lot.summary;
  document.getElementById("vacant-pill").textContent = `Free Bays: ${s.vacant} / ${s.total}`;

  ["A", "B", "C"].forEach((sec) => {
    const info = lot.sections[sec];
    document.getElementById(`sec-${sec}-count`).textContent =
      `Free: ${info.vacant}/${info.total} | Reserved: ${info.reserved} | Occupied: ${info.occupied}`;
    const grid = document.getElementById(`grid-${sec}`);
    grid.innerHTML = "";

    lot.bays
      .filter((b) => b.section === sec)
      .forEach((b) => {
        const div = document.createElement("div");
        div.className = `bay ${b.status}`;
        const tag = b.ev_flag ? "⚡" : b.accessible_flag ? "♿" : "";
        div.innerHTML = `<div>${b.code} ${tag}</div><div class="bay-meta">${b.distance_to_exit} m</div>`;
        div.title = `Bay ${b.code} | ${b.distance_to_exit} m from exit | Status: ${b.status}`;
        div.onclick = () => cycleBayStatus(b);
        grid.appendChild(div);
      });
  });
}

async function cycleBayStatus(bay) {
  const nextStatus = bay.status === "vacant" ? "occupied" : "vacant";
  await fetch(`/api/bays/${bay.id}/status`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ status: nextStatus, source: "manual_click" }),
  });
}

async function allocateVehicle(vehicleType) {
  const algorithm = document.getElementById("algorithm-select").value;
  const banner = document.getElementById("allocation-banner");
  const res = await fetch("/api/allocate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ vehicle_type: vehicleType, algorithm }),
  });
  const data = await res.json();
  banner.classList.remove("hidden", "error");

  if (!res.ok) {
    banner.classList.add("error");
    banner.textContent = data.detail || "No suitable bay available.";
    return;
  }

  const a = data.allocation;
  let text = `Assigned Bay ${a.bay_code} (Section ${a.section}, ${a.distance_to_exit} m walk) for ${a.vehicle_type.toUpperCase()} vehicle in ${a.request_ms} ms.`;
  if (a.breakdown && a.breakdown.balance_term !== undefined) {
    text += ` Score = ${a.score} (Distance penalty: ${a.breakdown.distance_term}, Section balance bonus: +${a.breakdown.balance_term}, Special-bay penalty: ${a.breakdown.penalty_term})`;
  }
  banner.textContent = text;
}

async function resetLot(mode) {
  document.getElementById("allocation-banner").classList.add("hidden");
  await fetch("/api/reset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ mode }),
  });
}

async function runVisionFrame() {
  const condition = document.getElementById("vision-cond").value;
  const method = document.getElementById("vision-method").value;
  const sync_to_lot = document.getElementById("vision-sync").checked;

  const res = await fetch("/api/vision/simulate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ condition, method, sync_to_lot }),
  });
  const data = await res.json();

  document.getElementById("vision-image-wrap").innerHTML =
    `<img src="${data.image_data_url}" alt="OpenCV Bay Detection" />`;
  document.getElementById("vision-stats").innerHTML =
    `<strong>Simulated Accuracy:</strong> ${data.accuracy_pct}% (24 bays) &bull; ` +
    `<strong>Occupied:</strong> ${data.occupied_count} &bull; <strong>Free:</strong> ${data.vacant_count} &bull; ` +
    `<strong>Process Time:</strong> ${data.vision_ms} ms`;

  const tbody = document.querySelector("#vision-det-table tbody");
  tbody.innerHTML = data.detections
    .map(
      (d) => `<tr>
        <td>Bay ${d.bay_id}</td>
        <td>${d.occupied ? "Occupied" : "Free"}</td>
        <td>${d.ground_truth ? "Occupied" : "Free"}</td>
        <td>${(d.confidence * 100).toFixed(0)}%</td>
        <td>${d.bg_diff}</td>
        <td>${(d.edge_density * 100).toFixed(1)}%</td>
      </tr>`
    )
    .join("");
}

async function loadForecast() {
  const weather = document.getElementById("forecast-weather").value;
  const res = await fetch(`/api/forecast?weather=${weather}`);
  const data = await res.json();

  document.getElementById("forecast-pill").textContent = `Next 30 min Forecast: ${data.predicted_30m_pct}%`;
  document.getElementById("forecast-live-summary").innerHTML =
    `Current Lot Occupancy: <strong>${data.live_occupancy_pct}%</strong> &rarr; ` +
    `Predicted in 30 min: <strong>${data.predicted_30m_pct}%</strong> ` +
    `<span class="muted">(Random Forest time: ${data.inference_ms} ms)</span>`;

  const tbody = document.querySelector("#tbl-forecast tbody");
  tbody.innerHTML = data.metrics_table
    .map(
      (r) => `<tr class="${r.method.includes("all inputs") ? "highlight-row" : ""}">
        <td>${r.method}</td><td>${r.mae}</td><td>${r.rmse}</td><td>${r.r2}</td>
      </tr>`
    )
    .join("");

  const impBox = document.getElementById("importance-bars");
  impBox.innerHTML = Object.entries(data.feature_importances)
    .sort((a, b) => b[1] - a[1])
    .map(
      ([k, v]) => `<div class="importance-row">
        <div class="importance-label">
          <span>${FEATURE_LABELS[k] || k}</span>
          <span>${v}%</span>
        </div>
        <div class="bar-bg"><div class="bar-fill" style="width:${Math.min(100, v)}%"></div></div>
      </div>`
    )
    .join("");

  renderSvgChart("chart-48h", data.test_last_48h.actual_pct, data.test_last_48h.predicted_pct);
}

function renderSvgChart(containerId, actual, pred) {
  const w = 620, h = 220, pad = 36;
  const n = actual.length;
  const xStep = (w - 2 * pad) / Math.max(1, n - 1);
  const toY = (val) => h - pad - (Math.min(100, Math.max(0, val)) / 100) * (h - 2 * pad);

  const ptsActual = actual.map((v, i) => `${(pad + i * xStep).toFixed(1)},${toY(v).toFixed(1)}`).join(" ");
  const ptsPred = pred.map((v, i) => `${(pad + i * xStep).toFixed(1)},${toY(v).toFixed(1)}`).join(" ");

  document.getElementById(containerId).innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" width="100%" height="220">
      <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${h - pad}" stroke="#94a3b8" />
      <line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${h - pad}" stroke="#94a3b8" />
      <text x="4" y="${pad + 4}" font-size="11" fill="#64748b">100%</text>
      <text x="10" y="${h / 2}" font-size="11" fill="#64748b">50%</text>
      <text x="16" y="${h - pad}" font-size="11" fill="#64748b">0%</text>
      <polyline fill="none" stroke="#2563eb" stroke-width="2.2" points="${ptsActual}" />
      <polyline fill="none" stroke="#f97316" stroke-width="2.2" stroke-dasharray="5,3" points="${ptsPred}" />
      <text x="${w - 210}" y="18" font-size="12" fill="#2563eb" font-weight="600">━ Actual</text>
      <text x="${w - 135}" y="18" font-size="12" fill="#f97316" font-weight="600">┈ Random Forest</text>
    </svg>`;
}

async function loadBenchmarks() {
  const res = await fetch("/api/benchmarks");
  const data = await res.json();

  document.querySelector("#tbl-allocation tbody").innerHTML = data.allocation_table
    .map(
      (r) => `<tr class="${r.algorithm === "Multi-criteria" ? "highlight-row" : ""}">
        <td>${r.algorithm}</td>
        <td>${r.avg_walking_distance_m} m</td>
        <td>${r.section_imbalance}</td>
        <td>${r.special_users_suited_pct}%</td>
        <td>${r.normal_in_special_pct}%</td>
        <td>${r.unserved_requests}</td>
      </tr>`
    )
    .join("");

  document.querySelector("#tbl-vision tbody").innerHTML = Object.entries(data.vision_table)
    .map(
      ([method, conds]) => `<tr class="${method.includes("Combined") ? "highlight-row" : ""}">
        <td>${method}</td>
        <td>${conds.normal}%</td>
        <td>${conds.light_change}%</td>
        <td>${conds.light_and_shadow}%</td>
      </tr>`
    )
    .join("");
}

async function loadEvents() {
  const res = await fetch("/api/events?limit=50");
  const data = await res.json();
  document.querySelector("#tbl-events tbody").innerHTML = data.events
    .map(
      (e) => `<tr>
        <td>#${e.id}</td>
        <td><strong>${e.bay_code}</strong></td>
        <td>${e.previous_status}</td>
        <td>${e.new_status}</td>
        <td>${e.source}</td>
        <td>${e.timestamp}</td>
      </tr>`
    )
    .join("");
}

async function loadKaggle() {
  const res = await fetch("/api/kaggle/status");
  const data = await res.json();
  const s = data.summary;

  document.querySelector("#tbl-kaggle-stats tbody").innerHTML = `
    <tr><th>Dataset File</th><td>${s.file_name}</td></tr>
    <tr><th>Size</th><td>${s.rows} rows &times; ${s.columns} columns (${s.unique_spots} spots)</td></tr>
    <tr><th>Date Range</th><td>${s.date_start} to ${s.date_end} (~${s.mean_step_hours} hours between rows)</td></tr>
    <tr><th>Time Continuity</th><td>Lag-1 correlation = ${s.occupancy_rate_lag1_corr} (independent snapshots, not 30-min series)</td></tr>
    <tr><th>Status Counts</th><td>Occupied: ${s.overall_status_counts.Occupied || 0} | Vacant: ${s.overall_status_counts.Vacant || 0}</td></tr>
  `;

  document.querySelector("#tbl-kaggle-sensors tbody").innerHTML = Object.entries(s.sensor_means_by_status)
    .map(
      ([st, vals]) => `<tr>
        <td><strong>${st}</strong></td>
        <td>${vals.Sensor_Reading_Proximity}</td>
        <td>${vals.Sensor_Reading_Pressure}</td>
        <td>${vals.Sensor_Reading_Ultrasonic}</td>
        <td>${vals.Weather_Temperature}</td>
        <td>${vals.Proximity_To_Exit}</td>
      </tr>`
    )
    .join("");

  renderKaggleSnapshot(data.snapshot);
}

function renderKaggleSnapshot(snapshot) {
  const container = document.getElementById("kaggle-zones-container");
  container.innerHTML = "";
  Object.keys(snapshot.zones)
    .sort()
    .forEach((zone) => {
      const zInfo = snapshot.zones[zone];
      const zoneSpots = snapshot.spots.filter((sp) => sp.section === zone);
      const card = document.createElement("div");
      card.className = "card section-card";
      card.innerHTML = `
        <div class="section-header">
          <h2>${zone} <span class="badge-mid">Latest Kaggle Spot State</span></h2>
          <span class="sec-count">Free: ${zInfo.vacant || 0}/${zInfo.total} | Reserved: ${zInfo.reserved || 0}</span>
        </div>
        <div class="bay-grid"></div>
      `;
      const grid = card.querySelector(".bay-grid");
      zoneSpots.forEach((sp) => {
        const div = document.createElement("div");
        div.className = `bay ${sp.status}`;
        div.innerHTML = `<div>${sp.code} ${sp.ev_flag ? "⚡" : ""}</div><div class="bay-meta">${sp.distance_to_exit} m</div>`;
        div.title = `Spot ${sp.code} (${sp.section}) | ${sp.distance_to_exit} m | ${sp.status}`;
        grid.appendChild(div);
      });
      container.appendChild(card);
    });
}

async function allocateKaggle(vehicleType) {
  const algorithm = document.getElementById("kaggle-algo-select").value;
  const banner = document.getElementById("kaggle-banner");
  const res = await fetch("/api/kaggle/allocate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ vehicle_type: vehicleType, algorithm }),
  });
  const data = await res.json();
  banner.classList.remove("hidden", "error");
  if (!res.ok) {
    banner.classList.add("error");
    banner.textContent = data.detail || "No suitable Kaggle spot available.";
    return;
  }
  const a = data.allocation;
  let txt = `Assigned Kaggle Spot ${a.bay_code} (${a.section}, ${a.distance_to_exit} m walk) for ${a.vehicle_type.toUpperCase()}.`;
  if (a.breakdown && a.breakdown.balance_term !== undefined) {
    txt += ` Score = ${a.score} (Distance: ${a.breakdown.distance_term}, Balance: +${a.breakdown.balance_term}, Penalty: ${a.breakdown.penalty_term})`;
  }
  banner.textContent = txt;
  renderKaggleSnapshot(data.snapshot);
}

async function resetKaggle() {
  document.getElementById("kaggle-banner").classList.add("hidden");
  const res = await fetch("/api/kaggle/reset", { method: "POST" });
  const data = await res.json();
  renderKaggleSnapshot(data.snapshot);
}

connectWebSocket();
loadInitialLot();
loadForecast();

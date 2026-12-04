/* Live demo client: one multiplexed SSE connection carries every request's
 * tokens plus the engine metrics snapshot. No polling loops, no per-request
 * EventSource connections (browsers cap those at ~6 per origin). */

const $ = (id) => document.getElementById(id);

const ui = {
  connDot: $("conn-dot"),
  badgeConn: $("badge-conn"),
  badgeDevice: $("badge-device"),
  badgeBatch: $("badge-batch"),
  prompt: $("prompt"),
  maxNew: $("max-new"),
  burstN: $("burst-n"),
  burstLabel: $("burst-label"),
  generate: $("generate"),
  burst: $("burst"),
  output: $("output"),
  mainStatus: $("main-status"),
  lanes: $("lanes"),
  lanesCount: $("lanes-count"),
  tps: $("m-tps"),
  ttft: $("m-ttft"),
  itl50: $("m-itl50"),
  itl95: $("m-itl95"),
  batch: $("m-batch"),
  queue: $("m-queue"),
  step: $("m-step"),
  total: $("m-total"),
  kvText: $("m-kv-text"),
  kvFill: $("m-kv-fill"),
  spark: $("spark"),
};

const state = {
  mainId: null,
  lanes: new Map(), // request id -> {el, textEl, footEl, prompt, tokens}
  tpsHistory: [],
  maxBatch: "?",
};

const fmt = (v, digits = 1, suffix = "") =>
  v === null || v === undefined || Number.isNaN(v) ? "—" : `${Number(v).toFixed(digits)}${suffix}`;

/* -- lanes -------------------------------------------------------------- */
function createLane(id, prompt) {
  if (state.lanes.has(id)) return state.lanes.get(id);

  const el = document.createElement("div");
  el.className = "lane active";
  el.innerHTML = `
    <div class="lane-head">
      <span class="lane-prompt"></span>
      <span class="lane-id">#${id}</span>
    </div>
    <div class="lane-text"></div>
    <div class="lane-foot">queued…</div>`;
  el.querySelector(".lane-prompt").textContent = prompt || "(prompt)";
  const entry = {
    el,
    textEl: el.querySelector(".lane-text"),
    footEl: el.querySelector(".lane-foot"),
    tokens: 0,
  };
  state.lanes.set(id, entry);
  ui.lanes.appendChild(el);
  trimLanes();
  updateLaneCount();
  return entry;
}

function trimLanes() {
  const done = [...state.lanes.values()].filter((l) => l.el.classList.contains("done"));
  while (state.lanes.size > 24 && done.length) {
    const oldest = done.shift();
    oldest.el.remove();
    for (const [id, lane] of state.lanes) {
      if (lane === oldest) state.lanes.delete(id);
    }
  }
}

function updateLaneCount() {
  const active = [...state.lanes.values()].filter((l) => !l.el.classList.contains("done")).length;
  ui.lanesCount.textContent = state.lanes.size
    ? `${state.lanes.size} request${state.lanes.size === 1 ? "" : "s"} shown · ${active} in flight`
    : "none yet — press “Fire N concurrent”";
}

/* -- SSE ---------------------------------------------------------------- */
function connect() {
  const es = new EventSource("/api/events");

  es.onopen = () => {
    ui.connDot.classList.add("live");
    ui.connDot.classList.remove("down");
    ui.badgeConn.textContent = "live";
    ui.badgeConn.className = "badge live";
  };

  es.onerror = () => {
    ui.connDot.classList.remove("live");
    ui.connDot.classList.add("down");
    ui.badgeConn.textContent = "reconnecting…";
    ui.badgeConn.className = "badge down";
  };

  es.onmessage = (msg) => {
    let ev;
    try {
      ev = JSON.parse(msg.data);
    } catch {
      return;
    }
    handleEvent(ev);
  };
}

function handleEvent(ev) {
  switch (ev.type) {
    case "hello":
      ui.badgeDevice.textContent = `device: ${ev.device}`;
      ui.badgeBatch.textContent = `max batch: ${ev.max_batch_size}`;
      state.maxBatch = ev.max_batch_size;
      break;

    case "request_started":
      createLane(ev.id, ev.prompt);
      break;

    case "token": {
      const lane = state.lanes.get(ev.id);
      if (lane) {
        lane.textEl.textContent += ev.text;
        lane.textEl.scrollTop = lane.textEl.scrollHeight;
        lane.tokens = ev.tokens;
        lane.footEl.textContent = `${ev.tokens} tokens`;
      }
      if (ev.id === state.mainId) {
        ui.output.textContent += ev.text;
        ui.output.scrollTop = ui.output.scrollHeight;
        ui.mainStatus.textContent = `${ev.tokens} tokens`;
      }
      break;
    }

    case "request_done": {
      const lane = state.lanes.get(ev.id);
      if (lane) {
        lane.el.classList.remove("active");
        lane.el.classList.add("done");
        lane.footEl.textContent = `${ev.tokens} tok · ${fmt(ev.elapsed_ms, 0, " ms")} · ${ev.reason}`;
      }
      if (ev.id === state.mainId) {
        ui.mainStatus.textContent = `done · ${ev.tokens} tokens · TTFT ${fmt(ev.ttft_ms, 0, " ms")}`;
        ui.generate.disabled = false;
        state.mainId = null;
      }
      updateLaneCount();
      break;
    }

    case "metrics":
      renderMetrics(ev);
      break;
  }
}

/* -- HUD ---------------------------------------------------------------- */
function renderMetrics(m) {
  ui.tps.textContent = fmt(m.tokens_per_sec, 1);
  ui.ttft.textContent = m.ttft_ms_p50 === null ? "—" : `${fmt(m.ttft_ms_p50, 0)} / ${fmt(m.ttft_ms_last, 0)} ms`;
  ui.itl50.textContent = fmt(m.itl_ms_p50, 1, " ms");
  ui.itl95.textContent = fmt(m.itl_ms_p95, 1, " ms");
  ui.batch.textContent = m.batch_size;
  ui.batch.parentElement.classList.toggle("hot", m.batch_size > 1);
  ui.queue.textContent = `${m.waiting} / ${m.running}`;
  ui.step.textContent = m.step_ms_last ? fmt(m.step_ms_last, 1, " ms") : "—";
  ui.total.textContent = m.tokens_total;

  const used = m.total_blocks ? `${m.kv_used_blocks} / ${m.total_blocks} blocks (${fmt(m.kv_used_pct, 1, "%")})` : "—";
  ui.kvText.textContent = used;
  ui.kvFill.style.width = `${m.total_blocks ? (100 * m.kv_used_blocks) / m.total_blocks : 0}%`;

  state.tpsHistory.push(m.tokens_per_sec || 0);
  if (state.tpsHistory.length > 30) state.tpsHistory.shift();
  drawSpark();
}

function drawSpark() {
  const canvas = ui.spark;
  const dpr = window.devicePixelRatio || 1;
  const cssWidth = canvas.clientWidth || 520;
  const cssHeight = 72;
  if (canvas.width !== Math.round(cssWidth * dpr)) {
    canvas.width = Math.round(cssWidth * dpr);
    canvas.height = Math.round(cssHeight * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssWidth, cssHeight);

  const data = state.tpsHistory;
  const max = Math.max(1, ...data);
  const n = Math.max(data.length - 1, 1);

  ctx.strokeStyle = "#262b35";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, cssHeight - 0.5);
  ctx.lineTo(cssWidth, cssHeight - 0.5);
  ctx.stroke();

  if (data.length < 2) return;

  ctx.beginPath();
  data.forEach((v, i) => {
    const x = (i / n) * cssWidth;
    const y = cssHeight - 4 - (v / max) * (cssHeight - 12);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = "#8fb4d9";
  ctx.lineWidth = 1.5;
  ctx.stroke();

  ctx.lineTo(cssWidth, cssHeight);
  ctx.lineTo(0, cssHeight);
  ctx.closePath();
  ctx.fillStyle = "rgba(143, 180, 217, 0.12)";
  ctx.fill();
}

/* -- actions ------------------------------------------------------------ */
async function startGeneration() {
  const prompt = ui.prompt.value.trim();
  if (!prompt) return;
  ui.generate.disabled = true;
  ui.output.textContent = "";
  ui.mainStatus.textContent = "submitting…";
  try {
    const res = await fetch("/api/requests", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, max_new_tokens: Number(ui.maxNew.value) || 48 }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
    const body = await res.json();
    state.mainId = body.id;
    const note = body.notes && body.notes.length ? ` · ${body.notes.join("; ")}` : "";
    ui.mainStatus.textContent = `#${body.id} · ${body.prompt_tokens} prompt tokens${note}`;
  } catch (err) {
    ui.mainStatus.textContent = `error: ${err.message}`;
    ui.generate.disabled = false;
  }
}

async function fireBurst() {
  const n = Math.max(1, Math.min(32, Number(ui.burstN.value) || 8));
  ui.burst.disabled = true;
  try {
    const res = await fetch("/api/burst", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ n, max_new_tokens: Number(ui.maxNew.value) || 40 }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
  } catch (err) {
    ui.mainStatus.textContent = `burst error: ${err.message}`;
  } finally {
    ui.burst.disabled = false;
  }
}

ui.generate.addEventListener("click", startGeneration);
ui.burst.addEventListener("click", fireBurst);
ui.burstN.addEventListener("input", () => {
  ui.burstLabel.textContent = ui.burstN.value || "8";
});
ui.prompt.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") startGeneration();
});

connect();

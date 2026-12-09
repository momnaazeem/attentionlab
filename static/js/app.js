/* AttentionLab app wiring: views, uploads, jobs polling, results, compare,
   history, language switching (re-renders without losing the result). */

const $ = (sel) => document.querySelector(sel);

const state = {
  file: null,
  fileA: null,
  fileB: null,
  result: null,
  compare: null,
  renderer: null,
  samples: [],
};

const STAGE_ORDER = ["prepare", "saliency", "ai", "scoring", "done"];

function showView(id) {
  ["homeView", "analyzingView", "resultView", "compareView"].forEach((v) => {
    document.getElementById(v).classList.toggle("hidden", v !== id);
  });
  window.scrollTo({ top: 0 });
}

function scoreColor(score) {
  return score >= 75 ? "#22C55E" : score >= 50 ? "#F59E0B" : "#EF4444";
}

function scoreClass(score) {
  return score >= 75 ? "good" : score >= 50 ? "mid" : "bad";
}

/* ---------------- analyzing screen ---------------- */
function setStage(stage) {
  const idx = STAGE_ORDER.indexOf(stage);
  document.querySelectorAll(".stage-list li").forEach((li) => {
    const s = li.getAttribute("data-stage");
    const liIdx = STAGE_ORDER.indexOf(s);
    li.classList.toggle("done", liIdx < idx || stage === "done");
    li.classList.toggle("active", liIdx === idx && stage !== "done");
  });
}

async function runJob(jobPromise, previewUrl) {
  showView("analyzingView");
  setStage("prepare");
  if (previewUrl) $("#scanImage").src = previewUrl;
  try {
    const { job_id } = await jobPromise;
    const result = await API.pollJob(job_id, setStage);
    renderResult(result);
  } catch (err) {
    showView("homeView");
    const el = $("#uploadError");
    el.textContent = friendlyError(err);
    el.classList.remove("hidden");
  }
}

/* ---------------- result rendering ---------------- */
async function renderResult(result) {
  state.result = result;
  showView("resultView");
  if (state.renderer) state.renderer.stop();
  state.renderer = new AttentionCanvas($("#mainCanvas"));
  await state.renderer.load(result);
  syncLayerControls();

  // Gauge animation
  const arc = $("#gaugeArc");
  const circumference = 326.7;
  arc.style.stroke = scoreColor(result.score);
  requestAnimationFrame(() => {
    arc.style.strokeDashoffset = String(circumference * (1 - result.score / 100));
  });
  animateNumber($("#scoreNumber"), result.score);
  $("#elapsedVal").textContent = result.elapsed_seconds != null ? result.elapsed_seconds : "–";
  $("#aiVal").textContent = result.ai_used ? t("ai_used") : t("ai_unavailable");

  // Sub-score bars
  const subs = $("#subScores");
  subs.innerHTML = "";
  Object.keys(result.sub_scores || {}).forEach((key) => {
    const val = result.sub_scores[key];
    const row = document.createElement("div");
    row.className = "sub-row";
    row.innerHTML = `<span>${t("sub_" + key) || key}</span>
      <div class="sub-track"><div class="sub-fill" style="background:${scoreColor(val)}"></div></div>
      <span class="sub-val">${val}</span>`;
    subs.appendChild(row);
    requestAnimationFrame(() => {
      row.querySelector(".sub-fill").style.width = val + "%";
    });
  });

  // Attention share list
  const share = $("#shareList");
  share.innerHTML = "";
  const elements = [...(result.elements || [])].sort(
    (a, b) => (b.attention_share || 0) - (a.attention_share || 0));
  if (!elements.length) {
    share.innerHTML = `<p class="none-note">${t("ai_unavailable")}</p>`;
  }
  elements.forEach((el) => {
    const low = (el.kind === "cta" || el.kind === "price") && (el.attention_share || 0) < 6;
    const row = document.createElement("div");
    row.className = "share-row" + (low ? " low" : "");
    row.innerHTML = `<span>${el.label}</span><span class="share-pct">${(el.attention_share || 0)}%</span>
      <div class="share-bar"><div class="share-fill" style="width:${Math.min(100, (el.attention_share || 0) * 2.2)}%"></div></div>`;
    share.appendChild(row);
  });

  // Ignored list
  const ignored = $("#ignoredList");
  ignored.innerHTML = "";
  if (!result.ignored || !result.ignored.length) {
    ignored.innerHTML = `<p class="none-note">${t("ignored_none")}</p>`;
  }
  (result.ignored || []).forEach((ig) => {
    const item = document.createElement("div");
    item.className = "ignored-item" + (ig.critical ? " critical" : "");
    item.innerHTML = `<div class="ig-head"><span>${ig.label || ig.element_id}</span>
      ${ig.critical ? `<span class="crit-badge">${t("critical")}</span>` : ""}</div>
      <p>${ig.reason || ""}</p>`;
    ignored.appendChild(item);
  });

  $("#summaryText").textContent = result.summary || "";

  // Fixes
  const fixes = $("#fixList");
  fixes.innerHTML = "";
  (result.fixes || []).forEach((fix) => {
    const item = document.createElement("div");
    item.className = "fix-item";
    const prio = Math.min(3, Math.max(1, fix.priority || 2));
    item.innerHTML = `<div class="fix-head"><span class="prio p${prio}">${t("priority")} ${prio}</span><h4>${fix.title}</h4></div>
      <p>${fix.detail || ""}</p>
      ${fix.expected_effect ? `<p class="effect">${t("expected_effect")}: ${fix.expected_effect}</p>` : ""}
      ${fix.suggested_bbox ? `<button type="button" class="show-btn">${t("show_on_image")}</button>` : ""}`;
    const btn = item.querySelector(".show-btn");
    if (btn) {
      btn.addEventListener("click", () => {
        state.renderer.setState({ fixBox: fix.suggested_bbox, heatmap: true });
        $("#layerHeatmap").checked = true;
        $("#mainCanvas").scrollIntoView({ behavior: "smooth", block: "center" });
      });
    }
    fixes.appendChild(item);
  });

  loadHistory();
}

function animateNumber(el, target) {
  const start = performance.now();
  const dur = 1000;
  const step = (now) => {
    const p = Math.min(1, (now - start) / dur);
    el.textContent = String(Math.round(target * p));
    if (p < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function syncLayerControls() {
  if (!state.renderer) return;
  const splitOn = $("#layerBeforeAfter").checked;
  state.renderer.setState({
    heatmap: $("#layerHeatmap").checked,
    opacity: Number($("#opacityRange").value) / 100,
    gaze: $("#layerGaze").checked,
    ignored: $("#layerIgnored").checked,
    confusion: $("#layerConfusion").checked,
    split: splitOn ? Number($("#splitRange").value) / 100 : null,
  });
  $("#splitRange").classList.toggle("hidden", !splitOn);
}

/* ---------------- history ---------------- */
async function loadHistory() {
  try {
    const items = await API.history();
    const list = $("#historyList");
    list.innerHTML = "";
    if (!items.length) {
      list.innerHTML = `<p class="none-note">${t("history_empty")}</p>`;
      return;
    }
    items.forEach((item) => {
      const row = document.createElement("button");
      row.type = "button";
      row.className = "history-item";
      const date = item.created_at ? new Date(item.created_at).toLocaleString() : "";
      row.innerHTML = `<span>${item.filename}</span>
        <span class="h-score ${scoreClass(item.score)}">${item.score}/100</span>
        <span class="h-date">${date}</span>`;
      row.addEventListener("click", async () => {
        try {
          const result = await API.analysis(item.id);
          renderResult(result);
        } catch (e) { /* history entry without a stored result */ }
      });
      list.appendChild(row);
    });
  } catch (e) { /* history is non-critical */ }
}

/* ---------------- samples ---------------- */
async function loadSamples() {
  try {
    state.samples = await API.samples();
    const row = $("#sampleRow");
    row.innerHTML = "";
    state.samples.forEach((sample) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-item";
      btn.innerHTML = `<img src="${sample.image_url}" alt=""><span>${sample.name}</span>`;
      btn.addEventListener("click", () => {
        $("#uploadError").classList.add("hidden");
        runJob(API.analyzeSample(sample.id, currentLang), sample.image_url);
      });
      row.appendChild(btn);
    });
  } catch (e) { /* samples optional */ }
}

/* ---------------- compare ---------------- */
async function renderCompare(data) {
  state.compare = data;
  showView("compareView");
  const winnerName = data.winner === "a" ? "Design A" : "Design B";
  const winScore = data.winner === "a" ? data.a.score : data.b.score;
  $("#winnerBanner").textContent = `${t("winner")}: ${winnerName} — ${winScore}/100`;
  $("#compareReason").textContent = data.reason || "";
  $("#cmpScoreA").textContent = data.a.score + "/100";
  $("#cmpScoreB").textContent = data.b.score + "/100";
  await drawMiniCompare($("#cmpCanvasA"), data.a);
  await drawMiniCompare($("#cmpCanvasB"), data.b);
}

/* ---------------- wiring ---------------- */
function bindFileSlot(zoneEl, inputEl, onFile) {
  zoneEl.addEventListener("click", () => inputEl.click());
  inputEl.addEventListener("change", () => {
    if (inputEl.files && inputEl.files[0]) onFile(inputEl.files[0]);
  });
  zoneEl.addEventListener("dragover", (e) => { e.preventDefault(); zoneEl.classList.add("dragover"); });
  zoneEl.addEventListener("dragleave", () => zoneEl.classList.remove("dragover"));
  zoneEl.addEventListener("drop", (e) => {
    e.preventDefault();
    zoneEl.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) onFile(e.dataTransfer.files[0]);
  });
}

function init() {
  applyI18n();

  document.querySelectorAll(".lang-toggle button").forEach((btn) => {
    btn.addEventListener("click", () => setLang(btn.getAttribute("data-lang")));
  });
  $("#projectorBtn").addEventListener("click", () => {
    document.body.classList.toggle("projector");
  });

  bindFileSlot($("#dropZone"), $("#fileInput"), (file) => {
    state.file = file;
    $("#chosenFileName").textContent = file.name;
  });

  $("#analyzeBtn").addEventListener("click", () => {
    const errEl = $("#uploadError");
    if (!state.file) {
      errEl.textContent = t("error_pick_file");
      errEl.classList.remove("hidden");
      return;
    }
    errEl.classList.add("hidden");
    const preview = URL.createObjectURL(state.file);
    runJob(API.analyze(state.file, $("#goalSelect").value, currentLang), preview);
  });

  const slotSetup = (slotId, inputId, key) => {
    const slot = $(slotId);
    bindFileSlot(slot, $(inputId), (file) => {
      state[key] = file;
      slot.querySelector(".chosen-name").textContent = file.name;
    });
  };
  slotSetup("#slotA", "#fileA", "fileA");
  slotSetup("#slotB", "#fileB", "fileB");

  $("#compareBtn").addEventListener("click", async () => {
    const errEl = $("#compareError");
    if (!state.fileA || !state.fileB) {
      errEl.textContent = t("error_pick_two");
      errEl.classList.remove("hidden");
      return;
    }
    errEl.classList.add("hidden");
    try {
      const data = await API.compare(state.fileA, state.fileB, currentLang);
      renderCompare(data);
    } catch (err) {
      errEl.textContent = friendlyError(err);
      errEl.classList.remove("hidden");
    }
  });

  $("#compareSamplesBtn").addEventListener("click", async () => {
    const errEl = $("#compareError");
    errEl.classList.add("hidden");
    try {
      const data = await API.compareSamples(currentLang);
      renderCompare(data);
    } catch (err) {
      errEl.textContent = friendlyError(err);
      errEl.classList.remove("hidden");
    }
  });

  // Layer controls
  ["layerHeatmap", "layerGaze", "layerIgnored", "layerConfusion", "layerBeforeAfter"]
    .forEach((id) => $("#" + id).addEventListener("change", syncLayerControls));
  $("#opacityRange").addEventListener("input", syncLayerControls);
  $("#splitRange").addEventListener("input", syncLayerControls);

  // Confusion tooltip on hover / tap
  const canvas = $("#mainCanvas");
  const tip = $("#confusionTip");
  canvas.addEventListener("pointermove", (event) => {
    if (!state.renderer || !state.result || !$("#layerConfusion").checked) {
      tip.classList.add("hidden");
      return;
    }
    const { nx, ny } = state.renderer.pointerInfo(event);
    const cp = state.renderer.confusionAt(nx, ny);
    if (cp) {
      tip.textContent = cp.issue;
      const holder = canvas.parentElement.getBoundingClientRect();
      tip.style.left = Math.min(holder.width - 250, Math.max(6, (event.clientX - holder.left) + 14)) + "px";
      tip.style.top = Math.max(6, (event.clientY - holder.top) - 10) + "px";
      tip.classList.remove("hidden");
    } else {
      tip.classList.add("hidden");
    }
  });
  canvas.addEventListener("pointerleave", () => tip.classList.add("hidden"));

  // Downloads + back buttons
  $("#dlPngBtn").addEventListener("click", () => {
    if (state.result) window.open(`/api/analysis/${state.result.id}/report.png?lang=${currentLang}`, "_blank");
  });
  $("#dlPdfBtn").addEventListener("click", () => {
    if (state.result) window.open(`/api/analysis/${state.result.id}/report.pdf?lang=${currentLang}`, "_blank");
  });
  $("#backHomeBtn").addEventListener("click", () => showView("homeView"));
  $("#backHomeBtn2").addEventListener("click", () => showView("homeView"));
  $("#fullA").addEventListener("click", () => { if (state.compare) renderResult(state.compare.a); });
  $("#fullB").addEventListener("click", () => { if (state.compare) renderResult(state.compare.b); });

  // Demo badge + data loads
  API.config().then((cfg) => {
    $("#demoBadge").classList.toggle("hidden", !cfg.demo_mode);
  }).catch(() => {});
  loadSamples();
  loadHistory();
}

// Language switch: re-render the current result without losing it.
window.onLanguageChanged = () => {
  if (state.result && !$("#resultView").classList.contains("hidden")) {
    renderResult(state.result);
  }
  loadHistory();
};

document.addEventListener("DOMContentLoaded", init);

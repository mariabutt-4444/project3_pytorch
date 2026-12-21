// Vanilla JavaScript for Steam Game Popularity Predictor Cyberpunk Dashboard

const TIER_INFO = {
  Low: {
    display: "Hidden gem",
    range: "Under 20,000 owners",
  },
  Medium: {
    display: "Rising",
    range: "20,000 to 100,000 owners",
  },
  High: {
    display: "Viral",
    range: "Over 100,000 owners",
  },
};

const MODEL_LABELS = {
  pytorch_mlp: "PyTorch MLP",
  logistic_regression: "Logistic Regression",
  random_forest: "Random Forest",
  dummy_majority: "Dummy (Majority Class)",
};

const ABLATION_LABELS = {
  only_release_year: "Only release_year (1 feature)",
  without_release_year: "Without release_year (21 features)",
  all_22_features: "All 22 features",
};

const TAB_TITLES = {
  overview: "Overview",
  predictor: "Game Predictor",
  "model-lab": "Model Lab",
  experiments: "Experiments",
  registry: "Model Registry",
  settings: "Settings",
};

let cachedMetrics = null;
let cachedOptions = null;
let ringAnimationId = null;
const sessionHistory = [];
const endpointSources = new Map();

function updateFooterSummary() {
  const footerEl = document.getElementById("footer-years");
  if (!footerEl) {
    return;
  }
  const totalGames = cachedMetrics
    ? (
        cachedMetrics.split_sizes.train +
        cachedMetrics.split_sizes.val +
        cachedMetrics.split_sizes.test
      ).toLocaleString()
    : null;
  if (totalGames && cachedOptions) {
    footerEl.textContent = `Trained on ${totalGames} Steam games released ${cachedOptions.year_min} to ${cachedOptions.year_max}.`;
  } else if (totalGames) {
    footerEl.textContent = `Trained on ${totalGames} Steam games.`;
  } else if (cachedOptions) {
    footerEl.textContent = `Steam games released ${cachedOptions.year_min} to ${cachedOptions.year_max}.`;
  }
}

// ==================== WEB AUDIO API ENGINE (BGM + SFX) ====================
const audioEngine = (() => {
  let ctx = null;
  let sfxMasterGain = null;
  let bgmMasterGain = null;
  let bgmFilter = null;
  let bgmTimer = null;
  let bgmOscs = [];
  let bgmState = "stopped"; // "stopped" | "playing" | "paused"
  let bgmMuted = false;
  let sfxEnabled = true;
  let bgmVolume = 0.35;
  let sfxVolume = 0.45;
  let stepIndex = 0;
  let lastHoverAt = 0;

  // Cyberpunk ambient progression (D minor / Fmaj7 / C / Am9 frequencies in Hz)
  const BASS_PATTERN = [73.42, 73.42, 87.31, 65.41, 55.0, 55.0, 65.41, 82.41];
  const ARP_NOTES = [293.66, 349.23, 440.0, 523.25, 440.0, 349.23, 329.63, 261.63];

  function ensureContext() {
    if (ctx) {
      if (ctx.state === "suspended") {
        ctx.resume().catch(() => {});
      }
      return ctx;
    }
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) {
      return null;
    }
    ctx = new AudioCtx();
    sfxMasterGain = ctx.createGain();
    sfxMasterGain.gain.value = sfxEnabled ? sfxVolume : 0;
    sfxMasterGain.connect(ctx.destination);

    bgmMasterGain = ctx.createGain();
    bgmMasterGain.gain.value = bgmMuted ? 0 : bgmVolume;
    bgmFilter = ctx.createBiquadFilter();
    bgmFilter.type = "lowpass";
    bgmFilter.frequency.value = 680;
    bgmFilter.Q.value = 1.4;
    bgmFilter.connect(bgmMasterGain);
    bgmMasterGain.connect(ctx.destination);
    return ctx;
  }

  function playTone(freq, duration, type, volumeScale, endFreq = null) {
    if (!sfxEnabled) {
      return;
    }
    try {
      const audioCtx = ensureContext();
      if (!audioCtx) {
        return;
      }
      const now = audioCtx.currentTime;
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.type = type;
      osc.frequency.setValueAtTime(freq, now);
      if (endFreq !== null) {
        osc.frequency.exponentialRampToValueAtTime(Math.max(20, endFreq), now + duration);
      }
      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.linearRampToValueAtTime(0.18 * volumeScale, now + 0.01);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + duration);
      osc.connect(gain);
      gain.connect(sfxMasterGain);
      osc.start(now);
      osc.stop(now + duration + 0.02);
    } catch (_) {
      // Never let Web Audio failures interrupt UI or predictions
    }
  }

  function playSfx(kind, flagOn = true) {
    if (!sfxEnabled) {
      return;
    }
    if (kind === "hover") {
      const now = performance.now();
      if (now - lastHoverAt < 90) {
        return;
      }
      lastHoverAt = now;
      playTone(960, 0.025, "sine", 0.2);
      return;
    }
    if (kind === "click") {
      playTone(620, 0.045, "triangle", 0.45, 420);
      return;
    }
    if (kind === "tab") {
      playTone(340, 0.08, "sine", 0.42, 540);
      return;
    }
    if (kind === "toggle") {
      playTone(flagOn ? 460 : 620, 0.055, "triangle", 0.4, flagOn ? 680 : 380);
      return;
    }
    if (kind === "success") {
      [523.25, 659.25, 783.99, 987.77].forEach((freq, idx) => {
        setTimeout(() => playTone(freq, 0.14, "triangle", 0.45), idx * 55);
      });
      return;
    }
    if (kind === "notify") {
      playTone(320, 0.09, "sine", 0.45, 220);
      setTimeout(() => playTone(240, 0.1, "sine", 0.35, 190), 85);
      return;
    }
    if (kind === "transition") {
      playTone(260, 0.075, "sine", 0.3, 410);
    }
  }

  function startBgmLoop() {
    const audioCtx = ensureContext();
    if (!audioCtx) {
      return false;
    }
    stopBgmNodes();

    // Soft warm cyberpunk sub-pad oscillators
    const pad1 = audioCtx.createOscillator();
    const pad2 = audioCtx.createOscillator();
    const padGain = audioCtx.createGain();
    pad1.type = "sawtooth";
    pad2.type = "triangle";
    pad1.frequency.value = 73.42;
    pad2.frequency.value = 110.0;
    padGain.gain.value = 0.08;
    pad1.connect(padGain);
    pad2.connect(padGain);
    padGain.connect(bgmFilter);
    pad1.start();
    pad2.start();
    bgmOscs = [pad1, pad2];

    const tick = () => {
      if (bgmState !== "playing" || !ctx) {
        return;
      }
      const now = ctx.currentTime;
      const bassFreq = BASS_PATTERN[stepIndex % BASS_PATTERN.length];
      const arpFreq = ARP_NOTES[stepIndex % ARP_NOTES.length];
      pad1.frequency.setTargetAtTime(bassFreq, now, 0.12);
      pad2.frequency.setTargetAtTime(bassFreq * 1.5, now, 0.12);

      // Gentle plucked synth pulse
      const arpOsc = ctx.createOscillator();
      const arpGain = ctx.createGain();
      arpOsc.type = "triangle";
      arpOsc.frequency.setValueAtTime(arpFreq, now);
      arpGain.gain.setValueAtTime(0.0001, now);
      arpGain.gain.linearRampToValueAtTime(0.055, now + 0.02);
      arpGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.42);
      arpOsc.connect(arpGain);
      arpGain.connect(bgmFilter);
      arpOsc.start(now);
      arpOsc.stop(now + 0.45);

      // Subtle filter sweep
      const sweep = 520 + 260 * Math.sin(stepIndex * 0.4);
      bgmFilter.frequency.setTargetAtTime(sweep, now, 0.25);
      stepIndex += 1;
    };

    tick();
    bgmTimer = window.setInterval(tick, 500);
    return true;
  }

  function stopBgmNodes() {
    if (bgmTimer !== null) {
      clearInterval(bgmTimer);
      bgmTimer = null;
    }
    bgmOscs.forEach((osc) => {
      try {
        osc.stop();
        osc.disconnect();
      } catch (_) {}
    });
    bgmOscs = [];
  }

  function playBgm() {
    bgmState = "playing";
    const ok = startBgmLoop();
    if (ok && bgmMasterGain && ctx) {
      bgmMasterGain.gain.setTargetAtTime(bgmMuted ? 0 : bgmVolume, ctx.currentTime, 0.08);
    }
  }

  function pauseBgm() {
    if (bgmState !== "playing") {
      return;
    }
    bgmState = "paused";
    stopBgmNodes();
  }

  function resumeBgm() {
    if (bgmState !== "paused") {
      return;
    }
    playBgm();
  }

  function stopBgm() {
    bgmState = "stopped";
    stepIndex = 0;
    stopBgmNodes();
  }

  function toggleMuteBgm() {
    bgmMuted = !bgmMuted;
    if (bgmMasterGain && ctx) {
      bgmMasterGain.gain.setTargetAtTime(bgmMuted ? 0 : bgmVolume, ctx.currentTime, 0.04);
    }
    return bgmMuted;
  }

  function setBgmVolume(pct) {
    bgmVolume = Math.max(0, Math.min(1, pct / 100));
    if (bgmMasterGain && ctx && !bgmMuted) {
      bgmMasterGain.gain.setTargetAtTime(bgmVolume, ctx.currentTime, 0.04);
    }
  }

  function setSfxEnabled(enabled) {
    sfxEnabled = Boolean(enabled);
    if (sfxMasterGain && ctx) {
      sfxMasterGain.gain.setTargetAtTime(sfxEnabled ? sfxVolume : 0, ctx.currentTime, 0.03);
    }
  }

  function setSfxVolume(pct) {
    sfxVolume = Math.max(0, Math.min(1, pct / 100));
    if (sfxMasterGain && ctx && sfxEnabled) {
      sfxMasterGain.gain.setTargetAtTime(sfxVolume, ctx.currentTime, 0.03);
    }
  }

  return {
    playSfx,
    playBgm,
    pauseBgm,
    resumeBgm,
    stopBgm,
    toggleMuteBgm,
    setBgmVolume,
    setSfxEnabled,
    setSfxVolume,
    getState: () => ({ bgmState, bgmMuted, sfxEnabled }),
  };
})();

// ==================== UI HELPERS ====================
function showToast(message) {
  const toast = document.getElementById("toast-banner");
  toast.textContent = message;
  toast.hidden = false;
  audioEngine.playSfx("notify");
  window.clearTimeout(toast._timer);
  toast._timer = window.setTimeout(() => {
    toast.hidden = true;
  }, 4200);
}

function showFormError(message) {
  const errorEl = document.getElementById("form-error");
  if (!message) {
    errorEl.hidden = true;
    errorEl.textContent = "";
    return;
  }
  errorEl.textContent = message;
  errorEl.hidden = false;
}

function resetResultToPlaceholder() {
  document.getElementById("result-empty").hidden = false;
  document.getElementById("result-content").hidden = true;
}

function setApiStatus(isOnline, detail) {
  const pill = document.getElementById("api-status-pill");
  const text = document.getElementById("api-status-text");
  pill.classList.remove("is-checking", "is-online", "is-offline");
  pill.classList.add(isOnline ? "is-online" : "is-offline");
  text.textContent = detail;
}

function updateApiStatus() {
  if (endpointSources.size < 2) {
    setApiStatus(false, "Checking API...");
    return;
  }

  const sources = Array.from(endpointSources.values());
  const allLive = sources.every((source) => source === "api");
  const hasSavedData = sources.includes("saved");
  setApiStatus(allLive, allLive ? "API Connected" : hasSavedData ? "API Offline · Saved Data" : "API Unreachable");
}

async function fetchApiOrSavedData(endpoint, fallbackPath, key) {
  try {
    const response = await fetch(endpoint);
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const data = await response.json();
    endpointSources.set(key, "api");
    updateApiStatus();
    return { data, source: "api" };
  } catch (apiError) {
    try {
      const response = await fetch(fallbackPath);
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }
      const data = await response.json();
      endpointSources.set(key, "saved");
      updateApiStatus();
      return { data, source: "saved" };
    } catch (savedError) {
      endpointSources.set(key, "offline");
      updateApiStatus();
      throw new Error(`${endpoint} unavailable (${apiError.message}); saved data unavailable (${savedError.message}).`);
    }
  }
}

function formatScore(value) {
  return Number(value).toFixed(4);
}

// ==================== NAVIGATION & SIDEBAR ====================
function switchTab(tabName) {
  const panels = document.querySelectorAll(".tab-panel");
  const navButtons = document.querySelectorAll(".nav-item");

  panels.forEach((panel) => {
    const match = panel.id === `tab-${tabName}`;
    panel.hidden = !match;
    panel.classList.toggle("is-active", match);
  });

  navButtons.forEach((btn) => {
    const active = btn.dataset.tab === tabName;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });

  document.getElementById("active-section-title").textContent = TAB_TITLES[tabName] || "Dashboard";
  closeMobileDrawer();
}

function openMobileDrawer() {
  document.getElementById("sidebar").classList.add("is-open");
  document.getElementById("sidebar-backdrop").hidden = false;
  document.getElementById("menu-toggle").setAttribute("aria-expanded", "true");
}

function closeMobileDrawer() {
  document.getElementById("sidebar").classList.remove("is-open");
  document.getElementById("sidebar-backdrop").hidden = true;
  document.getElementById("menu-toggle").setAttribute("aria-expanded", "false");
}

// ==================== DATA LOADERS (/api/options & /api/metrics) ====================
async function loadOptions() {
  const start = performance.now();
  const diagEl = document.getElementById("diag-options");
  try {
    const { data: options, source } = await fetchApiOrSavedData(
      "/api/options",
      "/fallback-options.json",
      "options"
    );
    cachedOptions = options;
    const ms = Math.round(performance.now() - start);
    diagEl.textContent = source === "api" ? `200 OK (${ms} ms)` : "Saved project data · API offline";

    const ageSelect = document.getElementById("required_age");
    ageSelect.innerHTML = "";
    options.valid_ages.forEach((age) => {
      const opt = document.createElement("option");
      opt.value = String(age);
      opt.textContent = age === 0 ? "0 (Everyone)" : `${age}+`;
      ageSelect.appendChild(opt);
    });

    const yearSelect = document.getElementById("release_year");
    yearSelect.innerHTML = "";
    for (let year = options.year_min; year <= options.year_max; year += 1) {
      const opt = document.createElement("option");
      opt.value = String(year);
      opt.textContent = String(year);
      if (year === options.year_max) {
        opt.selected = true;
      }
      yearSelect.appendChild(opt);
    }

    const genresContainer = document.getElementById("genres-container");
    genresContainer.innerHTML = "";
    options.genres.forEach((genre) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip";
      btn.dataset.genre = genre;
      btn.setAttribute("aria-pressed", "false");
      btn.textContent = genre;
      btn.addEventListener("click", () => {
        const pressed = btn.getAttribute("aria-pressed") === "true";
        const nextState = !pressed;
        btn.setAttribute("aria-pressed", nextState ? "true" : "false");
        audioEngine.playSfx("toggle", nextState);
      });
      genresContainer.appendChild(btn);
    });

    document.getElementById("kpi-year-range").textContent = `Release years: ${options.year_min}–${options.year_max}`;
    updateFooterSummary();
  } catch (err) {
    diagEl.textContent = `Error: ${err.message}`;
    throw err;
  }
}

async function loadMetrics() {
  const start = performance.now();
  const diagEl = document.getElementById("diag-metrics");
  const tbody = document.getElementById("metrics-tbody");

  try {
    const { data: metrics, source } = await fetchApiOrSavedData(
      "/api/metrics",
      "/fallback-metrics.json",
      "metrics"
    );
    cachedMetrics = metrics;
    const ms = Math.round(performance.now() - start);
    diagEl.textContent = source === "api" ? `200 OK (${ms} ms)` : "Saved project data · API offline";

    renderOverview(metrics);
    renderModelLab(metrics);
    renderExperimentsAndRegistry(metrics);
  } catch (err) {
    diagEl.textContent = `Error: ${err.message}`;
    tbody.innerHTML = `<tr><td colspan="5" class="loading-cell">Failed to load model metrics.</td></tr>`;
  }
}

// ==================== RENDERERS ====================
function renderOverview(metrics) {
  const mlp = metrics.models.pytorch_mlp;
  const totalGames = metrics.split_sizes.train + metrics.split_sizes.val + metrics.split_sizes.test;

  document.getElementById("kpi-accuracy").textContent = `${(mlp.accuracy * 100).toFixed(1)}%`;
  document.getElementById("kpi-test-summary").textContent =
    `Evaluated once on ${metrics.split_sizes.test.toLocaleString()} held-out games`;
  document.getElementById("kpi-macro-f1").textContent = formatScore(mlp.macro_f1);
  const mlpCi = mlp.bootstrap_95ci?.macro_f1_ci95;
  document.getElementById("kpi-val-f1").textContent = mlpCi
    ? `95% CI [${mlpCi[0].toFixed(3)}, ${mlpCi[1].toFixed(3)}] · Val: ${formatScore(metrics.best_val_macro_f1)}`
    : `Val Macro-F1: ${formatScore(metrics.best_val_macro_f1)}`;
  document.getElementById("kpi-dataset-size").textContent = totalGames.toLocaleString();
  document.getElementById("kpi-split-summary").textContent =
    `${metrics.split_sizes.train} train / ${metrics.split_sizes.val} val / ${metrics.split_sizes.test} test`;
  document.getElementById("overview-train-badge").textContent =
    `${metrics.split_sizes.train.toLocaleString()} Train Rows`;
  document.getElementById("overview-run-id").textContent = `Run: ${metrics.best_run_id.slice(0, 8)}...`;
  updateFooterSummary();

  // Performance Comparison bars
  const perfContainer = document.getElementById("overview-perf-chart");
  perfContainer.innerHTML = "";
  Object.entries(metrics.models).forEach(([key, m]) => {
    const block = document.createElement("div");
    block.className = "perf-model-block";
    block.innerHTML = `
      <div class="perf-model-header">
        <span>${MODEL_LABELS[key] || key}</span>
        <span class="mono-val accent-cyan">F1 ${formatScore(m.macro_f1)}</span>
      </div>
      <div class="perf-bar-row">
        <span>Accuracy</span>
        <div class="perf-track"><div class="perf-fill fill-violet" style="width: ${(m.accuracy * 100).toFixed(1)}%"></div></div>
        <span class="mono-val">${(m.accuracy * 100).toFixed(1)}%</span>
      </div>
      <div class="perf-bar-row">
        <span>Macro-F1</span>
        <div class="perf-track"><div class="perf-fill fill-cyan" style="width: ${(m.macro_f1 * 100).toFixed(1)}%"></div></div>
        <span class="mono-val">${(m.macro_f1 * 100).toFixed(1)}%</span>
      </div>
    `;
    perfContainer.appendChild(block);
  });

  // Train class distribution bars
  const distContainer = document.getElementById("overview-class-bars");
  distContainer.innerHTML = "";
  const trainTotal = metrics.split_sizes.train;
  const barClasses = { Low: "prob-low", Medium: "prob-medium", High: "prob-high" };
  Object.entries(metrics.class_counts_train).forEach(([cls, count]) => {
    const pct = (count / trainTotal) * 100;
    const item = document.createElement("div");
    item.innerHTML = `
      <div class="dist-item-head">
        <span>${cls} (${TIER_INFO[cls]?.display || cls})</span>
        <span class="mono-val">${count} (${pct.toFixed(1)}%)</span>
      </div>
      <div class="dist-track">
        <div class="dist-fill ${barClasses[cls] || "prob-low"}" style="width: ${pct.toFixed(1)}%"></div>
      </div>
    `;
    distContainer.appendChild(item);
  });

  renderParamCards("overview-best-params", metrics.best_params);
}

function renderParamCards(containerId, params) {
  const grid = document.getElementById(containerId);
  grid.innerHTML = "";
  Object.entries(params).forEach(([paramName, paramValue]) => {
    const card = document.createElement("div");
    card.className = "param-card";

    const nameSpan = document.createElement("span");
    nameSpan.className = "param-name";
    nameSpan.textContent = paramName;

    const valSpan = document.createElement("span");
    valSpan.className = "param-val mono-val";
    valSpan.textContent =
      typeof paramValue === "number" && !Number.isInteger(paramValue)
        ? paramValue.toFixed(5)
        : String(paramValue);

    card.appendChild(nameSpan);
    card.appendChild(valSpan);
    grid.appendChild(card);
  });
}

function renderModelLab(metrics) {
  // Architecture visualization built from real best_params
  const arch = document.getElementById("arch-diagram");
  arch.innerHTML = "";
  const { n_layers, hidden_size, dropout } = metrics.best_params;
  const nodes = [{ title: "Input Layer", sub: "22 Pre-Launch Features" }];
  for (let i = 1; i <= n_layers; i += 1) {
    nodes.push({
      title: `Hidden ${i}`,
      sub: `Linear(${hidden_size}) · ReLU · Drop(${dropout.toFixed(2)})`,
    });
  }
  nodes.push({ title: "Output Layer", sub: "Linear(3) · Softmax" });

  nodes.forEach((node, idx) => {
    const div = document.createElement("div");
    div.className = "arch-node";
    div.innerHTML = `<strong>${node.title}</strong><span>${node.sub}</span>`;
    arch.appendChild(div);
    if (idx < nodes.length - 1) {
      const arrow = document.createElement("span");
      arrow.className = "arch-arrow";
      arrow.setAttribute("aria-hidden", "true");
      arrow.textContent = "→";
      arch.appendChild(arrow);
    }
  });

  // Comparison table
  const tbody = document.getElementById("metrics-tbody");
  const entries = Object.entries(metrics.models);
  const bestMacroF1 = Math.max(...entries.map(([, m]) => m.macro_f1));
  tbody.innerHTML = "";

  entries.forEach(([key, m]) => {
    const tr = document.createElement("tr");
    const isBest = m.macro_f1 === bestMacroF1;
    if (isBest) {
      tr.className = "best-row";
    }
    const ci = m.bootstrap_95ci?.macro_f1_ci95;
    const f1Text = ci
      ? `${formatScore(m.macro_f1)} <small class="card-sub">[${ci[0].toFixed(3)}, ${ci[1].toFixed(3)}]</small>`
      : formatScore(m.macro_f1);
    tr.innerHTML = `
      <td>${MODEL_LABELS[key] || key}</td>
      <td class="mono-val">${formatScore(m.accuracy)}</td>
      <td class="mono-val ${isBest ? "best-f1-cell" : ""}">${f1Text}</td>
      <td class="mono-val">${formatScore(m.macro_precision)}</td>
      <td class="mono-val">${formatScore(m.macro_recall)}</td>
    `;
    tbody.appendChild(tr);
  });

  renderConfusionMatrix(metrics.classes, metrics.models.pytorch_mlp.confusion_matrix);
  renderPerClassBreakdown("pytorch_mlp");
  renderAblationAndCv(metrics);
}

function renderAblationAndCv(metrics) {
  const abBody = document.getElementById("ablation-tbody");
  if (abBody && metrics.release_year_ablation) {
    abBody.innerHTML = "";
    Object.entries(metrics.release_year_ablation).forEach(([key, row]) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${ABLATION_LABELS[key] || key}</td>
        <td class="mono-val">${formatScore(row.val_macro_f1)}</td>
        <td class="mono-val accent-cyan">${formatScore(row.test_macro_f1)}</td>
        <td class="mono-val">${(row.test_accuracy * 100).toFixed(1)}%</td>
      `;
      abBody.appendChild(tr);
    });
  }

  const cvBody = document.getElementById("cv-tbody");
  if (cvBody && metrics.cv_5fold_train_val) {
    cvBody.innerHTML = "";
    Object.entries(metrics.cv_5fold_train_val).forEach(([key, row]) => {
      const tr = document.createElement("tr");
      const ci = row.macro_f1_ci95;
      tr.innerHTML = `
        <td>${MODEL_LABELS[key] || key}</td>
        <td class="mono-val">${row.macro_f1_mean.toFixed(4)} ± ${row.macro_f1_std.toFixed(4)}</td>
        <td class="mono-val">[${ci[0].toFixed(3)}, ${ci[1].toFixed(3)}]</td>
      `;
      cvBody.appendChild(tr);
    });
  }
}

function renderPerClassBreakdown(modelKey) {
  if (!cachedMetrics || !cachedMetrics.models[modelKey]) {
    return;
  }
  const container = document.getElementById("per-class-grid");
  container.innerHTML = "";
  const perClass = cachedMetrics.models[modelKey].per_class;
  Object.entries(perClass).forEach(([cls, vals]) => {
    const card = document.createElement("div");
    card.className = "per-class-card";
    card.innerHTML = `
      <h4>${cls} <small class="accent-violet">(${TIER_INFO[cls]?.display || cls})</small></h4>
      <div class="per-class-row"><span>Precision</span><strong class="mono-val">${formatScore(vals.precision)}</strong></div>
      <div class="per-class-row"><span>Recall</span><strong class="mono-val">${formatScore(vals.recall)}</strong></div>
      <div class="per-class-row"><span>F1 Score</span><strong class="mono-val accent-cyan">${formatScore(vals.f1)}</strong></div>
    `;
    container.appendChild(card);
  });
}

function renderConfusionMatrix(classes, matrix) {
  const container = document.getElementById("confusion-matrix");
  container.innerHTML = "";

  const corner = document.createElement("div");
  corner.className = "cm-label";
  container.appendChild(corner);

  classes.forEach((cls) => {
    const colLabel = document.createElement("div");
    colLabel.className = "cm-label";
    colLabel.textContent = cls;
    container.appendChild(colLabel);
  });

  const maxCount = Math.max(1, ...matrix.flat());
  matrix.forEach((row, rowIdx) => {
    const rowLabel = document.createElement("div");
    rowLabel.className = "cm-label cm-row-label";
    rowLabel.textContent = classes[rowIdx];
    container.appendChild(rowLabel);

    row.forEach((count, colIdx) => {
      const cell = document.createElement("div");
      cell.className = "cm-cell";
      cell.setAttribute("role", "gridcell");
      const intensity = 0.14 + 0.62 * (count / maxCount);
      const baseRgb = rowIdx === colIdx ? "6, 182, 212" : "139, 92, 246";
      cell.style.background = `rgba(${baseRgb}, ${intensity.toFixed(2)})`;
      cell.textContent = String(count);
      cell.title = `True ${classes[rowIdx]}, Predicted ${classes[colIdx]}: ${count}`;
      container.appendChild(cell);
    });
  });
}

function renderExperimentsAndRegistry(metrics) {
  document.getElementById("exp-run-id").textContent = metrics.best_run_id;
  document.getElementById("exp-val-f1").textContent = formatScore(metrics.best_val_macro_f1);
  renderParamCards("best-params", metrics.best_params);

  document.getElementById("reg-run-id").textContent = metrics.best_run_id;
  document.getElementById("reg-test-f1").textContent = formatScore(metrics.models.pytorch_mlp.macro_f1);
}

// ==================== PREDICTION FLOW (REAL /api/predict) ====================
function animateConfidenceRing(targetPct) {
  const ringEl = document.getElementById("confidence-ring");
  const valueEl = document.getElementById("confidence-value");
  if (ringAnimationId !== null) {
    cancelAnimationFrame(ringAnimationId);
  }
  const duration = 550;
  const startTime = performance.now();

  function step(now) {
    const elapsed = now - startTime;
    const progress = Math.min(elapsed / duration, 1);
    const eased = 1 - Math.pow(1 - progress, 3);
    const currentPct = eased * targetPct;
    ringEl.style.setProperty("--progress", currentPct.toFixed(2));
    valueEl.textContent = `${Math.round(currentPct)}%`;
    if (progress < 1) {
      ringAnimationId = requestAnimationFrame(step);
    } else {
      ringAnimationId = null;
    }
  }
  ringAnimationId = requestAnimationFrame(step);
}

function renderPrediction(result, payload) {
  document.getElementById("result-empty").hidden = true;
  document.getElementById("result-content").hidden = false;

  const info = TIER_INFO[result.tier] || { display: result.tier, range: "" };
  document.getElementById("tier-badge").textContent = `${result.tier} Tier`;
  document.getElementById("tier-title").textContent = info.display;
  document.getElementById("tier-range").textContent = info.range;

  animateConfidenceRing(result.confidence * 100);

  const probs = result.probabilities;
  ["Low", "Medium", "High"].forEach((key) => {
    const pct = (probs[key] || 0) * 100;
    const lower = key.toLowerCase();
    document.getElementById(`prob-${lower}-text`).textContent = `${pct.toFixed(1)}%`;
    document.getElementById(`prob-${lower}-bar`).style.width = `${pct.toFixed(1)}%`;
  });

  // Record real prediction into session activity list
  sessionHistory.unshift({
    tier: result.tier,
    display: info.display,
    confidence: `${(result.confidence * 100).toFixed(1)}%`,
    summary: `£${payload.price.toFixed(2)} · ${payload.genres.slice(0, 2).join(", ")}`,
  });
  if (sessionHistory.length > 5) {
    sessionHistory.pop();
  }
  const listEl = document.getElementById("session-activity-list");
  listEl.innerHTML = "";
  sessionHistory.forEach((entry) => {
    const row = document.createElement("div");
    row.className = "activity-item";
    row.innerHTML = `
      <span><strong>${entry.display}</strong> (${entry.tier}) · <small>${entry.summary}</small></span>
      <strong class="mono-val accent-cyan">${entry.confidence}</strong>
    `;
    listEl.appendChild(row);
  });
}

async function handlePredictSubmit(event) {
  event.preventDefault();
  showFormError("");

  const predictBtn = document.getElementById("predict-btn");
  const btnLabel = predictBtn.querySelector(".btn-label");
  predictBtn.disabled = true;
  predictBtn.classList.add("is-loading");
  btnLabel.textContent = "Running MLP Inference...";

  const selectedGenres = Array.from(
    document.querySelectorAll("#genres-container .chip[aria-pressed='true']")
  ).map((chip) => chip.dataset.genre);

  const payload = {
    price: Number(document.getElementById("price").value),
    achievements: Number(document.getElementById("achievements").value),
    required_age: Number(document.getElementById("required_age").value),
    release_year: Number(document.getElementById("release_year").value),
    release_month: Number(document.getElementById("release_month").value),
    genres: selectedGenres,
    windows: document.getElementById("windows").checked,
    mac: document.getElementById("mac").checked,
    linux: document.getElementById("linux").checked,
    single_player: document.getElementById("single_player").checked,
    multi_player: document.getElementById("multi_player").checked,
  };

  try {
    let response;
    try {
      response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
    } catch (_) {
      throw new Error("Network error while reaching /api/predict.");
    }

    let data;
    try {
      data = await response.json();
    } catch (_) {
      throw new Error(`The API returned an unreadable response (HTTP ${response.status}).`);
    }

    if (!response.ok) {
      resetResultToPlaceholder();
      showFormError(data.error || "Prediction failed. Please check your inputs.");
      audioEngine.playSfx("notify");
      return;
    }

    renderPrediction(data, payload);
    audioEngine.playSfx("success");
  } catch (err) {
    resetResultToPlaceholder();
    showFormError(err.message || "Could not read the response from /api/predict.");
    audioEngine.playSfx("notify");
  } finally {
    predictBtn.disabled = false;
    predictBtn.classList.remove("is-loading");
    btnLabel.textContent = "Predict Popularity Tier";
  }
}

// ==================== GALLERY & AUDIO CONTROLS ====================
function showGalleryPlaceholder(img) {
  if (!img || !img.parentNode) {
    return;
  }
  const placeholder = document.createElement("div");
  placeholder.className = "gallery-placeholder";
  placeholder.textContent = img.dataset.placeholder || "Add MLflow screenshot here";
  img.replaceWith(placeholder);
}

function setupGalleryPlaceholders() {
  // Attach error handlers inside JS (never inline onerror) for any optional gallery <img> elements.
  document.querySelectorAll(".gallery-item img").forEach((img) => {
    img.addEventListener("error", () => showGalleryPlaceholder(img), { once: true });
    if (img.complete && img.naturalWidth === 0) {
      showGalleryPlaceholder(img);
    }
  });
}

function syncAudioUI() {
  const { bgmState, bgmMuted, sfxEnabled } = audioEngine.getState();
  const playBtn = document.getElementById("bgm-play-btn");
  const pauseBtn = document.getElementById("bgm-pause-btn");
  const resumeBtn = document.getElementById("bgm-resume-btn");
  const stopBtn = document.getElementById("bgm-stop-btn");
  const muteBtn = document.getElementById("bgm-mute-btn");
  const statusBadge = document.getElementById("bgm-status-badge");
  const settingsBadge = document.getElementById("settings-bgm-state");
  const quickBgmBtn = document.getElementById("quick-bgm-btn");
  const quickSfxBtn = document.getElementById("quick-sfx-btn");

  playBtn.disabled = bgmState === "playing";
  pauseBtn.disabled = bgmState !== "playing";
  resumeBtn.disabled = bgmState !== "paused";
  stopBtn.disabled = bgmState === "stopped";

  muteBtn.setAttribute("aria-pressed", bgmMuted ? "true" : "false");
  muteBtn.textContent = bgmMuted ? "Unmute" : "Mute";

  const label = bgmState === "playing" ? (bgmMuted ? "Muted" : "Playing") : bgmState === "paused" ? "Paused" : "Stopped";
  statusBadge.textContent = label;
  settingsBadge.textContent = label;
  statusBadge.classList.toggle("is-playing", bgmState === "playing" && !bgmMuted);
  settingsBadge.classList.toggle("is-playing", bgmState === "playing" && !bgmMuted);

  quickBgmBtn.textContent = bgmState === "playing" ? "Pause BGM" : bgmState === "paused" ? "Resume BGM" : "Play BGM";
  quickSfxBtn.textContent = sfxEnabled ? "SFX On" : "SFX Off";
  quickSfxBtn.setAttribute("aria-pressed", sfxEnabled ? "true" : "false");
  quickSfxBtn.classList.toggle("is-on", sfxEnabled);
}

function bindEvents() {
  // Sidebar tab navigation
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => {
      switchTab(btn.dataset.tab);
      audioEngine.playSfx("tab");
    });
    btn.addEventListener("mouseenter", () => audioEngine.playSfx("hover"));
  });

  // Mobile drawer
  document.getElementById("menu-toggle").addEventListener("click", () => {
    const sidebar = document.getElementById("sidebar");
    if (sidebar.classList.contains("is-open")) {
      closeMobileDrawer();
    } else {
      openMobileDrawer();
    }
    audioEngine.playSfx("transition");
  });
  document.getElementById("sidebar-backdrop").addEventListener("click", closeMobileDrawer);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeMobileDrawer();
    }
  });

  // Topbar jump button
  document.getElementById("jump-predictor-btn").addEventListener("click", () => {
    switchTab("predictor");
    audioEngine.playSfx("tab");
  });

  document.getElementById("hero-predictor-btn").addEventListener("click", () => {
    switchTab("predictor");
    audioEngine.playSfx("tab");
  });

  // Predict form & checkboxes
  document.getElementById("predict-form").addEventListener("submit", handlePredictSubmit);
  ["windows", "mac", "linux", "single_player", "multi_player"].forEach((id) => {
    document.getElementById(id).addEventListener("change", (e) => {
      audioEngine.playSfx("toggle", e.target.checked);
    });
  });

  // Model Lab per-class selector
  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      renderPerClassBreakdown(btn.dataset.modelKey);
      audioEngine.playSfx("click");
    });
  });

  // Registry preview buttons
  document.querySelectorAll(".preview-action-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      showToast(`${btn.dataset.previewAction} is a UI preview only. Manage versions locally via MLflow UI.`);
    });
  });

  // BGM & SFX controls
  document.getElementById("bgm-play-btn").addEventListener("click", () => {
    audioEngine.playBgm();
    audioEngine.playSfx("click");
    syncAudioUI();
  });
  document.getElementById("bgm-pause-btn").addEventListener("click", () => {
    audioEngine.pauseBgm();
    audioEngine.playSfx("click");
    syncAudioUI();
  });
  document.getElementById("bgm-resume-btn").addEventListener("click", () => {
    audioEngine.resumeBgm();
    audioEngine.playSfx("click");
    syncAudioUI();
  });
  document.getElementById("bgm-stop-btn").addEventListener("click", () => {
    audioEngine.stopBgm();
    audioEngine.playSfx("click");
    syncAudioUI();
  });
  document.getElementById("bgm-mute-btn").addEventListener("click", () => {
    audioEngine.toggleMuteBgm();
    audioEngine.playSfx("toggle", !audioEngine.getState().bgmMuted);
    syncAudioUI();
  });

  document.getElementById("quick-bgm-btn").addEventListener("click", () => {
    const { bgmState } = audioEngine.getState();
    if (bgmState === "playing") {
      audioEngine.pauseBgm();
    } else if (bgmState === "paused") {
      audioEngine.resumeBgm();
    } else {
      audioEngine.playBgm();
    }
    audioEngine.playSfx("click");
    syncAudioUI();
  });

  document.getElementById("quick-sfx-btn").addEventListener("click", () => {
    const next = !audioEngine.getState().sfxEnabled;
    audioEngine.setSfxEnabled(next);
    document.getElementById("sfx-master-toggle").checked = next;
    if (next) {
      audioEngine.playSfx("toggle", true);
    }
    syncAudioUI();
  });

  document.getElementById("sfx-master-toggle").addEventListener("change", (e) => {
    audioEngine.setSfxEnabled(e.target.checked);
    if (e.target.checked) {
      audioEngine.playSfx("toggle", true);
    }
    syncAudioUI();
  });

  document.getElementById("bgm-volume").addEventListener("input", (e) => {
    const val = Number(e.target.value);
    document.getElementById("bgm-volume-val").textContent = `${val}%`;
    audioEngine.setBgmVolume(val);
  });

  document.getElementById("sfx-volume").addEventListener("input", (e) => {
    const val = Number(e.target.value);
    document.getElementById("sfx-volume-val").textContent = `${val}%`;
    audioEngine.setSfxVolume(val);
  });

  document.querySelectorAll(".sfx-demo-btn").forEach((btn) => {
    btn.addEventListener("click", () => audioEngine.playSfx(btn.dataset.sfx, true));
  });

  document.getElementById("reduced-motion-toggle").addEventListener("change", (e) => {
    document.body.classList.toggle("reduce-motion", e.target.checked);
    audioEngine.playSfx("toggle", e.target.checked);
  });
}

// ==================== BOOTSTRAP ====================
document.addEventListener("DOMContentLoaded", () => {
  setupGalleryPlaceholders();
  bindEvents();
  syncAudioUI();
  loadOptions().catch((err) => showFormError(`Could not load options: ${err.message}`));
  loadMetrics();
});

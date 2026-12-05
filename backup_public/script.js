// Vanilla JavaScript frontend for Steam Game Popularity Predictor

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
};

let ringAnimationId = null;

// Populate select options, genre chips, and footer year range from /api/options.
async function loadOptions() {
  const response = await fetch("/api/options");
  if (!response.ok) {
    throw new Error("Could not load form options.");
  }
  const options = await response.json();

  // Populate valid required ages
  const ageSelect = document.getElementById("required_age");
  ageSelect.innerHTML = "";
  options.valid_ages.forEach((age) => {
    const opt = document.createElement("option");
    opt.value = String(age);
    opt.textContent = age === 0 ? "0 (Everyone)" : `${age}+`;
    ageSelect.appendChild(opt);
  });

  // Populate release years from year_min to year_max, defaulting to year_max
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

  // Build clickable multi-select genre pill chips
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
      btn.setAttribute("aria-pressed", pressed ? "false" : "true");
    });
    genresContainer.appendChild(btn);
  });

  // Dynamically populate the footer years from /api/options
  const footerYears = document.getElementById("footer-years");
  footerYears.textContent = `Trained on 1,500 Steam games released ${options.year_min} to ${options.year_max}.`;
}

// Animate the conic-gradient confidence ring smoothly from 0 to targetPct.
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
    // Ease-out cubic curve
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

// Show or hide an inline error message below the form.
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

// Show the empty-state placeholder and hide any previous prediction result.
function resetResultToPlaceholder() {
  document.getElementById("result-empty").hidden = false;
  document.getElementById("result-content").hidden = true;
}

// Render the prediction response inside the result card.
function renderPrediction(result) {
  document.getElementById("result-empty").hidden = true;
  document.getElementById("result-content").hidden = false;

  const info = TIER_INFO[result.tier] || { display: result.tier, range: "" };
  document.getElementById("tier-badge").textContent = `${result.tier} Tier`;
  document.getElementById("tier-title").textContent = info.display;
  document.getElementById("tier-range").textContent = info.range;

  const confidencePct = result.confidence * 100;
  animateConfidenceRing(confidencePct);

  const probs = result.probabilities;
  ["Low", "Medium", "High"].forEach((key) => {
    const pct = (probs[key] || 0) * 100;
    const lower = key.toLowerCase();
    document.getElementById(`prob-${lower}-text`).textContent = `${pct.toFixed(1)}%`;
    document.getElementById(`prob-${lower}-bar`).style.width = `${pct.toFixed(1)}%`;
  });
}

// Gather typed form inputs and submit POST /api/predict.
async function handlePredictSubmit(event) {
  event.preventDefault();
  showFormError("");

  const predictBtn = document.getElementById("predict-btn");
  const btnLabel = predictBtn.querySelector(".btn-label");
  predictBtn.disabled = true;
  btnLabel.textContent = "Predicting...";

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
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json();

    if (!response.ok) {
      resetResultToPlaceholder();
      showFormError(data.error || "Prediction failed. Please check your inputs.");
      return;
    }

    renderPrediction(data);
  } catch (err) {
    resetResultToPlaceholder();
    showFormError("Network error while reaching /api/predict.");
  } finally {
    predictBtn.disabled = false;
    btnLabel.textContent = "Predict Popularity Tier";
  }
}

// Format a numeric metric as a 4-decimal string or percentage-friendly score.
function formatScore(value) {
  return Number(value).toFixed(4);
}

// Render the 3x3 confusion matrix heatmap inside #confusion-matrix.
function renderConfusionMatrix(classes, matrix) {
  const container = document.getElementById("confusion-matrix");
  container.innerHTML = "";

  // Top-left corner spacer + predicted column labels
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
      const intensity = 0.12 + 0.65 * (count / maxCount);
      const baseRgb = rowIdx === colIdx ? "139, 92, 246" : "236, 72, 153";
      cell.style.background = `rgba(${baseRgb}, ${intensity.toFixed(2)})`;
      cell.textContent = String(count);
      cell.title = `True ${classes[rowIdx]}, Predicted ${classes[colIdx]}: ${count}`;
      container.appendChild(cell);
    });
  });
}

// Fetch /api/metrics and populate comparison table, confusion matrix, and Optuna params.
async function loadMetrics() {
  const tbody = document.getElementById("metrics-tbody");
  try {
    const response = await fetch("/api/metrics");
    if (!response.ok) {
      throw new Error("Could not load metrics.");
    }
    const metrics = await response.json();

    const entries = Object.entries(metrics.models);
    const bestMacroF1 = Math.max(...entries.map(([, m]) => m.macro_f1));

    tbody.innerHTML = "";
    entries.forEach(([key, m]) => {
      const tr = document.createElement("tr");
      const isBest = m.macro_f1 === bestMacroF1;
      if (isBest) {
        tr.className = "best-row";
      }

      const nameTd = document.createElement("td");
      nameTd.textContent = MODEL_LABELS[key] || key;
      tr.appendChild(nameTd);

      const accTd = document.createElement("td");
      accTd.textContent = formatScore(m.accuracy);
      tr.appendChild(accTd);

      const f1Td = document.createElement("td");
      f1Td.textContent = formatScore(m.macro_f1);
      if (isBest) {
        f1Td.className = "best-f1-cell";
      }
      tr.appendChild(f1Td);

      const precTd = document.createElement("td");
      precTd.textContent = formatScore(m.macro_precision);
      tr.appendChild(precTd);

      const recTd = document.createElement("td");
      recTd.textContent = formatScore(m.macro_recall);
      tr.appendChild(recTd);

      tbody.appendChild(tr);
    });

    renderConfusionMatrix(metrics.classes, metrics.models.pytorch_mlp.confusion_matrix);

    const paramsGrid = document.getElementById("best-params");
    paramsGrid.innerHTML = "";
    Object.entries(metrics.best_params).forEach(([paramName, paramValue]) => {
      const card = document.createElement("div");
      card.className = "param-card";

      const nameSpan = document.createElement("span");
      nameSpan.className = "param-name";
      nameSpan.textContent = paramName;

      const valSpan = document.createElement("span");
      valSpan.className = "param-val";
      valSpan.textContent = typeof paramValue === "number" && !Number.isInteger(paramValue)
        ? paramValue.toFixed(5)
        : String(paramValue);

      card.appendChild(nameSpan);
      card.appendChild(valSpan);
      paramsGrid.appendChild(card);
    });
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="5" class="loading-cell">Failed to load model metrics.</td></tr>`;
  }
}

// Replace a missing MLflow image with a clean placeholder box.
function showGalleryPlaceholder(img) {
  if (!img || !img.parentNode) {
    return;
  }
  const placeholder = document.createElement("div");
  placeholder.className = "gallery-placeholder";
  placeholder.textContent = img.dataset.placeholder || "Add MLflow screenshot here";
  img.replaceWith(placeholder);
}

// Check any gallery images that may have already failed before script execution.
function setupGalleryPlaceholders() {
  document.querySelectorAll(".gallery-item img").forEach((img) => {
    if (img.complete && img.naturalWidth === 0) {
      showGalleryPlaceholder(img);
    }
  });
}

// Initialize page data and event listeners once DOM is ready.
document.addEventListener("DOMContentLoaded", () => {
  setupGalleryPlaceholders();
  loadOptions().catch((err) => showFormError(err.message));
  loadMetrics();

  const form = document.getElementById("predict-form");
  form.addEventListener("submit", handlePredictSubmit);
});

(() => {
  const state = {
    metadata: null,
    batchFile: null,
    history: [],
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  // Theme management
  function initTheme() {
    const saved = localStorage.getItem("agrosense-theme") || "dark";
    applyTheme(saved);
    $("#theme-toggle").addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      applyTheme(next);
      localStorage.setItem("agrosense-theme", next);
    });
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    $("#theme-icon-sun").classList.toggle("hidden", theme === "dark");
    $("#theme-icon-moon").classList.toggle("hidden", theme === "light");
  }

  // Error banner
  function showError(msg) {
    $("#error-message").textContent = msg;
    $("#error-banner").classList.remove("hidden");
    $("#error-banner").scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  function hideError() {
    $("#error-banner").classList.add("hidden");
  }

  $("#error-close").addEventListener("click", hideError);

  // Tabs
  function initTabs() {
    $$(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.tab;
        $$(".tab-btn").forEach((b) => {
          const active = b.dataset.tab === target;
          b.classList.toggle("active", active);
          b.setAttribute("aria-selected", String(active));
        });
        $$(".tab-panel").forEach((panel) => {
          panel.classList.toggle("active", panel.id === `panel-${target}`);
        });
        hideError();
      });
    });
  }

  // Sync range sliders and number inputs
  function bindSliderPairs() {
    $$("input[type='range']").forEach((rangeEl) => {
      const numId = rangeEl.id.replace(/-range$/, "");
      const numEl = document.getElementById(numId);
      if (!numEl) return;

      rangeEl.addEventListener("input", () => {
        numEl.value = rangeEl.value;
      });
      numEl.addEventListener("input", () => {
        const val = parseFloat(numEl.value);
        if (Number.isFinite(val)) {
          rangeEl.value = String(Math.min(Math.max(val, parseFloat(rangeEl.min)), parseFloat(rangeEl.max)));
        }
      });
    });
  }

  function setLoading(buttonEl, isLoading) {
    buttonEl.disabled = isLoading;
    const spinner = buttonEl.querySelector(".btn-spinner");
    if (spinner) spinner.classList.toggle("hidden", !isLoading);
  }

  function formatPct(val) {
    return `${(val * 100).toFixed(1)}%`;
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderBars(items, labelKey, valKey, title) {
    const rows = items
      .map((item) => {
        const pct = Math.max(0, Math.min(100, Number(item[valKey]) * 100));
        return `
          <div class="bar-row">
            <span class="bar-label" title="${escapeHtml(item[labelKey])}">${escapeHtml(item[labelKey])}</span>
            <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
            <span class="bar-val">${pct.toFixed(1)}%</span>
          </div>`;
      })
      .join("");
    return `<div class="result-block"><h4>${escapeHtml(title)}</h4>${rows}</div>`;
  }

  function renderImportanceBars(importancesObj, title) {
    const items = Object.entries(importancesObj || {}).map(([k, v]) => ({ label: k, val: v }));
    return renderBars(items, "label", "val", title);
  }

  function renderCropResult(data) {
    const diags = (data.diagnostics || [])
      .map(
        (d) => `
        <div class="diag-item">
          <div class="diag-top">
            <strong>${escapeHtml(d.metric)}</strong>
            <span class="diag-status">${escapeHtml(d.status)}</span>
          </div>
          <p class="diag-detail">${escapeHtml(d.detail)}</p>
        </div>`
      )
      .join("");

    return `
      <div class="prediction-hero">
        <span class="prediction-eyebrow">Recommended Crop • ${escapeHtml(data.model_used)}</span>
        <div class="prediction-title-row">
          <h3 class="prediction-title">🌾 ${escapeHtml(data.recommended_crop)}</h3>
          <span class="confidence-badge">${formatPct(data.confidence)} confidence</span>
        </div>
        <p class="prediction-note">${escapeHtml(data.agronomic_note)}</p>
      </div>
      ${renderBars(data.top_predictions || [], "crop", "confidence", "Top-5 Crop Probabilities")}
      ${renderImportanceBars(data.feature_importances, "Model Feature Importance")}
      <div class="result-block">
        <h4>Soil &amp; Climate Diagnostics</h4>
        <div class="diag-grid">${diags}</div>
      </div>
    `;
  }

  function renderFertResult(data) {
    return `
      <div class="prediction-hero">
        <span class="prediction-eyebrow">Recommended Fertilizer • ${escapeHtml(data.model_used)}</span>
        <div class="prediction-title-row">
          <h3 class="prediction-title">🧪 ${escapeHtml(data.recommended_fertilizer)}</h3>
          <span class="confidence-badge">${formatPct(data.confidence)} confidence</span>
        </div>
        <p class="prediction-note"><strong>${escapeHtml(data.formula)}</strong> — ${escapeHtml(data.summary)}</p>
      </div>
      <div class="diag-item">
        <div class="diag-top"><strong>Application Guidance</strong><span class="diag-status">Field Action</span></div>
        <p class="diag-detail">${escapeHtml(data.application_guidance)}</p>
      </div>
      ${renderBars(data.top_predictions || [], "fertilizer", "confidence", "Fertilizer Class Probabilities")}
      ${renderImportanceBars(data.feature_importances, "Model Feature Importance")}
    `;
  }

  function addHistory(kind, label, confidence) {
    state.history.unshift({
      kind,
      label,
      confidence,
      time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }),
    });
    if (state.history.length > 8) state.history.pop();
    renderHistory();
  }

  function renderHistory() {
    const section = $("#history-section");
    const list = $("#history-list");
    if (!state.history.length) {
      section.classList.add("hidden");
      return;
    }
    section.classList.remove("hidden");
    list.innerHTML = state.history
      .map(
        (h) => `
      <div class="history-item">
        <div class="diag-top">
          <strong>${escapeHtml(h.kind)}</strong>
          <span class="diag-status">${formatPct(h.confidence)}</span>
        </div>
        <div>${escapeHtml(h.label)}</div>
        <span class="range-hint">${escapeHtml(h.time)}</span>
      </div>`
      )
      .join("");
  }

  $("#clear-history-btn").addEventListener("click", () => {
    state.history = [];
    renderHistory();
  });

  function extractFormNumericPayload(formEl) {
    const payload = {};
    const elements = Array.from(formEl.elements).filter((el) => el.name);
    for (const el of elements) {
      if (el.tagName === "SELECT") {
        payload[el.name] = el.value;
        continue;
      }
      const raw = el.value.trim();
      const val = Number(raw);
      if (raw === "" || !Number.isFinite(val)) {
        throw new Error(`Invalid numeric value for "${el.name}".`);
      }
      const min = el.min !== "" ? Number(el.min) : -Infinity;
      const max = el.max !== "" ? Number(el.max) : Infinity;
      if (val < min || val > max) {
        throw new Error(`"${el.name}" must be between ${min} and ${max} (received ${val}).`);
      }
      payload[el.name] = val;
    }
    return payload;
  }

  async function postJson(url, body) {
    const t0 = performance.now();
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const elapsed = Math.round(performance.now() - t0);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const detail = Array.isArray(data.detail)
        ? data.detail.map((d) => `${d.loc?.slice(-1)[0] || "input"}: ${d.msg}`).join("; ")
        : data.detail || `Request failed (${res.status})`;
      throw new Error(detail);
    }
    $("#kpi-latency").textContent = `${elapsed} ms`;
    return data;
  }

  // Form submissions
  $("#crop-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    hideError();
    const btn = $("#crop-submit-btn");
    setLoading(btn, true);
    try {
      const payload = extractFormNumericPayload(e.target);
      const result = await postJson("/api/predict/crop", payload);
      $("#crop-empty-state").classList.add("hidden");
      const out = $("#crop-result-content");
      out.innerHTML = renderCropResult(result);
      out.classList.remove("hidden");
      addHistory("Crop", result.recommended_crop, result.confidence);
    } catch (err) {
      showError(err.message);
    } finally {
      setLoading(btn, false);
    }
  });

  $("#fert-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    hideError();
    const btn = $("#fert-submit-btn");
    setLoading(btn, true);
    try {
      const payload = extractFormNumericPayload(e.target);
      const result = await postJson("/api/predict/fertilizer", payload);
      $("#fert-empty-state").classList.add("hidden");
      const out = $("#fert-result-content");
      out.innerHTML = renderFertResult(result);
      out.classList.remove("hidden");
      addHistory("Fertilizer", result.recommended_fertilizer, result.confidence);
    } catch (err) {
      showError(err.message);
    } finally {
      setLoading(btn, false);
    }
  });

  $("#combined-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    hideError();
    const btn = $("#combined-submit-btn");
    setLoading(btn, true);
    try {
      const payload = extractFormNumericPayload(e.target);
      if (!payload.fertilizer_crop_override) {
        delete payload.fertilizer_crop_override;
      }
      const result = await postJson("/api/predict/combined", payload);
      $("#combined-empty-state").classList.add("hidden");
      const out = $("#combined-result-content");
      out.innerHTML = `
        <div class="diag-item" style="margin-bottom:14px;">
          <div class="diag-top">
            <strong>Pipeline Mapping</strong>
            <span class="diag-status">${escapeHtml(result.crop_recommendation.recommended_crop)} → ${escapeHtml(result.mapped_fertilizer_crop_type)}</span>
          </div>
          <p class="diag-detail">Predicted crop automatically mapped to fertilizer ontology category <strong>${escapeHtml(result.mapped_fertilizer_crop_type)}</strong>.</p>
        </div>
        ${renderCropResult(result.crop_recommendation)}
        <div style="margin-top:20px;"></div>
        ${renderFertResult(result.fertilizer_recommendation)}
      `;
      out.classList.remove("hidden");
      addHistory(
        "Combined",
        `${result.crop_recommendation.recommended_crop} + ${result.fertilizer_recommendation.recommended_fertilizer}`,
        result.crop_recommendation.confidence
      );
    } catch (err) {
      showError(err.message);
    } finally {
      setLoading(btn, false);
    }
  });

  // Batch CSV Upload
  function initBatchUpload() {
    const dropZone = $("#drop-zone");
    const fileInput = $("#batch-file-input");
    const submitBtn = $("#batch-submit-btn");

    const setSelectedFile = (file) => {
      if (!file) return;
      if (!file.name.toLowerCase().endsWith(".csv")) {
        showError("Only .csv files are supported for batch scoring.");
        return;
      }
      state.batchFile = file;
      $("#selected-file-label").textContent = `Selected: ${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
      submitBtn.disabled = false;
      hideError();
    };

    dropZone.addEventListener("click", () => fileInput.click());
    dropZone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fileInput.click();
      }
    });
    fileInput.addEventListener("change", (e) => setSelectedFile(e.target.files[0]));

    dropZone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropZone.classList.add("dragover");
    });
    dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
    dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropZone.classList.remove("dragover");
      setSelectedFile(e.dataTransfer.files[0]);
    });

    $("#download-sample-csv").addEventListener("click", () => {
      const mode = $("#batch-mode").value;
      const csvText =
        mode === "crop"
          ? "N,P,K,temperature,humidity,ph,rainfall\n90,42,43,20.9,82.0,6.5,202.9\n107,34,32,26.8,66.4,6.8,177.8\n40,72,77,17.0,17.0,7.5,88.5\n"
          : "Temperature,Humidity,Moisture,Soil Type,Crop Type,Nitrogen,Potassium,Phosphorous\n26,52,38,Sandy,Maize,37,0,0\n29,52,45,Loamy,Sugarcane,12,0,36\n34,65,62,Black,Cotton,7,9,30\n";
      const blob = new Blob([csvText], { type: "text/csv;charset=utf-8;" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `sample_${mode}_batch.csv`;
      a.click();
      URL.revokeObjectURL(url);
    });

    submitBtn.addEventListener("click", async () => {
      if (!state.batchFile) return;
      hideError();
      setLoading(submitBtn, true);
      try {
        const formData = new FormData();
        formData.append("mode", $("#batch-mode").value);
        formData.append("file", state.batchFile);
        const res = await fetch("/api/predict/batch", { method: "POST", body: formData });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.detail || "Batch prediction failed.");

        const summaryItems = Object.entries(data.summary || {}).map(([k, v]) => ({
          label: k,
          share: v / Math.max(1, data.total_rows),
        }));
        const rowsHtml = (data.predictions || [])
          .slice(0, 100)
          .map(
            (r) => `
            <tr>
              <td>#${r.row_index}</td>
              <td><strong>${escapeHtml(r.prediction)}</strong></td>
              <td>${formatPct(r.confidence)}</td>
            </tr>`
          )
          .join("");

        const area = $("#batch-results-area");
        area.innerHTML = `
          <div class="diag-item">
            <div class="diag-top">
              <strong>Batch Completed (${escapeHtml(data.mode.toUpperCase())})</strong>
              <span class="diag-status">${data.total_rows} rows scored</span>
            </div>
          </div>
          ${renderBars(summaryItems, "label", "share", "Predicted Class Distribution")}
          <div class="table-wrap">
            <table>
              <thead><tr><th>Row</th><th>Prediction</th><th>Confidence</th></tr></thead>
              <tbody>${rowsHtml}</tbody>
            </table>
          </div>
        `;
        area.classList.remove("hidden");
      } catch (err) {
        showError(err.message);
      } finally {
        setLoading(submitBtn, false);
      }
    });
  }

  function renderTelemetry(meta) {
    const modelMeta = meta.model_metadata;
    const renderBenchGroup = (title, info) => {
      const benchRows = (info.benchmarks || [])
        .map(
          (b) => `
          <tr>
            <td><strong>${escapeHtml(b.model)}</strong>${b.model === info.selected_model ? " ★" : ""}</td>
            <td>${(b.cv_accuracy * 100).toFixed(2)}% ± ${(b.cv_accuracy_std * 100).toFixed(2)}%</td>
            <td>${(b.holdout_accuracy * 100).toFixed(2)}%</td>
            <td>${(b.holdout_f1_macro * 100).toFixed(2)}%</td>
          </tr>`
        )
        .join("");
      return `
        <div class="bench-card">
          <h3>${escapeHtml(title)}</h3>
          <div class="bench-meta">
            <span class="bench-pill">Selected: <strong>${escapeHtml(info.selected_model)}</strong></span>
            <span class="bench-pill">Rows: <strong>${info.dataset_rows}</strong></span>
            <span class="bench-pill">Classes: <strong>${info.n_classes}</strong></span>
          </div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Candidate</th><th>CV Acc</th><th>Holdout</th><th>Macro F1</th></tr></thead>
              <tbody>${benchRows}</tbody>
            </table>
          </div>
        </div>
      `;
    };

    $("#telemetry-content").innerHTML =
      renderBenchGroup("Crop Pipeline Benchmarks", modelMeta.crop) +
      renderBenchGroup("Fertilizer Pipeline Benchmarks", modelMeta.fertilizer);
  }

  function populateDropdownsAndPresets(meta) {
    const soilTypes = meta.features.fertilizer.soil_types;
    const cropTypes = meta.features.fertilizer.crop_types;

    const fillSelect = (id, options) => {
      const el = $(id);
      el.innerHTML = options.map((o) => `<option value="${escapeHtml(o)}">${escapeHtml(o)}</option>`).join("");
    };
    fillSelect("#fert-soil", soilTypes);
    fillSelect("#fert-crop", cropTypes);
    fillSelect("#comb-soil", soilTypes);
    const overrideEl = $("#comb-override");
    cropTypes.forEach((c) => {
      const opt = document.createElement("option");
      opt.value = c;
      opt.textContent = c;
      overrideEl.appendChild(opt);
    });

    // Presets
    const cropPresetsEl = $("#crop-presets");
    cropPresetsEl.innerHTML = "";
    meta.samples.crop.forEach((sample) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-chip";
      btn.textContent = sample.name;
      btn.title = sample.description;
      btn.addEventListener("click", () => {
        Object.entries(sample.values).forEach(([k, v]) => {
          const input = document.getElementById(`crop-${k}`);
          const range = document.getElementById(`crop-${k}-range`);
          if (input) input.value = v;
          if (range) range.value = v;
        });
      });
      cropPresetsEl.appendChild(btn);
    });

    const fertPresetsEl = $("#fert-presets");
    fertPresetsEl.innerHTML = "";
    meta.samples.fertilizer.forEach((sample) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-chip";
      btn.textContent = sample.name;
      btn.title = sample.description;
      btn.addEventListener("click", () => {
        Object.entries(sample.values).forEach(([k, v]) => {
          if (k === "Soil Type") {
            $("#fert-soil").value = v;
          } else if (k === "Crop Type") {
            $("#fert-crop").value = v;
          } else {
            const input = document.getElementById(`fert-${k}`);
            const range = document.getElementById(`fert-${k}-range`);
            if (input) input.value = v;
            if (range) range.value = v;
          }
        });
      });
      fertPresetsEl.appendChild(btn);
    });
  }

  async function bootstrap() {
    initTheme();
    initTabs();
    bindSliderPairs();
    initBatchUpload();

    try {
      const [healthRes, metaRes] = await Promise.all([
        fetch("/health"),
        fetch("/api/metadata"),
      ]);
      if (!healthRes.ok || !metaRes.ok) {
        throw new Error("Backend models are still initializing.");
      }
      const health = await healthRes.json();
      const meta = await metaRes.json();
      state.metadata = meta;

      const pill = $("#health-pill");
      pill.classList.remove("status-loading", "status-error");
      pill.classList.add("status-ok");
      $("#health-text").textContent = `Ready • ${meta.model_metadata.crop.n_classes} Crops • ${meta.model_metadata.fertilizer.n_classes} Fertilizers`;

      $("#kpi-crop-acc").textContent = `${(meta.model_metadata.crop.metrics.cv_accuracy * 100).toFixed(1)}%`;
      $("#kpi-fert-acc").textContent = `${(meta.model_metadata.fertilizer.metrics.cv_accuracy * 100).toFixed(1)}%`;

      populateDropdownsAndPresets(meta);
      renderTelemetry(meta);
    } catch (err) {
      const pill = $("#health-pill");
      pill.classList.remove("status-loading", "status-ok");
      pill.classList.add("status-error");
      $("#health-text").textContent = "Service Unavailable";
      showError(err.message);
    }
  }

  bootstrap();
})();

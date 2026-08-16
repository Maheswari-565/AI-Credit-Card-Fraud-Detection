/**
 * AI Credit Card Fraud Detection & Financial Risk Analysis
 * Client-side Controller & UI Interaction Script
 */

// --- Default Sample Presets ---
const PRESETS = {
  normal: {
    Time: 0.0,
    Amount: 149.62,
    V1: -1.359807, V2: -0.072781, V3: 2.536347, V4: 1.378155,
    V5: -0.338321, V6: 0.462388, V7: 0.239599, V8: 0.098698,
    V9: 0.363787, V10: 0.090794, V11: -0.551600, V12: -0.617801,
    V13: -0.991390, V14: -0.311169, V15: 1.468177, V16: -0.470401,
    V17: 0.207971, V18: 0.025791, V19: 0.403993, V20: 0.251412,
    V21: -0.018307, V22: 0.277838, V23: -0.110474, V24: 0.066928,
    V25: 0.128539, V26: -0.189115, V27: 0.133558, V28: -0.021053
  },
  fraud: {
    Time: 406.0,
    Amount: 0.00,
    V1: -2.312227, V2: 1.951992, V3: -1.609851, V4: 3.997906,
    V5: -0.522188, V6: -1.426545, V7: -2.537387, V8: 1.391657,
    V9: -2.770089, V10: -2.772272, V11: 3.202033, V12: -2.899907,
    V13: -0.595222, V14: -4.289254, V15: 0.389724, V16: -1.140747,
    V17: -2.830056, V18: -0.016822, V19: 0.416956, V20: 0.126911,
    V21: 0.517232, V22: -0.035049, V23: -0.465211, V24: 0.320198,
    V25: 0.044519, V26: 0.177840, V27: 0.261145, V28: -0.143276
  },
  anomaly: {
    Time: 1200.0,
    Amount: 1850.50,
    V1: -3.852100, V2: 2.741200, V3: -2.154000, V4: 1.854000,
    V5: -1.124000, V6: -0.854000, V7: -1.954000, V8: 1.854000,
    V9: -1.124000, V10: -1.542000, V11: 1.254000, V12: -1.854000,
    V13: 0.452000, V14: -2.154000, V15: 0.154000, V16: -1.254000,
    V17: -1.452000, V18: 0.542000, V19: 0.854000, V20: 0.654000,
    V21: 0.452000, V22: -0.154000, V23: -0.325000, V24: 0.124000,
    V25: 0.324000, V26: 0.154000, V27: 0.452000, V28: 0.124000
  }
};

// Global State
let sessionStats = {
  totalAnalyzed: 0,
  fraudDetected: 0,
  totalRiskSum: 0
};

let currentBatchData = null;
let currentBatchPage = 1;
let currentBatchPageSize = 25;
let currentBatchFiltered = [];

// --- DOM Initializer ---
document.addEventListener("DOMContentLoaded", () => {
  initClock();
  initPCAInputs();
  populateForm(PRESETS.normal);
  initTabNavigation();
  initPresetButtons();
  initSingleFormSubmit();
  initCSVUpload();
  checkSystemHealth();
});

// Live UTC Clock
function initClock() {
  const clockEl = document.getElementById("current-time");
  function updateTime() {
    const now = new Date();
    if (clockEl) {
      clockEl.textContent = now.toUTCString().slice(17, 25) + " UTC";
    }
  }
  updateTime();
  setInterval(updateTime, 1000);
}

// Generate V1 to V28 input fields
function initPCAInputs() {
  const container = document.getElementById("pca-features-grid");
  if (!container) return;

  container.innerHTML = "";
  for (let i = 1; i <= 28; i++) {
    const fieldId = `feature-V${i}`;
    const group = document.createElement("div");
    group.className = "input-group";
    group.innerHTML = `
      <label for="${fieldId}">V${i}</label>
      <input type="number" step="any" id="${fieldId}" name="V${i}" value="0.0" required>
    `;
    container.appendChild(group);
  }
}

// Tab Switching
function initTabNavigation() {
  const tabBtns = document.querySelectorAll(".tab-btn");
  tabBtns.forEach(btn => {
    btn.addEventListener("click", () => {
      tabBtns.forEach(b => b.classList.remove("active"));
      document.querySelectorAll(".tab-content").forEach(c => c.classList.remove("active"));

      btn.classList.add("active");
      const targetTabId = btn.getAttribute("data-tab");
      const targetContent = document.getElementById(targetTabId);
      if (targetContent) targetContent.classList.add("active");
    });
  });
}

// Preset Buttons
function initPresetButtons() {
  document.getElementById("preset-normal")?.addEventListener("click", () => {
    populateForm(PRESETS.normal);
    showToast("Loaded Legitimate Normal Sample", "info");
  });

  document.getElementById("preset-fraud")?.addEventListener("click", () => {
    populateForm(PRESETS.fraud);
    showToast("Loaded High-Risk Fraud Sample", "info");
  });

  document.getElementById("preset-anomaly")?.addEventListener("click", () => {
    populateForm(PRESETS.anomaly);
    showToast("Loaded Borderline Anomaly Sample", "info");
  });

  document.getElementById("preset-clear")?.addEventListener("click", () => {
    const form = document.getElementById("single-transaction-form");
    if (form) form.reset();
    showToast("Form cleared to defaults", "info");
  });
}

// Populate Single Transaction Form
function populateForm(data) {
  for (const [key, value] of Object.entries(data)) {
    const input = document.getElementById(`feature-${key}`);
    if (input) {
      input.value = value;
    }
  }
}

// Collect 30 Features from Form
function collectFormData() {
  const payload = {};
  payload["Time"] = parseFloat(document.getElementById("feature-Time").value) || 0.0;
  payload["Amount"] = parseFloat(document.getElementById("feature-Amount").value) || 0.0;

  for (let i = 1; i <= 28; i++) {
    const val = parseFloat(document.getElementById(`feature-V${i}`).value);
    payload[`V${i}`] = isNaN(val) ? 0.0 : val;
  }
  return payload;
}

// Check Backend Health
async function checkSystemHealth() {
  const healthPill = document.getElementById("system-health-pill");
  const healthText = document.getElementById("system-health-text");

  try {
    const res = await fetch("/health");
    if (!res.ok) throw new Error("Health check failed");
    const data = await res.json();

    if (data.status === "healthy" && data.models_loaded) {
      if (healthText) healthText.textContent = `Dual AI Engine: Active (30 Features)`;
    } else {
      if (healthText) healthText.textContent = "AI Engine: Degraded";
    }
  } catch (err) {
    if (healthText) healthText.textContent = "Backend: Offline";
    if (healthPill) {
      const dot = healthPill.querySelector(".status-dot");
      if (dot) dot.style.backgroundColor = "var(--risk-critical)";
    }
  }
}

// --- Single Transaction Form Submit ---
function initSingleFormSubmit() {
  const form = document.getElementById("single-transaction-form");
  const btn = document.getElementById("btn-analyze-single");
  const btnText = document.getElementById("btn-analyze-text");
  const btnSpinner = document.getElementById("btn-analyze-spinner");

  if (!form) return;

  form.addEventListener("submit", async (e) => {
    e.preventDefault();

    const payload = collectFormData();

    // Set loading state
    if (btn) btn.disabled = true;
    if (btnText) btnText.textContent = "Evaluating Neural Networks...";
    if (btnSpinner) btnSpinner.style.display = "inline-block";

    try {
      const response = await fetch("/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({ detail: "Inference failed" }));
        throw new Error(errorData.detail || "Server error analyzing transaction");
      }

      const result = await response.json();
      renderSingleResult(result);
      updateSessionKPIs(result);
      showToast("Transaction analyzed successfully", "success");

    } catch (error) {
      console.error("Single transaction analysis error:", error);
      showToast(error.message || "Failed to analyze transaction", "error");
    } finally {
      if (btn) btn.disabled = false;
      if (btnText) btnText.textContent = "Analyze Financial Risk";
      if (btnSpinner) btnSpinner.style.display = "none";
    }
  });
}

// Render Single Result to UI
function renderSingleResult(res) {
  const banner = document.getElementById("result-banner");
  const bannerIcon = document.getElementById("banner-icon");
  const title = document.getElementById("result-prediction-title");
  const desc = document.getElementById("result-prediction-desc");
  const riskBadge = document.getElementById("result-risk-badge");

  const isFraud = res.is_fraud || res.prediction === "FRAUDULENT";

  // Banner State
  if (banner) {
    banner.className = `result-banner ${isFraud ? "fraud" : "normal"}`;
  }

  if (title) {
    title.textContent = isFraud ? "FRAUDULENT PATTERN DETECTED" : "NORMAL TRANSACTION";
  }

  if (desc) {
    desc.textContent = isFraud
      ? `DNN confidence: ${res.fraud_percentage.toFixed(2)}% | Action: IMMEDIATE BLOCK`
      : `Verified safe transaction pattern by dual AI engine.`;
  }

  if (bannerIcon) {
    bannerIcon.innerHTML = isFraud
      ? `<svg width="24" height="24" fill="currentColor" viewBox="0 0 24 24"><path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm1 15h-2v-2h2v2zm0-4h-2V7h2v6z"/></svg>`
      : `<svg width="24" height="24" fill="currentColor" viewBox="0 0 24 24"><path d="M9 16.17L4.83 12l-1.42 1.41L9 19 21 7l-1.41-1.41z"/></svg>`;
  }

  // Risk Badge
  if (riskBadge) {
    const level = (res.risk_level || "LOW").toUpperCase();
    riskBadge.textContent = `${level} RISK`;
    riskBadge.className = `risk-badge badge-${level.toLowerCase()}`;
  }

  // Core Metric Numbers
  document.getElementById("res-fraud-prob").textContent = `${res.fraud_percentage.toFixed(2)}%`;
  document.getElementById("res-anomaly-score").textContent = `${res.anomaly_score.toFixed(2)}%`;
  document.getElementById("res-rec-error").textContent = `${res.reconstruction_error.toFixed(5)}`;
  document.getElementById("res-hybrid-risk").textContent = `${res.hybrid_risk_score.toFixed(2)}%`;

  // Progress Bar Widths
  document.getElementById("bar-fraud-prob").style.width = `${Math.min(100, Math.max(2, res.fraud_percentage))}%`;
  document.getElementById("bar-anomaly-score").style.width = `${Math.min(100, Math.max(2, res.anomaly_score))}%`;
  document.getElementById("bar-rec-error").style.width = `${Math.min(100, Math.max(2, (res.reconstruction_error / 0.5) * 100))}%`;
  document.getElementById("bar-hybrid-risk").style.width = `${Math.min(100, Math.max(2, res.hybrid_risk_score))}%`;

  // Breakdown Math
  document.getElementById("res-dnn-contrib").textContent = `${(res.dnn_contribution || 0).toFixed(2)} pts`;
  document.getElementById("res-ae-contrib").textContent = `${(res.autoencoder_contribution || 0).toFixed(2)} pts`;
  document.getElementById("res-total-points").textContent = `${res.hybrid_risk_score.toFixed(2)} / 100`;
}

// Update Top KPI Counters
function updateSessionKPIs(newResult) {
  sessionStats.totalAnalyzed += 1;
  if (newResult.is_fraud || newResult.prediction === "FRAUDULENT") {
    sessionStats.fraudDetected += 1;
  }
  sessionStats.totalRiskSum += newResult.hybrid_risk_score;

  const totalEl = document.getElementById("kpi-total-analyzed");
  const fraudEl = document.getElementById("kpi-fraud-detected");
  const fraudRateEl = document.getElementById("kpi-fraud-rate");
  const avgRiskEl = document.getElementById("kpi-avg-risk");

  if (totalEl) totalEl.textContent = sessionStats.totalAnalyzed.toLocaleString();
  if (fraudEl) fraudEl.textContent = sessionStats.fraudDetected.toLocaleString();

  const rate = (sessionStats.fraudDetected / sessionStats.totalAnalyzed) * 100;
  if (fraudRateEl) fraudRateEl.textContent = `${rate.toFixed(1)}% Detection Rate`;

  const avgRisk = sessionStats.totalRiskSum / sessionStats.totalAnalyzed;
  if (avgRiskEl) avgRiskEl.textContent = `${avgRisk.toFixed(1)}%`;
}

// --- Bulk CSV Handling ---
function initCSVUpload() {
  const dropzone = document.getElementById("csv-dropzone");
  const fileInput = document.getElementById("csv-file-input");
  const actionBar = document.getElementById("csv-action-bar");
  const selectedName = document.getElementById("selected-file-name");
  const selectedSize = document.getElementById("selected-file-size");
  const processBtn = document.getElementById("btn-process-csv");
  const csvSpinner = document.getElementById("csv-spinner");

  let selectedFile = null;

  if (dropzone && fileInput) {
    dropzone.addEventListener("click", (e) => {
      if (e.target.tagName === "BUTTON") return;
      fileInput.click();
    });

    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });

    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));

    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      if (e.dataTransfer.files.length > 0) {
        handleFileSelection(e.dataTransfer.files[0]);
      }
    });

    fileInput.addEventListener("change", (e) => {
      if (e.target.files.length > 0) {
        handleFileSelection(e.target.files[0]);
      }
    });
  }

  function handleFileSelection(file) {
    if (!file.name.toLowerCase().endsWith(".csv")) {
      showToast("Please select a valid .csv file", "error");
      return;
    }
    selectedFile = file;
    if (selectedName) selectedName.textContent = file.name;
    if (selectedSize) selectedSize.textContent = `(${(file.size / 1024).toFixed(1)} KB)`;
    if (actionBar) actionBar.style.display = "flex";
  }

  // Quick Sample Dataset Loaders
  document.getElementById("load-sample-legit")?.addEventListener("click", () => {
    const csvContent = generateSampleCSV("legitimate");
    const file = new File([csvContent], "sample_legitimate.csv", { type: "text/csv" });
    handleFileSelection(file);
    showToast("Loaded sample legitimate CSV", "info");
  });

  document.getElementById("load-sample-fraud")?.addEventListener("click", () => {
    const csvContent = generateSampleCSV("fraud");
    const file = new File([csvContent], "sample_fraud.csv", { type: "text/csv" });
    handleFileSelection(file);
    showToast("Loaded sample fraud CSV", "info");
  });

  // Process CSV Button
  if (processBtn) {
    processBtn.addEventListener("click", async () => {
      if (!selectedFile) return;

      const formData = new FormData();
      formData.append("file", selectedFile);

      processBtn.disabled = true;
      if (csvSpinner) csvSpinner.style.display = "inline-block";

      try {
        const res = await fetch("/analyze-csv", {
          method: "POST",
          body: formData
        });

        if (!res.ok) {
          const err = await res.json().catch(() => ({ detail: "Batch analysis failed" }));
          throw new Error(err.detail || "Failed to process CSV file");
        }

        const data = await res.json();
        renderBatchResults(data);
        showToast(`Analyzed ${data.summary.total_transactions} transactions successfully!`, "success");

      } catch (error) {
        console.error("Batch CSV error:", error);
        showToast(error.message || "Batch CSV inference failed", "error");
      } finally {
        processBtn.disabled = false;
        if (csvSpinner) csvSpinner.style.display = "none";
      }
    });
  }

  // Export CSV
  document.getElementById("btn-export-csv")?.addEventListener("click", () => {
    if (!currentBatchData || !currentBatchData.results) return;
    downloadAnalyzedCSV(currentBatchData);
  });

  // Table Filter & Search Listeners
  document.getElementById("table-search")?.addEventListener("input", applyBatchFilters);
  document.getElementById("table-filter-risk")?.addEventListener("change", applyBatchFilters);
  document.getElementById("table-page-size")?.addEventListener("change", (e) => {
    currentBatchPageSize = parseInt(e.target.value, 10);
    currentBatchPage = 1;
    renderBatchTablePage();
  });

  document.getElementById("btn-prev-page")?.addEventListener("click", () => {
    if (currentBatchPage > 1) {
      currentBatchPage--;
      renderBatchTablePage();
    }
  });

  document.getElementById("btn-next-page")?.addEventListener("click", () => {
    const maxPage = Math.ceil(currentBatchFiltered.length / currentBatchPageSize);
    if (currentBatchPage < maxPage) {
      currentBatchPage++;
      renderBatchTablePage();
    }
  });
}

// Render Batch CSV Result Overview
function renderBatchResults(batchData) {
  currentBatchData = batchData;
  const section = document.getElementById("bulk-results-section");
  if (section) section.style.display = "block";

  const { summary, filename } = batchData;

  document.getElementById("batch-meta-info").textContent = `File: ${filename} | Total Evaluated: ${summary.total_transactions}`;
  document.getElementById("batch-total").textContent = summary.total_transactions.toLocaleString();
  document.getElementById("batch-fraud-count").textContent = summary.fraud_detected_count.toLocaleString();
  document.getElementById("batch-fraud-rate").textContent = `${summary.fraud_rate_percentage.toFixed(1)}% of total`;
  document.getElementById("batch-avg-anomaly").textContent = `${summary.average_anomaly_score.toFixed(2)}%`;
  document.getElementById("batch-avg-hybrid").textContent = `${summary.average_hybrid_risk_score.toFixed(2)}%`;

  // Risk Breakdown Legend & Bars
  const rb = summary.risk_breakdown || { LOW: 0, MEDIUM: 0, HIGH: 0, CRITICAL: 0 };
  const total = summary.total_transactions || 1;
  document.getElementById("risk-breakdown-legend").textContent =
    `LOW: ${rb.LOW || 0} | MED: ${rb.MEDIUM || 0} | HIGH: ${rb.HIGH || 0} | CRIT: ${rb.CRITICAL || 0}`;

  const barContainer = document.getElementById("risk-breakdown-bar");
  if (barContainer) {
    barContainer.innerHTML = `
      <div style="background: var(--risk-low); width: ${((rb.LOW || 0) / total) * 100}%;" title="Low: ${rb.LOW || 0}"></div>
      <div style="background: var(--risk-medium); width: ${((rb.MEDIUM || 0) / total) * 100}%;" title="Medium: ${rb.MEDIUM || 0}"></div>
      <div style="background: var(--risk-high); width: ${((rb.HIGH || 0) / total) * 100}%;" title="High: ${rb.HIGH || 0}"></div>
      <div style="background: var(--risk-critical); width: ${((rb.CRITICAL || 0) / total) * 100}%;" title="Critical: ${rb.CRITICAL || 0}"></div>
    `;
  }

  // Update session stats
  sessionStats.totalAnalyzed += summary.total_transactions;
  sessionStats.fraudDetected += summary.fraud_detected_count;
  sessionStats.totalRiskSum += (summary.average_hybrid_risk_score * summary.total_transactions);
  
  const totalEl = document.getElementById("kpi-total-analyzed");
  const fraudEl = document.getElementById("kpi-fraud-detected");
  const fraudRateEl = document.getElementById("kpi-fraud-rate");
  const avgRiskEl = document.getElementById("kpi-avg-risk");

  if (totalEl) totalEl.textContent = sessionStats.totalAnalyzed.toLocaleString();
  if (fraudEl) fraudEl.textContent = sessionStats.fraudDetected.toLocaleString();
  if (fraudRateEl) fraudRateEl.textContent = `${((sessionStats.fraudDetected / sessionStats.totalAnalyzed) * 100).toFixed(1)}% Detection Rate`;
  if (avgRiskEl) avgRiskEl.textContent = `${(sessionStats.totalRiskSum / sessionStats.totalAnalyzed).toFixed(1)}%`;

  applyBatchFilters();
}

// Filter Batch Table
function applyBatchFilters() {
  if (!currentBatchData || !currentBatchData.results) return;

  const searchQuery = (document.getElementById("table-search")?.value || "").toLowerCase().trim();
  const riskFilter = document.getElementById("table-filter-risk")?.value || "ALL";

  currentBatchFiltered = currentBatchData.results.filter((item, idx) => {
    // Risk filter
    if (riskFilter === "FRAUD_ONLY" && !item.is_fraud) return false;
    if (riskFilter !== "ALL" && riskFilter !== "FRAUD_ONLY" && item.risk_level !== riskFilter) return false;

    // Search filter
    if (searchQuery) {
      const matchIndex = (idx + 1).toString().includes(searchQuery);
      const matchLevel = item.risk_level.toLowerCase().includes(searchQuery);
      const matchPred = item.prediction.toLowerCase().includes(searchQuery);
      const matchScore = item.hybrid_risk_score.toString().includes(searchQuery);
      return matchIndex || matchLevel || matchPred || matchScore;
    }
    return true;
  });

  currentBatchPage = 1;
  renderBatchTablePage();
}

// Render Paginated Batch Rows
function renderBatchTablePage() {
  const tbody = document.getElementById("batch-table-body");
  const pageInfo = document.getElementById("page-info");
  const prevBtn = document.getElementById("btn-prev-page");
  const nextBtn = document.getElementById("btn-next-page");

  if (!tbody) return;
  tbody.innerHTML = "";

  const totalFiltered = currentBatchFiltered.length;
  const startIdx = (currentBatchPage - 1) * currentBatchPageSize;
  const endIdx = Math.min(startIdx + currentBatchPageSize, totalFiltered);
  const pageItems = currentBatchFiltered.slice(startIdx, endIdx);

  if (pageItems.length === 0) {
    tbody.innerHTML = `<tr><td colspan="9" style="text-align: center; color: var(--text-muted); padding: 2rem;">No matching records found.</td></tr>`;
    if (pageInfo) pageInfo.textContent = "Showing 0 of 0 records";
    if (prevBtn) prevBtn.disabled = true;
    if (nextBtn) nextBtn.disabled = true;
    return;
  }

  pageItems.forEach((r, i) => {
    const rowIdx = startIdx + i + 1;
    const isFraud = r.is_fraud || r.prediction === "FRAUDULENT";
    const tr = document.createElement("tr");

    const timeVal = r.features_summary?.Time !== undefined ? r.features_summary.Time.toFixed(0) : "-";
    const amountVal = r.features_summary?.Amount !== undefined ? `$${r.features_summary.Amount.toFixed(2)}` : "-";

    tr.innerHTML = `
      <td style="font-family: var(--font-mono); color: var(--text-muted);">${rowIdx}</td>
      <td style="font-family: var(--font-mono);">${timeVal}</td>
      <td style="font-family: var(--font-mono); font-weight: 600;">${amountVal}</td>
      <td style="color: ${isFraud ? 'var(--risk-critical)' : 'var(--accent-cyan)'}; font-family: var(--font-mono); font-weight: 600;">
        ${r.fraud_percentage.toFixed(2)}%
      </td>
      <td style="color: var(--accent-purple); font-family: var(--font-mono);">
        ${r.anomaly_score.toFixed(2)}%
      </td>
      <td style="font-family: var(--font-mono); color: var(--text-secondary);">
        ${r.reconstruction_error.toFixed(5)}
      </td>
      <td style="font-family: var(--font-mono); font-weight: 700; color: #38BDF8;">
        ${r.hybrid_risk_score.toFixed(2)}%
      </td>
      <td>
        <span class="risk-badge badge-${r.risk_level.toLowerCase()}" style="font-size: 0.72rem; padding: 0.25rem 0.6rem;">
          ${r.risk_level}
        </span>
      </td>
      <td>
        <span style="font-weight: 700; font-size: 0.78rem; color: ${isFraud ? 'var(--risk-critical)' : 'var(--risk-low)'};">
          ${r.prediction}
        </span>
      </td>
    `;
    tbody.appendChild(tr);
  });

  if (pageInfo) {
    pageInfo.textContent = `Showing ${startIdx + 1}–${endIdx} of ${totalFiltered} records`;
  }
  if (prevBtn) prevBtn.disabled = currentBatchPage <= 1;
  if (nextBtn) nextBtn.disabled = endIdx >= totalFiltered;
}

// Download Analyzed CSV
function downloadAnalyzedCSV(batchData) {
  const headers = [
    "Transaction_Index", "DNN_Fraud_Probability", "DNN_Fraud_Percentage",
    "Autoencoder_Reconstruction_MSE", "Autoencoder_Anomaly_Score",
    "Hybrid_Risk_Score", "Risk_Level", "AI_Prediction", "Is_Fraud"
  ];

  const rows = batchData.results.map((r, i) => [
    i + 1,
    r.fraud_probability,
    r.fraud_percentage,
    r.reconstruction_error,
    r.anomaly_score,
    r.hybrid_risk_score,
    r.risk_level,
    r.prediction,
    r.is_fraud ? 1 : 0
  ]);

  let csvContent = headers.join(",") + "\n";
  rows.forEach(row => {
    csvContent += row.join(",") + "\n";
  });

  const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.setAttribute("href", url);
  link.setAttribute("download", `analyzed_${batchData.filename || 'transactions.csv'}`);
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  showToast("Analyzed dataset downloaded successfully", "success");
}

// Generate in-browser Sample CSV data for immediate testing
function generateSampleCSV(type) {
  const featureCols = [
    "Time", "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9", "V10",
    "V11", "V12", "V13", "V14", "V15", "V16", "V17", "V18", "V19", "V20",
    "V21", "V22", "V23", "V24", "V25", "V26", "V27", "V28", "Amount"
  ];

  let rows = [];
  rows.push(featureCols.join(","));

  if (type === "fraud") {
    for (let k = 0; k < 15; k++) {
      const f = PRESETS.fraud;
      const row = [
        f.Time + k * 10,
        f.V1 + (Math.random() * 0.2 - 0.1),
        f.V2 + (Math.random() * 0.2 - 0.1),
        f.V3, f.V4, f.V5, f.V6, f.V7, f.V8, f.V9, f.V10,
        f.V11, f.V12, f.V13, f.V14, f.V15, f.V16, f.V17, f.V18, f.V19, f.V20,
        f.V21, f.V22, f.V23, f.V24, f.V25, f.V26, f.V27, f.V28,
        (Math.random() * 50).toFixed(2)
      ];
      rows.push(row.join(","));
    }
  } else {
    for (let k = 0; k < 25; k++) {
      const n = PRESETS.normal;
      const row = [
        n.Time + k * 50,
        (n.V1 + (Math.random() * 0.1 - 0.05)).toFixed(6),
        (n.V2 + (Math.random() * 0.1 - 0.05)).toFixed(6),
        n.V3, n.V4, n.V5, n.V6, n.V7, n.V8, n.V9, n.V10,
        n.V11, n.V12, n.V13, n.V14, n.V15, n.V16, n.V17, n.V18, n.V19, n.V20,
        n.V21, n.V22, n.V23, n.V24, n.V25, n.V26, n.V27, n.V28,
        (Math.random() * 200 + 10).toFixed(2)
      ];
      rows.push(row.join(","));
    }
  }

  return rows.join("\n");
}

// Toast Notification Manager
function showToast(message, type = "info") {
  const container = document.getElementById("toast-container");
  if (!container) return;

  const toast = document.createElement("div");
  toast.className = `toast toast-${type}`;

  const icon = type === "success"
    ? `<svg width="18" height="18" fill="currentColor" viewBox="0 0 24 24"><path d="M9 16.17L4.83 12l-1.42 1.41L9 19 21 7l-1.41-1.41z"/></svg>`
    : type === "error"
    ? `<svg width="18" height="18" fill="currentColor" viewBox="0 0 24 24"><path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm1 15h-2v-2h2v2zm0-4h-2V7h2v6z"/></svg>`
    : `<svg width="18" height="18" fill="currentColor" viewBox="0 0 24 24"><path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm1 15h-2v-6h2v6zm0-8h-2V7h2v2z"/></svg>`;

  toast.innerHTML = `${icon} <span>${message}</span>`;
  container.appendChild(toast);

  setTimeout(() => {
    toast.style.opacity = "0";
    toast.style.transform = "translateX(100%)";
    toast.style.transition = "all 0.3s ease-out";
    setTimeout(() => toast.remove(), 300);
  }, 4000);
}

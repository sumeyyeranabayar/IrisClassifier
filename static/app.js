let FEATURE_COUNT = 34;
let featureLabels = [];

const form = document.getElementById("predict-form");
const resultEl = document.getElementById("result");
const predictedClassEl = document.getElementById("predicted-class");
const probsEl = document.getElementById("probs");
const messageEl = document.getElementById("message");
const featuresGrid = document.getElementById("features-grid");
const bulkInput = document.getElementById("bulk-input");
const applyBulkBtn = document.getElementById("apply-bulk");

function showMessage(text, isError = false) {
  messageEl.textContent = text;
  messageEl.classList.toggle("error", isError);
}

function renderProbabilities(probabilities) {
  probsEl.innerHTML = "";
  Object.entries(probabilities).forEach(([label, value]) => {
    const percent = (value * 100).toFixed(2);
    const item = document.createElement("div");
    item.className = "prob-item";
    item.innerHTML = `
      <div class="prob-label"><span>${label}</span><span>${percent}%</span></div>
      <div class="bar"><span style="width:${percent}%"></span></div>
    `;
    probsEl.appendChild(item);
  });
}

function featureLabelHtml(i) {
  const idx = i + 1;
  const title = featureLabels[i] ? `${idx}. ${featureLabels[i]}` : `Özellik ${idx}`;
  const short = featureLabels[i] || `x${idx}`;
  return `
      <span class="feature-idx" title="${escapeAttr(title)}">${idx}. <span class="feature-title">${escapeHtml(short)}</span></span>
      <input type="number" step="any" class="feature-input" data-idx="${i}" value="0" required aria-label="${escapeAttr(title)}" />
    `;
}

function escapeHtml(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function escapeAttr(s) {
  return escapeHtml(s).replace(/'/g, "&#39;");
}

function buildFeatureInputs() {
  featuresGrid.innerHTML = "";
  for (let i = 0; i < FEATURE_COUNT; i++) {
    const wrap = document.createElement("label");
    wrap.className = "feature-cell";
    wrap.innerHTML = featureLabelHtml(i);
    featuresGrid.appendChild(wrap);
  }
}

function parseBulk(text) {
  const parts = text
    .trim()
    .split(/[\s,;]+/)
    .filter((s) => s.length > 0)
    .map((s) => Number(s));
  return parts;
}

function applyBulk() {
  const nums = parseBulk(bulkInput.value);
  if (nums.length !== FEATURE_COUNT) {
    showMessage(`Tam ${FEATURE_COUNT} sayı gerekli; ${nums.length} sayı bulundu.`, true);
    return;
  }
  if (nums.some((n) => Number.isNaN(n))) {
    showMessage("Tüm değerler sayı olmalı.", true);
    return;
  }
  const inputs = featuresGrid.querySelectorAll(".feature-input");
  nums.forEach((n, i) => {
    inputs[i].value = String(n);
  });
  showMessage("Değerler kutulara uygulandı.");
}

function collectFeatures() {
  const inputs = featuresGrid.querySelectorAll(".feature-input");
  const out = [];
  for (const el of inputs) {
    const v = Number(el.value);
    if (Number.isNaN(v)) {
      throw new Error("Tüm özellik alanları geçerli sayı olmalı.");
    }
    out.push(v);
  }
  return out;
}

applyBulkBtn.addEventListener("click", applyBulk);

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  showMessage("Tahmin yapılıyor…");

  let features;
  try {
    features = collectFeatures();
  } catch (err) {
    showMessage(err.message, true);
    return;
  }

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ features }),
    });

    const data = await res.json();
    if (!res.ok) {
      const detail = data.detail;
      const msg =
        typeof detail === "string"
          ? detail
          : Array.isArray(detail)
            ? detail.map((d) => d.msg || d).join(" ")
            : "Bilinmeyen bir hata oluştu.";
      throw new Error(msg);
    }

    predictedClassEl.textContent = `Tahmin edilen sınıf: ${data.predicted_class}`;
    renderProbabilities(data.probabilities);
    resultEl.classList.remove("hidden");
    showMessage("Tahmin tamamlandı.");
  } catch (err) {
    showMessage(err.message, true);
    resultEl.classList.add("hidden");
  }
});

async function loadMeta() {
  try {
    const res = await fetch("/api/meta");
    if (!res.ok) throw new Error("meta");
    const data = await res.json();
    if (Array.isArray(data.feature_labels) && data.feature_labels.length > 0) {
      featureLabels = data.feature_labels;
      FEATURE_COUNT = data.feature_count || featureLabels.length;
    }
  } catch {
    featureLabels = [];
  }
  buildFeatureInputs();
}

loadMeta();

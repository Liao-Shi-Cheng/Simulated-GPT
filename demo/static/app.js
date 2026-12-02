const form = document.querySelector("#generator-form");
const generateButton = document.querySelector("#generate-button");
const randomSeedButton = document.querySelector("#random-seed");
const copyButton = document.querySelector("#copy-button");
const temperature = document.querySelector("#temperature");
const temperatureOutput = document.querySelector("#temperature-output");
const poemPanel = document.querySelector("#poem-panel");
const poemCopy = document.querySelector("#poem-copy");
const validationStamp = document.querySelector("#validation-stamp");
const metrics = document.querySelector("#metrics");
const metricPattern = document.querySelector("#metric-pattern");
const metricTime = document.querySelector("#metric-time");
const metricMasked = document.querySelector("#metric-masked");
const metricRetry = document.querySelector("#metric-retry");
const poemMeta = document.querySelector("#poem-meta");
const toast = document.querySelector("#toast");
const strategyInputs = [...document.querySelectorAll('input[name="strategy"]')];
const patternField = document.querySelector("#pattern-field");
const rhymeField = document.querySelector("#rhyme-field");
const methodTitle = document.querySelector("#method-title");
const methodCopy = document.querySelector("#method-copy");
const runtimeLabel = document.querySelector("#runtime-label");
const introCopy = document.querySelector("#intro-copy");
const footerRuntime = document.querySelector("#footer-runtime");

let currentPoem = "";
let toastTimer = 0;

const STRATEGY_META = {
  fixed: {
    title: "FIXED · 固定格式",
    copy: "指定首句格式，逐字屏蔽不合平仄与韵部的字",
    idle: "生成一首",
    idleHint: "约一秒落笔",
    loading: "正在落笔",
    loadingHint: "正在逐字校验平仄",
    result: "固定格式",
  },
  sample: {
    title: "SAMPLE · 自然取样",
    copy: "按全唐诗中四种格式的出现频率加权采样",
    idle: "生成一首",
    idleHint: "依语料频率取式",
    loading: "正在取式",
    loadingHint: "按语料分布选择格律",
    result: "自然取样",
  },
  search: {
    title: "SEARCH · 似然寻优",
    copy: "遍历多种格式与高频韵部，选取平均似然最高的诗稿",
    idle: "开始寻优",
    idleHint: "多篇候选，可能数秒",
    loading: "正在寻优",
    loadingHint: "比较多个格律候选",
    result: "似然寻优",
  },
};

function currentStrategy() {
  return strategyInputs.find((input) => input.checked)?.value || "fixed";
}

function syncStrategyUI() {
  const strategy = currentStrategy();
  const meta = STRATEGY_META[strategy];
  patternField.hidden = strategy !== "fixed";
  rhymeField.hidden = strategy !== "search";
  methodTitle.textContent = meta.title;
  methodCopy.textContent = meta.copy;
  generateButton.querySelector("b").textContent = meta.idle;
  generateButton.querySelector("small").textContent = meta.idleHint;
}

function showToast(message) {
  window.clearTimeout(toastTimer);
  toast.textContent = message;
  toast.classList.add("is-visible");
  toastTimer = window.setTimeout(() => toast.classList.remove("is-visible"), 2800);
}

function setLoading(loading) {
  const meta = STRATEGY_META[currentStrategy()];
  generateButton.disabled = loading;
  generateButton.querySelector("b").textContent = loading ? meta.loading : meta.idle;
  generateButton.querySelector("small").textContent = loading ? meta.loadingHint : meta.idleHint;
  generateButton.setAttribute("aria-busy", String(loading));
}

function renderEmpty(message) {
  currentPoem = "";
  copyButton.disabled = true;
  poemPanel.classList.remove("has-result");
  metrics.hidden = true;
  validationStamp.textContent = "未生成";
  validationStamp.classList.remove("is-valid");
  poemCopy.classList.remove("has-poem");
  poemCopy.innerHTML = `
    <p class="empty-title">落笔未成</p>
    <p class="empty-hint">${message}</p>
  `;
  poemMeta.textContent = "生成失败 · 请调整设置后重试";
}

function renderPoem(data) {
  currentPoem = data.poem.join("\n");
  poemPanel.classList.add("has-result");
  poemCopy.classList.add("has-poem");
  poemCopy.innerHTML = "";

  const lines = document.createElement("p");
  lines.className = "poem-lines";
  data.poem.forEach((line) => {
    const span = document.createElement("span");
    span.textContent = line;
    lines.append(span);
  });
  poemCopy.append(lines);

  validationStamp.textContent = data.valid ? "合律" : "待复核";
  validationStamp.classList.toggle("is-valid", Boolean(data.valid));
  metrics.hidden = false;
  metricPattern.textContent = `${data.first} · ${data.pattern_label.split(" · ")[0]}`;
  metricTime.textContent = `${data.elapsed_ms} ms`;
  metricMasked.textContent = `${(data.masked_prob * 100).toFixed(1)}%`;
  metricRetry.textContent = `${data.line_retries.reduce((sum, value) => sum + value, 0)} 次`;
  const rhyme = data.rhyme_group ? ` · ${data.rhyme_group}` : "";
  poemMeta.textContent = `${data.engine_label} · ${STRATEGY_META[data.strategy].result}${rhyme} · 签号 ${data.seed} · ${data.temperature}`;
  copyButton.disabled = false;
}

async function generatePoem() {
  if (generateButton.disabled) {
    return;
  }

  const formData = new FormData(form);
  const strategy = currentStrategy();
  const payload = {
    strategy,
    temperature: Number(formData.get("temperature")),
    seed: Number(formData.get("seed")),
    rhyme_groups: Number(formData.get("rhyme_groups") || 10),
  };
  if (strategy === "fixed") {
    payload.first = formData.get("first");
  }

  setLoading(true);
  validationStamp.textContent = "校验中";
  validationStamp.classList.remove("is-valid");

  try {
    const response = await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "生成失败");
    }
    renderPoem(data);
  } catch (error) {
    renderEmpty(error.message || "无法连接生成服务");
    showToast(error.message || "生成失败，请重试");
  } finally {
    setLoading(false);
  }
}

async function copyPoem() {
  if (!currentPoem) {
    return;
  }
  try {
    await navigator.clipboard.writeText(currentPoem);
    showToast("诗笺已复制");
  } catch {
    const textarea = document.createElement("textarea");
    textarea.value = currentPoem;
    textarea.style.position = "fixed";
    textarea.style.opacity = "0";
    document.body.append(textarea);
    textarea.select();
    document.execCommand("copy");
    textarea.remove();
    showToast("诗笺已复制");
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  generatePoem();
});

strategyInputs.forEach((input) => input.addEventListener("change", syncStrategyUI));

temperature.addEventListener("input", () => {
  temperatureOutput.value = temperature.value;
  temperatureOutput.textContent = temperature.value;
});

randomSeedButton.addEventListener("click", () => {
  const seedInput = document.querySelector("#seed");
  const values = new Uint32Array(1);
  crypto.getRandomValues(values);
  seedInput.value = String(values[0]);
});

copyButton.addEventListener("click", copyPoem);

document.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    event.preventDefault();
    generatePoem();
  }
});

fetch("/api/health")
  .then((response) => {
    if (!response.ok) {
      throw new Error("health check failed");
    }
    return response.json();
  })
  .then((data) => {
    runtimeLabel.textContent = data.engine_label;
    footerRuntime.textContent =
      data.engine === "checkpoint"
        ? `真实模型已连接 · ${data.engine_detail}`
        : "当前使用 W1 随机模型，仅用于流程调试";
    introCopy.textContent =
      data.engine === "checkpoint"
        ? "选定策略，约束每一个字。真实 Transformer 与平水韵格律共同决定每一次落笔。"
        : "当前连接的是随机模型，用于检查掩码解码流程；请使用 checkpoint 模式进行最终验收。";
  })
  .catch(() => showToast("生成服务尚未连接，请确认 demo/app.py 正在运行"));

const pageParams = new URLSearchParams(window.location.search);
const queryStrategy = pageParams.get("strategy");
if (["fixed", "sample", "search"].includes(queryStrategy)) {
  const input = strategyInputs.find((item) => item.value === queryStrategy);
  if (input) {
    input.checked = true;
  }
}
const queryRhymeGroups = pageParams.get("rhyme_groups");
if (queryRhymeGroups) {
  const select = document.querySelector("#rhyme-groups");
  if ([...select.options].some((option) => option.value === queryRhymeGroups)) {
    select.value = queryRhymeGroups;
  }
}
syncStrategyUI();

if (pageParams.get("demo") === "1") {
  window.setTimeout(generatePoem, 100);
}

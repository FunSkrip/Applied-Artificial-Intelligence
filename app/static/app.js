"use strict";

const $ = (id) => document.getElementById(id);

const PRESETS = {
  jfk: {
    tpep_pickup_datetime: "2019-01-25T22:00",
    passenger_count: 1,
    VendorID: 2,
    PULocationID: 230,
    DOLocationID: 132,
    RatecodeID: 1,
    store_and_fwd_flag: "N",
  },
  short: {
    tpep_pickup_datetime: "2019-01-14T08:00",
    passenger_count: 1,
    VendorID: 1,
    PULocationID: 230,
    DOLocationID: 233,
    RatecodeID: 1,
    store_and_fwd_flag: "N",
  },
  bronx: {
    tpep_pickup_datetime: "2019-01-12T23:30",
    passenger_count: 2,
    VendorID: 1,
    PULocationID: 68,
    DOLocationID: 132,
    RatecodeID: 1,
    store_and_fwd_flag: "N",
  },
};

function setStatus(kind, text) {
  const status = $("status");
  status.classList.remove("ok", "err");
  if (kind === "ok") status.classList.add("ok");
  if (kind === "err") status.classList.add("err");
  $("status-text").textContent = text;
}

async function loadModelInfo() {
  try {
    const health = await fetch("/health").then((r) => r.json());
    const info = await fetch("/model-info").then((r) => r.json());
    setStatus("ok", "Сервис работает · модель загружена");
    $("mi-name").textContent = info.model_name;
    $("mi-threshold").textContent = `${Number(info.threshold).toFixed(2)} мин`;
    $("mi-features").textContent = info.features.length;
    $("mi-status").textContent = health.model_loaded ? "ok" : "нет модели";
  } catch (err) {
    setStatus("err", "Сервис недоступен");
    $("mi-status").textContent = "ошибка";
    console.error(err);
  }
}

function showError(message) {
  const box = $("error");
  box.textContent = message;
  box.classList.remove("hidden");
}

function clearError() {
  $("error").classList.add("hidden");
  $("error").textContent = "";
}

function renderResult(data) {
  const probability = Number(data.probability);
  const isLong = Number(data.long_trip) === 1;

  $("probability").textContent = (probability * 100).toFixed(1);
  $("prob-raw").textContent = probability.toFixed(4);
  $("threshold").textContent = `${Number(data.threshold).toFixed(2)} мин`;
  $("model-version").textContent = data.model_version;

  const badge = $("class-badge");
  badge.textContent = isLong ? "Длительная поездка" : "Обычная поездка";
  badge.classList.remove("long", "short");
  badge.classList.add(isLong ? "long" : "short");

  $("result-empty").classList.add("hidden");
  $("result").classList.remove("hidden");
}

function formPayload() {
  return {
    VendorID: Number($("VendorID").value),
    tpep_pickup_datetime: $("pickup_datetime").value,
    passenger_count: Number($("passenger_count").value),
    PULocationID: Number($("PULocationID").value),
    DOLocationID: Number($("DOLocationID").value),
    RatecodeID: Number($("RatecodeID").value),
    store_and_fwd_flag: $("store_and_fwd_flag").value,
  };
}

function fillForm(values) {
  $("pickup_datetime").value = values.tpep_pickup_datetime;
  $("passenger_count").value = values.passenger_count;
  $("VendorID").value = String(values.VendorID);
  $("PULocationID").value = values.PULocationID;
  $("DOLocationID").value = values.DOLocationID;
  $("RatecodeID").value = String(values.RatecodeID);
  $("store_and_fwd_flag").value = values.store_and_fwd_flag;
}

async function predict() {
  clearError();
  const button = $("submit-btn");
  const label = $("submit-label");
  button.disabled = true;
  label.textContent = "Считаю…";

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(formPayload()),
    });

    if (!response.ok) {
      const data = await response.json().catch(() => null);
      if (response.status === 422 && data && Array.isArray(data.detail)) {
        const lines = data.detail.map((item) => {
          const field = item.loc ? item.loc[item.loc.length - 1] : "поле";
          return `${field}: ${item.msg}`;
        });
        showError(`Проверьте входные данные:\n${lines.join("\n")}`);
      } else {
        showError(`Ошибка ${response.status}: ${JSON.stringify(data)}`);
      }
      return;
    }

    renderResult(await response.json());
  } catch (err) {
    showError(`Не удалось выполнить запрос: ${err.message}`);
  } finally {
    button.disabled = false;
    label.textContent = "Предсказать";
  }
}

$("predict-form").addEventListener("submit", (event) => {
  event.preventDefault();
  predict();
});

document.querySelectorAll("[data-preset]").forEach((button) => {
  button.addEventListener("click", () => {
    const preset = PRESETS[button.dataset.preset];
    if (!preset) return;
    fillForm(preset);
    predict();
  });
});

loadModelInfo();

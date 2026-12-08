// Voice Studio: common console for the TTS services behind this nginx.
//   Pocket TTS -> /gen/*    (tts/app/main.py)
//   Indic TTS  -> /indic/*  (indian-tts/tts-service)
// No build step, no dependencies. All user/server text is inserted with textContent.
"use strict";

const API = {
  pocket: "/gen",
  indic: "/indic",
};

const SAMPLES = {
  pocket: [
    "Welcome to today's lesson. We will learn how plants make their own food.",
    "Hello, this is a reminder that your fee payment is due on the fifteenth of this month.",
    "Thank you for calling. Please hold while we connect you to the next available counsellor.",
  ],
  // Indic samples per language (keys match INDIC_LABELS). With "Detect from the script" the
  // first sample of every language is shown; with a language selected, all of its samples.
  indic: {
    telugu: [
      "నమస్కారం, మీరు ఎలా ఉన్నారు?",
      "రేపు ఉదయం పది గంటలకు తల్లిదండ్రుల సమావేశం జరుగుతుంది.",
      "మీ fee ₹2500 ఈ నెల 15 లోపు చెల్లించండి.",
    ],
    english: ["Your admission is confirmed. Classes begin on Monday at 9 AM."],
    hindi: ["नमस्ते, कल सुबह दस बजे अभिभावक-शिक्षक बैठक होगी।"],
    marathi: ["नमस्कार, उद्या सकाळी दहा वाजता पालक सभा होईल."],
    bengali: ["নমস্কার, আগামীকাল সকাল দশটায় অভিভাবক সভা অনুষ্ঠিত হবে।"],
    assamese: ["নমস্কাৰ, কাইলৈ পুৱা দহ বজাত অভিভাৱক সভা অনুষ্ঠিত হ'ব।"],
    punjabi: ["ਸਤ ਸ੍ਰੀ ਅਕਾਲ, ਕੱਲ੍ਹ ਸਵੇਰੇ ਦਸ ਵਜੇ ਮਾਪਿਆਂ ਦੀ ਮੀਟਿੰਗ ਹੋਵੇਗੀ।"],
    gujarati: ["નમસ્તે, આવતીકાલે સવારે દસ વાગ્યે વાલી સભા યોજાશે."],
    odia: ["ନମସ୍କାର, ଆସନ୍ତାକାଲି ସକାଳ ଦଶଟାରେ ଅଭିଭାବକ ବୈଠକ ହେବ।"],
    tamil: ["வணக்கம், நாளை காலை பத்து மணிக்கு பெற்றோர் கூட்டம் நடைபெறும்."],
    kannada: ["ನಮಸ್ಕಾರ, ನಾಳೆ ಬೆಳಿಗ್ಗೆ ಹತ್ತು ಗಂಟೆಗೆ ಪೋಷಕರ ಸಭೆ ನಡೆಯಲಿದೆ."],
    malayalam: ["നമസ്കാരം, നാളെ രാവിലെ പത്ത് മണിക്ക് രക്ഷാകർതൃ യോഗം നടക്കും."],
  },
};

function currentSamples() {
  if (state.engine === "pocket") return SAMPLES.pocket;
  const lang = $("#i-lang").value;
  if (lang && SAMPLES.indic[lang]) return SAMPLES.indic[lang];
  return Object.values(SAMPLES.indic).map((list) => list[0]);
}

const RAW_FORMATS = new Set(["pcm", "mulaw", "alaw"]);
const OPUS_RATES = new Set(["8000", "16000", "24000", "48000"]);
const EXT = { mp3: "mp3", wav: "wav", flac: "flac", opus: "ogg", pcm: "pcm", mulaw: "ulaw", alaw: "alaw" };
const FORMAT_LABEL = { mp3: "MP3", wav: "WAV", flac: "FLAC", opus: "Opus", pcm: "Raw PCM", mulaw: "μ-law", alaw: "A-law" };

const $ = (sel) => document.querySelector(sel);
const state = { engine: "pocket", busy: false, maxChars: 5000, speedTouched: false, pitchTouched: false, gainTouched: false, takes: 0 };
let audioCtx = null;

// ---------------------------------------------------------------- engine tabs
function setEngine(engine) {
  state.engine = engine;
  for (const tab of document.querySelectorAll(".engine")) {
    const on = tab.dataset.engine === engine;
    tab.setAttribute("aria-selected", String(on));
    tab.tabIndex = on ? 0 : -1;
  }
  $("#opts-pocket").hidden = engine !== "pocket";
  $("#opts-indic").hidden = engine !== "indic";
  renderSamples();
  updateCount();
  updateCurl();
}

document.querySelector(".engines").addEventListener("click", (e) => {
  const tab = e.target.closest(".engine");
  if (tab) setEngine(tab.dataset.engine);
});
document.querySelector(".engines").addEventListener("keydown", (e) => {
  if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
  const next = state.engine === "pocket" ? "indic" : "pocket";
  setEngine(next);
  $(`#tab-${next}`).focus();
});

function renderSamples() {
  const box = $("#samples");
  box.replaceChildren();
  for (const text of currentSamples()) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "sample";
    b.textContent = text;
    b.title = "Use this sample";
    b.addEventListener("click", () => {
      $("#script").value = text;
      updateCount();
      updateCurl();
      $("#script").focus();
    });
    box.append(b);
  }
}

// ---------------------------------------------------------------- service status
async function checkHealth() {
  await Promise.all([
    probe("pocket", `${API.pocket}/health`, (j) => {
      const bits = [j.voice_cloning ? "Ready, voice cloning on" : "Ready, built-in voices only"];
      if (j.cache === "down") bits.push("cache unavailable");
      return bits.join(", ");
    }),
    probe("indic", `${API.indic}/health`, (j) => {
      fillIndicLanguages(j.languages || []);
      const n = (j.languages || []).length;
      return j.status === "healthy" ? `Ready, ${n} language${n === 1 ? "" : "s"}` : "Loading models";
    }),
  ]);
}

async function probe(name, url, describe) {
  const el = $(`#status-${name}`);
  try {
    const res = await fetch(url, { cache: "no-store" });
    const j = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error();
    el.dataset.state = "ok";
    el.querySelector(".service__state").textContent = describe(j);
  } catch {
    el.dataset.state = "down";
    el.querySelector(".service__state").textContent = "Unavailable";
  }
}

async function loadPocketVoices(select) {
  const sel = $("#p-voice");
  const keep = select || sel.value;
  try {
    const res = await fetch(`${API.pocket}/voices`, { cache: "no-store" });
    if (!res.ok) throw new Error();
    const j = await res.json();
    sel.replaceChildren();
    for (const v of j.voices) {
      const o = document.createElement("option");
      o.value = v;
      o.textContent = v === j.default ? `${v} (default)` : v;
      o.selected = keep ? v === keep : v === j.default;
      sel.append(o);
    }
    if (!sel.value) sel.value = j.default;
    const up = j.upload || {};
    $("#p-upload").hidden = !up.enabled;
    $("#u-token-row").hidden = !up.token_required;
    state.upload = up;
    if (j.default_format) $("#p-format").value = j.default_format;
    if (j.default_sample_rate) $("#p-rate").value = String(j.default_sample_rate);
    if (j.max_text_chars) state.maxChars = j.max_text_chars;
  } catch {
    sel.replaceChildren(new Option("Pocket TTS is unavailable", ""));
  }
  syncPocketOptions();
  updateCurl();
}

// ---------------------------------------------------------------- options
function syncPocketOptions() {
  // Opus only supports 8/16/24/48 kHz.
  const opus = $("#p-format").value === "opus";
  for (const o of $("#p-rate").options) o.disabled = opus && !OPUS_RATES.has(o.value);
  if (opus && !OPUS_RATES.has($("#p-rate").value)) $("#p-rate").value = "24000";
  $("#p-folder-row").hidden = pocketMode() !== "save";
}

const pocketMode = () => document.querySelector('input[name="p-mode"]:checked').value;
const indicVoice = () => document.querySelector('input[name="i-voice"]:checked').value;

const INDIC_LABELS = {
  telugu: "Telugu", english: "Indian English", hindi: "Hindi", marathi: "Marathi", bengali: "Bengali",
  assamese: "Assamese", punjabi: "Punjabi", gujarati: "Gujarati", odia: "Odia", tamil: "Tamil",
  kannada: "Kannada", malayalam: "Malayalam",
};
const indicLabel = (name) => INDIC_LABELS[name] || name;

// Every language the engine supports is listed; the ones the server has not loaded (/health
// "languages", set by INDIC_LANGUAGES) are shown but disabled, so it is clear what can be installed.
function fillIndicLanguages(languages) {
  const select = $("#i-lang");
  const key = languages.join();
  if (!languages.length || select.dataset.loaded === key) return;
  select.dataset.loaded = key;
  const current = select.value;
  select.replaceChildren(new Option("Detect from the script", ""));
  const installed = Object.keys(INDIC_LABELS).filter((n) => languages.includes(n));
  const missing = Object.keys(INDIC_LABELS).filter((n) => !languages.includes(n));
  for (const name of installed) select.add(new Option(indicLabel(name), name));
  if (missing.length) {
    const group = document.createElement("optgroup");
    group.label = "Not installed on the server";
    for (const name of missing) {
      const o = new Option(indicLabel(name), name);
      o.disabled = true;
      group.append(o);
    }
    select.add(group);
  }
  select.value = languages.includes(current) ? current : "";
}

function defaultIndicSpeed() {
  const lang = $("#i-lang").value;
  return lang === "telugu" || lang === "" ? 1.1 : 1.0;
}

function syncIndicOptions() {
  if (!state.speedTouched) {
    $("#i-speed").value = String(defaultIndicSpeed());
    $("#i-speed-out").textContent = "Default";
  } else {
    $("#i-speed-out").textContent = `${Number($("#i-speed").value).toFixed(2)}×`;
  }
  const p = Number($("#i-pitch").value);
  if (!state.pitchTouched) $("#i-pitch").value = "0";
  $("#i-pitch-out").textContent = state.pitchTouched ? `${p > 0 ? "+" : ""}${p} st` : "Default";
  const g = Number($("#i-gain").value);
  if (!state.gainTouched) $("#i-gain").value = "0";
  $("#i-gain-out").textContent = state.gainTouched ? `${g > 0 ? "+" : ""}${g} dB` : "Default";
}

$("#p-format").addEventListener("change", () => { syncPocketOptions(); updateCurl(); });
for (const r of document.querySelectorAll('input[name="p-mode"]')) r.addEventListener("change", () => { syncPocketOptions(); updateCurl(); });
for (const id of ["#p-voice", "#p-rate", "#p-cache", "#p-folder", "#i-seed"]) $(id).addEventListener("input", updateCurl);
for (const r of document.querySelectorAll('input[name="i-voice"]')) r.addEventListener("change", updateCurl);
$("#i-lang").addEventListener("change", () => { syncIndicOptions(); renderSamples(); updateCurl(); });
$("#i-speed").addEventListener("input", () => { state.speedTouched = true; syncIndicOptions(); updateCurl(); });
$("#i-speed-reset").addEventListener("click", () => { state.speedTouched = false; syncIndicOptions(); updateCurl(); });
$("#i-pitch").addEventListener("input", () => { state.pitchTouched = true; syncIndicOptions(); updateCurl(); });
$("#i-pitch-reset").addEventListener("click", () => { state.pitchTouched = false; syncIndicOptions(); updateCurl(); });
$("#i-gain").addEventListener("input", () => { state.gainTouched = true; syncIndicOptions(); updateCurl(); });
$("#i-gain-reset").addEventListener("click", () => { state.gainTouched = false; syncIndicOptions(); updateCurl(); });

// ---------------------------------------------------------------- script
function updateCount() {
  const n = $("#script").value.trim().length;
  const el = $("#count");
  const max = state.engine === "pocket" ? state.maxChars : null;
  el.textContent = max ? `${n} of ${max} characters` : `${n} characters`;
  if (max && n > max) el.dataset.over = ""; else delete el.dataset.over;
}
$("#script").addEventListener("input", () => { updateCount(); updateCurl(); });

// ---------------------------------------------------------------- requests
function buildRequest() {
  const text = $("#script").value.trim();
  if (state.engine === "pocket") {
    const mode = pocketMode();
    const body = {
      id: `take-${Date.now()}`,
      text,
      voice: $("#p-voice").value,
      format: $("#p-format").value,
      sample_rate: Number($("#p-rate").value),
    };
    if (!$("#p-cache").checked) body.cache = false;
    if (mode === "save") body.folder_name = $("#p-folder").value.trim();
    return { path: `${API.pocket}/${mode}`, body, mode };
  }
  const lang = $("#i-lang").value;
  const body = { text, voice: indicVoice() };
  if (lang) body.language = lang;
  if (state.speedTouched) body.speed = Number($("#i-speed").value);
  if (state.pitchTouched) body.pitch = Number($("#i-pitch").value);
  if (state.gainTouched) body.gain_db = Number($("#i-gain").value);
  const seed = $("#i-seed").value.trim();
  if (seed !== "") body.seed = Number(seed);
  return { path: `${API.indic}/v1/synthesize`, body, mode: "tts" };
}

function updateCurl() {
  const { path, body } = buildRequest();
  const shown = { ...body, text: body.text || "Your script" };
  if (shown.id) shown.id = "my-audio-001";
  const out = state.engine === "pocket" && body.folder_name === undefined
    ? ` \\\n  -o speech.${EXT[body.format]}`
    : state.engine === "indic" ? " \\\n  -o speech.wav" : "";
  $("#curl").textContent =
    `curl -X POST ${location.origin}${path} \\\n` +
    `  -H 'Content-Type: application/json' \\\n` +
    `  -d '${JSON.stringify(shown).replaceAll("'", "'\\''")}'${out}`;
}

$("#copy-curl").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText($("#curl").textContent);
    $("#copy-curl").textContent = "Copied";
    setTimeout(() => ($("#copy-curl").textContent = "Copy"), 1500);
  } catch {
    $("#copy-curl").textContent = "Select the text to copy";
  }
});

async function errorMessage(res) {
  let msg = `${res.status} ${res.statusText}`.trim();
  try {
    const j = await res.json();
    if (typeof j.detail === "string") msg = j.detail;
    else if (Array.isArray(j.detail)) msg = j.detail.map((d) => d.msg.replace(/^Value error, /, "")).join(" ");
    else if (j.error) msg = j.error;
  } catch { /* not JSON */ }
  if (res.status === 503) msg = `The server is busy. ${msg}. Try again in a few seconds.`;
  if (res.status === 502 || res.status === 504) msg = "The speech service didn't respond. Check that it's running, then try again.";
  return msg;
}

function showError(msg) {
  const el = $("#error");
  el.textContent = msg;
  el.hidden = !msg;
}

async function generate() {
  if (state.busy) return;
  const req = buildRequest();
  if (!req.body.text) { showError("Write a script first."); $("#script").focus(); return; }
  if (state.engine === "pocket") {
    if (!req.body.voice) { showError("Pocket TTS is unavailable, so there are no voices to use."); return; }
    if (req.body.text.length > state.maxChars) { showError(`The script is longer than ${state.maxChars} characters. Shorten it or split it into parts.`); return; }
    if (req.mode === "save" && !$("#p-folder").checkValidity()) { showError("Fix the folder name: letters, digits, - and _ only, with / between subfolders."); return; }
  }

  showError("");
  state.busy = true;
  const btn = $("#generate");
  btn.setAttribute("aria-busy", "true");
  btn.textContent = "Generating";
  const started = performance.now();

  try {
    const res = await fetch(req.path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req.body),
    });
    if (!res.ok) throw new Error(await errorMessage(res));

    let bytes, cache, savedUrl = null, normalized = null;
    const format = state.engine === "pocket" ? req.body.format : "wav";
    const rate = state.engine === "pocket" ? req.body.sample_rate : 24000;

    if (req.mode === "save") {
      const j = await res.json();
      cache = j.cache;
      savedUrl = j.url;
      const file = await fetch(j.url, { cache: "no-store" });
      if (!file.ok) throw new Error("The file was saved but couldn't be loaded for preview.");
      bytes = await file.arrayBuffer();
    } else {
      bytes = await res.arrayBuffer();
      cache = res.headers.get("X-Cache");
      const nt = res.headers.get("X-Normalized-Text");
      if (nt) normalized = decodeURIComponent(nt);
    }

    await addTake({
      engine: state.engine,
      text: req.body.text,
      voice: state.engine === "pocket" ? req.body.voice : `${req.body.voice}${req.body.language ? `, ${indicLabel(req.body.language)}` : ""}`,
      format, rate, bytes, cache, savedUrl, normalized,
      latency: performance.now() - started,
    });
  } catch (err) {
    showError(err instanceof TypeError ? "Couldn't reach the server. Check your connection and try again." : err.message);
  } finally {
    state.busy = false;
    btn.removeAttribute("aria-busy");
    btn.textContent = "Generate speech";
  }
}

$("#generate").addEventListener("click", generate);
document.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); generate(); }
});

// ---------------------------------------------------------------- raw audio preview
// Raw PCM / G.711 have no header, so browsers can't play them. For the preview only,
// decode to 16-bit PCM and wrap it in a WAV header. Downloads keep the original bytes.
function mulawToPcm(u) {
  u = ~u & 0xff;
  const sign = u & 0x80, exp = (u >> 4) & 7, mant = u & 0x0f;
  const s = (((mant << 3) + 0x84) << exp) - 0x84;
  return sign ? -s : s;
}
function alawToPcm(a) {
  a ^= 0x55;
  const sign = a & 0x80, exp = (a & 0x70) >> 4, mant = a & 0x0f;
  const s = exp === 0 ? (mant << 4) + 8 : ((mant << 4) + 0x108) << (exp - 1);
  return sign ? s : -s;
}
function rawToWav(bytes, format, rate) {
  let pcm;
  if (format === "pcm") {
    pcm = new Int16Array(bytes.slice(0, bytes.byteLength - (bytes.byteLength % 2)));
  } else {
    const src = new Uint8Array(bytes);
    const dec = format === "mulaw" ? mulawToPcm : alawToPcm;
    pcm = new Int16Array(src.length);
    for (let i = 0; i < src.length; i++) pcm[i] = dec(src[i]);
  }
  const buf = new ArrayBuffer(44 + pcm.byteLength);
  const v = new DataView(buf);
  const str = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  str(0, "RIFF"); v.setUint32(4, 36 + pcm.byteLength, true); str(8, "WAVE");
  str(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  str(36, "data"); v.setUint32(40, pcm.byteLength, true);
  new Int16Array(buf, 44).set(pcm);
  return buf;
}

// ---------------------------------------------------------------- takes
function mimeFor(format) {
  return { mp3: "audio/mpeg", wav: "audio/wav", flac: "audio/flac", opus: "audio/ogg" }[format] || "application/octet-stream";
}

function formatBytes(n) {
  return n < 1024 ? `${n} B` : n < 1048576 ? `${(n / 1024).toFixed(1)} KB` : `${(n / 1048576).toFixed(2)} MB`;
}

async function addTake(t) {
  const node = $("#take-template").content.firstElementChild.cloneNode(true);
  node.querySelector(".take__text").textContent = t.text;

  const playable = RAW_FORMATS.has(t.format) ? rawToWav(t.bytes, t.format, t.rate) : t.bytes;
  const previewUrl = URL.createObjectURL(new Blob([playable], { type: RAW_FORMATS.has(t.format) ? "audio/wav" : mimeFor(t.format) }));
  const downloadUrl = URL.createObjectURL(new Blob([t.bytes], { type: mimeFor(t.format) }));
  const audio = new Audio(previewUrl);
  audio.preload = "auto";

  const dl = node.querySelector(".take__download");
  dl.href = downloadUrl;
  dl.download = `speech-${++state.takes}.${EXT[t.format]}`;
  if (t.savedUrl) {
    const open = node.querySelector(".take__open");
    open.href = t.savedUrl;
    open.hidden = false;
  }
  if (t.normalized) {
    const p = node.querySelector(".take__normalized");
    p.textContent = `Read as: ${t.normalized}`;
    p.hidden = false;
  }

  // Waveform from the decoded audio
  const canvas = node.querySelector(".take__wave");
  const play = node.querySelector(".take__play");
  let peaks = null, duration = 0;
  try {
    audioCtx ??= new (window.AudioContext || window.webkitAudioContext)();
    const decoded = await audioCtx.decodeAudioData(playable.slice(0));
    duration = decoded.duration;
    peaks = computePeaks(decoded.getChannelData(0), 160);
  } catch {
    canvas.hidden = true;
    node.querySelector(".take__nopreview").hidden = false;
    play.disabled = true;
  }

  const meta = [
    ["Engine", t.engine === "pocket" ? "Pocket TTS" : "Indic TTS"],
    ["Voice", t.voice],
    ["Format", `${FORMAT_LABEL[t.format]}, ${t.rate / 1000} kHz`],
    ["Length", duration ? `${duration.toFixed(1)} s` : "Unknown"],
    ["Size", formatBytes(t.bytes.byteLength)],
    ["Took", `${(t.latency / 1000).toFixed(2)} s`],
  ];
  if (t.cache) meta.push(["Cache", t.cache === "HIT" ? "Reused" : t.cache === "MISS" ? "New" : "Not used"]);
  const dlEl = node.querySelector(".take__meta");
  for (const [k, v] of meta) {
    const row = document.createElement("div");
    const dt = document.createElement("dt"); dt.textContent = k;
    const dd = document.createElement("dd"); dd.textContent = v;
    if (k === "Cache") dd.dataset.cache = t.cache;
    row.append(dt, dd);
    dlEl.append(row);
  }

  const draw = () => drawWave(canvas, peaks, duration ? audio.currentTime / duration : 0);
  let raf = 0;
  const loop = () => { draw(); if (!audio.paused) raf = requestAnimationFrame(loop); };
  play.addEventListener("click", () => {
    if (audio.paused) {
      document.querySelectorAll(".take[data-playing]").forEach((n) => n._stop?.());
      audio.play();
    } else audio.pause();
  });
  audio.addEventListener("play", () => { node.dataset.playing = ""; play.setAttribute("aria-label", "Pause"); loop(); });
  const stopped = () => { delete node.dataset.playing; play.setAttribute("aria-label", "Play"); cancelAnimationFrame(raf); draw(); };
  audio.addEventListener("pause", stopped);
  audio.addEventListener("ended", () => { audio.currentTime = 0; stopped(); });
  node._stop = () => audio.pause();
  canvas.addEventListener("click", (e) => {
    if (!duration) return;
    const r = canvas.getBoundingClientRect();
    audio.currentTime = ((e.clientX - r.left) / r.width) * duration;
    draw();
  });

  $("#takes").prepend(node);
  $("#empty").hidden = true;
  $("#clear").hidden = false;
  requestAnimationFrame(draw);
  new ResizeObserver(draw).observe(canvas);
  if (!play.disabled) audio.play().catch(() => { /* autoplay blocked: user presses play */ });
}

function computePeaks(data, buckets) {
  const size = Math.floor(data.length / buckets) || 1;
  const out = new Float32Array(buckets);
  let max = 0;
  for (let b = 0; b < buckets; b++) {
    let m = 0;
    for (let i = b * size, end = Math.min(data.length, i + size); i < end; i++) {
      const a = Math.abs(data[i]);
      if (a > m) m = a;
    }
    out[b] = m;
    if (m > max) max = m;
  }
  if (max > 0) for (let b = 0; b < buckets; b++) out[b] /= max;
  return out;
}

function drawWave(canvas, peaks, progress) {
  if (!peaks) return;
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w) return;
  if (canvas.width !== Math.round(w * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const styles = getComputedStyle(document.documentElement);
  const played = styles.getPropertyValue("--turmeric").trim();
  const rest = styles.getPropertyValue("--wave").trim();
  const step = w / peaks.length;
  const bar = Math.max(1, step * 0.6);
  for (let i = 0; i < peaks.length; i++) {
    const bh = Math.max(2, peaks[i] * (h - 4));
    ctx.fillStyle = i / peaks.length < progress ? played : rest;
    ctx.fillRect(i * step, (h - bh) / 2, bar, bh);
  }
}

$("#clear").addEventListener("click", () => {
  document.querySelectorAll(".take").forEach((n) => n._stop?.());
  $("#takes").replaceChildren();
  $("#empty").hidden = false;
  $("#clear").hidden = true;
});

// ---------------------------------------------------------------- voice upload (Pocket TTS)
function uploadStatus(msg, kind = "") {
  const el = $("#u-status");
  el.textContent = msg;
  el.dataset.kind = kind;
}

$("#upload-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = $("#u-submit");
  if (btn.getAttribute("aria-busy") === "true") return;
  const name = $("#u-name").value.trim();
  const file = $("#u-file").files[0];
  if (!/^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/.test(name)) {
    uploadStatus("Give the voice a name: letters, digits, - and _.", "error");
    $("#u-name").focus();
    return;
  }
  if (!file) {
    uploadStatus("Choose a recording to upload.", "error");
    $("#u-file").focus();
    return;
  }
  const maxMb = (state.upload && state.upload.max_mb) || 20;
  if (file.size > maxMb * 1024 * 1024) {
    uploadStatus(`The file is larger than ${maxMb} MB.`, "error");
    return;
  }
  const form = new FormData();
  form.append("name", name);
  form.append("file", file);
  form.append("overwrite", $("#u-overwrite").checked ? "true" : "false");
  const headers = {};
  const token = $("#u-token").value.trim();
  if (token) headers.Authorization = `Bearer ${token}`;

  btn.setAttribute("aria-busy", "true");
  uploadStatus("Uploading…");
  try {
    const res = await fetch(`${API.pocket}/voices`, { method: "POST", body: form, headers });
    const j = await res.json().catch(() => ({}));
    if (!res.ok) {
      const detail = Array.isArray(j.detail) ? j.detail.map((d) => d.msg).join("; ") : j.detail;
      throw new Error(detail || (res.status === 413 ? "The file is too large." : `Upload failed (${res.status}).`));
    }
    const secs = Number(j.duration_seconds).toFixed(1);
    uploadStatus(`Voice “${j.voice}” ${j.replaced ? "replaced" : "added"} (${secs} s${j.trimmed ? ", trimmed" : ""}). It is now selected.`);
    $("#upload-form").reset();
    await loadPocketVoices(j.voice);
  } catch (err) {
    uploadStatus(err.message || "Upload failed.", "error");
  } finally {
    btn.removeAttribute("aria-busy");
  }
});

// ---------------------------------------------------------------- start
setEngine("pocket");
syncPocketOptions();
syncIndicOptions();
loadPocketVoices();
checkHealth();
setInterval(checkHealth, 30000);

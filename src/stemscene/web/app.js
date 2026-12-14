import { sampleAt, selection, describeEvent } from "./event.mjs";

const $ = (id) => document.getElementById(id);
const token = document.querySelector('meta[name="stemscene-token"]').content;
const colors = ["#b6cba0", "#b5b3df", "#d7b28b", "#8bc5c4", "#d19eb0", "#c2c88e", "#8eb6dc", "#cba5d7"];
const ui = { project: null, selectedId: null, editId: null, config: { model_ready: false }, pending: false,
  sampleMode: false, jobId: null, pollTimer: null, span: [0, 0], pendingPlayback: null, loadedPlayback: null };

function text(id, value) { $(id).textContent = value; }
function showError(error) {
  text("error-message", error instanceof Error ? error.message : String(error));
  $("error-panel").hidden = false;
}
function clearError() { $("error-panel").hidden = true; }
function status(message) { text("status-message", message); }
function busy() { return ui.pending || Boolean(ui.jobId); }
function selectedLayer() { return ui.project?.layers.find((layer) => layer.id === ui.selectedId); }
function time(value, precision = 2) {
  const scale = 10 ** precision;
  const ticks = Math.round(Math.max(0, Number(value) || 0) * scale);
  const minutes = Math.floor(ticks / (60 * scale));
  const seconds = (ticks % (60 * scale)) / scale;
  return `${minutes}:${seconds.toFixed(precision).padStart(precision ? 3 + precision : 2, "0")}`;
}

function spanLabel(first, stop) {
  const rate = ui.project.sample_rate;
  return stop - first < rate / 100
    ? `Samples [${first}, ${stop})`
    : `${time(first / rate)}–${time(stop / rate)}`;
}
function colorFor(id) {
  const index = ui.project?.layers.findIndex((layer) => layer.id === id) ?? 0;
  return colors[Math.max(0, index) % colors.length];
}

async function api(path, options = {}) {
  const headers = { "X-StemScene-Token": token, ...(options.headers || {}) };
  let body = options.body;
  if (body !== undefined && !options.raw) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(body);
  }
  const response = await fetch(path, { method: options.method || "GET", headers, body,
    credentials: "same-origin", cache: "no-store" });
  if (!response.ok) {
    let message = `The local engine returned ${response.status}.`;
    try {
      const problem = await response.json();
      message = typeof problem.error === "string" ? problem.error : problem.message || message;
    } catch (_) { /* A non-JSON error still has a useful status. */ }
    throw new Error(message);
  }
  return options.blob ? response.blob() : response.json();
}

function updateControls() {
  const hasProject = Boolean(ui.project);
  const hasLayer = Boolean(selectedLayer());
  $("request-fields").disabled = busy() || !hasProject || !ui.config.model_ready;
  $("edit-fields").disabled = busy() || !hasLayer;
  $("import-button").disabled = busy();
  $("empty-import-button").disabled = busy();
  $("empty-open-export").disabled = busy();
  $("project-picker").disabled = busy();
  $("reload-project").disabled = busy() || !hasProject;
  $("open-export").disabled = busy();
  $("undo-button").disabled = busy() || !hasProject || ui.project.revision === 0;
  $("export-button").disabled = busy() || !hasProject;
  $("anchor-present").disabled = busy() || !hasLayer || selectedLayer()?.locked;
  $("anchor-absent").disabled = busy() || !hasLayer || selectedLayer()?.locked;
  $("new-event").disabled = busy() || !hasLayer || !ui.editId;
  document.querySelectorAll(".event-button").forEach((button) => { button.disabled = busy(); });
  $("listen-original").disabled = !hasProject;
  $("listen-mix").disabled = !hasProject;
  $("listen-original-span").disabled = !hasProject;
  $("listen-mix-span").disabled = !hasProject;
  document.querySelectorAll(".lock-button").forEach((button) => { button.disabled = busy(); });
  document.querySelectorAll(".anchor-remove").forEach((button) => { button.disabled = busy() || selectedLayer()?.locked; });
  $("job-panel").hidden = !ui.jobId;
}

function renderLayers() {
  const list = $("layer-list");
  list.replaceChildren();
  const layers = ui.project?.layers || [];
  $("layers-empty").hidden = layers.length > 0;
  text("layer-count", layers.length);
  for (const layer of layers) {
    const card = document.createElement("div");
    card.className = `layer-card${layer.id === ui.selectedId ? " selected" : ""}`;
    card.style.setProperty("--layer-color", colorFor(layer.id));
    const select = document.createElement("button");
    select.type = "button"; select.className = "layer-select";
    select.setAttribute("aria-pressed", String(layer.id === ui.selectedId));
    select.setAttribute("aria-label", `Select ${layer.query}`);
    const name = document.createElement("strong"); name.textContent = layer.query;
    const identity = document.createElement("small");
    identity.textContent = `ESTIMATE · ${layer.id.slice(0, 8)}`;
    select.append(name, identity);
    select.addEventListener("click", () => {
      if (ui.selectedId !== layer.id) {
        ui.selectedId = layer.id;
        renderLayers();
        newEvent();
      }
      $("start-time").focus();
    });
    const actions = document.createElement("div"); actions.className = "layer-card-actions";
    const listen = document.createElement("button");
    listen.type = "button"; listen.className = "button"; listen.textContent = "▶ Listen";
    listen.setAttribute("aria-label", `Listen to estimated ${layer.query}`);
    listen.addEventListener("click", () => listenTo("stem", layer.id, layer.query));
    const lock = document.createElement("button");
    lock.type = "button"; lock.className = "button lock-button";
    lock.textContent = layer.locked ? "Locked" : "Lock estimate";
    lock.setAttribute("aria-pressed", String(Boolean(layer.locked)));
    lock.setAttribute("aria-label", `${layer.locked ? "Unlock" : "Lock"} ${layer.query} estimate`);
    lock.disabled = busy();
    lock.addEventListener("click", () => mutate("/api/lock", { layer_id: layer.id, locked: !layer.locked },
      layer.locked ? "Estimate unlocked." : "Estimate locked. Adding requests will keep its samples."));
    actions.append(listen, lock); card.append(select, actions); list.append(card);
  }
}

const percent = new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 3 });

function showGain() {
  const gain = $("gain-value").valueAsNumber;
  if (!Number.isFinite(gain) || gain < 0 || gain > 4) { text("gain-output", "0–4 only"); return; }
  // The slider is a coarse control. Only the number field is authoritative.
  const slider = $("gain-range");
  if (document.activeElement !== slider) slider.max = gain > 1 ? "4" : "1";
  slider.value = String(gain);
  text("gain-maximum", slider.max === "4" ? "400%" : "Original level");
  text("gain-output", percent.format(gain));
}

function renderPlan() {
  if (!selectedLayer()) return;
  try {
    const plan = describeEvent(ui.project, ui.selectedId, ui.editId, validateSpan(), fieldSeconds("fade-time"));
    if ($("edit-plan").textContent !== plan) text("edit-plan", plan);
  } catch (error) { text("edit-plan", error.message); }
}

function renderInspector() {
  const layer = selectedLayer();
  $("inspector-empty").hidden = Boolean(layer);
  $("inspector-content").hidden = !layer;
  if (!layer) return;
  text("selected-query", layer.query);
  text("selected-id", `LAYER ${layer.id.slice(0, 12)}`);
  $("selected-color").style.background = colorFor(layer.id);
  const index = ui.project.edits.findIndex(edit => edit.id === ui.editId && edit.layer_id === layer.id);
  const saved = ui.project.edits[index];
  text("event-mode", saved ? `Editing event ${index + 1}` : "New event");
  $("layer-id").value = layer.id;
  $("event-id-row").hidden = !saved;
  $("event-id").value = saved?.id || "";
  text("apply-edit", saved ? "Update event" : "Apply level change");
  if (saved) {
    $("gain-value").value = String(saved.gain);
    $("fade-time").value = fieldValue(saved.fade_samples / ui.project.sample_rate);
  }
  showGain();
  const querySet = layer.metadata?.query_set || [];
  const overlaps = layer.metadata?.refinement?.ambiguous_query_pairs || [];
  const related = overlaps.filter(([a,b]) => querySet[a] === layer.query || querySet[b] === layer.query)
    .flatMap(([a,b]) => [querySet[a],querySet[b]]).filter((query) => query && query !== layer.query);
  text("selected-uncertainty", related.length
    ? `This description overlaps ${[...new Set(related)].join(", ")}. These estimates may share a sound. Group them or add a useful anchor.`
    : "Estimated sound class. Listen for other sounds inside this layer before editing.");
  syncTimeFields();
  const list = $("anchor-list"); list.replaceChildren();
  (layer.anchors || []).forEach((anchor, index) => {
    const row = document.createElement("li");
    const kind = document.createElement("span"); kind.className = "anchor-kind";
    kind.textContent = anchor.present ? "PRESENT" : "ABSENT";
    const span = document.createElement("span"); span.textContent = `${time(anchor.start)}–${time(anchor.end)}`;
    const remove = document.createElement("button"); remove.type = "button"; remove.className = "anchor-remove";
    remove.textContent = "×"; remove.disabled = busy() || layer.locked;
    remove.setAttribute("aria-label", `Remove ${anchor.present ? "present" : "absent"} anchor from ${time(anchor.start)} to ${time(anchor.end)}`);
    remove.addEventListener("click", () => mutate("/api/anchors", {
      layer_id: layer.id, anchors: layer.anchors.filter((_, anchorIndex) => anchorIndex !== index)
    }, "Anchor removed. Estimate again to apply the remaining anchors."));
    row.append(kind, span, remove); list.append(row);
  });
}

function fieldValue(seconds) {
  return String(ui.sampleMode ? sampleAt(seconds, ui.project.sample_rate) : seconds);
}

function fieldSeconds(id) {
  const value = $(id).valueAsNumber;
  if (!ui.sampleMode) return value;
  if (!Number.isSafeInteger(value)) throw new Error("Use whole numbers for samples.");
  return value / ui.project.sample_rate;
}

function syncTimeFields() {
  const limit = String(ui.sampleMode ? ui.project.frames : ui.project.duration);
  $("start-time").max = limit;
  $("end-time").max = limit;
  $("start-time").value = fieldValue(ui.span[0]);
  $("end-time").value = fieldValue(ui.span[1]);
  renderSpan();
}

function renderSpan() {
  const [first, stop] = ui.span.map(t => sampleAt(t, ui.project.sample_rate));
  text("selection-summary", `${spanLabel(first, stop)} selected`);
  renderPlan();
  drawWaveform();
}

function setSpan(start, end, { syncFields = true } = {}) {
  if (!ui.project) return;
  const rate = ui.project.sample_rate;
  const next = [start, end].map(t => sampleAt(Math.max(0, Math.min(t, ui.project.duration)), rate) / rate)
    .sort((a, b) => a - b);
  if (ui.span[0] !== next[0] || ui.span[1] !== next[1]) {
    const pendingSelection = ui.pendingPlayback?.span;
    const loadedSelection = ui.loadedPlayback?.span;
    if (pendingSelection) ui.pendingPlayback = null;
    if (loadedSelection) releaseLoadedPlayback();
    if (!ui.pendingPlayback && (pendingSelection || loadedSelection)) {
      showPlayback(ui.loadedPlayback?.label || "Selection changed. Choose a source to listen.");
    }
  }
  ui.span = next;
  if (syncFields) syncTimeFields();
  else renderSpan();
}

function renderProject(project) {
  const changedProject = !ui.project || project.id !== ui.project.id;
  const changedRevision = !ui.project || project.revision !== ui.project.revision;
  const previous = ui.project?.edits || [];
  ui.project = project;
  if (changedProject) {
    if (["reject", "hard", "preserve"].includes(project.export_origin?.clipping)) $("clipping-policy").value = project.export_origin.clipping;
    const lastEdit = project.edits?.at(-1);
    ui.selectedId = lastEdit?.layer_id || project.layers[0]?.id || null;
    ui.editId = lastEdit?.id || null;
    if (!lastEdit) resetEventInputs();
    ui.span = [0, Math.min(5, project.duration)];
  } else if (!project.layers.some((layer) => layer.id === ui.selectedId)) {
    ui.selectedId = project.layers[0]?.id || null;
  }
  if (!changedProject && project.edits.length > previous.length) {
    const oldIds = new Set(previous.map(event => event.id));
    ui.editId = project.edits.find(event => !oldIds.has(event.id))?.id || null;
  }
  // A replacement keeps its ID. Undo must restore its boundaries as well as its gain.
  const selected = project.edits.find(event => event.id === ui.editId);
  if (selected) {
    ui.selectedId = selected.layer_id;
    ui.span = [selected.start_sample / project.sample_rate, selected.end_sample / project.sample_rate];
  } else ui.editId = null;
  if (changedProject || changedRevision) resetPlayback();
  $("empty-recording").hidden = true;
  $("recording-content").hidden = false;
  text("recording-title", project.title || "Untitled recording");
  text("recording-meta", `${time(project.duration)} · ${Number(project.sample_rate).toLocaleString()} Hz · ${project.channels === 1 ? "Mono" : `${project.channels} channels`} · ${Number(project.frames).toLocaleString()} samples`);
  text("revision-label", `REV ${String(project.revision).padStart(3, "0")}`);
  text("duration-label", time(project.duration));
  $("project-picker").value = project.id;
  $("timeline-ticks").replaceChildren(...[0, 0.25, 0.5, 0.75, 1].map((fraction) => {
    const tick = document.createElement("span"); tick.textContent = time(fraction * project.duration, 1); return tick;
  }));
  renderLayers(); renderInspector(); renderEvents(); updateControls(); syncTimeFields();
}

function resetEventInputs() {
  $("gain-value").value = ".25";
  $("fade-time").value = fieldValue(.02);
}

function newEvent() {
  ui.editId = null;
  resetEventInputs();
  renderInspector(); renderEvents(); updateControls();
}

function renderEvents() {
  const list = $("event-list"); list.replaceChildren();
  const events = ui.project?.edits || [];
  text("event-count", String(events.length));
  $("events-empty").hidden = events.length>0;
  $("events-limit").hidden = events.length<=100;
  for (let i = events.length - 1; i >= Math.max(0, events.length - 100); i--) {
    const event = events[i];
    const layer = ui.project.layers.find((item) => item.id===event.layer_id);
    if (!layer) continue;
    const row = document.createElement("div"); row.className = `event-row${event.id===ui.editId ? " selected" : ""}`;
    const edit = document.createElement("button"); edit.type="button"; edit.className="event-button event-select";
    const name = document.createElement("strong");
    name.textContent = `Event ${i + 1} · ${layer.query}`;
    const detail = document.createElement("span");
    const span = spanLabel(event.start_sample, event.end_sample);
    detail.textContent = `${span} · ${percent.format(event.gain)} gain`;
    edit.append(name, detail);
    edit.setAttribute("aria-label", `Edit ${name.textContent}, ${detail.textContent}`);
    edit.addEventListener("click", () => {
      ui.selectedId = layer.id; ui.editId = event.id;
      setSpan(event.start_sample / ui.project.sample_rate, event.end_sample / ui.project.sample_rate);
      renderLayers(); renderInspector(); renderEvents(); updateControls();
      $("start-time").focus();
    });
    const remove=document.createElement("button");remove.type="button";remove.className="event-button event-remove";remove.textContent="Remove";
    remove.setAttribute("aria-label", `Remove ${name.textContent}, ${detail.textContent}`);
    remove.addEventListener("click",()=>mutate("/api/remove-edit",{edit_id:event.id},"Event removed. Undo can restore it."));
    row.append(edit,remove);list.append(row);
  }
}

async function refreshProjects(selectedId = ui.project?.id) {
  const result = await api("/api/projects");
  const picker = $("project-picker");
  picker.replaceChildren();
  const empty = document.createElement("option"); empty.value = ""; empty.textContent = "Choose a saved recording"; picker.append(empty);
  for (const project of result.projects) {
    const option = document.createElement("option"); option.value = project.id; option.textContent = project.title || project.id; picker.append(option);
  }
  if (selectedId) picker.value = selectedId;
  return result.projects;
}

async function mutate(path, values, message) {
  if (!ui.project || busy()) return;
  ui.pending = true; updateControls(); clearError();
  try {
    const project = await api(path, { method: "POST", body: { id: ui.project.id, revision: ui.project.revision, ...values } });
    renderProject(project); status(message);
  } catch (error) { showError(error); }
  finally { ui.pending = false; updateControls(); }
}

async function importFile(file) {
  if (!file || busy()) return;
  if (!/\.(wav|flac)$/i.test(file.name)) { showError("Choose a WAV or FLAC recording."); return; }
  const cap = Number(ui.config.limits?.max_source_bytes);
  if (cap && file.size > cap) { showError("This recording exceeds the local engine's source-file size limit."); return; }
  ui.pending = true; updateControls(); clearError(); status("Preserving and decoding your recording…");
  try {
    const project = await api("/api/import", { method: "POST", raw: true, body: file,
      headers: { "Content-Type": "application/octet-stream", "X-Filename": encodeURIComponent(file.name) } });
    await refreshProjects(project.id); renderProject(project);
    status("Recording imported. Describe the sound layers you want to estimate.");
  } catch (error) { showError(error); status(""); }
  finally { ui.pending = false; $("file-input").value = ""; updateControls(); }
}

async function compute(event) {
  event.preventDefault();
  if (busy() || !ui.project || !ui.config.model_ready) return;
  let queries = $("queries").value.split(/[,\n]/).map((query) => query.trim()).filter(Boolean);
  if (!queries.length) queries = ui.project.layers.map((layer) => layer.query);
  if (!queries.length) { showError("Describe at least one sound to estimate."); $("queries").focus(); return; }
  ui.pending = true; updateControls(); clearError(); status("");
  try {
    const result = await api("/api/extract", { method: "POST", body: { id: ui.project.id, revision: ui.project.revision, queries } });
    ui.jobId = result.job_id; ui.pending = false;
    text("job-detail", "Computing from the original recording. Existing level edits are preserved.");
    $("job-progress").removeAttribute("value"); $("cancel-button").disabled = false;
    updateControls(); pollJob();
  } catch (error) { showError(error); ui.pending = false; updateControls(); }
}

async function pollJob() {
  if (!ui.jobId) return;
  const jobId = ui.jobId;
  try {
    const job = await api(`/api/job?id=${encodeURIComponent(jobId)}`);
    if (jobId !== ui.jobId) return;
    if (Number(job.total) > 0) {
      $("job-progress").max = job.total; $("job-progress").value = Math.max(0, Number(job.completed) || 0);
      text("job-detail", `${job.completed || 0} of ${job.total} layer steps complete. Local inference can take a while.`);
    }
    if (job.status === "running" || job.status === "pending" || job.status === "cancelling") {
      ui.pollTimer = setTimeout(pollJob, 1500); return;
    }
    ui.jobId = null; updateControls();
    if (job.status === "error") throw new Error(job.error || "Layer estimation did not complete. Your saved session is still available.");
    if (job.status === "cancelled") { status("Estimation cancelled. Saved layer estimates and edits remain available."); return; }
    const projectId = job.project_id || ui.project.id;
    renderProject(await api(`/api/state?id=${encodeURIComponent(projectId)}`));
    $("queries").value = "";
    status("Layer estimates saved. Listen to each layer before applying a level change.");
  } catch (error) {
    showError(error);
    if (ui.jobId) { text("job-detail", "Status is temporarily unavailable. Retrying the local engine…"); ui.pollTimer = setTimeout(pollJob, 4000); }
  }
}

function showPlayback(label) {
  text("playback-label", label);
  $("stop-button").disabled = !ui.pendingPlayback && !ui.loadedPlayback;
  for (const id of ["listen-original", "listen-mix", "listen-original-span", "listen-mix-span"]) {
    $(id).classList.toggle("active", ui.loadedPlayback?.button === id);
  }
}

function releaseLoadedPlayback() {
  const loaded = ui.loadedPlayback;
  if (!loaded) return;
  ui.loadedPlayback = null;
  const audio = $("audio-player");
  audio.pause();
  audio.removeAttribute("src");
  audio.load();
  audio.hidden = true;
  URL.revokeObjectURL(loaded.url);
}

function resetPlayback() {
  ui.pendingPlayback = null;
  releaseLoadedPlayback();
  showPlayback("Choose original, mix, or a layer.");
}

async function listenTo(kind, layerId = "", query = "", selection = false) {
  if (!ui.project) return;
  const projectId = ui.project.id;
  let span = null, startSample = 0, endSample = 0;
  if (selection) {
    try {
      ({ first: startSample, stop: endSample, seconds: span } = validateSpan());
      setSpan(...span);
    } catch (error) { showError(error); return; }
  }
  const label = kind === "original" ? "Original recording" : kind === "mix" ? "Edited mix" : `Estimated ${query}`;
  const pending = { span };
  ui.pendingPlayback = pending;
  const audio = $("audio-player");
  if (ui.loadedPlayback) {
    ui.loadedPlayback.allowPlayNotice = false;
    audio.pause();
  }
  showPlayback(`Loading ${label.toLowerCase()}…`);
  clearError();
  try {
    const bounds = span ? `&start_sample=${startSample}&end_sample=${endSample}` : "";
    const blob = await api(`/api/audio?id=${encodeURIComponent(projectId)}&kind=${kind}&layer_id=${encodeURIComponent(layerId)}${bounds}`, { blob: true });
    if (ui.pendingPlayback !== pending) return;
    const loaded = {
      span,
      start: startSample / ui.project.sample_rate,
      url: URL.createObjectURL(blob),
      label: span ? `${label} · selection ${spanLabel(startSample, endSample)}` : label,
      button: kind === "stem" ? null : `listen-${kind}${span ? "-span" : ""}`,
      allowPlayNotice: true,
    };
    releaseLoadedPlayback();
    ui.pendingPlayback = null;
    ui.loadedPlayback = loaded;
    audio.src = loaded.url;
    audio.hidden = false;
    showPlayback(loaded.label);
    drawWaveform();
    try { await audio.play(); }
    catch (_) {
      if (loaded.allowPlayNotice && ui.loadedPlayback === loaded) status("Audio is ready. Use the playback control to listen.");
    }
  } catch (error) {
    if (ui.pendingPlayback === pending) {
      ui.pendingPlayback = null;
      showPlayback(ui.loadedPlayback?.label || "Audio could not load. Try again.");
      showError(error);
    }
  }
}

function drawWaveform() {
  const canvas = $("waveform");
  if (!ui.project || !canvas.clientWidth) return;
  const ratio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth, height = canvas.clientHeight;
  canvas.width = Math.round(width * ratio); canvas.height = Math.round(height * ratio);
  const context = canvas.getContext("2d"); context.scale(ratio, ratio); context.clearRect(0, 0, width, height);
  context.strokeStyle = "#343d37"; context.lineWidth = 1;
  for (let tick = 0; tick <= 4; tick++) { const x = tick * width / 4; context.beginPath(); context.moveTo(x, 0); context.lineTo(x, height); context.stroke(); }
  context.beginPath(); context.moveTo(0, height / 2); context.lineTo(width, height / 2); context.stroke();
  const bins = (ui.project.waveform || []).filter((point) => Number.isFinite(Number(point.min)) && Number.isFinite(Number(point.max)));
  $("waveform-empty").hidden = bins.length > 0;
  let peak = 0;
  for (const point of bins) peak = Math.max(peak, Math.abs(point.min), Math.abs(point.max));
  if (bins.length && peak > 0) {
    context.strokeStyle = "#b5c1b3"; context.lineWidth = Math.max(1, width / bins.length);
    const scale = height * 0.37 / peak;
    context.beginPath();
    bins.forEach((point, index) => { const x = (index + 0.5) * width / bins.length;
      context.moveTo(x, height / 2 - point.max * scale); context.lineTo(x, height / 2 - point.min * scale); });
    context.stroke();
  }
  if (ui.project.duration > 0) {
    const start = ui.span[0] / ui.project.duration * width;
    const end = ui.span[1] / ui.project.duration * width;
    context.fillStyle = "rgba(232,202,120,.12)"; context.fillRect(start, 0, end - start, height);
    context.strokeStyle = "#e8ca78"; context.lineWidth = 1;
    for (const x of [start, end]) { context.beginPath(); context.moveTo(x, 0); context.lineTo(x, height); context.stroke(); }
    const audio = $("audio-player");
    if (ui.loadedPlayback && Number.isFinite(audio.currentTime)) {
      const cursor = (ui.loadedPlayback.start + audio.currentTime) / ui.project.duration * width;
      context.strokeStyle = "#a2d1be"; context.beginPath(); context.moveTo(cursor, 0); context.lineTo(cursor, height); context.stroke();
    }
  }
}

function validateSpan() {
  return selection(fieldSeconds("start-time"), fieldSeconds("end-time"), ui.project);
}

async function addAnchor(present) {
  const layer = selectedLayer(); if (!layer || busy()) return;
  try {
    const [start, end] = validateSpan().seconds;
    setSpan(start, end);
    await mutate("/api/anchors", { layer_id: layer.id, anchors: [...(layer.anchors || []), { start, end, present }] },
      "Anchor saved. Leave the request field blank and estimate again to apply anchors to existing layers.");
  } catch (error) { showError(error); }
}

async function exportProject() {
  if (!ui.project || busy()) return;
  ui.pending = true; updateControls(); clearError(); text("export-status", "Writing and checking aligned WAVs…");
  try {
    const result = await api("/api/export", { method: "POST", body: { id: ui.project.id, revision: ui.project.revision, subtype: "DOUBLE", clipping: $("clipping-policy").value } });
    text("export-status", "Preparing the ZIP download…");
    const blob = await api(`/api/download?id=${encodeURIComponent(result.export_id)}`, { blob: true });
    const url = URL.createObjectURL(blob), link = document.createElement("a");
    link.href = url; link.download = result.filename || "stemscene-export.zip"; document.body.append(link); link.click(); link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
    text("export-status", "Export checked. Your browser is downloading the aligned WAV bundle.");
  } catch (error) { showError(error); text("export-status", "Export did not complete. Your saved session is unchanged."); }
  finally { ui.pending = false; updateControls(); }
}

$("dismiss-error").addEventListener("click", clearError);
$("import-button").addEventListener("click", () => $("file-input").click());
$("empty-import-button").addEventListener("click", () => $("file-input").click());
$("empty-open-export").addEventListener("click", () => $("bundle-input").click());
$("file-input").addEventListener("change", (event) => importFile(event.target.files[0]));
$("request-form").addEventListener("submit", compute);
$("project-picker").addEventListener("change", async (event) => {
  if (!event.target.value || busy()) return;
  ui.pending = true; updateControls(); clearError();
  try { renderProject(await api(`/api/state?id=${encodeURIComponent(event.target.value)}&reload=1`)); status(""); }
  catch (error) { showError(error); }
  finally { ui.pending = false; updateControls(); }
});
$("undo-button").addEventListener("click", () => mutate("/api/undo", {}, "Previous session state restored."));
$("listen-original").addEventListener("click", () => listenTo("original"));
$("listen-mix").addEventListener("click", () => listenTo("mix"));
$("listen-original-span").addEventListener("click", () => listenTo("original", "", "", true));
$("listen-mix-span").addEventListener("click", () => listenTo("mix", "", "", true));
$("stop-button").addEventListener("click", () => {
  ui.pendingPlayback = null;
  if (ui.loadedPlayback) {
    ui.loadedPlayback.allowPlayNotice = false;
    const audio = $("audio-player");
    audio.pause();
    audio.currentTime = 0;
  }
  showPlayback("Playback stopped.");
  drawWaveform();
});
$("audio-player").addEventListener("timeupdate", drawWaveform);
$("gain-range").addEventListener("input", event => {
  $("gain-value").value = event.target.value;
  showGain();
});
$("gain-value").addEventListener("input", showGain);
$("fade-time").addEventListener("input", renderPlan);
for (const id of ["layer-id", "event-id"]) $(id).addEventListener("focus", event => event.target.select());
$("time-unit").addEventListener("change", () => {
  // ui.span holds the last valid selection. Never substitute it for a draft.
  const units = $("time-unit");
  let span, fade;
  try {
    span = validateSpan();
    fade = fieldSeconds("fade-time");
    if (!Number.isFinite(fade) || fade < 0) throw new Error("Enter a nonnegative fade.");
  } catch (error) {
    units.value = ui.sampleMode ? "samples" : "seconds";
    text("edit-plan", error.message + " Fix the fields before changing units.");
    return;
  }
  ui.sampleMode = units.value === "samples";
  for (const id of ["start-time", "end-time", "fade-time"]) $(id).step = ui.sampleMode ? "1" : "any";
  text("fade-unit", units.value);
  $("fade-time").value = fieldValue(fade);
  setSpan(...span.seconds);
});
for (const id of ["start-time", "end-time"]) $(id).addEventListener("change", () => {
  try { setSpan(...validateSpan().seconds); } catch (_) { renderPlan(); }
});
for (const id of ["start-time", "end-time"]) $(id).addEventListener("input", () => {
  try {
    const [start, end] = validateSpan().seconds;
    setSpan(start, end, { syncFields: false });
  } catch (_) { renderPlan(); }
});
$("edit-form").addEventListener("submit", async (event) => {
  event.preventDefault(); const layer = selectedLayer(); if (!layer) return;
  try {
    const [start, end] = validateSpan().seconds;
    setSpan(start, end);
    const fade = fieldSeconds("fade-time"), gain = $("gain-value").valueAsNumber;
    if (!Number.isFinite(fade) || fade < 0 || !Number.isFinite(gain)) throw new Error("Choose a finite fade and layer level.");
    await mutate("/api/edit", { layer_id: layer.id, start, end, gain, fade_seconds: fade, edit_id: ui.editId },
      "Level change saved. Choose Edited selection to hear the saved interval.");
  } catch (error) { showError(error); }
});
$("new-event").addEventListener("click", () => { newEvent(); $("start-time").focus(); });
$("anchor-present").addEventListener("click", () => addAnchor(true));
$("anchor-absent").addEventListener("click", () => addAnchor(false));
$("export-button").addEventListener("click", exportProject);
$("cancel-button").addEventListener("click", async () => {
  if (!ui.jobId) return; $("cancel-button").disabled = true;
  try { await api("/api/cancel", { method: "POST", body: { job_id: ui.jobId } }); text("job-detail", "Cancellation requested. Finishing the current bounded inference step…"); }
  catch (error) { showError(error); $("cancel-button").disabled = false; }
});

let dragStart = null;
const canvas = $("waveform");
function pointerTime(event) { const box = canvas.getBoundingClientRect(); return Math.min(1, Math.max(0, (event.clientX - box.left) / box.width)) * ui.project.duration; }
canvas.addEventListener("pointerdown", (event) => {
  if (!ui.project || busy()) return;
  newEvent();
  dragStart = pointerTime(event); canvas.setPointerCapture(event.pointerId); setSpan(dragStart, dragStart);
});
canvas.addEventListener("pointermove", (event) => { if (dragStart !== null && ui.project) setSpan(dragStart, pointerTime(event)); });
canvas.addEventListener("pointerup", (event) => {
  if (dragStart === null || !ui.project) return;
  const end = pointerTime(event); setSpan(dragStart, end); dragStart = null;
  if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
});
canvas.addEventListener("pointercancel", () => { dragStart = null; });
const empty = $("empty-recording");
for (const type of ["dragenter", "dragover"]) empty.addEventListener(type, (event) => { event.preventDefault(); if (!busy()) empty.classList.add("drag-over"); });
for (const type of ["dragleave", "drop"]) empty.addEventListener(type, (event) => { event.preventDefault(); empty.classList.remove("drag-over"); });
empty.addEventListener("drop", (event) => importFile(event.dataTransfer.files[0]));
if (typeof ResizeObserver !== "undefined") new ResizeObserver(drawWaveform).observe($("waveform-wrap"));
else window.addEventListener("resize", drawWaveform);

async function initialize() {
  updateControls();
  try {
    ui.config = await api("/api/config");
    $("model-notice").hidden = Boolean(ui.config.model_ready);
    text("model-message", ui.config.model_message || "The local separation model is not ready. Import and saved-session editing remain available.");
    const projects = await refreshProjects();
    if (projects.length) renderProject(await api(`/api/state?id=${encodeURIComponent(projects[0].id)}`));
    updateControls();
  } catch (error) { showError(error); status("The local engine is unavailable. Keep this page open and reconnect to its local address."); }
}
initialize();

$("reload-project").addEventListener("click", async () => {
  if (!ui.project || busy()) return;
  try { renderProject(await api(`/api/state?id=${encodeURIComponent(ui.project.id)}&reload=1`)); clearError(); status("Latest saved revision loaded. Review it before editing."); }
  catch (error) { showError(error); }
});
$("open-export").addEventListener("click", () => $("bundle-input").click());
$("bundle-input").addEventListener("change", async () => {
  const file = $("bundle-input").files?.[0];
  if (!file || busy()) return;
  if (file.size >512*1024*1024) { showError("Export bundles must be at most512 MiB; use CLI reopen for larger projects."); return; }
  ui.pending = true; updateControls(); clearError(); status("Checking and reopening the exact saved project…");
  try {
    const project = await api("/api/reopen", {method:"POST", raw:true, body:file, headers:{"Content-Type":"application/zip"}});
    await refreshProjects(project.id); renderProject(project); status("Project reopened with exact estimates, events and undo history. No model was run.");
  } catch (error) { showError(error); status("Reopen did not complete. Existing projects are unchanged."); }
  finally { ui.pending=false; $("bundle-input").value=""; updateControls(); }
});

const REVIEW_SIZE = 12;
const state = {
  stats: null,
  source: null,
  sourceOffset: 0,
  sourceTotal: 0,
  lines: [],
  crop: { x: 0, y: 0, width: 32, height: 32 },
  dragging: false,
  dragStart: null,
  reviewOffset: 0,
  reviewTotal: 0,
};

const $ = (selector) => document.querySelector(selector);
const els = {
  totals: $("#totals"),
  labelView: $("#labelView"),
  reviewView: $("#reviewView"),
  search: $("#search"),
  dataset: $("#dataset"),
  minWidth: $("#minWidth"),
  minHeight: $("#minHeight"),
  sourceKicker: $("#sourceKicker"),
  sourceTitle: $("#sourceTitle"),
  sourceMeta: $("#sourceMeta"),
  sourcePosition: $("#sourcePosition"),
  stageWrap: $("#stageWrap"),
  stage: $("#stage"),
  sourceAscii: $("#sourceAscii"),
  selection: $("#selection"),
  selectionLabel: $("#selectionLabel"),
  lock32: $("#lock32"),
  cropX: $("#cropX"),
  cropY: $("#cropY"),
  cropW: $("#cropW"),
  cropH: $("#cropH"),
  cropNotes: $("#cropNotes"),
  saveStatus: $("#saveStatus"),
  saveMessage: $("#saveMessage"),
  cropReadout: $("#cropReadout"),
  cropPreview: $("#cropPreview"),
  reviewStatus: $("#reviewStatus"),
  reviewCount: $("#reviewCount"),
  reviewGrid: $("#reviewGrid"),
  reviewTemplate: $("#reviewTemplate"),
};

function normalizeLines(content) {
  return content.replaceAll("\r\n", "\n").replaceAll("\r", "\n").split("\n");
}

function sourceWidth() {
  return Math.max(0, ...state.lines.map((line) => Array.from(line).length));
}

function clampCrop() {
  const maxWidth = sourceWidth();
  const maxHeight = state.lines.length;
  state.crop.width = Math.max(1, Math.min(state.crop.width, maxWidth || 1));
  state.crop.height = Math.max(1, Math.min(state.crop.height, maxHeight || 1));
  state.crop.x = Math.max(0, Math.min(state.crop.x, Math.max(0, maxWidth - state.crop.width)));
  state.crop.y = Math.max(0, Math.min(state.crop.y, Math.max(0, maxHeight - state.crop.height)));
}

function exactCrop() {
  const { x, y, width, height } = state.crop;
  return state.lines.slice(y, y + height)
    .map((line) => Array.from(line).slice(x, x + width).join("").padEnd(width))
    .join("\n");
}

function cellMetrics() {
  const styles = getComputedStyle(els.sourceAscii);
  const canvas = document.createElement("canvas");
  const context = canvas.getContext("2d");
  context.font = `${styles.fontWeight} ${styles.fontSize} ${styles.fontFamily}`;
  return {
    width: context.measureText("M").width,
    height: Number.parseFloat(styles.lineHeight),
  };
}

function renderSelection() {
  if (!state.source) return;
  clampCrop();
  const cell = cellMetrics();
  els.selection.style.left = `${state.crop.x * cell.width}px`;
  els.selection.style.top = `${state.crop.y * cell.height}px`;
  els.selection.style.width = `${state.crop.width * cell.width}px`;
  els.selection.style.height = `${state.crop.height * cell.height}px`;
  els.selectionLabel.textContent = `${state.crop.width}x${state.crop.height} @ ${state.crop.x},${state.crop.y}`;
  els.cropX.value = state.crop.x;
  els.cropY.value = state.crop.y;
  els.cropW.value = state.crop.width;
  els.cropH.value = state.crop.height;
  els.cropW.disabled = els.lock32.checked;
  els.cropH.disabled = els.lock32.checked;
  els.cropPreview.textContent = exactCrop();
  els.cropReadout.textContent = `x ${state.crop.x}, y ${state.crop.y} / ${state.crop.width} columns x ${state.crop.height} rows / Unicode preserved`;
}

function renderSource(item) {
  state.source = item;
  state.lines = normalizeLines(item.content);
  const width = sourceWidth();
  els.sourceAscii.textContent = state.lines.join("\n");
  els.sourceKicker.textContent = `${item.dataset} / ${item.category}`;
  els.sourceTitle.textContent = item.title || "Untitled";
  els.sourceMeta.textContent = `Source #${item.id} / ${width}x${state.lines.length} / ${item.variant} / SHA-256 ${item.sha256.slice(0, 12)}...`;
  els.sourcePosition.textContent = `${(state.sourceOffset + 1).toLocaleString()} of ${state.sourceTotal.toLocaleString()}`;
  const cell = cellMetrics();
  els.stage.style.width = `${Math.max(width * cell.width, els.stageWrap.clientWidth)}px`;
  els.stage.style.height = `${Math.max(state.lines.length * cell.height, els.stageWrap.clientHeight)}px`;
  state.crop.width = els.lock32.checked ? Math.min(32, width) : Math.min(state.crop.width, width);
  state.crop.height = els.lock32.checked ? Math.min(32, state.lines.length) : Math.min(state.crop.height, state.lines.length);
  state.crop.x = Math.max(0, Math.floor((width - state.crop.width) / 2));
  state.crop.y = Math.max(0, Math.floor((state.lines.length - state.crop.height) / 2));
  els.stageWrap.scrollLeft = Math.max(0, state.crop.x * cell.width - 180);
  els.stageWrap.scrollTop = Math.max(0, state.crop.y * cell.height - 120);
  renderSelection();
}

function sourceParams() {
  const params = new URLSearchParams({
    limit: "1",
    offset: String(state.sourceOffset),
    min_width: els.minWidth.value || "1",
    min_height: els.minHeight.value || "1",
  });
  if (els.search.value.trim()) params.set("query", els.search.value.trim());
  if (els.dataset.value) params.set("dataset", els.dataset.value);
  return params;
}

async function loadSource() {
  els.sourceTitle.textContent = "Loading source...";
  const response = await fetch(`/api/sources?${sourceParams()}`);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || "Could not load source.");
  state.sourceTotal = payload.total;
  if (!payload.items.length) {
    els.sourceTitle.textContent = "No artworks match these filters.";
    state.source = null;
    return;
  }
  renderSource(payload.items[0]);
}

async function randomSource() {
  const params = sourceParams();
  params.delete("offset");
  const response = await fetch(`/api/source/random?${params}`);
  const item = await response.json();
  if (!response.ok) throw new Error(item.error || "No matching source.");
  renderSource(item);
  els.sourcePosition.textContent = `Random result from ${state.sourceTotal.toLocaleString()} matches`;
}

function eventCell(event) {
  const bounds = els.stage.getBoundingClientRect();
  const cell = cellMetrics();
  return {
    x: Math.floor((event.clientX - bounds.left) / cell.width),
    y: Math.floor((event.clientY - bounds.top) / cell.height),
  };
}

function startDrag(event) {
  if (!state.source || event.button !== 0) return;
  event.preventDefault();
  els.stage.setPointerCapture(event.pointerId);
  const point = eventCell(event);
  state.dragging = true;
  state.dragStart = point;
  if (els.lock32.checked) {
    state.crop.x = point.x - 16;
    state.crop.y = point.y - 16;
    state.crop.width = 32;
    state.crop.height = 32;
  } else {
    state.crop = { x: point.x, y: point.y, width: 1, height: 1 };
  }
  renderSelection();
}

function moveDrag(event) {
  if (!state.dragging) return;
  const point = eventCell(event);
  if (els.lock32.checked) {
    state.crop.x = point.x - 16;
    state.crop.y = point.y - 16;
  } else {
    state.crop.x = Math.min(point.x, state.dragStart.x);
    state.crop.y = Math.min(point.y, state.dragStart.y);
    state.crop.width = Math.abs(point.x - state.dragStart.x) + 1;
    state.crop.height = Math.abs(point.y - state.dragStart.y) + 1;
  }
  renderSelection();
}

function stopDrag() {
  state.dragging = false;
}

function syncCoordinates() {
  state.crop.x = Number(els.cropX.value) || 0;
  state.crop.y = Number(els.cropY.value) || 0;
  state.crop.width = els.lock32.checked ? 32 : Number(els.cropW.value) || 1;
  state.crop.height = els.lock32.checked ? 32 : Number(els.cropH.value) || 1;
  renderSelection();
}

async function saveCrop() {
  if (!state.source) return;
  els.saveMessage.textContent = "Saving provenance and exact glyph array...";
  const response = await fetch("/api/crops", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      source_id: state.source.id,
      x: state.crop.x,
      y: state.crop.y,
      width: state.crop.width,
      height: state.crop.height,
      status: els.saveStatus.value,
      notes: els.cropNotes.value,
    }),
  });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || "Crop save failed.");
  els.saveMessage.textContent = `Saved crop #${payload.id} with source and crop hashes.`;
  els.cropNotes.value = "";
  await loadStats();
}

function contextMarkup(item, padding = 5) {
  const lines = normalizeLines(item.source.content);
  const x0 = Math.max(0, item.x - padding);
  const y0 = Math.max(0, item.y - padding);
  const x1 = item.x + item.width + padding;
  const y1 = Math.min(lines.length, item.y + item.height + padding);
  const output = [];
  for (let y = y0; y < y1; y += 1) {
    const chars = Array.from(lines[y] || "");
    const before = chars.slice(x0, item.x).join("");
    const selected = chars.slice(item.x, item.x + item.width).join("").padEnd(item.width);
    const after = chars.slice(item.x + item.width, x1).join("");
    const escapedBefore = escapeHtml(before);
    const escapedSelected = escapeHtml(selected);
    const escapedAfter = escapeHtml(after);
    output.push(`${escapedBefore}<mark>${escapedSelected}</mark>${escapedAfter}`);
  }
  return output.join("\n");
}

function escapeHtml(text) {
  return text.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
}

async function setCropStatus(id, status) {
  const response = await fetch(`/api/crop/${id}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ status }),
  });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || "Status update failed.");
  await Promise.all([loadReview(), loadStats()]);
}

async function loadReview() {
  els.reviewGrid.innerHTML = '<p class="metadata">Loading saved crops...</p>';
  const params = new URLSearchParams({
    limit: String(REVIEW_SIZE),
    offset: String(state.reviewOffset),
    status: els.reviewStatus.value,
  });
  const response = await fetch(`/api/crops?${params}`);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || "Could not load review crops.");
  state.reviewTotal = payload.total;
  els.reviewGrid.replaceChildren();
  const start = payload.total ? state.reviewOffset + 1 : 0;
  const end = Math.min(state.reviewOffset + REVIEW_SIZE, payload.total);
  els.reviewCount.textContent = `${start}-${end} of ${payload.total}`;
  for (const item of payload.items) {
    const card = els.reviewTemplate.content.firstElementChild.cloneNode(true);
    card.querySelector(".crop-id").textContent = `Crop #${item.id} / Source #${item.source_id}`;
    card.querySelector(".review-title").textContent = item.source?.title || "Missing source";
    card.querySelector(".review-meta").textContent = `${item.source?.dataset || "unknown"} / (${item.x}, ${item.y}) ${item.width}x${item.height} / ${item.notes || "no notes"}`;
    const badge = card.querySelector(".status-badge");
    badge.textContent = item.status;
    badge.dataset.status = item.status;
    card.querySelector(".context-ascii").innerHTML = item.source ? contextMarkup(item) : "Source unavailable";
    card.querySelector(".saved-crop").textContent = item.content;
    card.querySelectorAll(".review-actions button").forEach((button) => {
      button.addEventListener("click", () => setCropStatus(item.id, button.dataset.status).catch(showError));
    });
    els.reviewGrid.append(card);
  }
}

async function loadStats() {
  const response = await fetch("/api/stats");
  state.stats = await response.json();
  els.totals.textContent = `${state.stats.crops} crops / ${state.stats.pending} pending / ${state.stats.accepted} accepted`;
  if (els.dataset.options.length === 1) {
    for (const entry of state.stats.datasets) {
      const option = document.createElement("option");
      option.value = entry.dataset;
      option.textContent = `${entry.dataset} (${entry.count.toLocaleString()})`;
      els.dataset.append(option);
    }
  }
}

function showError(error) {
  els.saveMessage.textContent = error.message;
  console.error(error);
}

document.querySelectorAll(".mode").forEach((button) => {
  button.addEventListener("click", () => {
    const review = button.dataset.view === "review";
    document.querySelectorAll(".mode").forEach((node) => node.classList.toggle("active", node === button));
    els.labelView.classList.toggle("hidden", review);
    els.reviewView.classList.toggle("hidden", !review);
    if (review) loadReview().catch(showError);
  });
});

els.stage.addEventListener("pointerdown", startDrag);
els.stage.addEventListener("pointermove", moveDrag);
els.stage.addEventListener("pointerup", stopDrag);
els.stage.addEventListener("pointercancel", stopDrag);
for (const input of [els.cropX, els.cropY, els.cropW, els.cropH]) input.addEventListener("change", syncCoordinates);
els.lock32.addEventListener("change", () => {
  if (els.lock32.checked) {
    state.crop.width = 32;
    state.crop.height = 32;
  }
  renderSelection();
});
$("#saveCrop").addEventListener("click", () => saveCrop().catch(showError));
$("#applyFilters").addEventListener("click", () => { state.sourceOffset = 0; loadSource().catch(showError); });
$("#previousSource").addEventListener("click", () => { state.sourceOffset = Math.max(0, state.sourceOffset - 1); loadSource().catch(showError); });
$("#nextSource").addEventListener("click", () => {
  state.sourceOffset = Math.min(Math.max(0, state.sourceTotal - 1), state.sourceOffset + 1);
  loadSource().catch(showError);
});
$("#randomSource").addEventListener("click", () => randomSource().catch(showError));
els.reviewStatus.addEventListener("change", () => { state.reviewOffset = 0; loadReview().catch(showError); });
$("#previousReview").addEventListener("click", () => { state.reviewOffset = Math.max(0, state.reviewOffset - REVIEW_SIZE); loadReview().catch(showError); });
$("#nextReview").addEventListener("click", () => {
  state.reviewOffset = Math.min(Math.max(0, state.reviewTotal - REVIEW_SIZE), state.reviewOffset + REVIEW_SIZE);
  loadReview().catch(showError);
});

await loadStats();
await loadSource();

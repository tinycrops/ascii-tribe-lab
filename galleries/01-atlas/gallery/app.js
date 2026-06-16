const PAGE_SIZE = 36;
const state = {
  family: "complete",
  offset: 0,
  total: 0,
  items: [],
  selected: null,
  stats: null,
};

const $ = (selector) => document.querySelector(selector);
const els = {
  totals: $("#totals"),
  gallery: $("#gallery"),
  resultCount: $("#resultCount"),
  search: $("#search"),
  dataset: $("#dataset"),
  category: $("#category"),
  minDensity: $("#minDensity"),
  maxDensity: $("#maxDensity"),
  minDensityValue: $("#minDensityValue"),
  maxDensityValue: $("#maxDensityValue"),
  previous: $("#previous"),
  next: $("#next"),
  random: $("#random"),
  reset: $("#reset"),
  archiveNote: $("#archiveNote"),
  title: $("#detailTitle"),
  meta: $("#detailMeta"),
  ascii: $("#detailAscii"),
  fields: $("#detailFields"),
  copy: $("#copy"),
  template: $("#cardTemplate"),
};

const ansiColors = (() => {
  const colors = [
    "#000", "#800000", "#008000", "#808000", "#000080", "#800080", "#008080", "#c0c0c0",
    "#808080", "#f00", "#0f0", "#ff0", "#00f", "#f0f", "#0ff", "#fff",
  ];
  const level = [0, 95, 135, 175, 215, 255];
  for (const r of level) for (const g of level) for (const b of level) colors.push(`rgb(${r},${g},${b})`);
  for (let i = 0; i < 24; i += 1) colors.push(`rgb(${8 + i * 10},${8 + i * 10},${8 + i * 10})`);
  return colors;
})();

function escapeHtml(text) {
  return text.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
}

function ansiToHtml(text) {
  let color = "";
  let cursor = 0;
  const output = [];
  const expression = /\x1b\[([0-9;]*)m/g;
  for (const match of text.matchAll(expression)) {
    const chunk = escapeHtml(text.slice(cursor, match.index));
    output.push(color ? `<span style="color:${color}">${chunk}</span>` : chunk);
    const codes = match[1].split(";").filter(Boolean).map(Number);
    if (!codes.length || codes.includes(0)) color = "";
    const index = codes.indexOf(38);
    if (index >= 0 && codes[index + 1] === 5) color = ansiColors[codes[index + 2]] || "";
    cursor = match.index + match[0].length;
  }
  const tail = escapeHtml(text.slice(cursor));
  output.push(color ? `<span style="color:${color}">${tail}</span>` : tail);
  return output.join("");
}

function renderAscii(target, item, preview = false) {
  const lines = item.content.replaceAll("\r\n", "\n").split("\n");
  const text = preview ? lines.slice(0, 22).join("\n") : lines.join("\n");
  const pre = document.createElement("pre");
  if (item.has_ansi) pre.innerHTML = ansiToHtml(text);
  else pre.textContent = text;
  target.replaceChildren(pre);
}

function addField(label, value, warning = false) {
  if (value === undefined || value === null || value === "") return;
  const dt = document.createElement("dt");
  const dd = document.createElement("dd");
  dt.textContent = label;
  dd.textContent = value;
  if (warning) dd.className = "warning";
  els.fields.append(dt, dd);
}

function selectItem(item) {
  state.selected = item;
  document.querySelectorAll(".card").forEach((card) => {
    card.classList.toggle("selected", card.dataset.key === item.key);
  });
  els.title.textContent = item.title || "Untitled";
  const density = item.density === null ? "" : ` | ${(item.density * 100).toFixed(1)}% ink`;
  els.meta.textContent = `${item.dataset} / ${item.category} / ${item.variant} | ${item.width}x${item.height}${density}`;
  renderAscii(els.ascii, item);
  els.fields.replaceChildren();
  addField("ID", item.key);
  addField("Prompt", item.prompt);
  addField("Labels", item.labels);
  addField("Charsets", item.charsets);
  addField("Types", item.chartypes);
  addField("Top glyphs", item.top_glyphs?.map(([glyph, count]) => `${JSON.stringify(glyph)} ${count}`).join(", "));
  addField("Source", item.source_ref);
  addField("Warning", item.provenance_warning, true);
  els.copy.disabled = false;
  history.replaceState(null, "", `#${item.key}`);
}

function renderGallery() {
  els.gallery.replaceChildren();
  for (const item of state.items) {
    const card = els.template.content.firstElementChild.cloneNode(true);
    card.dataset.key = item.key;
    card.querySelector(".kicker").textContent = `${item.dataset} / ${item.category}`;
    card.querySelector("strong").textContent = item.title || "Untitled";
    const density = item.density === null ? "" : ` / ${(item.density * 100).toFixed(1)}% ink`;
    card.querySelector(".dimensions").textContent = `${item.width}x${item.height} / ${item.variant}${density}`;
    renderAscii(card.querySelector(".ascii"), item, true);
    card.addEventListener("click", () => selectItem(item));
    els.gallery.append(card);
  }
}

function updatePager() {
  const start = state.total ? state.offset + 1 : 0;
  const end = Math.min(state.offset + PAGE_SIZE, state.total);
  els.resultCount.textContent = `${start.toLocaleString()}-${end.toLocaleString()} of ${state.total.toLocaleString()}`;
  els.previous.disabled = state.offset === 0;
  els.next.disabled = end >= state.total;
}

async function loadItems() {
  els.gallery.innerHTML = '<p class="metadata">Reading artifacts...</p>';
  const params = new URLSearchParams({
    family: state.family,
    limit: PAGE_SIZE,
    offset: state.offset,
  });
  if (state.family === "complete") {
    if (els.search.value.trim()) params.set("query", els.search.value.trim());
    if (els.dataset.value) params.set("dataset", els.dataset.value);
    if (els.category.value) params.set("category", els.category.value);
  } else {
    params.set("min_density", els.minDensity.value);
    params.set("max_density", els.maxDensity.value);
  }
  const response = await fetch(`/api/items?${params}`);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || "Gallery request failed");
  state.total = payload.total;
  state.items = payload.items;
  renderGallery();
  updatePager();

  const hash = location.hash.slice(1);
  const requested = state.items.find((item) => item.key === hash);
  if (requested) selectItem(requested);
  else if (state.items[0]) selectItem(state.items[0]);
}

function setFamily(family) {
  state.family = family;
  state.offset = 0;
  document.querySelectorAll(".family").forEach((button) => {
    button.classList.toggle("active", button.dataset.family === family);
  });
  document.querySelectorAll(".complete-control").forEach((node) => node.classList.toggle("hidden", family !== "complete"));
  $(".crop-controls").classList.toggle("hidden", family !== "crops");
  loadItems().catch(showError);
}

function applyDatasetCategories() {
  const selected = els.category.value;
  els.category.querySelectorAll("option:not(:first-child)").forEach((option) => option.remove());
  const entries = state.stats.categories.filter((entry) => !els.dataset.value || entry.dataset === els.dataset.value);
  for (const entry of entries) {
    const option = document.createElement("option");
    option.value = entry.category;
    option.textContent = `${entry.dataset}/${entry.category} (${entry.count.toLocaleString()})`;
    els.category.append(option);
  }
  if ([...els.category.options].some((option) => option.value === selected)) els.category.value = selected;
}

async function loadStats() {
  const response = await fetch("/api/stats");
  state.stats = await response.json();
  els.totals.textContent = `${state.stats.total.toLocaleString()} viewable artifacts`;
  els.archiveNote.textContent = `${state.stats.complete.toLocaleString()} complete works + ${state.stats.crops.toLocaleString()} crops. Crop density: ${(state.stats.crop_density.min * 100).toFixed(1)}%-${(state.stats.crop_density.max * 100).toFixed(1)}%.`;
  for (const entry of state.stats.datasets) {
    const option = document.createElement("option");
    option.value = entry.dataset;
    option.textContent = `${entry.dataset} (${entry.count.toLocaleString()})`;
    els.dataset.append(option);
  }
  applyDatasetCategories();
}

function refresh() {
  state.offset = 0;
  loadItems().catch(showError);
}

function showError(error) {
  els.gallery.innerHTML = `<p class="metadata">${escapeHtml(error.message)}</p>`;
}

document.querySelectorAll(".family").forEach((button) => button.addEventListener("click", () => setFamily(button.dataset.family)));
els.search.addEventListener("change", refresh);
els.dataset.addEventListener("change", () => { applyDatasetCategories(); refresh(); });
els.category.addEventListener("change", refresh);
for (const slider of [els.minDensity, els.maxDensity]) {
  slider.addEventListener("input", () => {
    els.minDensityValue.textContent = `${els.minDensity.value}%`;
    els.maxDensityValue.textContent = `${els.maxDensity.value}%`;
  });
  slider.addEventListener("change", refresh);
}
els.previous.addEventListener("click", () => { state.offset = Math.max(0, state.offset - PAGE_SIZE); loadItems().catch(showError); });
els.next.addEventListener("click", () => { state.offset += PAGE_SIZE; loadItems().catch(showError); });
els.random.addEventListener("click", () => {
  const pages = Math.max(1, Math.ceil(state.total / PAGE_SIZE));
  state.offset = Math.floor(Math.random() * pages) * PAGE_SIZE;
  loadItems().catch(showError);
});
els.reset.addEventListener("click", () => {
  els.search.value = "";
  els.dataset.value = "";
  els.category.value = "";
  els.minDensity.value = "10";
  els.maxDensity.value = "100";
  els.minDensityValue.textContent = "10%";
  els.maxDensityValue.textContent = "100%";
  applyDatasetCategories();
  refresh();
});
els.copy.addEventListener("click", async () => {
  await navigator.clipboard.writeText(state.selected.content);
  els.copy.textContent = "Copied";
  setTimeout(() => { els.copy.textContent = "Copy text"; }, 1000);
});

await loadStats();
await loadItems();

const PAGE_SIZE = 12;
let offset = 0;
let total = 0;

const gallery = document.querySelector("#gallery");
const search = document.querySelector("#search");
const count = document.querySelector("#count");
const previous = document.querySelector("#previous");
const next = document.querySelector("#next");

async function load() {
  const params = new URLSearchParams({
    limit: PAGE_SIZE,
    offset,
  });
  if (search.value.trim()) params.set("query", search.value.trim());

  gallery.textContent = "Loading...";
  const response = await fetch(`/api/items?${params}`);
  const data = await response.json();
  if (!response.ok) {
    gallery.textContent = data.error || "Unable to load the gallery.";
    return;
  }

  total = data.total;
  gallery.replaceChildren();
  for (const item of data.items) {
    const article = document.createElement("article");
    const heading = document.createElement("p");
    const art = document.createElement("pre");
    heading.textContent = `${item.title || item.labels || "Untitled"} · ${item.width}×${item.height} · ${item.dataset} · #${item.id}`;
    art.textContent = item.content;
    article.append(heading, art);
    gallery.append(article);
  }

  const start = total ? offset + 1 : 0;
  const end = Math.min(offset + PAGE_SIZE, total);
  count.textContent = `${start}–${end} of ${total.toLocaleString()}`;
  previous.disabled = offset === 0;
  next.disabled = end >= total;
}

document.querySelector("#searchForm").addEventListener("submit", (event) => {
  event.preventDefault();
  offset = 0;
  load();
});
previous.addEventListener("click", () => {
  offset = Math.max(0, offset - PAGE_SIZE);
  load();
});
next.addEventListener("click", () => {
  offset += PAGE_SIZE;
  load();
});

load();

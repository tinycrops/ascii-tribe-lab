#!/usr/bin/env python3
"""Serve the local complete-artwork and 32x32-crop gallery."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from functools import lru_cache
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
WEB_ROOT = ROOT / "gallery"
DEFAULT_DB = Path("/media/ath/video/ascii-datasets/gallery/gallery.db")
DEFAULT_GRIDS = Path(
    "/media/ath/video/personality-compressor/ascii_epicure/grids.npz"
)
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def bounded_int(
    params: dict[str, list[str]], name: str, default: int, low: int, high: int
) -> int:
    try:
        value = int((params.get(name) or [str(default)])[0])
    except ValueError:
        value = default
    return max(low, min(value, high))


def quote_fts(query: str) -> str:
    tokens = [token.replace('"', "").strip() for token in query.split()]
    return " ".join(f'"{token}"' for token in tokens if token)


def decode_grid(grid: np.ndarray) -> str:
    return "\n".join(
        "".join(chr(int(value) + 32) for value in row) for row in grid
    )


class GalleryData:
    def __init__(self, db_path: Path, grids_path: Path):
        self.db_path = db_path
        self.grids_path = grids_path
        self._grids: np.ndarray | None = None
        self._density: np.ndarray | None = None

    def open_db(self) -> sqlite3.Connection:
        con = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        return con

    @property
    def grids(self) -> np.ndarray:
        if self._grids is None:
            self._grids = np.load(self.grids_path, allow_pickle=False)["grids"]
        return self._grids

    @property
    def density(self) -> np.ndarray:
        if self._density is None:
            self._density = (self.grids > 0).mean(axis=(1, 2))
        return self._density

    @lru_cache(maxsize=1)
    def stats(self) -> dict:
        with self.open_db() as con:
            complete = con.execute("SELECT COUNT(*) FROM items").fetchone()[0]
            datasets = [
                dict(row)
                for row in con.execute(
                    "SELECT dataset, COUNT(*) count FROM items "
                    "GROUP BY dataset ORDER BY count DESC"
                )
            ]
            categories = [
                dict(row)
                for row in con.execute(
                    "SELECT dataset, category, COUNT(*) count FROM items "
                    "GROUP BY dataset, category ORDER BY dataset, count DESC"
                )
            ]
        crop_count = int(self.grids.shape[0])
        density = self.density
        return {
            "total": complete + crop_count,
            "complete": complete,
            "crops": crop_count,
            "datasets": datasets,
            "categories": categories,
            "crop_density": {
                "min": float(density.min()),
                "mean": float(density.mean()),
                "median": float(np.median(density)),
                "max": float(density.max()),
            },
        }

    def complete_items(self, params: dict[str, list[str]]) -> dict:
        query = (params.get("query") or [""])[0].strip()
        dataset = (params.get("dataset") or [""])[0].strip()
        category = (params.get("category") or [""])[0].strip()
        limit = bounded_int(params, "limit", 36, 1, 72)
        offset = bounded_int(params, "offset", 0, 0, 10_000_000)

        where: list[str] = []
        values: list[object] = []
        join = ""
        order = "items.id"
        if query:
            join = "JOIN items_fts ON items_fts.rowid = items.id"
            where.append("items_fts MATCH ?")
            values.append(quote_fts(query))
            order = "bm25(items_fts), items.id"
        if dataset:
            where.append("items.dataset = ?")
            values.append(dataset)
        if category:
            where.append("items.category = ?")
            values.append(category)
        where_sql = f"WHERE {' AND '.join(where)}" if where else ""

        with self.open_db() as con:
            total = con.execute(
                f"SELECT COUNT(*) FROM items {join} {where_sql}", values
            ).fetchone()[0]
            rows = con.execute(
                f"""
                SELECT items.id, items.dataset, items.split, items.category,
                       items.variant, items.title, items.prompt, items.labels,
                       items.charsets, items.chartypes, items.width, items.height,
                       items.has_ansi, items.source_ref, items.content
                FROM items {join} {where_sql}
                ORDER BY {order} LIMIT ? OFFSET ?
                """,
                [*values, limit, offset],
            ).fetchall()
        return {
            "family": "complete",
            "total": total,
            "items": [self.complete_payload(row) for row in rows],
        }

    @staticmethod
    def complete_payload(row: sqlite3.Row) -> dict:
        item = dict(row)
        item["key"] = f"complete:{item['id']}"
        item["family"] = "complete"
        item["density"] = None
        return item

    def crop_items(self, params: dict[str, list[str]]) -> dict:
        limit = bounded_int(params, "limit", 36, 1, 72)
        offset = bounded_int(params, "offset", 0, 0, 10_000_000)
        minimum = bounded_int(params, "min_density", 10, 0, 100) / 100
        maximum = bounded_int(params, "max_density", 100, 0, 100) / 100
        indices = np.flatnonzero(
            (self.density >= min(minimum, maximum))
            & (self.density <= max(minimum, maximum))
        )
        page = indices[offset : offset + limit]
        return {
            "family": "crops",
            "total": int(indices.size),
            "items": [self.crop_payload(int(index)) for index in page],
        }

    def crop_payload(self, index: int) -> dict:
        grid = self.grids[index]
        content = decode_grid(grid)
        values, counts = np.unique(grid[grid > 0], return_counts=True)
        order = np.argsort(counts)[::-1][:8]
        top_glyphs = [
            [chr(int(values[i]) + 32), int(counts[i])] for i in order
        ]
        return {
            "id": index,
            "key": f"crop:{index}",
            "family": "crops",
            "dataset": "ascii_epicure",
            "split": "",
            "category": "32x32 printable crop",
            "variant": "grids.npz",
            "title": f"Training crop {index:,}",
            "prompt": "",
            "labels": "",
            "charsets": "Unicode codepoints 32-126",
            "chartypes": f"{len(values)} distinct non-space glyphs",
            "width": 32,
            "height": 32,
            "has_ansi": 0,
            "source_ref": str(self.grids_path),
            "content": content,
            "density": float(self.density[index]),
            "top_glyphs": top_glyphs,
            "provenance_warning": (
                "The source row and crop coordinates were not stored in grids.npz."
            ),
        }

    def item(self, family: str, item_id: int) -> dict | None:
        if family == "crop":
            if item_id < 0 or item_id >= len(self.grids):
                return None
            return self.crop_payload(item_id)
        with self.open_db() as con:
            row = con.execute(
                "SELECT * FROM items WHERE id = ?", (item_id,)
            ).fetchone()
        return self.complete_payload(row) if row else None


class GalleryHandler(SimpleHTTPRequestHandler):
    data: GalleryData

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_ROOT), **kwargs)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/api/stats":
                self.send_json(self.data.stats())
                return
            if parsed.path == "/api/items":
                params = parse_qs(parsed.query)
                family = (params.get("family") or ["complete"])[0]
                payload = (
                    self.data.crop_items(params)
                    if family == "crops"
                    else self.data.complete_items(params)
                )
                self.send_json(payload)
                return
            if parsed.path.startswith("/api/item/"):
                parts = parsed.path.strip("/").split("/")
                if len(parts) != 4:
                    self.send_error(404, "Artwork not found")
                    return
                _, _, family, raw_id = parts
                item = self.data.item(family, int(raw_id))
                if item is None:
                    self.send_error(404, "Artwork not found")
                else:
                    self.send_json(item)
                return
        except (ValueError, sqlite3.OperationalError) as exc:
            self.send_json({"error": str(exc)}, status=400)
            return
        if parsed.path == "/":
            self.path = "/index.html"
        super().do_GET()

    def send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        if self.server.verbose:
            super().log_message(format, *args)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8051)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--grids", type=Path, default=DEFAULT_GRIDS)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    for path in (args.db, args.grids):
        if not path.exists():
            raise SystemExit(f"Required artifact is missing: {path}")

    GalleryHandler.data = GalleryData(args.db, args.grids)
    server = ThreadingHTTPServer((args.host, args.port), GalleryHandler)
    server.verbose = args.verbose
    print(f"ASCII Tribe gallery: http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

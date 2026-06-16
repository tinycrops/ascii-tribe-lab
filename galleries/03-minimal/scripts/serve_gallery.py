#!/usr/bin/env python3
"""Serve a minimal gallery of complete ASCII artworks."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


ROOT = Path(__file__).resolve().parent.parent
WEB_ROOT = ROOT / "gallery"
DEFAULT_DB = Path("/media/ath/video/ascii-datasets/gallery/gallery.db")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def integer(params: dict[str, list[str]], name: str, default: int) -> int:
    try:
        return max(0, int((params.get(name) or [str(default)])[0]))
    except ValueError:
        return default


def fts_query(value: str) -> str:
    words = [word.replace('"', "").strip() for word in value.split()]
    return " ".join(f'"{word}"' for word in words if word)


class Gallery:
    def __init__(self, db_path: Path):
        self.db_path = db_path

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        return connection

    def items(self, params: dict[str, list[str]]) -> dict:
        query = (params.get("query") or [""])[0].strip()
        offset = integer(params, "offset", 0)
        limit = min(12, max(1, integer(params, "limit", 12)))
        join = ""
        where = ""
        values: list[object] = []
        order = "items.id"
        if query:
            join = "JOIN items_fts ON items_fts.rowid = items.id"
            where = "WHERE items_fts MATCH ?"
            values.append(fts_query(query))
            order = "bm25(items_fts), items.id"

        with self.connect() as connection:
            total = connection.execute(
                f"SELECT COUNT(*) FROM items {join} {where}", values
            ).fetchone()[0]
            rows = connection.execute(
                f"""
                SELECT items.id, items.dataset, items.title, items.labels,
                       items.width, items.height, items.has_ansi, items.content
                FROM items {join} {where}
                ORDER BY {order}
                LIMIT ? OFFSET ?
                """,
                [*values, limit, offset],
            ).fetchall()

        items = []
        for row in rows:
            item = dict(row)
            if item.pop("has_ansi"):
                item["content"] = ANSI_RE.sub("", item["content"])
            items.append(item)
        return {"total": total, "offset": offset, "items": items}

    def total(self) -> int:
        with self.connect() as connection:
            return connection.execute("SELECT COUNT(*) FROM items").fetchone()[0]


class Handler(SimpleHTTPRequestHandler):
    gallery: Gallery

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_ROOT), **kwargs)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/api/items":
                return self.send_json(self.gallery.items(parse_qs(parsed.query)))
            if parsed.path == "/api/stats":
                return self.send_json({"total": self.gallery.total()})
        except sqlite3.Error as error:
            return self.send_json({"error": str(error)}, 400)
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
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8053)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    args = parser.parse_args()
    if not args.db.exists():
        raise SystemExit(f"Gallery database is missing: {args.db}")

    Handler.gallery = Gallery(args.db)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"ASCII gallery: http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

"""Private, prediction-blind span annotation on a loopback-only server."""

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3

from .cohort import open_subset, require, text_hash

HTML = """<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ReviewLens annotation</title>
<style>
body{font:16px system-ui;margin:3rem auto;padding:0 1.25rem;max-width:58rem;color:#172224;background:#f6f8f7}
article{white-space:pre-wrap;overflow-wrap:anywhere;border:1px solid #9aaba5;padding:1.25rem;background:white;line-height:1.65}
button,input{font:inherit;padding:.45rem .65rem;margin:.2rem}button{cursor:pointer}
nav{margin:1rem 0}li{margin:.25rem 0}#status{min-height:1.5em}#status:empty{visibility:hidden}
</style>
<h1>ReviewLens annotation</h1>
<p id="progress"></p>
<article id="review" tabindex="0" aria-label="Review text"></article>
<nav><button id="add">Add selected span</button><button id="none">Confirm no explicit aspects</button>
<button id="complete">Mark complete</button></nav>
<ol id="spans" aria-label="Selected spans"></ol>
<label for="note">Implicit aspect evidence (optional)</label><input id="note" maxlength="2000">
<button id="saveNote">Save evidence</button>
<p id="status" role="status"></p>
<nav><button id="previous">Previous review</button><button id="next">Next review</button>
<a href="/export">Export annotations</a></nav>
<script>
const token = "__TOKEN__";
const el = id => document.getElementById(id);
let item, spans, selected, busy = false;
const status = msg => el("status").textContent = msg;
document.addEventListener("selectionchange", () => {
  const sel = getSelection(), node = el("review").firstChild;
  if (sel.rangeCount && !sel.isCollapsed && sel.anchorNode === node && sel.focusNode === node) {
    const range = sel.getRangeAt(0);
    if (range.startContainer === node && range.endContainer === node) {
      const lowSurrogate = n => /[\\uDC00-\\uDFFF]/.test(node.data.charAt(n));
      selected = [range.startOffset, range.endOffset].some(lowSurrogate) ? null :
        [range.startOffset, range.endOffset].map(n => Array.from(node.data.slice(0,n)).length);
    }
  }
});
async function request(path, body) {
  const options = body === undefined ? {} : {
    method:"POST", headers:{"Content-Type":"application/json","X-Annotation-Token":token},
    body:JSON.stringify(body)
  };
  const response = await fetch(path, options);
  if (!response.ok) throw Error(await response.text());
  return response.json();
}
async function load(index) {
  item = await request("/review?i=" + index);
  selected = null;
  el("review").textContent = item.text;
  el("note").value = item.annotation.note;
  draw(item.annotation);
}
function draw(state) {
  spans = state.spans;
  el("progress").textContent = item.subset + " · Review " + (item.index + 1) + " of "
    + item.total + " · " + state.done + " complete · " + state.state;
  el("previous").disabled = item.index === 0;
  el("next").disabled = item.index + 1 >= item.total;
  el("spans").replaceChildren();
  spans.forEach(([a,b], i) => {
    const li = document.createElement("li");
    li.append("[" + a + ", " + b + ") " + Array.from(item.text).slice(a,b).join(""));
    const button = document.createElement("button");
    button.textContent = "Remove";
    button.onclick = () => attempt(() => save(spans.filter((_,n) => i !== n), "draft"));
    li.append(button); el("spans").append(li);
  });
}
async function save(next, state) {
  const annotation = await request("/save", {index:item.index, spans:next, state,
    note:el("note").value, version:item.annotation.version});
  item.annotation = annotation; draw(annotation); status("Saved locally.");
}
async function attempt(action) {
  if (busy) return;
  busy = true;
  try { await action(); } catch (e) {status(e.message);} finally { busy = false; }
}
el("add").onclick = () => attempt(async () => {
  if (!selected) throw Error("Select text in the review first.");
  await save([...spans, selected], "draft"); selected = null;
});
el("none").onclick = () => attempt(() => {
  if (spans.length) throw Error("Remove existing spans before confirming no aspects.");
  return save([], "none");
});
el("complete").onclick = () => attempt(() => save(spans, "complete"));
el("saveNote").onclick = () => attempt(() => save(spans, item.annotation.state));
el("previous").onclick = () => attempt(() => load(item.index-1));
el("next").onclick = () => attempt(() => load(item.index+1));
el("note").onchange = () => attempt(() => save(spans, item.annotation.state));
attempt(async () => { const state = await request("/position"); return load(state.index); });
</script>
"""


def validate(text, spans, state, note):
    require(state in {"draft", "none", "complete"}, "Invalid completion state")
    require(isinstance(note, str) and len(note) <= 2000, "Invalid implicit evidence")
    require(isinstance(spans, list) and len(spans) <= 1000, "Invalid span list")
    clean = []
    for pair in spans:
        require(
            isinstance(pair, list) and len(pair) == 2 and all(type(x) is int for x in pair),
            "Offsets must be integer pairs",
        )
        a, b = pair
        require(0 <= a < b <= len(text) and bool(text[a:b].strip()), "Invalid source span bounds")
        clean.append((a, b))
    clean.sort()
    require(all(b <= c for (_, b), (c, _) in zip(clean, clean[1:])), "Spans overlap or repeat")
    require(state != "none" or not clean, "No-aspect confirmation requires zero spans")
    require(state != "complete" or clean, "Use explicit no-aspect confirmation for zero spans")
    return clean


class Store:
    def __init__(self, path, manifest, subset, annotator):
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with os.fdopen(os.open(path, os.O_CREAT | os.O_RDWR, 0o600), "rb"):
            pass
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS meta (id INTEGER PRIMARY KEY CHECK(id=1), binding TEXT)"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS annotation (id TEXT PRIMARY KEY, payload TEXT NOT NULL)"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS cursor (id INTEGER PRIMARY KEY CHECK(id=1), position INTEGER)"
        )
        binding = json.dumps([manifest, subset, annotator])
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO meta VALUES (1,?)", (binding,))
        require(
            self.db.execute("SELECT binding FROM meta").fetchone()[0] == binding,
            "Database belongs to a different cohort, subset or annotator",
        )

    def get(self, review_id):
        data = self.db.execute("SELECT payload FROM annotation WHERE id=?", (review_id,)).fetchone()
        return (
            json.loads(data[0])
            if data
            else {"state": "draft", "spans": [], "note": "", "version": 0}
        )

    def save(self, review, spans, state, note, version):
        clean = validate(review["text"], spans, state, note)
        payload = {
            "state": state,
            "spans": clean,
            "note": note,
            "version": version + 1,
            "text_sha256": review["text_sha256"],
        }
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            require(
                version == self.get(review["review_id"])["version"],
                "Stale edit. Reload before retrying",
            )
            self.db.execute(
                "INSERT OR REPLACE INTO annotation VALUES (?,?)",
                (review["review_id"], json.dumps(payload)),
            )
        return {**payload, "done": self.done()}

    def done(self):
        return self.db.execute(
            "SELECT count(*) FROM annotation WHERE json_extract(payload,'$.state') != 'draft'"
        ).fetchone()[0]

    def position(self, index=None):
        if index is not None:
            with self.db:
                self.db.execute("INSERT OR REPLACE INTO cursor VALUES (1,?)", (index,))
        row = self.db.execute("SELECT position FROM cursor").fetchone()
        return row[0] if row else 0


def serve(rows, store, subset, manifest, annotator, port, *, correction=None):
    from urllib.parse import parse_qs, urlsplit

    token = secrets.token_urlsafe(32)
    host = f"127.0.0.1:{port}"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, data, content="application/json", code=200, attachment=False):
            payload = (
                json.dumps(data, ensure_ascii=False) if content == "application/json" else data
            ).encode()
            self.send_response(code)
            self.send_header("Content-Type", content + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; script-src 'unsafe-inline'; "
                "style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'",
            )
            if attachment:
                name = (
                    "calibration-corrections-export.json"
                    if correction
                    else "reviewlens-annotations.json"
                )
                self.send_header("Content-Disposition", f'attachment; filename="{name}"')
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def valid_host(self):
            require(self.headers.get("Host") == host, "Use the loopback URL printed by the server")

        def row_at(self, index):
            require(type(index) is int and 0 <= index < len(rows), "Unknown review index")
            return rows[index]

        def do_GET(self):
            try:
                self.valid_host()
                endpoint = urlsplit(self.path)
                if endpoint.path == "/":
                    self.send(
                        (correction.page if correction else HTML).replace("__TOKEN__", token),
                        "text/html",
                    )
                elif endpoint.path == "/position":
                    self.send({"index": store.position()})
                elif endpoint.path == "/review":
                    index = int(parse_qs(endpoint.query)["i"][0])
                    row = self.row_at(index)
                    store.position(index)
                    body = {
                        "index": index,
                        "total": len(rows),
                        "subset": subset,
                        "text": row["text"],
                        "annotation": {**store.get(row["review_id"]), "done": store.done()},
                    }
                    if correction:
                        body.update(correction.detail(row))
                    self.send(body)
                elif correction and endpoint.path == "/guidelines":
                    self.send(correction.guidelines, "text/plain")
                elif endpoint.path == "/export":
                    records = []
                    for row in rows:
                        state = store.get(row["review_id"])
                        if state["version"]:
                            records.append(
                                {
                                    "review_id": row["review_id"],
                                    **state,
                                    "aspect_text": [row["text"][a:b] for a, b in state["spans"]],
                                }
                            )
                    self.send(
                        {
                            "manifest_sha256": manifest,
                            "subset": subset,
                            "annotator": annotator,
                            "records": records,
                        },
                        attachment=True,
                    )
                else:
                    self.send("Unknown endpoint", "text/plain", 404)
            except (ValueError, KeyError, TypeError):
                self.send("Invalid request", "text/plain", 400)

        def do_POST(self):
            try:
                self.valid_host()
                require(
                    self.path == "/save"
                    and self.headers.get("Origin") == f"http://{host}"
                    and secrets.compare_digest(self.headers.get("X-Annotation-Token", ""), token),
                    "Invalid annotation request",
                )
                size = int(self.headers["Content-Length"])
                require(0 < size <= 64_000, "Invalid annotation request size")
                data = json.loads(self.rfile.read(size))
                require(type(data["version"]) is int, "Invalid edit version")
                args = (
                    self.row_at(data["index"]),
                    data["spans"],
                    data["state"],
                    data["note"],
                    data["version"],
                )
                self.send(
                    correction.save(*args, data["contributor"], data["reviewed"])
                    if correction
                    else store.save(*args)
                )
            except (ValueError, KeyError, TypeError) as exc:
                self.send(str(exc), "text/plain", 400)

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Open http://{host}/ for {subset} annotation", flush=True)
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument(
        "--subset", choices=["calibration", "development", "evaluation"], required=True
    )
    parser.add_argument("--annotator", required=True)
    parser.add_argument("--progress", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    require(
        re.fullmatch(r"[A-Za-z0-9_-]{1,40}", args.annotator) is not None, "Use an annotator alias"
    )
    file, count = open_subset(args.cohort, args.subset, args.manifest)
    rows = file.read(columns=["review_id", "text", "text_sha256"]).to_pylist()
    require(
        count == len(rows) and all(text_hash(row["text"]) == row["text_sha256"] for row in rows),
        "Annotation text failed integrity check",
    )
    serve(
        rows,
        Store(args.progress, args.manifest, args.subset, args.annotator),
        args.subset,
        args.manifest,
        args.annotator,
        args.port,
    )


if __name__ == "__main__":
    main()

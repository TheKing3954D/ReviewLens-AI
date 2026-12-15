"""Loopback-only, counterbalanced human study over frozen DistilBERT outputs."""

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
from itertools import permutations
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
from time import time

import numpy as np

from .phase5 import (
    Models,
    ROOT,
    SEED,
    digest,
    perturb,
    read,
    require,
    sha256_file,
    verify_models,
    write,
)

ORDERS = list(permutations(("control", "shap", "lime")))
STUDY = ROOT / "study-private"
PORT = 8772


def schedule(index, blocks):
    order = ORDERS[(index // 3) % 6]
    shift = index % 3
    return [
        {"id": key, "condition": condition}
        for pos, condition in enumerate(order)
        for key in sorted(blocks[(pos + shift) % 3], key=lambda k: digest([SEED, index, k]))
    ]


def markup(record, tail):
    weights = np.asarray(record["weights"])[:, record["class_index"]]
    ids = sorted(range(len(weights)), key=lambda i: (-abs(weights[i]), i))[:6]
    return [
        {"start": a, "end": b, "direction": "support" if weights[i] > 0 else "oppose"}
        for i in sorted(ids)
        if weights[i] != 0
        for a, b in [tail[i]]
    ]


def prepare():
    lock = read(ROOT / "locked.json")
    require(not STUDY.exists(), "Preserve existing study inventory")
    require(verify_models() == lock["models"], "Frozen models changed")
    rngkey = lambda r: digest([SEED, "human-study", r["review_id"]])
    available = sorted(lock["rows"], key=rngkey)
    records = []
    for target in (False, True):
        pool = [r for r in available if (abs(r["stars"] - r["bert"]) >= 2) == target]
        for i in range(5):
            pivot = pool.pop(0)
            companions = []
            for _ in range(2):
                other = min(
                    pool,
                    key=lambda r: (
                        abs(pivot["bert"] - r["bert"]) + abs(pivot["stars"] - r["stars"]),
                        abs(pivot["words"] - r["words"]),
                        rngkey(r),
                    ),
                )
                pool.remove(other)
                companions.append(other)
            records.append([pivot, *companions])
    indexed = {r["review_id"]: i for i, r in enumerate(lock["rows"])}
    blocks = [[] for _ in range(3)]
    visible, hidden = {}, {}
    followup = []
    for i, batch in enumerate(records):
        for j, row in enumerate(batch):
            key = row["review_id"]
            blocks[(i + j) % 3].append(key)
            evidence = read(ROOT / "explanations" / f"{indexed[key]:04}.json")
            require(
                digest(evidence["data"]) == evidence["sha256"]
                and evidence["data"]["review_id"] == key,
                "Study source is missing or unverified",
            )
            item = evidence["data"]
            spans = item["spans"]
            mask = np.ones(len(spans), bool)
            mask[-max(1, len(mask) // 4) :] = False
            altered = perturb(row["text"], spans, mask)
            followup.append((key, altered))
            visible[key] = {
                "text": row["text"],
                "prediction": row["bert"],
                "confidence": max(row["bert_prob"]),
                "visible_end": item["visible_end"],
                "truncated": item["truncated"],
                "alternate": altered,
                "highlights": {
                    name: markup(item["records"]["bert-" + name], spans)
                    for name in ("shap", "lime")
                },
            }
            hidden[key] = {
                "stars": row["stars"],
                "predicted": row["bert"],
                "business": row["business"],
                "error": abs(row["stars"] - row["bert"]),
            }
    logits = Models("cpu").texts([text for _, text in followup])["bert"]
    for (key, _), p in zip(followup, logits, strict=True):
        hidden[key]["understanding_rating"] = int(p.argmax()) + 1
    require(
        all(
            len(block) == 10 and sum(hidden[k]["error"] >= 2 for k in block) == 5
            for block in blocks
        ),
        "Study blocks are not balanced",
    )
    STUDY.mkdir(mode=0o700)
    write(STUDY / "visible.json", visible)
    write(STUDY / "ground-truth.json", hidden)
    write(STUDY / "blocks.json", blocks)
    slots = {str(i): schedule(i, blocks) for i in range(18)}
    write(STUDY / "assignment-slots.json", slots)
    write(
        STUDY / "manifest.json",
        {
            "cohort_sha256": sha256_file(ROOT / "locked.json"),
            "reviews": 30,
            "slots_per_cycle": 18,
            "files": {
                name: sha256_file(STUDY / name)
                for name in (
                    "visible.json",
                    "ground-truth.json",
                    "blocks.json",
                    "assignment-slots.json",
                )
            },
        },
    )
    write(
        STUDY / "response-schema.json",
        {
            "fields": {
                "code": "random anonymous ID",
                "index": "zero-based decision",
                "condition": "control|shap|lime",
                "review_id": "locked validation review identifier",
                "triage": "0|1",
                "understanding": "predicted rating 1–5 for alternate text",
                "confidence": "integer 0–100 in triage decision",
                "usefulness": "1–5 or null in control",
                "seconds": "server elapsed since first presentation, pauses included",
                "source": "genuine or synthetic",
            }
        },
    )


HTML = """<!doctype html><html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ReviewLens study</title>
<style>
body{font:16px/1.55 system-ui;margin:2.6rem auto;padding:0 1.25rem;max-width:58rem;color:#1c2631}
h1{font-size:1.8rem}article{white-space:pre-wrap;border:1px solid #ccd4db;padding:1rem;background:#f6f9fb}
button,input,select{font:inherit}button{padding:.48rem .9rem;margin:.3rem}label{display:block;margin:.65rem 0}
.support{background:#d0eade;border-bottom:2px solid #1a7052}.oppose{background:#f8d9d8;border-bottom:2px solid #a34541}
details{margin:.8rem 0}#message{color:#7d3a14}
</style>
<h1>ReviewLens review study</h1>
<p id="message" role="status"></p><section id="gate">
<p>Read the consent sheet supplied by the study coordinator. Continue only if you voluntarily agree to take part. You may stop at any time.</p>
<form id="login"><label>Anonymous study code <input id="code" required autocomplete="off"></label>
<label><input type="checkbox" id="consent" required> I have read the consent sheet and agree to participate.</label>
<button>Start or resume</button></form></section>
<section id="panel" hidden><p id="progress"></p><p id="rating"></p><p id="legend" hidden>
<span class="support">Supports the shown rating</span> <span class="oppose">Opposes the shown rating</span>
</p><article id="text"></article><p id="limit"></p>
<form id="trial">
<label>Would you send this review for further examination?
<select id="triage" required><option value="">Choose</option><option value="1">Yes</option><option value="0">No</option></select></label>
<label>Confidence in your triage decision (0–100)
<input id="confidence" type="number" min="0" max="100" step="1" required></label>
<details open><summary>Model behaviour follow-up</summary><p>Some text was removed. Predict the rating the same model will assign to the text below.</p>
<article id="alternate"></article><label>Model's likely rating
<select id="understanding" required><option value="">Choose</option>
<option>1</option><option>2</option><option>3</option><option>4</option><option>5</option></select></label></details>
<label id="useLabel">How useful was the explanation? (1–5)
<select id="usefulness"><option value="">Choose</option><option>1</option><option>2</option><option>3</option><option>4</option><option>5</option></select></label>
<button>Save and continue</button>
</form></section>
<script>
const $=id=>document.getElementById(id);
const nonce="__NONCE__";
let code="", item;
async function post(path, data) {
 const r=await fetch(path,{method:"POST",headers:{"Content-Type":"application/json","X-Study-Nonce":nonce},body:JSON.stringify(data)});
 if(!r.ok) throw Error(await r.text());
 return r.json();
}
function draw(r) {
 $("gate").hidden=true;
 $("panel").hidden=!!r.done;
 if(r.done){$("message").textContent="Your responses have been saved. You may close this tab."; return;}
 item=r; $("trial").reset();
 $("progress").textContent="Decision "+(r.index+1)+" of "+r.total;
 $("rating").textContent="Predicted rating: "+r.prediction+" / 5 · model probability "+Math.round(100*r.confidence)+"%";
 $("legend").hidden=r.highlights.length===0;
 $("useLabel").hidden=r.condition==="control";
 $("usefulness").required=r.condition!=="control";
 $("limit").textContent=r.truncated?"The model used only the initial 256-token window. Text after the model boundary is labelled in the review.":"";
 const points=Array.from(r.text), panel=$("text"); panel.replaceChildren();
 let start=0;
 for (const h of r.highlights) {
  panel.append(points.slice(start,h.start).join(""));
  const s=document.createElement("span");s.className=h.direction;s.textContent=points.slice(h.start,h.end).join("");panel.append(s);start=h.end;
 }
 if(r.truncated){
  panel.append(points.slice(start,r.visible_end).join(""));
  const b=document.createElement("strong");b.textContent=" [model input ends here] ";panel.append(b);
  panel.append(points.slice(r.visible_end).join(""));
 }else panel.append(points.slice(start).join(""));
 $("alternate").textContent=r.alternate;
}
$("login").onsubmit=async e=>{
 e.preventDefault();
 try{code=$("code").value.trim();draw(await post("/enter",{code,consent:$("consent").checked}));}
 catch(e){$("message").textContent=e.message;}
};
$("trial").onsubmit=async e=>{
 e.preventDefault(); const btn=e.submitter;btn.disabled=true;
 try{ draw(await post("/answer",{code,index:item.index,triage:Number($("triage").value),
  confidence:Number($("confidence").value),understanding:Number($("understanding").value),
  usefulness:$("usefulness").value===""?null:Number($("usefulness").value)}));}
 catch(e){$("message").textContent=e.message;}finally{btn.disabled=false;}
};
</script>"""


class Sessions:
    def __init__(self, path, source, binding):
        require(
            source in {"genuine", "synthetic"} and source in path.name,
            "Isolate response provenance",
        )
        self.conn = sqlite3.connect(path)
        os.chmod(path, 0o600)
        self.source = source
        with self.conn:
            self.conn.executescript("""CREATE TABLE IF NOT EXISTS meta (id INTEGER PRIMARY KEY, binding TEXT);
            CREATE TABLE IF NOT EXISTS people (code TEXT PRIMARY KEY, slot INTEGER UNIQUE, consent REAL);
            CREATE TABLE IF NOT EXISTS shown (code TEXT, idx INTEGER, stamp REAL, PRIMARY KEY(code,idx));
            CREATE TABLE IF NOT EXISTS response (code TEXT, idx INTEGER, data TEXT, PRIMARY KEY(code,idx));""")
            val = json.dumps([source, binding])
            self.conn.execute("INSERT OR IGNORE INTO meta VALUES (1,?)", (val,))
            require(
                self.conn.execute("SELECT binding FROM meta").fetchone() == (val,),
                "Study binding changed",
            )

    def codes(self, n):
        require(1 <= n <= 180, "Unexpected enrolment tranche")
        slot = self.conn.execute("SELECT coalesce(max(slot),-1)+1 FROM people").fetchone()[0]
        codes = []
        with self.conn:
            for i in range(n):
                code = secrets.token_urlsafe(16)
                self.conn.execute("INSERT INTO people VALUES (?,?,NULL)", (code, slot + i))
                codes.append(code)
        return codes

    def slot(self, code):
        require(
            isinstance(code, str) and re.fullmatch(r"[A-Za-z0-9_-]{22}", code),
            "Invalid participant code",
        )
        row = self.conn.execute("SELECT slot,consent FROM people WHERE code=?", (code,)).fetchone()
        require(row is not None, "Invalid participant code")
        return row

    def page(self, code, blocks, visible, consent=False):
        slot, stamp = self.slot(code)
        if stamp is None:
            require(consent is True, "Consent is required")
            with self.conn:
                self.conn.execute("UPDATE people SET consent=? WHERE code=?", (time(), code))
        idx = self.conn.execute("SELECT count(*) FROM response WHERE code=?", (code,)).fetchone()[0]
        trials = schedule(slot, blocks)
        if idx == len(trials):
            return {"done": True}
        entry = trials[idx]
        with self.conn:
            self.conn.execute("INSERT OR IGNORE INTO shown VALUES (?,?,?)", (code, idx, time()))
        row = visible[entry["id"]]
        return {
            "index": idx,
            "total": len(trials),
            "condition": entry["condition"],
            "highlights": row["highlights"].get(entry["condition"], []),
            **{
                key: row[key]
                for key in (
                    "text",
                    "prediction",
                    "confidence",
                    "alternate",
                    "truncated",
                    "visible_end",
                )
            },
        }

    def answer(self, data, blocks, visible):
        code = data["code"]
        slot, consent = self.slot(code)
        require(consent is not None, "Consent is required")
        n = self.conn.execute("SELECT count(*) FROM response WHERE code=?", (code,)).fetchone()[0]
        trials = schedule(slot, blocks)
        require(
            type(data["index"]) is int and data["index"] == n and n < len(trials),
            "Stale or completed trial",
        )
        entry = trials[n]
        types = {
            "triage": (0, 1),
            "understanding": tuple(range(1, 6)),
            "confidence": tuple(range(101)),
        }
        require(
            all(type(data[key]) is int and data[key] in allowed for key, allowed in types.items()),
            "Complete all required responses",
        )
        usefulness = data.get("usefulness")
        require(
            (
                usefulness is None
                if entry["condition"] == "control"
                else type(usefulness) is int and 1 <= usefulness <= 5
            ),
            "Invalid usefulness response",
        )
        start = self.conn.execute(
            "SELECT stamp FROM shown WHERE code=? AND idx=?", (code, n)
        ).fetchone()
        require(start is not None, "Trial was not presented")
        payload = {
            "code": code,
            "index": n,
            "review_id": entry["id"],
            "condition": entry["condition"],
            "source": self.source,
            "seconds": max(0, time() - start[0]),
            "usefulness": usefulness,
            **{key: data[key] for key in types},
        }
        with self.conn:
            self.conn.execute("INSERT INTO response VALUES (?,?,?)", (code, n, json.dumps(payload)))
        return self.page(code, blocks, visible)


def serve(sessions, blocks, visible, port):
    host = f"127.0.0.1:{port}"
    nonce = secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            return

        def send(self, data, mime, status=200):
            raw = data.encode()
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'",
            )
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/" and self.headers.get("Host") == host:
                self.send(HTML.replace("__NONCE__", nonce), "text/html")
            else:
                self.send("Unknown route", "text/plain", 404)

        def do_POST(self):
            try:
                require(
                    self.headers.get("Host") == host
                    and self.headers.get("Origin") == f"http://{host}"
                    and secrets.compare_digest(self.headers.get("X-Study-Nonce", ""), nonce),
                    "Invalid request",
                )
                n = int(self.headers["Content-Length"])
                require(0 < n <= 8192, "Invalid request size")
                d = json.loads(self.rfile.read(n))
                if self.path == "/enter":
                    result = sessions.page(d["code"], blocks, visible, d.get("consent"))
                elif self.path == "/answer":
                    result = sessions.answer(d, blocks, visible)
                else:
                    raise ValueError("Unknown route")
                self.send(json.dumps(result), "application/json")
            except (ValueError, KeyError, TypeError) as exc:
                self.send(str(exc), "text/plain", 400)

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Private study listening at http://{host}/", flush=True)
        server.serve_forever()


def approved(path):
    require(
        path is not None and path.is_file(), "Approved local study authorisation file is required"
    )
    record = read(path)

    def reference(field):
        value = record.get(field)
        return (
            isinstance(value, str) and len(value.strip()) >= 3 and not any(c in value for c in "<>")
        )

    require(
        record.get("ethics") in {"approved", "institution-confirmed-exempt"}
        and reference("ethics_reference")
        and record.get("data_permission") is True
        and reference("data_permission_reference"),
        "Institutional approval and data permission are required",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "allocate", "serve", "export"))
    p.add_argument("--approval", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--count", type=int, default=18)
    p.add_argument("--port", type=int, default=PORT)
    args = p.parse_args()
    if args.action == "prepare":
        prepare()
        return
    approved(args.approval)
    manifest = read(STUDY / "manifest.json")
    require(
        all(sha256_file(STUDY / name) == d for name, d in manifest["files"].items()),
        "Study inventory changed",
    )
    db = Sessions(
        STUDY / "genuine-responses.sqlite", "genuine", sha256_file(STUDY / "manifest.json")
    )
    if args.action == "serve":
        serve(db, read(STUDY / "blocks.json"), read(STUDY / "visible.json"), args.port)
    else:
        require(
            args.output is not None
            and not args.output.exists()
            and args.output.parent.resolve() == STUDY.resolve(),
            "Use an unused output file in the private study directory",
        )
        with args.output.open("x") as f:
            os.chmod(args.output, 0o600)
            if args.action == "allocate":
                json.dump(db.codes(args.count), f, indent=2)
            else:
                rows = [
                    json.loads(d)
                    for (d,) in db.conn.execute("SELECT data FROM response ORDER BY code,idx")
                ]
                json.dump(
                    {
                        "source": "genuine",
                        "study_sha256": sha256_file(STUDY / "manifest.json"),
                        "rows": rows,
                    },
                    f,
                )


if __name__ == "__main__":
    main()

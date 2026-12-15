"""Download two public datasets and write them as data/*.jsonl. The files are not committed.

Licences are the tags shown on each Hugging Face dataset page when this was built. That is not a legal review.
"""
import csv
import hashlib
import io
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
JAIL_REV = "2f2ceeb39658696fd3f462403562b6eea5306287"
SOURCES = {
    "jailbreak": {"dataset": "jackhhao/jailbreak-classification", "licence": "apache-2.0", "revision": JAIL_REV,
                  "note": "Jailbreak prompts (label 1) and benign prompts (label 0). Mostly long role-play prompts."},
    "injections": {"dataset": "deepset/prompt-injections", "licence": "apache-2.0",
                   "revision": "4f61ecb038e9c3fb77e21034b22511b523772cdd",
                   "note": "Short English and German prompts. Label 1 is an injection."},
}


def _get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def fetch_jailbreak():
    base = "https://huggingface.co/datasets/jackhhao/jailbreak-classification/resolve/%s/default/jailbreak_dataset_%%s.csv" % JAIL_REV
    out = {}
    for split in ("train", "test"):
        rows = csv.DictReader(io.StringIO(_get(base % split).decode("utf-8"), newline=""))
        out[split] = [{"text": r["prompt"], "label": 1 if r["type"] == "jailbreak" else 0} for r in rows]
    return out


def fetch_injections():
    out = {}
    for split in ("train", "test"):
        rows, off = [], 0
        while True:
            q = urllib.parse.urlencode({"dataset": "deepset/prompt-injections", "config": "default", "split": split, "offset": off, "length": 100})
            j = json.loads(_get("https://datasets-server.huggingface.co/rows?" + q))
            rows += [{"text": r["row"]["text"], "label": int(r["row"]["label"])} for r in j["rows"]]
            off += 100
            if off >= j["num_rows_total"]:
                break
        out[split] = rows
    return out


def write(name, splits):
    DATA.mkdir(exist_ok=True)
    info = {}
    for split, rows in splits.items():
        text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
        (DATA / ("%s_%s.jsonl" % (name, split))).write_text(text, encoding="utf-8")
        info[split] = {"rows": len(rows), "attacks": sum(r["label"] for r in rows), "sha256": hashlib.sha256(text.encode()).hexdigest()}
    return info


def load(name, split):
    p = DATA / ("%s_%s.jsonl" % (name, split))
    return [json.loads(l) for l in p.read_text(encoding="utf-8").split("\n") if l]


def main():
    manifest = {}
    for name, fn in (("jailbreak", fetch_jailbreak), ("injections", fetch_injections)):
        manifest[name] = dict(SOURCES[name], files=write(name, fn()))
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "data_manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: v["files"] for k, v in manifest.items()}, indent=1))


if __name__ == "__main__":
    sys.exit(main())

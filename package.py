"""Build submission/platform.zip:  python package.py [--data <folder>]

Takes only what the tool needs. Reads every file that goes in, and refuses to build if one holds a customer, invoice or staff id.
With --data (default ../ArteDrink_Data) it also looks for every real id of the CSV files, whatever its form.
"""
import argparse
import csv
import io
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "submission" / "platform.zip"
TOP = "platform"
TAKE = ["demo.py", "run.py", "package.py", "README.md", "requirements.txt", "requirements-ml.txt", "src", "tests", "results", "ui"]
SKIP = {"node_modules", "__pycache__", ".pytest_cache", ".venv", "work", ".git", ".DS_Store", "handoff", "fake_data", "output", "screenshots", ".vite"}
DROP = {".csv", ".pyc", ".zip", ".xlsx", ".parquet", ".pkl", ".log", ".map"}
IDS = re.compile(rb"CUST\d{3,}|\bS\d{2}-\d{4,}|\b(?:DL|IV)\d{9}|MSR_[A-Z]{3}_\d{6,}|\bPRS\d{3}\b")
HOME = re.compile(rb"/Users/\w+|[A-Z]:\\\\?Users\\\\?\w+")

def prepare(rel, raw):
    """The bytes that go in the zip for this file."""
    if rel == "results/effects/always_on.json":                # one account's own sales history: no screen uses it
        d = json.loads(raw)
        d.pop("key_account_start", None)
        return (json.dumps(d, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
    return raw


def collect(root):
    files, dropped = {}, []
    for name in TAKE:
        p = root / name
        for f in sorted(p.rglob("*")) if p.is_dir() else [p] if p.is_file() else []:
            rel = f.relative_to(root)
            if not f.is_file() or SKIP & set(rel.parts):
                continue
            if f.suffix.lower() in DROP or f.is_symlink():
                dropped.append(rel.as_posix())
                continue
            files[rel.as_posix()] = prepare(rel.as_posix(), f.read_bytes())
    return files, dropped


def real_ids(folder):
    """Every customer and invoice id of the CSV files."""
    want, ids = {"SINVOICE_CODE", "NUMERO_FACTURE", "CodeClient", "Code client"}, set()
    for f in folder.rglob("*.csv"):
        with open(f, encoding="utf-8", errors="replace", newline="") as h:
            rows = csv.reader(h)
            head = next(rows, [])
            cols = [i for i, c in enumerate(head) if c.strip() in want]
            for r in rows if cols else []:
                ids.update(r[i].strip().encode() for i in cols if i < len(r))
    return {i for i in ids if len(i) >= 6}


def find_ids(files, ids=frozenset()):
    """Where an id shows up: [(file, how many)]. The ids themselves are not printed."""
    bad = []
    for rel, raw in files.items():
        hits = set(IDS.findall(raw)) | set(IDS.findall(rel.encode()))
        if ids:
            hits |= ids & set(re.findall(rb"[A-Za-z0-9_-]+", raw))
        if hits:
            bad.append((rel, len(hits)))
    return bad


def build(root=ROOT, out=OUT, data=None):
    files, dropped = collect(root)
    ids = real_ids(data) if data and data.is_dir() else set()
    print(f"Checked {len(files)} files for ids: by form" + (f", and against {len(ids):,} real ids" if ids else " only (no data folder to compare with)"))
    bad = find_ids(files, ids)
    if bad:
        for rel, n in bad:
            print(f"  REFUSED: {rel} holds {n} customer, invoice or staff id(s)")
        return False
    for rel in dropped:
        print(f"  left out: {rel}")
    for rel, raw in files.items():
        if HOME.search(raw):
            print(f"  WARNING: {rel} shows a path of this computer")
    if "ui/dist/index.html" not in files:
        print("  WARNING: ui/dist is missing. The zip works, but has no screens. NOT READY to hand in.")
    if "results/model/scores.json" not in files:
        print("  WARNING: no model scores yet. Test 2 will say 'not run yet'.")
    if b"placeholder" in files.get("results/lead.json", b""):
        print("  WARNING: results/lead.json is still marked as a placeholder.")
    out.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for rel, raw in files.items():
            z.writestr(f"{TOP}/{rel}", raw)
    out.write_bytes(buffer.getvalue())
    print(f"Built {out} ({len(files)} files, {out.stat().st_size / 1024:.0f} KB)")
    return True


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--data", type=Path, default=ROOT.parent / "ArteDrink_Data")
    sys.exit(0 if build(data=a.parse_args().data) else 1)

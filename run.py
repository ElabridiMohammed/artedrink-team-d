"""Start the ArteDrink promotion tool.

    python run.py --data <folder>              open the tool with the stored results
    python run.py --data <folder> --rebuild    recompute the results from the CSV files first
"""
import argparse
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EFFECTS, MODEL, WORK = ROOT / "results" / "effects", ROOT / "results" / "model", ROOT / "work"
NEED = {"sales_rows": ["TYPE_CANAL", "NUMERO_FACTURE", "CodeClient", "QTE_PACK", "QTE_GRATUIT", "REMISE", "CA_NET"],
        "invoice_head": ["SINVOICE_CODE", "Code client", "PRICELIST_CODE"],
        "invoice_lines": ["SINVOICE_CODE", "PRODUCT_CODE", "QUANTITY", "DISCOUNT"],
        "promo_details": ["SINVOICE_CODE", "PROMO_CODE", "MINIMUMVALUE", "DISCOUNT"],
        "calendar_events": ["date", "event"]}


def say(text):
    print(text, flush=True)


def check_data(folder):
    """Return {name: file} for the CSV files found, and a list of plain sentences about what is wrong."""
    if not folder.is_dir():
        return {}, [f"The data folder does not exist: {folder}"]
    found, wrong = {}, []
    for name, columns in NEED.items():
        hits = sorted(folder.rglob(f"{name}.csv"))              # same rule as the loader: subfolders count, first one wins
        if not hits:
            wrong.append(f"{name}.csv is missing from {folder}")
            continue
        found[name] = hits[0]
        if len(hits) > 1:
            say(f"  Note: {len(hits)} copies of {name}.csv. Using {hits[0]}")
        with open(hits[0], encoding="utf-8-sig", errors="replace") as f:
            head = [c.strip().strip('"') for c in f.readline().split(",")]
        gone = [c for c in columns if c not in head]
        if gone:
            wrong.append(f"{name}.csv has no column {', '.join(gone)}")
    return found, wrong


def same_data(path):
    """Do the stored results come from these files? Compare net sales of the stored year."""
    import json
    import pandas as pd
    m = json.loads((EFFECTS / "meta.json").read_text(encoding="utf-8"))
    s = pd.read_csv(path, usecols=["ANNEE", "MOIS", "JOUR", "CA_NET"], na_values=["NULL"])
    day = pd.to_datetime(dict(year=s.ANNEE, month=s.MOIS, day=s.JOUR))
    return abs(s.CA_NET[day.between(m["period"]["from"], m["period"]["to"])].sum() - m["net_sales_year"]) < 1


def largest_account(path):
    import pandas as pd
    s = pd.read_csv(path, usecols=["CodeClient", "CA_NET"], na_values=["NULL"])
    return s.groupby(s.CodeClient.str.strip()).CA_NET.sum().idxmax()


def step(args, cwd, env):
    try:
        return subprocess.run([sys.executable, *map(str, args)], cwd=cwd, env=env).returncode == 0
    except OSError as e:
        say(f"  {e}")
        return False


def rebuild(folder, files):
    """Rerun the effects, then the model when its code is there. A failed step leaves the stored results as they were."""
    try:
        env = {**os.environ, "PYTHONUTF8": "1", "ARTE_KEY_ACCOUNT": largest_account(files["sales_rows"])}
    except ValueError as e:
        say(f"The rebuild was not started: sales_rows.csv cannot be used ({e}).")
        return False
    say("Rebuilding the deal effects. This takes about a minute.")
    with tempfile.TemporaryDirectory() as t:
        keep = Path(t) / "effects"
        if EFFECTS.is_dir():
            shutil.copytree(EFFECTS, keep)
        good = step(["-m", "src.effects.run", "--data", folder], ROOT, env)
        if not good and keep.is_dir():
            shutil.copytree(keep, EFFECTS, dirs_exist_ok=True)
    say("Deal effects rebuilt." if good else "The rebuild of the effects FAILED (see above). The stored results were put back.")
    train = ROOT / "src" / "model" / "train.py"
    if not train.is_file():
        say("The model was not rerun: src/model/train.py is not in this version.")
        return good
    say("Rerunning the model and the simple rule. This can take several minutes, and needs requirements-ml.txt.")
    here = WORK / "model"                                       # predictions are per customer: they stay in work/
    (here / "output").mkdir(parents=True, exist_ok=True)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src" / "data"), str(ROOT / "src" / "model")])
    done = step([train, folder], here, env) and step([ROOT / "src" / "model" / "score.py"], here, env)
    if done:
        MODEL.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(here / "output" / "scores.json", MODEL / "scores.json")
        check = ROOT / "src" / "model" / "deal_check.py"         # the 5L deals, measured again with the model
        done = not check.is_file() or step([check, folder], ROOT, env)
        done = done and step(["-m", "src.effects.versus_others", folder, "quarter"], ROOT, env)      # the same deals, next to all other drinks
        done = done and step(["-m", "src.effects.go_back", folder], ROOT, env)
        done = done and step(["-m", "src.effects.next_break", folder], ROOT, env)
        done = done and step(["-m", "src.effects.numbers"], ROOT, env)      # numbers.json quotes the model, so it comes last
    say("Model scores rebuilt." if done else "The model run FAILED (see above). Earlier model scores, if any, were kept.")
    return good and done


def free_port(first):
    """A listening socket on 127.0.0.1, on the first free port from the one asked."""
    for port in range(first, min(first + 50, 65536)):
        with socket.socket() as probe:
            probe.settimeout(.3)
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                continue                                        # something answers there
        s = socket.socket()
        if os.name == "posix":
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)   # allows a quick restart
        try:
            s.bind(("127.0.0.1", port))
            s.listen(128)
            return s, port
        except OSError:
            s.close()
    sys.exit(f"No free port between {first} and {first + 49}. Try --port with another number.")


def main():
    a = argparse.ArgumentParser(description="Start the ArteDrink promotion tool.")
    a.add_argument("--data", help="folder that holds the five CSV files, directly or in a subfolder (default: ../data)")
    a.add_argument("--rebuild", action="store_true", help="recompute the results from the CSV files before starting")
    a.add_argument("--no-browser", action="store_true", help="do not open the browser")
    a.add_argument("--port", type=int, default=8000)
    z = a.parse_args()
    if not 1 <= z.port <= 65535:
        sys.exit("The port must be between 1 and 65535.")
    folder = Path(z.data).expanduser().resolve() if z.data else (ROOT.parent / "data").resolve()

    try:
        import pandas  # noqa: F401
        import uvicorn
        sys.path.insert(0, str(ROOT))
        from src.api import server
    except ImportError as e:
        sys.exit(f"A Python package is missing ({e.name}). Run:  python -m pip install -r requirements.txt")

    say(f"Data folder: {folder}")
    files, wrong = check_data(folder)
    for w in wrong:
        say(f"  {w}")
    ok = True
    if wrong:
        say("Starting without data. The screens show the stored results." + (" --rebuild was skipped: it needs the five files." if z.rebuild else ""))
        ok = not z.rebuild
    else:
        say("  All five CSV files are there.")
        if z.rebuild:
            ok = rebuild(folder, files)
        elif same_data(files["sales_rows"]):
            say("The screens show the stored results, computed from this data. Add --rebuild to compute them again.")
        else:
            say("WARNING: this data is not the data behind the stored results. Add --rebuild, or the screens will not match your files.")
    if not (EFFECTS / "deals.json").is_file():
        sys.exit("There are no stored results in results/effects. Start again with --data <folder> --rebuild.")
    for p in server.problems():
        say(f"WARNING, a stored result does not fit the agreed format: {p}")
    if not (server.DIST / "index.html").is_file():
        say("WARNING: ui/dist is missing. The page will say so; the results are still served under /api.")
    if not ok:
        say("WARNING: the rebuild did not complete. The screens show the earlier results for the part that failed.")

    sock, port = free_port(z.port)
    if port != z.port:
        say(f"Port {z.port} is taken, using {port}.")
    url = f"http://127.0.0.1:{port}/"
    say(f"\nOpen {url}   (Ctrl+C stops the tool)")
    if not z.no_browser:
        threading.Timer(1, webbrowser.open, [url]).start()
    uvicorn.Server(uvicorn.Config(server.create_app(), log_level="warning")).run(sockets=[sock])


if __name__ == "__main__":
    main()

"""Render the two prespecified contrasts after both official runs complete."""
import json
from pathlib import Path
import sys


def load(root, name, size):
    data = json.loads((root / name / "summary.json").read_text())
    assert set(data) == {"sparse", "o40", "u40", "dense"}
    assert all(len(x["meetings"]) == x["stable"] == size for x in data.values())
    uris = [x["uri"] for x in data["u40"]["meetings"]]
    for runs in data.values():
        assert [x["uri"] for x in runs["meetings"]] == uris
    assert all(u["windows"] == o["windows"] for u, o in
               zip(data["u40"]["meetings"], data["o40"]["meetings"]))
    return data


root = Path(sys.argv[1])
data = {"AMI-SDM test": load(root, "ami", 16), "AISHELL-4 test": load(root, "aishell4", 20)}
print("# Controlled layout validation\n")
print("| Dataset | Layout | Windows | DER (%) | JER (%) | Count MAE | Time (s) | RTF (%) |")
print("|---|---|---:|---:|---:|---:|---:|---:|")
for name, methods in data.items():
    for method, r in methods.items():
        print(f"| {name} | {method} | {r['windows']} | {r['der']:.4f} | {r['jer']:.4f} | "
              f"{r['mae']:.4f} | {r['seconds']:.2f} | {100*r['rtf']:.4f} |")
print("\nDifferences are uniform minus the comparator; positive runtime saving means uniform is faster.\n")
print("| Dataset | Comparator | DER difference (pp) | JER difference (pp) | Count MAE difference | Runtime saving (%) | JER improved/tied/worse |")
print("|---|---|---:|---:|---:|---:|---:|")
for name, methods in data.items():
    u = methods["u40"]
    for key in ("dense", "o40"):
        c = methods[key]
        delta = [a["jer"] - b["jer"] for a, b in zip(u["meetings"], c["meetings"])]
        counts = [sum(x < -1e-8 for x in delta), sum(abs(x) <= 1e-8 for x in delta),
                  sum(x > 1e-8 for x in delta)]
        print(f"| {name} | {key} | {u['der']-c['der']:+.4f} | {u['jer']-c['jer']:+.4f} | "
              f"{u['mae']-c['mae']:+.4f} | {100*(1-u['seconds']/c['seconds']):+.2f} | "
              f"{'/'.join(map(str, counts))} |")

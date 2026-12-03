"""Compact every review result file to the numbers the paper needs, as gzip+base64 text.

python review_extract.py [glob]  -> prints BEGIN/END-delimited payload
"""
import base64, glob, gzip, json, sys

pats = sys.argv[1:] or ["results/bench_*.json"]
out = {}
for f in sorted({f for p in pats for f in glob.glob(p)}):
    j = json.load(open(f))
    rows = {}
    for a, r in j["results"].items():
        if "error" in r:
            rows[a] = {"error": r["error"][:200]}
            continue
        rows[a] = {"per_ic": [float(f"{v:.6g}") for v in r["_per_ic_rel_l2"]],
                   "params": int(r["params"]["mean"]),
                   "drift": float(f"{r['conservation_drift_final']['mean']:.6g}"),
                   "batch": int(r["_batch_used"]["mean"]),
                   "wall": round(r["_cell_wall_s"]["mean"])}
    out[f.split("/")[-1].split("\\")[-1]] = {"seeds": j["seeds"], "lr": j["config"]["lr"],
                                             "schedule": j["config"].get("schedule"),
                                             "backend": j["device"].get("devices"),
                                             "results": rows}
s = base64.b64encode(gzip.compress(json.dumps(out, separators=(",", ":")).encode(), 9)).decode()
print("BEGIN", len(s))
for i in range(0, len(s), 100):
    print(s[i:i + 100])
print("END")

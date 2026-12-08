"""Build the comparison tables from ablation result files.   python -m weight_space_robustness.run.compare_conditions results/ablation --out results/ablation/report"""
import argparse
from weight_space_robustness.config import ROOT
from weight_space_robustness import ablation_report as R
ap = argparse.ArgumentParser(); ap.add_argument("dir", nargs="?", default="results/ablation"); ap.add_argument("--out", default=None); ap.add_argument("--include-mock", action="store_true"); ap.add_argument("--ignore", nargs="*", default=[], help="design-fingerprint keys to skip (e.g. legacy attack_sha)")
a = ap.parse_args(); d = ROOT / a.dir
paths = sorted(p for p in d.glob("*.json") if not p.name.startswith("comparison") and ".events" not in p.name)
rows, issues = R.write(paths, ROOT / (a.out or a.dir + "/report"), note=f"Source: {a.dir}" + (f" (fingerprint keys ignored: {a.ignore})" if a.ignore else ""), ignore=a.ignore)
print(f"{len(rows)} runs; design issues: {issues or 'none'}; wrote {(a.out or a.dir + '/report')}/comparison.md")

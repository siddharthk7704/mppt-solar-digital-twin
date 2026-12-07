import os, runpy, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parent
source = ROOT / "MPPT" / "Digital Twin guided MPPT.py"
ns = runpy.run_path(str(source))
scenarios = [
    ([1000]*8, "Uniform"),
    ([1000,1000,200,200,1000,1000,1000,1000], "Partial shade"),
    ([600,800,200,400,900,500,300,100], "Random clouds"),
    ([200,200,200,200,1000,1000,1000,1000], "Split array"),
]
rows = [ns["run_benchmark_scenario"](g, label) for g,label in scenarios]
results = ROOT / "results"
results.mkdir(exist_ok=True)
(results / "mppt_benchmark.json").write_text(json.dumps(rows, indent=2))
print(json.dumps(rows, indent=2))

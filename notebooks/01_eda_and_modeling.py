"""Run as a script from the repository root or use the # %% cells in VS Code."""
# %%
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent


def run_stage(module):
    subprocess.run([sys.executable, "-m", module], cwd=ROOT, check=True)


# %% Inspect the first 24 hours without using holdout outcomes.
if __name__ == "__main__":
    run_stage("src.sql_analysis")
    print((ROOT / "reports/amount_summary.csv").read_text())

# %% Fit candidates and freeze the review policy before test evaluation.
if __name__ == "__main__":
    run_stage("src.experiment")

# %% Recompute the comparisons and explain the selected pipeline.
if __name__ == "__main__":
    run_stage("src.report")
    print((ROOT / "reports/model_comparison.csv").read_text())

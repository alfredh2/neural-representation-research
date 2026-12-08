"""Study I: behavioural verbalization through soft prompts."""
import os
import pathlib

PKG = pathlib.Path(__file__).resolve().parent
ROOT = pathlib.Path(os.environ.get("RUNS_DIR", PKG.parent / "runs")).resolve() / PKG.name  # all outputs (data, results, runs)

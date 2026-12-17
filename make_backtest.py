"""Rebuild data/backtest.csv: the dissertation's walk-forward test of the Stage 2
gradient boosting model (12 monthly folds, October 2025 to September 2026).
Run:  python make_backtest.py   (takes a few minutes)"""
from pathlib import Path

from src.features import load_training
from src.lookback import walk_forward

ROOT = Path(__file__).parent
bt = walk_forward(load_training(ROOT / "data" / "train.csv"))
bt.to_csv(ROOT / "data" / "backtest.csv", index_label="ts_utc")
print(f"saved {len(bt)} half-hours to data/backtest.csv")

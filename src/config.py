from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, LABELS = ROOT / "data/raw", ROOT / "data/processed", ROOT / "data/labels"
MODELS, REPORTS = ROOT / "models", ROOT / "reports"
CLASSES = ["negative", "neutral", "positive"]
SEED = 42

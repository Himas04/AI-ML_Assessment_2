"""Run/resume baseline and isolated validation ablations; no test dataset is opened."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from task2.train import run_training

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = Path(__file__).resolve().parent / "configs"

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "task2_outputs" / "runs")
    parser.add_argument("--force", action="store_true", help="rerun even if metrics exist")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for path in sorted(CONFIGS.glob("*.json")):
        config = json.loads(path.read_text(encoding="utf-8"))
        run_dir = args.output / config["name"]
        metrics_path, checkpoint_path = run_dir / "metrics.json", run_dir / "best.pt"
        if metrics_path.is_file() and checkpoint_path.is_file() and not args.force:
            try:
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                if metrics.get("name") == config["name"] and metrics.get("checkpoint") == "best.pt":
                    print(f"Skipping valid completed run: {config['name']}")
                    continue
            except (json.JSONDecodeError, OSError):
                pass
        print(f"Running or repairing incomplete experiment: {config['name']}")
        run_training(config, run_dir)

if __name__ == "__main__":
    main()

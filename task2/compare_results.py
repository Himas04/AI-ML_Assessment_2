"""Aggregate validation-only results and freeze the macro-F1 winner."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

def aggregate(runs: Path, output: Path) -> dict:
    runs = runs.resolve()
    output = output.resolve()
    rows=[]
    for metrics_path in sorted(runs.glob("*/metrics.json")):
        m=json.loads(metrics_path.read_text(encoding="utf-8"))
        # Test results must never be fed into selection, even if nested in a result record.
        if any(key.startswith("test_") for key in m):
            raise ValueError(f"Test fields forbidden in model selection metrics: {metrics_path}")
        required = ("name", "val_accuracy", "val_macro_f1", "val_loss")
        missing = [key for key in required if key not in m]
        if missing:
            raise ValueError(f"Missing required validation metrics {missing}: {metrics_path}")
        checkpoint = (metrics_path.parent / m.get("checkpoint", "best.pt")).resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Experiment checkpoint missing: {checkpoint}")
        m["checkpoint_path"] = str(checkpoint)
        rows.append(m)
    if not rows: raise RuntimeError("No completed experiments found")
    # Highest validation macro F1 wins; lower validation loss breaks an exact tie.
    rows.sort(key=lambda x: (-float(x["val_macro_f1"]), float(x["val_loss"])))
    output.mkdir(parents=True,exist_ok=True)
    fields=["name","seed","best_epoch","val_accuracy","val_macro_precision","val_macro_recall","val_macro_f1","val_loss","checkpoint_path"]
    with (output/"results.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    lines=["| Experiment | Val accuracy | Macro precision | Macro recall | Macro F1 | Val loss |","|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        # Build a dedicated format mapping so no explicit key collides with **r.
        values = {
            "name": r["name"],
            "val_accuracy": float(r["val_accuracy"]),
            "val_macro_precision": float(r.get("val_macro_precision", 0.0)),
            "val_macro_recall": float(r.get("val_macro_recall", 0.0)),
            "val_macro_f1": float(r["val_macro_f1"]),
            "val_loss": float(r["val_loss"]),
        }
        lines.append(
            "| {name} | {val_accuracy:.4f} | {val_macro_precision:.4f} | "
            "{val_macro_recall:.4f} | {val_macro_f1:.4f} | {val_loss:.4f} |".format(**values)
        )
    (output/"comparison.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    for key,title in (("val_accuracy","Validation accuracy"),("val_macro_f1","Validation macro F1")):
        fig,ax=plt.subplots(figsize=(8,4)); ax.bar([r["name"] for r in rows],[r.get(key,0) for r in rows]); ax.set(title=title,ylabel=key); ax.tick_params(axis="x",rotation=25); fig.tight_layout(); fig.savefig(output/(key+".png"),dpi=150); plt.close(fig)
    best=rows[0]
    frozen={"selected_experiment":best["name"],"selection_metric":"validation macro F1; validation loss tie-break","val_macro_f1":best["val_macro_f1"],"val_loss":best["val_loss"],"checkpoint_path":best["checkpoint_path"],"test_evaluated":False}
    (output/"selected_model.json").write_text(json.dumps(frozen,indent=2),encoding="utf-8")
    return frozen

def main():
    p=argparse.ArgumentParser(); p.add_argument("--runs",type=Path,default=ROOT/"task2_outputs"/"runs"); p.add_argument("--output",type=Path,default=ROOT/"task2_outputs"/"comparison"); a=p.parse_args(); print(json.dumps(aggregate(a.runs,a.output),indent=2))
if __name__=="__main__": main()

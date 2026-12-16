"""Check source deliverables separately from run-generated outputs."""
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SOURCE_FILES=["task2/data.py","task2/models.py","task2/train.py","task2/run_experiments.py","task2/compare_results.py","task2/evaluate_test.py","task2/webcam.py","task2/workflow.py","task2/verify_data.py","scripts/package_submission.py"]
CONFIGS=["baseline.json","dropout.json","batch_norm.json","augmentation.json","class_weighted.json"]
DOCS=["README.md","requirements.txt","docs/task2_methodology.md","docs/task2_report_template.md","docs/task3_documentation.md","docs/video_demonstration_script.md","docs/assessment_report_structure.md"]

def main():
 missing=[p for p in SOURCE_FILES+DOCS if not (ROOT/p).is_file()]
 missing += [f"task2/configs/{p}" for p in CONFIGS if not (ROOT/"task2"/"configs"/p).is_file()]
 print("Missing source/documentation:")
 print("\n".join(f"  {x}" for x in missing) if missing else "  None")
 print("Local data/runtime prerequisites:")
 for name,path in (("FER2013 train/test folders",ROOT/"FER2013"),("split artifact",ROOT/"splits"/"fer2013_seed42.npz")):
  print(f"  {'present' if path.exists() else 'missing'}: {name} ({path.relative_to(ROOT)})")
 print("Generated outputs (only expected after local execution):")
 for path in (ROOT/"task2_outputs"/"runs",ROOT/"task2_outputs"/"comparison"/"selected_model.json",ROOT/"task2_outputs"/"final_test"/"metrics.json"):
  print(f"  {'present' if path.exists() else 'not generated'}: {path.relative_to(ROOT)}")
 if missing: raise SystemExit(1)
if __name__=="__main__": main()

"""Master validation workflow; held-out evaluation requires explicit opt-in."""
from __future__ import annotations
import argparse, subprocess, sys
from task2.run_experiments import main as run_experiments
from task2.compare_results import aggregate, ROOT

def main():
 p=argparse.ArgumentParser(); p.add_argument("--force",action="store_true"); p.add_argument("--evaluate-test",action="store_true"); p.add_argument("--webcam",action="store_true"); p.add_argument("--camera",type=int,default=0); a=p.parse_args()
 if a.webcam:
  from task2.webcam import main as webcam
  sys.argv=[sys.argv[0],"--camera",str(a.camera)]; webcam(); return
 sys.argv=[sys.argv[0]]+( ["--force"] if a.force else [] ); run_experiments()
 selection=aggregate(ROOT/"task2_outputs"/"runs",ROOT/"task2_outputs"/"comparison")
 if a.evaluate_test:
  subprocess.run([sys.executable,"-m","task2.evaluate_test","--confirm-frozen"],check=True)
 else: print("Validation selection frozen; test data not evaluated.")
if __name__=="__main__": main()

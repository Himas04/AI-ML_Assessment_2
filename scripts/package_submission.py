"""Create a source/documentation ZIP, excluding data, environments and run artifacts."""
from __future__ import annotations
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT=Path(__file__).resolve().parents[1]
EXCLUDED={".git",".venv","venv","env","FER2013","__pycache__","task2_outputs",".pytest_cache",".mypy_cache"}
EXCLUDED_SUFFIXES={".pyc",".pyo",".pt",".pth",".tmp",".log"}

def main():
 p=argparse.ArgumentParser(); p.add_argument("--output",type=Path,default=ROOT/"submission_source.zip"); a=p.parse_args(); target=a.output if a.output.is_absolute() else ROOT/a.output
 target.parent.mkdir(parents=True,exist_ok=True)
 with ZipFile(target,"w",ZIP_DEFLATED) as z:
  for f in ROOT.rglob("*"):
   rel=f.relative_to(ROOT)
   if not f.is_file() or any(part in EXCLUDED for part in rel.parts) or f.suffix.lower() in EXCLUDED_SUFFIXES: continue
   if f.name.startswith("~$") or f.name.endswith(".temporary"): continue
   if target==f.resolve(): continue
   z.write(f,rel.as_posix())
 print(f"Created source archive: {target}")
if __name__=="__main__": main()

"""One-shot held-out evaluation for a frozen validation-selected checkpoint."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix,f1_score,precision_score,recall_score
from task2.data import CLASS_NAMES,load_fer2013
from task2.models import FER2013CNN

ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(); p.add_argument("--selection",type=Path,default=ROOT/"task2_outputs"/"comparison"/"selected_model.json"); p.add_argument("--output",type=Path,default=ROOT/"task2_outputs"/"final_test"); p.add_argument("--confirm-frozen",action="store_true"); a=p.parse_args()
 if not a.confirm_frozen: raise SystemExit("Refusing test access: freeze selection first and pass --confirm-frozen")
 sel=json.loads(a.selection.read_text(encoding="utf-8"))
 if not sel.get("selected_experiment") or not sel.get("checkpoint_path") or sel.get("test_evaluated") is not False:
  raise ValueError("Selection file is not a frozen validation-only selection")
 ckpt=Path(sel["checkpoint_path"])
 if not ckpt.is_absolute(): ckpt=(ROOT/ckpt).resolve()
 if not ckpt.is_file(): raise FileNotFoundError(ckpt)
 # Load test split only after explicit user confirmation; no training/selection occurs here.
 _,_,test,_=load_fer2013(augmentation=False); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
 state=torch.load(ckpt,map_location=device,weights_only=False); cfg=state["config"]
 if state.get("class_names")!=list(CLASS_NAMES): raise ValueError("Checkpoint class order mismatch")
 model=FER2013CNN(cfg.get("batch_norm",False),cfg.get("dropout",0.0),double_conv=bool(cfg.get("double_conv",False)),global_avg_pool=bool(cfg.get("global_avg_pool",False))).to(device); model.load_state_dict(state["model_state"]); model.eval()
 ys=[]; ps=[]
 with torch.inference_mode():
  for x,y in DataLoader(test,batch_size=128,shuffle=False): ps.extend(model(x.to(device)).argmax(1).cpu().tolist()); ys.extend(y.tolist())
 a.output.mkdir(parents=True,exist_ok=True); report=classification_report(ys,ps,labels=list(range(7)),target_names=CLASS_NAMES,output_dict=True,zero_division=0)
 metrics={"accuracy":accuracy_score(ys,ps),"macro_precision":precision_score(ys,ps,average="macro",zero_division=0),"macro_recall":recall_score(ys,ps,average="macro",zero_division=0),"macro_f1":f1_score(ys,ps,average="macro",zero_division=0),"selection":str(a.selection)}
 (a.output/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8"); (a.output/"classification_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
 cm=confusion_matrix(ys,ps,labels=range(7)); fig,ax=plt.subplots(figsize=(7,6)); im=ax.imshow(cm,cmap="Blues"); ax.set(xticks=range(7),yticks=range(7),xticklabels=CLASS_NAMES,yticklabels=CLASS_NAMES,xlabel="Predicted",ylabel="True"); plt.setp(ax.get_xticklabels(),rotation=35,ha="right"); fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(a.output/"confusion_matrix.png",dpi=150); plt.close(fig)
 print(json.dumps(metrics,indent=2))
if __name__=="__main__": main()

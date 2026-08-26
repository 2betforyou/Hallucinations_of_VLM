#!/usr/bin/env python3
from __future__ import annotations
import argparse, sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from hallucination_vlm.config import load_config
from hallucination_vlm.io import read_jsonl, write_json, write_jsonl
from hallucination_vlm.modeling import chat_inputs, load_qwen2vl

def cls(text, visual, prior):
    text=text.lower(); v=[x for x in visual.lower().split("||") if x in text]; p=[x for x in prior.lower().split("||") if x in text]
    return "visual" if v and not p else "prior" if p and not v else "other"
def main():
 p=argparse.ArgumentParser(); p.add_argument("--manifest",required=True,nargs="+"); p.add_argument("--config",default=ROOT/"configs/mac_calibration_qwen2vl7b.yaml"); p.add_argument("--run-name",required=True); p.add_argument("--start",type=int,default=0); p.add_argument("--limit",type=int); a=p.parse_args()
 rows=[row for manifest in a.manifest for row in read_jsonl(manifest)]
 rows=rows[a.start:]; rows=rows[:a.limit] if a.limit else rows
 c=load_config(a.config); outdir=ROOT/"results/behavior"/a.run_name; outdir.mkdir(parents=True,exist_ok=False); model,processor=load_qwen2vl(c); result=[]
 for row in rows:
  inputs,_=chat_inputs(processor,row["image_path"],row["prompt"],c["model"]["device"])
  with torch.inference_mode(): gen=model.generate(**inputs,max_new_tokens=4,do_sample=False)
  text=processor.batch_decode(gen[:,inputs["input_ids"].shape[1]:],skip_special_tokens=True)[0].strip()
  result.append({**row,"generated":text,"outcome":cls(text,row["answer"],row["conflict_answer"])})
 write_jsonl(outdir/"outputs.jsonl",result)
 summary=[]
 for key,part in __import__("pandas").DataFrame(result).groupby(["condition","arm","dose"]):
  summary.append({"condition":key[0],"arm":key[1],"dose":int(key[2]),"n":len(part),"visual_rate":float((part.outcome=="visual").mean()),"prior_rate":float((part.outcome=="prior").mean()),"other_rate":float((part.outcome=="other").mean())})
 write_json(outdir/"summary.json",{"n":len(result),"summary":summary,"rule":"P1 requires induced prior_rate to increase monotonically with dose before MAC interpretation."}); print({"run_dir":str(outdir),"summary":summary})
if __name__=="__main__": main()

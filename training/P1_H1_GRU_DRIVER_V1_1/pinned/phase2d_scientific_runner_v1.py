#!/usr/bin/env python3
"""Prospectively frozen Phase-2D held-forward outer adjudication runner.

No architecture selection exists here. Exact G@e9 anchors, R_STATIC@e4 controls,
and the development-selected R_ATTN@e4 treatment are trained first for all six
outer origin/seed blocks. Held-forward Spearman is computed only after every
training checkpoint has been completed. Graph >=44 is hard rejected.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch

SCRIPT_VERSION="1.0.0"
STATIC_STATUS="PROSPECTIVELY_FROZEN_PHASE2D_DESIGN_BEFORE_OUTER_CACHE_OR_OUTCOMES"
EXEC_STATUS="FROZEN_PHASE2D_EXECUTION_AFTER_CACHE_INTEGRITY_BEFORE_OUTER_METRICS"
SOURCE_ORIGIN="RO2_2024_MAY_AUG"
TASKS=("H1","H2","H3")
SEEDS=(101,211)
ORIGINS={
 "O1":{"train":tuple(range(1,32)),"validation":tuple(range(32,36))},
 "O2":{"train":tuple(range(1,36)),"validation":tuple(range(36,40))},
 "O3":{"train":tuple(range(1,40)),"validation":tuple(range(40,44))},
}
MAX_GRAPH=43
P1_TEST_START=44
G_EPOCHS=tuple(range(10))
RESIDUAL_EPOCHS=tuple(range(5))
INTERVENTIONS=("gate_off","content_neutralized","relative_bias_neutralized","uniform")
OPTIMIZER={"lr":1e-3,"weight_decay":1e-4,"betas":(0.9,0.999),"eps":1e-8,"gradient_clip_norm":1.0}
EXPECTED_ORDERED_SOURCE_SHA256="41b4ffef2bc1d7dd41a63afd4ccccd53232609b9d90f3605818f3e07c8f1d695"
EXPECTED_FACTORIZED_SOURCE_SHA256="b2cc8281b4308c18f3a9239ad57c7e3735381c6f067ee11d7a1ce26c457a46e1"


def sha256_file(path:Path)->str:
 h=hashlib.sha256()
 with path.open("rb") as f:
  for b in iter(lambda:f.read(8*1024*1024),b""): h.update(b)
 return h.hexdigest()

def canonical_json(v:Any)->str: return json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False,default=str)
def canonical_hash(v:Any)->str: return hashlib.sha256(canonical_json(v).encode()).hexdigest()
def read_json(p:Path)->Any: return json.loads(p.read_text(encoding="utf-8"))
def write_json(p:Path,v:Any)->None:
 p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_suffix(p.suffix+".tmp")
 tmp.write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False,default=str)+"\n",encoding="utf-8"); tmp.replace(p)
def load_module(path:Path,name:str)->Any:
 spec=importlib.util.spec_from_file_location(name,path)
 if spec is None or spec.loader is None: raise RuntimeError(f"could not import {path}")
 m=importlib.util.module_from_spec(spec); sys.modules[name]=m; spec.loader.exec_module(m); return m

def require_graphs(graphs:Sequence[int],operation:str)->tuple[int,...]:
 gs=tuple(int(g) for g in graphs)
 if not gs or min(gs)<1: raise RuntimeError(f"{operation}: invalid graph request")
 bad=tuple(g for g in gs if g>=P1_TEST_START)
 if bad: raise RuntimeError(f"{operation}: historical Paper-1 graph seal rejects {bad}")
 if max(gs)>MAX_GRAPH: raise RuntimeError(f"{operation}: Phase2D maximum graph is {MAX_GRAPH}")
 return gs

def derived_seed(*parts:Any)->int:
 d=hashlib.sha256("|".join(str(x) for x in parts).encode()).digest(); return int.from_bytes(d[:8],"big")%(2**31-1)
def seed_all(seed:int,device:torch.device)->None:
 random.seed(seed); np.random.seed(seed%(2**32-1)); torch.manual_seed(seed)
 if device.type=="cuda": torch.cuda.manual_seed_all(seed)
def configure_determinism(device:torch.device)->dict[str,Any]:
 if device.type!="cuda" or not torch.cuda.is_available(): raise RuntimeError("Phase2D science requires CUDA workstation")
 if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8",":16:8"): raise RuntimeError("set CUBLAS_WORKSPACE_CONFIG=:4096:8")
 torch.use_deterministic_algorithms(True,warn_only=False); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
 if hasattr(torch.backends.cuda.matmul,"allow_tf32"): torch.backends.cuda.matmul.allow_tf32=False
 if hasattr(torch.backends.cudnn,"allow_tf32"): torch.backends.cudnn.allow_tf32=False
 torch.set_float32_matmul_precision("highest")
 return {"device":str(device),"device_name":torch.cuda.get_device_name(device),"torch_version":torch.__version__,"cuda_version":torch.version.cuda}

def verify_contracts(args:argparse.Namespace)->tuple[dict[str,Any],dict[str,Any],dict[str,Any]]:
 if sha256_file(args.static_contract)!=args.expected_static_contract_sha256: raise RuntimeError("static contract SHA mismatch")
 static=read_json(args.static_contract)
 if static.get("status")!=STATIC_STATUS: raise RuntimeError("static contract status mismatch")
 # Artifact identity frozen by static design contract.
 arts=static["artifacts"]
 for p,key in ((args.protocol_json,"protocol_sha256"),(args.architectures_script,"architectures_sha256"),(args.adjudicator_script,"adjudicator_sha256"),
               (args.preflight_script,"preflight_sha256"),(Path(__file__).resolve(),"scientific_runner_sha256")):
  if sha256_file(Path(p).resolve())!=arts[key]: raise RuntimeError(f"frozen artifact changed: {p}")
 if sha256_file(args.phase2b_script)!=static["dependencies"]["phase2b_script_sha256"]: raise RuntimeError("Phase2B cache helper script changed")
 if sha256_file(args.common_helper)!=static["dependencies"]["common_helper_sha256"]: raise RuntimeError("common metric/training helper changed")
 execp=read_json(args.execution_contract)
 if execp.get("status")!=EXEC_STATUS: raise RuntimeError("execution contract status mismatch")
 expected=execp.get("contract_sha256"); tmp=dict(execp); tmp.pop("contract_sha256",None)
 if canonical_hash(tmp)!=expected or expected!=args.expected_execution_contract_sha256: raise RuntimeError("execution contract hash mismatch")
 if execp.get("static_contract_sha256")!=args.expected_static_contract_sha256: raise RuntimeError("execution/static contract mismatch")
 report=read_json(args.preflight_report)
 if report.get("status")!="PASS" or report.get("execution_contract_sha256")!=expected: raise RuntimeError("Phase2D preflight not PASS for this execution contract")
 safety=report["safety"]
 if safety.get("graphs_32_43_outcomes_inspected") is not False or safety.get("outer_performance_metric_computed") is not False or safety.get("graph_44_plus_access") is not False:
  raise RuntimeError("preflight outcome/firewall provenance invalid")
 if safety.get("phase2d_architecture_modified_after_development") is not False or safety.get("deepsets_accessed") is not False:
  raise RuntimeError("preflight architecture/DeepSets provenance invalid")
 return static,execp,report

def verify_cache(execp:Mapping[str,Any])->tuple[Path,dict[str,Any]]:
 root=Path(execp["cache"]["root"]).expanduser().resolve(); mp=Path(execp["cache"]["manifest"]).expanduser().resolve()
 if sha256_file(mp)!=execp["cache"]["manifest_sha256"]: raise RuntimeError("outer cache manifest changed")
 m=read_json(mp); entries=m["entries"]
 if len(entries)!=int(execp["cache"]["entry_count"]) or len(entries)!=344: raise RuntimeError("outer cache entry count changed")
 maximum=0
 for e in entries:
  g=int(e["graph_index"]); require_graphs((g,),"runtime_cache_integrity"); maximum=max(maximum,g)
  p=Path(e["path"]).expanduser().resolve()
  try: p.relative_to(root)
  except ValueError as exc: raise RuntimeError("cache file escaped frozen root") from exc
  if not p.is_file() or sha256_file(p)!=e["sha256"]: raise RuntimeError(f"outer cache file changed: {p}")
 if maximum!=43: raise RuntimeError("outer cache maximum graph changed")
 return root,{"status":"PASS","entry_count":len(entries),"maximum_graph":maximum,"all_file_shas_exact":True}

def verify_schedule(s:Mapping[str,Any],train:Sequence[int])->None:
 if len(s.get("epochs",[]))!=10: raise RuntimeError("schedule must contain 10 epochs")
 expected=set(int(g) for g in train)
 for i,e in enumerate(s["epochs"]):
  batches=e.get("batches",e.get("observed_batches")); flat=[int(g) for b in batches for g in b]
  if len(flat)!=len(expected) or len(set(flat))!=len(flat) or set(flat)!=expected: raise RuntimeError(f"schedule epoch {i} changed")
  require_graphs(flat,"schedule")

def load_samples(p2b:Any,root:Path,seed:int,graphs:Sequence[int],device:torch.device)->dict[str,dict[str,Any]]:
 gs=require_graphs(graphs,"cache_load")
 out={t:p2b.combine_cached_graphs(root,SOURCE_ORIGIN,seed,gs,t,device) for t in TASKS}
 for sample in out.values():
  for n,v in sample.items():
   if torch.is_tensor(v) and (v.requires_grad or v.grad_fn is not None): raise RuntimeError(f"cache tensor not detached: {n}")
 return out

def graph_periods(p2b:Any,root:Path,seed:int,graphs:Sequence[int])->tuple[str,...]:
 gs=require_graphs(graphs,"period_lookup"); out=[]
 for g in gs:
  x=torch.load(p2b.cache_common_path(root,SOURCE_ORIGIN,seed,g),map_location="cpu",weights_only=False)
  if int(x["graph_index"])!=g: raise RuntimeError("cache graph identity mismatch")
  out.append(str(x["period"]))
 return tuple(out)
def prediction_result(suffix:torch.nn.Module,sample:Mapping[str,Any],intervention:str="none"):
 return suffix(sample,intervention=intervention) if hasattr(suffix,"branch") else suffix(sample)
def task_loss(mods:Mapping[str,Any],suffix:torch.nn.Module,samples:Mapping[str,Mapping[str,Any]],seed:int,step:int)->torch.Tensor:
 vals=[]
 for ti,t in enumerate(TASKS):
  enc,r=prediction_result(suffix,samples[t])
  state=enc.last_valid_state if hasattr(enc,"last_valid_state") else enc.incumbent_state
  if not torch.isfinite(state).all() or not torch.isfinite(r.prediction).all() or not torch.isfinite(r.ranking_score).all(): raise RuntimeError("nonfinite model state/output")
  cfg=mods["losses"].CompositeRankingLossConfig(random_seed=int(seed))
  l=mods["losses"].composite_temporal_ranking_loss(r.prediction,r.ranking_score,samples[t]["target"],samples[t]["target_mask"],samples[t]["node_batch_index"],config=cfg,sampling_step=int(step*3+ti))
  if not torch.isfinite(l.total): raise RuntimeError("nonfinite loss")
  vals.append(l.total)
 return sum(vals)/len(vals)
def assert_finite(m:torch.nn.Module,label:str)->None:
 for n,p in m.named_parameters():
  if not torch.isfinite(p).all(): raise RuntimeError(f"{label}: nonfinite parameter {n}")

def save_checkpoint(path:Path,*,suffix:torch.nn.Module,arm:str,origin:str,seed:int,epoch:int,static_sha:str,exec_sha:str,steps:int,stage:str)->None:
 torch.save({"schema_version":"p1-phase2d-checkpoint-v1","static_contract_sha256":static_sha,"execution_contract_sha256":exec_sha,
  "arm":arm,"origin":origin,"seed":seed,"epoch":epoch,"optimizer_steps":steps,"stage":stage,
  "state_dict":{k:v.detach().cpu() for k,v in suffix.state_dict().items()},"graph_44_plus_access":False,"deepsets_used":False},path)

def train_fixed(*,suffix:torch.nn.Module,trainable:Sequence[torch.nn.Parameter],arm:str,origin:str,seed:int,train_graphs:Sequence[int],
                schedule:Mapping[str,Any],epochs:Sequence[int],p2b:Any,mods:Mapping[str,Any],root:Path,device:torch.device,
                training_seed:int,run_dir:Path,static_sha:str,exec_sha:str,stage:str)->dict[str,Any]:
 require_graphs(train_graphs,"training_origin"); opt=torch.optim.AdamW(trainable,lr=OPTIMIZER["lr"],weight_decay=OPTIMIZER["weight_decay"],betas=OPTIMIZER["betas"],eps=OPTIMIZER["eps"])
 seed_all(training_seed,device); step=0; rows=[]; torch.cuda.synchronize(device); started=time.perf_counter()
 for epoch in epochs:
  suffix.train(True); sums=0.0; nb=0; e0=time.perf_counter(); entry=schedule["epochs"][epoch]; batches=entry.get("batches",entry.get("observed_batches"))
  for batch in batches:
   gs=require_graphs(tuple(int(g) for g in batch),"train_batch"); samples=load_samples(p2b,root,seed,gs,device)
   opt.zero_grad(set_to_none=True); loss=task_loss(mods,suffix,samples,seed,step); loss.backward()
   gn=torch.nn.utils.clip_grad_norm_(trainable,float(OPTIMIZER["gradient_clip_norm"]));
   if not torch.isfinite(gn): raise RuntimeError("nonfinite gradient norm")
   opt.step(); assert_finite(suffix,f"{arm}/{origin}/s{seed}/step{step}"); sums+=float(loss.detach().cpu()); nb+=1; step+=1
  row={"epoch":epoch,"mean_training_total_loss":sums/nb,"batch_count":nb,"optimizer_step_end":step,"epoch_wall_seconds":time.perf_counter()-e0}
  rows.append(row); write_json(run_dir/f"training_epoch_{epoch:04d}.json",row)
 torch.cuda.synchronize(device); wall=time.perf_counter()-started; final_epoch=int(epochs[-1]); cp=run_dir/f"checkpoint_e{final_epoch}.pt"
 save_checkpoint(cp,suffix=suffix,arm=arm,origin=origin,seed=seed,epoch=final_epoch,static_sha=static_sha,exec_sha=exec_sha,steps=step,stage=stage)
 return {"checkpoint":str(cp),"checkpoint_sha256":sha256_file(cp),"optimizer_steps":step,"wall_seconds":wall,"training_epochs":rows}

def build_g(arch:Any,ordered_module:Any,factorized_module:Any,dims:Mapping[str,int],device:torch.device,dtype:torch.dtype,origin:str,seed:int):
 return arch.build_pure_suffix("G",ordered_cls=ordered_module.OrderedTemporalEncoder,ordered_config_cls=ordered_module.OrderedTemporalEncoderConfig,
  factorized_cls=factorized_module.FactorizedTemporalSpatialReadout,dims=dict(dims),device=device,dtype=dtype,
  encoder_seed=derived_seed("P1_PHASE2C_ENCODER",origin,seed),readout_seed=derived_seed("P1_PHASE2C_COMMON_READOUT",origin,seed))
def load_g_checkpoint(arch:Any,ordered_module:Any,factorized_module:Any,dims:Mapping[str,int],device:torch.device,dtype:torch.dtype,origin:str,seed:int,checkpoint:Path):
 m=build_g(arch,ordered_module,factorized_module,dims,device,dtype,origin,seed); x=torch.load(checkpoint,map_location="cpu",weights_only=False)
 if x["arm"]!="G" or x["origin"]!=origin or int(x["seed"])!=seed or int(x["epoch"])!=9: raise RuntimeError("mature G checkpoint identity mismatch")
 m.load_state_dict(x["state_dict"],strict=True); return m
def load_residual_checkpoint(arch:Any,arm:str,ordered_module:Any,factorized_module:Any,dims:Mapping[str,int],device:torch.device,dtype:torch.dtype,origin:str,seed:int,gcp:Path,rcp:Path):
 mature=load_g_checkpoint(arch,ordered_module,factorized_module,dims,device,dtype,origin,seed,gcp)
 m=arch.build_residual_suffix_from_mature_g(arm,mature_g_suffix=mature,branch_seed=derived_seed("P1_PHASE2R_RESIDUAL_BRANCH",origin,seed),device=device,dtype=dtype)
 x=torch.load(rcp,map_location="cpu",weights_only=False)
 if x["arm"]!=arm or x["origin"]!=origin or int(x["seed"])!=seed or int(x["epoch"])!=4: raise RuntimeError("residual checkpoint identity mismatch")
 m.load_state_dict(x["state_dict"],strict=True); return m

def evaluate(*,common:Any,mods:Mapping[str,Any],p2b:Any,suffix:torch.nn.Module,root:Path,seed:int,graphs:Sequence[int],device:torch.device,arm:str,origin:str,intervention:str="none")->dict[str,Any]:
 gs=require_graphs(graphs,"held_forward_evaluation"); suffix.eval(); monthly=[]; fps={}
 with torch.no_grad():
  for start in range(0,len(gs),2):
   batch=gs[start:start+2]; samples=load_samples(p2b,root,seed,batch,device); periods=graph_periods(p2b,root,seed,batch)
   for task in TASKS:
    _,r=prediction_result(suffix,samples[task],intervention)
    rows=common.monthly_metrics_for_task(mods=mods,prediction=r.prediction,target=samples[task]["target"],mask=samples[task]["target_mask"],graph_membership=samples[task]["node_batch_index"],graph_indices=tuple(batch),periods=periods,task=task)
    monthly.extend(rows); fps[f"{task}:{','.join(map(str,batch))}"]=p2b.tensor_sha256(r.prediction)
 if len(monthly)!=len(gs)*3: raise RuntimeError("held-forward metric coverage mismatch")
 grouped={}
 for row in monthly: grouped.setdefault((int(row["graph_index"]),str(row["period_month"])),[]).append(row)
 vals=[]; macro=[]
 for (g,p),rows in sorted(grouped.items()):
  if set(str(r["task"]) for r in rows)!=set(TASKS): raise RuntimeError("hazard coverage mismatch")
  d=[float(r["spearman"]) for r in rows if bool(r["spearman_defined"])]
  mm=None if not d else sum(d)/len(d)
  if mm is not None: vals.append(mm)
  macro.append({"graph_index":g,"period_month":p,"defined_spearman_hazard_count":len(d),"macro_spearman":mm})
 if not vals: raise RuntimeError("no defined held-forward macro Spearman")
 return {"arm":arm,"origin":origin,"seed":seed,"intervention":intervention,"validation_graphs":list(gs),"per_hazard_monthly":monthly,"macro_monthly":macro,
         "mean_macro_spearman":sum(vals)/len(vals),"prediction_fingerprints":fps,"undefined_monthly_spearman_imputed":False,"graph_44_plus_access":False}

def assert_gateoff_exact(*,p2b:Any,attn:torch.nn.Module,g:torch.nn.Module,root:Path,seed:int,graphs:Sequence[int],device:torch.device)->dict[str,Any]:
 gs=require_graphs(graphs,"gateoff_equivalence"); checks=0
 attn.eval(); g.eval()
 with torch.no_grad():
  for start in range(0,len(gs),2):
   batch=gs[start:start+2]; samples=load_samples(p2b,root,seed,batch,device)
   for task in TASKS:
    _,rg=g(samples[task]); _,ro=attn(samples[task],intervention="gate_off")
    if not torch.equal(rg.prediction,ro.prediction) or not torch.equal(rg.ranking_score,ro.ranking_score):
     raise RuntimeError(f"gate-off failed exact paired mature-G recovery: s{seed} {batch} {task}")
    checks+=1
 return {"status":"PASS","exact_prediction_and_ranking":True,"batch_hazard_checks":checks}

def main()->int:
 ap=argparse.ArgumentParser()
 ap.add_argument("--repo-root",required=True,type=Path); ap.add_argument("--expected-static-contract-sha256",required=True); ap.add_argument("--expected-execution-contract-sha256",required=True)
 ap.add_argument("--static-contract",required=True,type=Path); ap.add_argument("--execution-contract",required=True,type=Path); ap.add_argument("--preflight-report",required=True,type=Path)
 ap.add_argument("--protocol-json",required=True,type=Path); ap.add_argument("--architectures-script",required=True,type=Path); ap.add_argument("--adjudicator-script",required=True,type=Path); ap.add_argument("--preflight-script",required=True,type=Path)
 ap.add_argument("--phase2b-script",required=True,type=Path); ap.add_argument("--common-helper",required=True,type=Path); ap.add_argument("--output-dir",required=True,type=Path); ap.add_argument("--device",default="cuda:0")
 args=ap.parse_args()
 for k,v in vars(args).items():
  if isinstance(v,Path): setattr(args,k,v.expanduser().resolve())
 if args.output_dir.exists(): raise RuntimeError(f"output exists; refusing overwrite: {args.output_dir}")
 device=torch.device(args.device); dtype=torch.float32; determinism=configure_determinism(device)
 static,execp,preflight=verify_contracts(args); root,cache_audit=verify_cache(execp)
 arch=load_module(args.architectures_script,"_p2d_arch_science"); adj=load_module(args.adjudicator_script,"_p2d_adj_science"); p2b=load_module(args.phase2b_script,"_p2d_p2b_science"); common=load_module(args.common_helper,"_p2d_common_science"); mods=common.imports(args.repo_root)
 if str(args.repo_root) not in sys.path: sys.path.insert(0,str(args.repo_root))
 ordered_module=importlib.import_module("urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model.ordered_temporal_encoder")
 factorized_module=importlib.import_module("urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model.factorized_readout")
 if sha256_file(Path(ordered_module.__file__).resolve())!=EXPECTED_ORDERED_SOURCE_SHA256 or sha256_file(Path(factorized_module.__file__).resolve())!=EXPECTED_FACTORIZED_SOURCE_SHA256: raise RuntimeError("live model source changed")
 dims={"history_width":137,"sequence_length":12,"graph_dim":64,"ordered_dim":128,"ar_dim":64,"query_dim":64,"readout_hidden_dim":128}
 schedules={}
 for origin,spec in ORIGINS.items():
  for seed in SEEDS:
   info=execp["schedules"][f"{origin}:s{seed}"]; sp=args.execution_contract.parent/info["file"]
   if sha256_file(sp)!=info["file_sha256"]: raise RuntimeError("frozen schedule file changed")
   s=read_json(sp); verify_schedule(s,spec["train"]); schedules[(origin,seed)]=s
 print("P1 PHASE 2D — PROSPECTIVE HELD-FORWARD OUTER ADJUDICATION")
 print("fixed treatment: mature GRU + exact R_ATTN through residual e4 | no endpoint selection")
 print("O1 1..31->32..35 | O2 1..35->36..39 | O3 1..39->40..43 | graph44+ HARD SEAL")
 print("training all 18 checkpoints BEFORE any held-forward Spearman | DeepSets: NO")
 args.output_dir.mkdir(parents=True,exist_ok=False); (args.output_dir/"runs").mkdir()
 run_records=[]; checkpoints={}
 # Stage A/B: all training, no held-forward metric calls anywhere in this block.
 for origin,spec in ORIGINS.items():
  for seed in SEEDS:
   print(f"TRAIN {origin} s{seed}: G@e9 -> R_STATIC@e4 -> R_ATTN@e4",flush=True)
   schedule=schedules[(origin,seed)]
   gd=args.output_dir/"runs"/f"{origin}__G__s{seed}"; gd.mkdir(); g=build_g(arch,ordered_module,factorized_module,dims,device,dtype,origin,seed)
   exp=arch.EXPECTED_PARAMETER_COUNTS["G"]
   if arch.count_parameters(g)!=211458 or sum(p.numel() for p in g.parameters() if p.requires_grad)!=211458: raise RuntimeError("G parameter count/scope changed")
   gt=train_fixed(suffix=g,trainable=[p for p in g.parameters() if p.requires_grad],arm="G",origin=origin,seed=seed,train_graphs=spec["train"],schedule=schedule,epochs=G_EPOCHS,p2b=p2b,mods=mods,root=root,device=device,training_seed=derived_seed("P1_PHASE2C_TRAIN_RNG",origin,seed),run_dir=gd,static_sha=args.expected_static_contract_sha256,exec_sha=args.expected_execution_contract_sha256,stage="fresh_G_to_fixed_e9")
   gcp=Path(gt["checkpoint"]); checkpoints[(origin,seed,"G")]=gcp
   rec={"status":"COMPLETED_TRAINING_NO_OUTER_METRIC","origin":origin,"seed":seed,"arm":"G","parameter_counts":exp,**gt,"graph_44_plus_access":False,"held_forward_metric_computed":False}; write_json(gd/"COMPLETED_TRAINING.json",rec); run_records.append(rec)
   del g; torch.cuda.empty_cache()
   for arm in ("R_STATIC","R_ATTN"):
    rd=args.output_dir/"runs"/f"{origin}__{arm}__s{seed}"; rd.mkdir(); mature=load_g_checkpoint(arch,ordered_module,factorized_module,dims,device,dtype,origin,seed,gcp)
    r=arch.build_residual_suffix_from_mature_g(arm,mature_g_suffix=mature,branch_seed=derived_seed("P1_PHASE2R_RESIDUAL_BRANCH",origin,seed),device=device,dtype=dtype)
    exp=arch.EXPECTED_PARAMETER_COUNTS[arm]; trainable=[p for p in r.parameters() if p.requires_grad]
    if arch.count_parameters(r)!=int(exp["total_owned"]) or sum(p.numel() for p in trainable)!=int(exp["trainable_stage"]): raise RuntimeError(f"{arm} parameter count/scope changed")
    if any(p.requires_grad for p in r.gru_encoder.parameters()) or any(p.requires_grad for p in r.factorized_readout.parameters()): raise RuntimeError("mature G/readout not frozen in residual stage")
    rt=train_fixed(suffix=r,trainable=trainable,arm=arm,origin=origin,seed=seed,train_graphs=spec["train"],schedule=schedule,epochs=RESIDUAL_EPOCHS,p2b=p2b,mods=mods,root=root,device=device,training_seed=derived_seed("P1_PHASE2R_RESIDUAL_TRAIN_RNG",origin,seed),run_dir=rd,static_sha=args.expected_static_contract_sha256,exec_sha=args.expected_execution_contract_sha256,stage="frozen_mature_G_e9_residual_to_fixed_e4")
    rcp=Path(rt["checkpoint"]); checkpoints[(origin,seed,arm)]=rcp
    rec={"status":"COMPLETED_TRAINING_NO_OUTER_METRIC","origin":origin,"seed":seed,"arm":arm,"parameter_counts":exp,"mature_G_checkpoint_sha256":sha256_file(gcp),**rt,"graph_44_plus_access":False,"held_forward_metric_computed":False}; write_json(rd/"COMPLETED_TRAINING.json",rec); run_records.append(rec)
    del r,mature; torch.cuda.empty_cache()
 if len(run_records)!=18: raise RuntimeError("expected all 18 fixed checkpoints before outer evaluation")
 training_manifest=args.output_dir/"ALL_TRAINING_COMPLETE_BEFORE_OUTER_METRICS.json"; write_json(training_manifest,{"status":"PASS","run_count":18,"runs":run_records,"held_forward_metric_computed":False,"graph_44_plus_access":False})
 print("ALL 18 TRAINING CHECKPOINTS COMPLETE — opening frozen held-forward endpoint evaluation now",flush=True)
 # Stage C: fixed evaluation only.
 metrics={a:{o:{} for o in ORIGINS} for a in ("G","R_STATIC","R_ATTN")}; gate_audits={}
 for origin,spec in ORIGINS.items():
  for seed in SEEDS:
   gcp=checkpoints[(origin,seed,"G")]; g=load_g_checkpoint(arch,ordered_module,factorized_module,dims,device,dtype,origin,seed,gcp)
   ge=evaluate(common=common,mods=mods,p2b=p2b,suffix=g,root=root,seed=seed,graphs=spec["validation"],device=device,arm="G",origin=origin)
   metrics["G"][origin][str(seed)]=ge
   rs=load_residual_checkpoint(arch,"R_STATIC",ordered_module,factorized_module,dims,device,dtype,origin,seed,gcp,checkpoints[(origin,seed,"R_STATIC")])
   rse=evaluate(common=common,mods=mods,p2b=p2b,suffix=rs,root=root,seed=seed,graphs=spec["validation"],device=device,arm="R_STATIC",origin=origin)
   metrics["R_STATIC"][origin][str(seed)]=rse
   ra=load_residual_checkpoint(arch,"R_ATTN",ordered_module,factorized_module,dims,device,dtype,origin,seed,gcp,checkpoints[(origin,seed,"R_ATTN")])
   rae=evaluate(common=common,mods=mods,p2b=p2b,suffix=ra,root=root,seed=seed,graphs=spec["validation"],device=device,arm="R_ATTN",origin=origin)
   rae["interventions"]={}
   for intervention in INTERVENTIONS:
    rae["interventions"][intervention]=evaluate(common=common,mods=mods,p2b=p2b,suffix=ra,root=root,seed=seed,graphs=spec["validation"],device=device,arm="R_ATTN",origin=origin,intervention=intervention)
   gate=assert_gateoff_exact(p2b=p2b,attn=ra,g=g,root=root,seed=seed,graphs=spec["validation"],device=device)
   if rae["interventions"]["gate_off"]["mean_macro_spearman"]!=ge["mean_macro_spearman"]: raise RuntimeError("gate-off endpoint metric differs from exact G")
   gate_audits[f"{origin}:s{seed}"]=gate; metrics["R_ATTN"][origin][str(seed)]=rae
   del g,rs,ra; torch.cuda.empty_cache()
 metrics_path=args.output_dir/"PHASE2D_OUTER_METRICS.json"; write_json(metrics_path,metrics)
 decision=adj.adjudicate(metrics); decision.update({"static_contract_sha256":args.expected_static_contract_sha256,"execution_contract_sha256":args.expected_execution_contract_sha256,"metrics_sha256":sha256_file(metrics_path),"graphs_32_43_used_for_held_forward_evaluation":True,"graph_44_plus_access":False,"deepsets_used":False})
 decision_path=args.output_dir/"PHASE2D_OUTER_ADJUDICATION.json"; write_json(decision_path,decision)
 report={"schema_version":"p1-phase2d-outer-development-report-v1","status":"COMPLETED","static_contract_sha256":args.expected_static_contract_sha256,"execution_contract_sha256":args.expected_execution_contract_sha256,"determinism":determinism,"cache_integrity":cache_audit,"all_training_complete_before_outer_metrics_sha256":sha256_file(training_manifest),"gateoff_exact_audits":gate_audits,"metrics_sha256":sha256_file(metrics_path),"adjudication_sha256":sha256_file(decision_path),"primary":decision["primary"],"attention_specific_secondary":decision["attention_specific_secondary"],"same_checkpoint_interventions":decision["same_checkpoint_interventions"],"safety":{"maximum_graph_accessed":43,"graph_44_plus_access":False,"deepsets_used":False,"architecture_modified_after_development":False,"endpoint_selection":False,"new_candidate_introduced":False,"historical_p1_test_access":False}}
 rp=args.output_dir/"PHASE2D_OUTER_REPORT.json"; write_json(rp,report)
 print("\nPHASE 2D COMPLETE")
 print(f"primary: {decision['primary']['decision']} | delta_all={decision['primary']['overall_mean']:+.9f}")
 print("origin deltas: "+" | ".join(f"{o}={decision['primary']['origin_means'][o]:+.9f}" for o in ORIGINS))
 print(f"attention-specific secondary: {decision['attention_specific_secondary']['decision']} | M_all={decision['attention_specific_secondary']['overall_mean']:+.9f}")
 print("graph 44+ access: NO | DeepSets: NO | endpoint selection: NO")
 print(f"report: {rp}")
 return 0

if __name__=="__main__": raise SystemExit(main())

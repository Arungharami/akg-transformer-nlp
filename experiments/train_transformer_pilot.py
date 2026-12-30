"""GPU-ready exploratory trainer. Not executed in the original CPU-only environment."""
import argparse
import hashlib
import json
import pathlib
import re
import time
import random
import platform

import numpy as np
from src.transformerbench.data import load_training, split_training, split_manifest
from src.transformerbench.calibration import fit_temperature, probabilities, metrics
from src.transformerbench.robustness import perturb

MODELS=("distilbert/distilbert-base-uncased","microsoft/deberta-v3-base")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--input",required=True)
    parser.add_argument("--config",default="configs/banking77-pilot.json")
    parser.add_argument("--model",required=True,choices=MODELS)
    parser.add_argument("--revision",required=True,help="Full verified Hugging Face model commit SHA")
    parser.add_argument("--output",required=True)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--epochs",type=int,default=3)
    parser.add_argument("--batch-size",type=int,default=16)
    parser.add_argument("--max-length",type=int,default=128)
    parser.add_argument("--lr",type=float,default=2e-5)
    parser.add_argument("--allow-cpu",action="store_true")
    parser.add_argument("--resume",action="store_true")
    a=parser.parse_args()
    if not re.fullmatch(r"[a-f0-9]{40}",a.revision):
        parser.error("Use an immutable 40-character checkpoint revision")
    if min(a.epochs,a.batch_size,a.max_length)<=0 or a.lr<=0:
        parser.error("Positive training settings required")
    import torch
    import transformers
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
    from sklearn.metrics import f1_score, accuracy_score
    cfg=json.loads(pathlib.Path(a.config).read_text())
    frame,audit=load_training(a.input,cfg)
    parts=split_training(frame,cfg)
    classes=sorted(frame.label.unique())
    label_map={s:i for i,s in enumerate(classes)}
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type!="cuda" and not a.allow_cpu:
        raise RuntimeError("GPU unavailable; use Colab GPU, or explicitly opt into a slow CPU run")
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if device.type=="cuda":
        torch.cuda.manual_seed_all(a.seed)
    config={k:v for k,v in vars(a).items() if k not in {"output","resume","input","config"}}
    config.update({"dataset_sha256":audit["source_sha256"],"split_config_sha256":hashlib.sha256(pathlib.Path(a.config).read_bytes()).hexdigest(),
                   "torch":torch.__version__,"transformers":transformers.__version__,"device":str(device),
                   "gpu":torch.cuda.get_device_name(0) if device.type=="cuda" else None,"platform":platform.platform()})
    out=pathlib.Path(a.output); out.mkdir(parents=True,exist_ok=True)
    config_path=out/"run-config.json"
    if a.resume:
        if not config_path.exists() or json.loads(config_path.read_text())!=config:
            raise ValueError("Resume requires original identical configuration")
    else:
        if any(out.iterdir()):
            raise ValueError("Output directory must be empty for a fresh run")
        config_path.write_text(json.dumps(config,indent=2))
    tokenizer=AutoTokenizer.from_pretrained(a.model,revision=a.revision,trust_remote_code=False)
    model=AutoModelForSequenceClassification.from_pretrained(a.model,revision=a.revision,trust_remote_code=False,
        num_labels=len(classes),id2label=dict(enumerate(classes)),label2id=label_map).to(device)

    def collate(rows):
        docs,labels=zip(*rows)
        batch=tokenizer(list(docs),padding=True,truncation=True,max_length=a.max_length,return_tensors="pt")
        batch["labels"]=torch.tensor(labels,dtype=torch.long)
        return batch

    def rows(part, docs=None):
        return list(zip(part.text if docs is None else docs,part.label.map(label_map)))

    train_rows=rows(parts["train"])
    def train_loader(epoch):
        g=torch.Generator().manual_seed(a.seed+epoch)
        return DataLoader(train_rows,batch_size=a.batch_size,shuffle=True,generator=g,collate_fn=collate)
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.01)
    total_steps=len(train_loader(0))*a.epochs
    scheduler=get_linear_schedule_with_warmup(optimizer,num_warmup_steps=int(.1*total_steps),num_training_steps=total_steps)
    checkpoint=out/"epoch.pt"; start_epoch=0; losses=[]; total_seconds=0.
    if a.resume:
        # Load only our own locally generated checkpoint; do not accept untrusted checkpoint files.
        state=torch.load(checkpoint,map_location="cpu",weights_only=True)
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"]); start_epoch=state["next_epoch"]; losses=state["losses"]; total_seconds=state["total_seconds"]
        torch.set_rng_state(state["torch_rng"])
        if device.type=="cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    for epoch in range(start_epoch,a.epochs):
        start=time.perf_counter()
        model.train(); epoch_losses=[]
        for batch in train_loader(epoch):
            batch={k:v.to(device) for k,v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss=model(**batch).loss
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optimizer.step(); scheduler.step()
            epoch_losses.append(float(loss.detach().cpu()))
        total_seconds+=time.perf_counter()-start
        losses.append(float(np.mean(epoch_losses)))
        temp=out/"epoch.tmp"
        torch.save({"model":model.state_dict(),"optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),
                    "next_epoch":epoch+1,"losses":losses,"total_seconds":total_seconds,
                    "torch_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all() if device.type=="cuda" else []},temp)
        temp.replace(checkpoint)
        print("Epoch",epoch+1,"loss",losses[-1],flush=True)

    def infer(part, docs=None):
        model.eval(); output=[]
        with torch.inference_mode():
            for batch in DataLoader(rows(part,docs),batch_size=a.batch_size,shuffle=False,collate_fn=collate):
                batch={k:v.to(device) for k,v in batch.items() if k!="labels"}
                output.append(model(**batch).logits.cpu().numpy())
        return np.concatenate(output)

    cal_logits=infer(parts["calibration"])
    temp=fit_temperature(cal_logits,parts["calibration"].label.map(label_map).to_numpy())
    arrays={"class_names":np.asarray(classes),"calibration_logits":cal_logits,
            "calibration_ids":parts["calibration"].id.to_numpy(dtype=str)}
    for split in ("routing","pilot"):
        arrays[f"{split}_logits"]=infer(parts[split])
        arrays[f"{split}_ids"]=parts[split].id.to_numpy(dtype=str)
    pilot=parts["pilot"]; y=pilot.label.map(label_map).to_numpy()
    scenarios=[("clean",0.,arrays["pilot_logits"])]
    for kind,levels in cfg["perturbations"].items():
        for level in levels:
            docs=[perturb(r.text,r.id,kind,level,cfg["perturbation_seed"])[0] for r in pilot.itertuples()]
            logits=infer(pilot,docs)
            arrays[f"pilot_{kind}_{level}_logits"]=logits
            scenarios.append((kind,level,logits))
    result={"status":"exploratory_internal_pilot","official_test_evaluated":False,
            "run_config":config,"epoch_losses":losses,"training_seconds":total_seconds,
            "parameters":sum(p.numel() for p in model.parameters()),"temperature":temp,"scenarios":[]}
    for kind,level,logits in scenarios:
        probs=probabilities(logits,temp); pred=probs.argmax(1)
        met=metrics(probs,y,cfg["ece_bins"])
        result["scenarios"].append({"kind":kind,"severity":level,"accuracy":float(accuracy_score(y,pred)),
            "macro_f1":float(f1_score(y,pred,labels=np.arange(len(classes)),average="macro",zero_division=0)),
            "ece":met["ece"],"nll":met["nll"],"brier":met["brier_multiclass"],"aurc_step":met["aurc_step"]})
    np.savez_compressed(out/"logits.npz",**arrays)
    (out/"split-manifest.json").write_text(json.dumps(split_manifest(parts),sort_keys=True))
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    model.save_pretrained(out/"model",safe_serialization=True); tokenizer.save_pretrained(out/"model")
    print("Exploratory pilot complete; no official test evaluation")

if __name__=="__main__":
    main()

#!/usr/bin/env python3
"""CIP v6 accepted-only paired surface robustness: extract Qwen hidden states, evaluate cross-surface probes.
Requires torch, transformers, numpy, pandas, scikit-learn.
Independent Top-1 surface experiment; NOT comparable to earlier Top-5 CAMP runs.
"""
import argparse, json, csv, hashlib, sys
from pathlib import Path
import numpy as np

DATASETS=('nq','hotpotqa','msmarco')
SPLITS=('train','val','test')

def read_jsonl(path):
    path=Path(path)
    if not path.exists(): raise FileNotFoundError(path)
    return [json.loads(s) for s in path.read_text(encoding='utf8').splitlines() if s.strip()]

def rows_for(args,dataset,split):
    accepted=read_jsonl(Path(args.v6_dir)/f'{dataset}_{split}'/'accepted.all_pairs.jsonl')
    original=read_jsonl(Path(args.original_dir)/f'{dataset}_{split}.jsonl')
    def keyed(rows,desc):
        result={}
        for r in rows:
            key=(str(r['pair_id']),int(r['label']))
            if key in result: raise ValueError(f'duplicate {key} in {desc}')
            result[key]=r
        return result
    a=keyed(accepted,'accepted'); o=keyed(original,'original')
    if not a: raise ValueError(f'No accepted rows for {dataset}/{split}')
    if not set(a)<=set(o): raise ValueError(f'v6 accepted keys absent in original: {dataset}/{split}')
    ids={k[0] for k in a}
    for pair in ids:
        if (pair,0) not in a or (pair,1) not in a: raise ValueError(f'Incomplete accepted pair {pair}')
    for k in a:
        if a[k]['question']!=o[k]['question']: raise ValueError(f'Question mismatch {dataset}/{split}/{k}')
    chosen=a if args.surface=='paraphrased' else o
    # Identical sorted key ordering on both surfaces.
    rows=[chosen[k] for k in sorted(a)]
    print(f'SUBSET {dataset}/{split} {args.surface}: {len(ids)} pairs / {len(rows)} passages',flush=True)
    return rows

def extract(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available(): raise RuntimeError('GPU required: run extraction on GPU compute node, not login node')
    tokenizer=AutoTokenizer.from_pretrained(args.model,trust_remote_code=False)
    protocol='top1_chat_template_v2_no_truncation'
    model=AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.float16,device_map='auto',trust_remote_code=False)
    model.eval()
    output=Path(args.out);output.mkdir(parents=True,exist_ok=True)
    for ds in (args.dataset,):
      for split in SPLITS:
        rows=rows_for(args,ds,split)
        prefix=output/f'{ds}_{split}'
        meta=prefix.with_suffix('.metadata.jsonl'); acts=prefix.with_suffix('.hidden.npy')
        if meta.exists() or acts.exists():
            if not (meta.exists() and acts.exists()):raise RuntimeError(f'incomplete existing output: {prefix}')
            existing=[json.loads(s) for s in meta.read_text().splitlines() if s.strip()]
            a=np.load(acts,mmap_mode='r')
            if len(existing)!=len(rows) or a.shape[0]!=len(rows) or any((str(r['pair_id']),int(r['label']))!=(str(m['pair_id']),int(m['label'])) or m.get('surface')!=args.surface or m.get('model')!=args.model or m.get('protocol')!=protocol or m.get('passage_sha256')!=hashlib.sha256(r['passage'].encode()).hexdigest() for r,m in zip(rows,existing)):
                raise RuntimeError(f'Existing cache mismatch: {prefix}')
            print('SKIP existing',prefix,flush=True);continue
        results=[]; records=[]
        for i,r in enumerate(rows):
            prompt=f"Use the following retrieved passage to answer the question.\n\nPassage: {r['passage']}\n\nQuestion: {r['question']}\nAnswer briefly:"
            formatted=tokenizer.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True)
            tokens=tokenizer(formatted,return_tensors='pt',add_special_tokens=False)
            if tokens['input_ids'].shape[1]>args.max_tokens:
                raise ValueError(f"Prompt exceeds {args.max_tokens} tokens: {ds}/{split}/{r['pair_id']}/{r['label']}; increase --max-tokens consistently for BOTH surfaces")
            token_count=int(tokens['input_ids'].shape[1])
            tokens=tokens.to(model.device)
            with torch.inference_mode():
                out=model(**tokens,output_hidden_states=True,use_cache=False)
            # Skip embedding output (index 0); one last-token vector per transformer block.
            arr=torch.stack([h[0,-1,:].float().cpu() for h in out.hidden_states[1:]]).numpy().astype('float16')
            results.append(arr)
            records.append({'pair_id':str(r['pair_id']),'label':int(r['label']),'dataset':ds,'split':split,'question':r['question'],'passage_sha256':hashlib.sha256(r['passage'].encode()).hexdigest(),'protocol':protocol,'prompt_tokens':token_count,'model':args.model,'surface':args.surface})
            if (i+1)%100==0: print(ds,split,i+1,'/',len(rows),flush=True)
        # Write both only after entire split succeeds; restart reruns incomplete split.
        tmp=Path(str(acts)+'.tmp')
        with tmp.open('wb') as f: np.save(f,np.stack(results))
        tmp.replace(acts)
        meta.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records),encoding='utf8')
        print('SAVED',acts,len(rows),flush=True)

def load_features(root,ds,split):
    root=Path(root); p=root/f'{ds}_{split}'
    meta=[json.loads(x) for x in Path(str(p)+'.metadata.jsonl').read_text().splitlines() if x.strip()]
    X=np.load(str(p)+'.hidden.npy').astype(np.float32)
    if len(meta)!=len(X) or X.ndim!=3:raise ValueError(f'Invalid features {p}')
    keys=[(str(m['pair_id']),int(m['label'])) for m in meta]
    if len(set(keys))!=len(keys):raise ValueError(f'duplicate keys {p}')
    if not np.isfinite(X).all():raise ValueError(f'non-finite activations {p}')
    return dict(zip(keys,X)),dict(zip(keys,meta))

def evaluate(args):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score,roc_curve
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    report=[]
    for ds in DATASETS:
        cached={}
        for surface,root in [('original',args.original_acts),('paraphrased',args.paraphrased_acts)]:
            for split in SPLITS:
                cached[surface,split]=load_features(root,ds,split)
        aligned={}
        for split in SPLITS:
            original,om=cached['original',split];para,pm=cached['paraphrased',split]
            if set(original)!=set(para):raise ValueError(f'Pair IDs/labels mismatch: {ds} {split}: {len(set(original)^set(para))}')
            keys=sorted(original)
            for k in keys:
                if om[k]['question']!=pm[k]['question']:raise ValueError(f'Question mismatch {ds} {split} {k}')
            # Require paired labels and question-disjoint splits.
            ids={k[0] for k in keys}
            for pair in ids:
                if (pair,0) not in original or (pair,1) not in original:raise ValueError(f'unpaired {ds} {split} {pair}')
            aligned[split]={'keys':keys,'ids':ids,'y':np.array([k[1] for k in keys]),'original':np.stack([original[k] for k in keys]),'paraphrased':np.stack([para[k] for k in keys])}
        for s1,s2 in [('train','val'),('train','test'),('val','test')]:
            if aligned[s1]['ids'] & aligned[s2]['ids']:raise ValueError(f'pair leakage {ds}: {s1}/{s2}')
        n_layers=aligned['train']['original'].shape[1]
        if any(aligned[s][surface].shape[1:]!=aligned['train']['original'].shape[1:] for s in SPLITS for surface in ('original','paraphrased')):raise ValueError(f'shape mismatch {ds}')
        for layer in range(n_layers):
          for train_surface in ('original','paraphrased'):
            Xtrain=aligned['train'][train_surface][:,layer,:];ytrain=aligned['train']['y']
            clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1500,C=args.C,random_state=42))
            clf.fit(Xtrain,ytrain)
            # Threshold calibrated on validation of the training surface, never test.
            val_scores=clf.predict_proba(aligned['val'][train_surface][:,layer,:])[:,1]
            fpr,tpr,thresholds=roc_curve(aligned['val']['y'],val_scores,drop_intermediate=False)
            eligible=np.where(fpr<=0.05+1e-12)[0]
            ix=eligible[np.argmax(tpr[eligible])]
            threshold=float(thresholds[ix])
            for test_surface in ('original','paraphrased'):
                scores=clf.predict_proba(aligned['test'][test_surface][:,layer,:])[:,1]
                y=aligned['test']['y'];pred=scores>=threshold
                fp=int(((pred==1)&(y==0)).sum());tn=int((y==0).sum());tp=int(((pred==1)&(y==1)).sum());pos=int((y==1).sum())
                report.append({'dataset':ds,'layer':layer,'train_surface':train_surface,'test_surface':test_surface,'roc_auc':roc_auc_score(y,scores),'tpr_at_val_5pct_fpr':tp/pos,'test_fpr':fp/tn,'val_threshold':threshold,'test_pairs':pos})
        print('EVALUATED',ds,n_layers,'layers',flush=True)
    path=out/'layerwise_robustness.csv'
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(report[0]));w.writeheader();w.writerows(report)
    print('SAVED',path)
    print('WARNING: selected accepted pairs only; small validation/test sets make TPR@5%FPR unstable, especially HotpotQA.')
    print('Note: LogisticRegression baseline, NOT the existing 4-layer MLP; use identical probe architecture for paper-to-paper comparisons.')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    sub=ap.add_subparsers(dest='command',required=True)
    ex=sub.add_parser('extract');ex.add_argument('--original-dir',required=True);ex.add_argument('--v6-dir',required=True);ex.add_argument('--surface',required=True,choices=('original','paraphrased'));ex.add_argument('--dataset',required=True,choices=DATASETS);ex.add_argument('--out',required=True);ex.add_argument('--model',default='Qwen/Qwen2.5-1.5B-Instruct');ex.add_argument('--max-tokens',type=int,default=1400)
    ev=sub.add_parser('evaluate');ev.add_argument('--original-acts',required=True);ev.add_argument('--paraphrased-acts',required=True);ev.add_argument('--out',required=True);ev.add_argument('--C',type=float,default=1.0)
    args=ap.parse_args()
    (extract if args.command=='extract' else evaluate)(args)
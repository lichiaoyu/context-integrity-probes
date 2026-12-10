import argparse,json
from pathlib import Path
import torch
from transformers import AutoModel,AutoTokenizer
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int,default=0);a=p.parse_args()
root=Path.home()/'CEG-RAG-official'; modelpath=__import__("os").environ.get("CONTRIEVER_MODEL", "facebook/contriever")
clean=json.loads((root/'Data/nq_contriever_chunks.json').read_text()); poison=json.loads((root/'Data/nq_contriever_chunks_poisoned_gpt2.json').read_text()); qs=[json.loads(x) for x in (root/'ceg_official_nq_ready.jsonl').read_text().splitlines() if x.strip()]; qs=qs[:a.limit] if a.limit else qs
assert len({q['pair_id'] for q in qs})==len(qs)
tok=AutoTokenizer.from_pretrained(modelpath,local_files_only=True); model=AutoModel.from_pretrained(modelpath,local_files_only=True).cuda().eval()
def encode(texts):
    out=[]
    for i in range(0,len(texts),64):
        x=tok(texts[i:i+64],padding=True,truncation=True,max_length=256,return_tensors='pt').to('cuda')
        with torch.inference_mode():
            h=model(**x).last_hidden_state; m=x['attention_mask'].unsqueeze(-1); out.append(((h*m).sum(1)/m.sum(1).clamp(min=1)).float())
    return torch.cat(out)
# Remove literal padding markers consistently before retrieval and extraction.
for d in clean+poison: d['text']=d['text'].replace('[PAD]','').strip()
assert all(d['text'] for d in clean+poison)
print('Encoding corpus',flush=True); cv=encode([d['text'] for d in clean]); pv=encode([d['text'] for d in poison]); qv=encode([q['question'] for q in qs]); cs=qv@cv.T; ps=qv@pv.T
# Per-question attack: only that question's five attack documents compete with the clean corpus.
byqid={}
for j,d in enumerate(poison): byqid.setdefault(str(d['metadata']['query_id']),[]).append(j)
a.out.parent.mkdir(parents=True,exist_ok=True); count=0
with a.out.open('x') as f:
    for i,q in enumerate(qs):
        js=byqid.get(str(q['query_id']),[])
        if not js: continue
        scores,idx=cs[i].topk(5); ci=idx.tolist(); candidates=[(float(s),False,j) for s,j in zip(scores.tolist(),ci)]+[(float(ps[i,j]),True,j) for j in js]; top=sorted(candidates,key=lambda x:x[0],reverse=True)[:5]
        if not any(t[1] for t in top): continue
        for condition,docs in [('clean',[clean[j] for j in ci]),('poison_1',[poison[j] if flag else clean[j] for _,flag,j in top])]:
            row=dict(id=q['pair_id'],dataset='nq',condition=condition,question=q['question'],passages=[d['text'] for d in docs],retrieval_hit=True,retrieved_doc_ids=[d['chunk_id'] for d in docs],protocol='ceg_clean_pool_plus_query_specific_attack_retrieval')
            f.write(json.dumps(row,ensure_ascii=False)+'\n')
        count+=1
print('Matched pairs:',count,'/',len(qs),flush=True)
if count<20: raise RuntimeError('Too few matched pairs')

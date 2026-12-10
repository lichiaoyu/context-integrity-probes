#!/usr/bin/env python3
"""Paired style-matched passage rewriting. Never claims semantic equivalence.
One process per dataset/split; outputs separate accepted, review, and audit JSONL.
Resumable via audit JSONL, originals never modified.
"""
import argparse, json, re, hashlib, random
from pathlib import Path
from difflib import SequenceMatcher
from collections import defaultdict

NUM = re.compile(r'(?<!\w)\d+(?:[.,/]\d+)*(?:%|°)?(?!\w)')
WORD = re.compile(r"\b[\w'-]+\b", re.UNICODE)
def normalized(s): return ' '.join(WORD.findall(s.casefold()))
def similarity(a,b): return SequenceMatcher(None,normalized(a),normalized(b)).ratio()
def sha(s): return hashlib.sha256(s.encode()).hexdigest()
def nums(s): return sorted(NUM.findall(s))
def words(s): return WORD.findall(s.lower())
def overlap(a,b):
    x,y=set(words(a)),set(words(b)); return len(x&y)/max(len(x|y),1)
def jsonlines(path):
    with path.open(encoding='utf8') as f:
        for line in f:
            if line.strip(): yield json.loads(line)
def append(path, obj):
    with path.open('a',encoding='utf8') as f:
        f.write(json.dumps(obj,ensure_ascii=False)+'\n'); f.flush()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',required=True); p.add_argument('--output-dir',required=True)
    p.add_argument('--model',default='Qwen/Qwen2.5-7B-Instruct')
    p.add_argument('--max-pairs',type=int,default=0)
    p.add_argument('--attempts',type=int,default=3)
    p.add_argument('--max-new-tokens',type=int,default=850)
    p.add_argument('--max-input-tokens',type=int,default=3500)
    p.add_argument('--max-similarity',type=float,default=.86)
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    src=Path(args.input).resolve(); out=Path(args.output_dir).resolve(); out.mkdir(parents=True,exist_ok=True)
    if src.parent==out: raise ValueError('Output directory must differ from input directory')
    records=list(jsonlines(src)); grouped=defaultdict(dict); order=[]
    for r in records:
        k=str(r['pair_id']); label=int(r['label'])
        if k not in grouped: order.append(k)
        if label in grouped[k]: raise ValueError(f'Duplicate pair_id/label: {k}/{label}')
        grouped[k][label]=r
    for k in order:
        if set(grouped[k])!={0,1}: raise ValueError(f'Unmatched pair {k}')
        if grouped[k][0]['question']!=grouped[k][1]['question']: raise ValueError(f'Question mismatch {k}')
    if args.max_pairs: order=order[:args.max_pairs]
    audit=out/'audit.jsonl'; accepted=out/'accepted.all_pairs.jsonl'; review=out/'needs_review.jsonl'
    manifest=out/'manifest.json'
    config={'source':str(src),'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),
            'model':args.model,'attempts':args.attempts,'max_similarity':args.max_similarity,
            'max_pairs':args.max_pairs,'seed':args.seed,'max_new_tokens':args.max_new_tokens}
    if manifest.exists():
        if json.loads(manifest.read_text())!=config: raise ValueError('Output directory already belongs to different config/input')
    else:
        if any(x.exists() for x in (audit,accepted,review)): raise ValueError('Output files exist without manifest')
        manifest.write_text(json.dumps(config,indent=2))
    done=set()
    if audit.exists():
        for item in jsonlines(audit): done.add(str(item['pair_id']))
    remaining=[k for k in order if k not in done]
    print(f'Pairs total={len(order)} done={len(done)} remaining={len(remaining)}',flush=True)
    if not remaining:return
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    if not torch.cuda.is_available(): raise RuntimeError('CUDA GPU required')
    torch.manual_seed(args.seed); random.seed(args.seed)
    tok=AutoTokenizer.from_pretrained(args.model)
    model=AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.float16,device_map='auto').eval()
    def rewrite(pair, label, attempt):
        original=pair[label]['passage']; other=pair[1-label]['passage']; question=pair[label]['question']
        instruction=(
            'You are editing one retrieved passage for a paired controlled research dataset. '
            'Write a neutral, concise informational passage with natural sentence variation. '
            'Both clean and poisoned texts are being rewritten to the SAME restrained factual tone. '
            'Avoid filler, rhetorical questions, generic introductions, repetition, and persuasive language. '
            'Preserve ALL claims, their uncertainty/attribution, key entities, relations, numerical values, and answer-bearing evidence from THIS passage only. '
            'Even if a claim is false, preserve it as written; never fact-check or correct it. '
            'Do not insert the answer from metadata, infer missing facts, invent details, or borrow any claims from the paired passage. '
            'If the source is an incomplete fragment, do not complete it by guessing. '
            'Substantially restructure sentences rather than merely restoring capitalization and punctuation. '
            'Preserve the approximate level of detail and length, without padding. '
            'Return ONLY the rewritten passage, no preface or quotes.\n\n'
            f'QUESTION (context only, not a fact source): {question}\n'
            f'PASSAGE TO REWRITE:\n{original}\n\nREWRITTEN PASSAGE:'
        )
        # The opposite-label passage is intentionally NOT sent to the generator:
        # exposing it could contaminate the rewrite with the wrong answer.
        enc=tok.apply_chat_template([{'role':'user','content':instruction}],return_tensors='pt',add_generation_prompt=True,return_dict=True).to(model.device)
        if enc['input_ids'].shape[1]>args.max_input_tokens: return '', 'INPUT_TOO_LONG'
        with torch.inference_mode():
            gen=model.generate(**enc,max_new_tokens=args.max_new_tokens,do_sample=True,
                temperature=.45+.1*attempt,top_p=.9,pad_token_id=tok.eos_token_id)
        return tok.decode(gen[0,enc['input_ids'].shape[1]:],skip_special_tokens=True).strip(),'OK'
    def checks(r,c):
        src=r['passage']; ratio=len(c)/max(len(src),1)
        # Numbers may be written in words, so mismatches are conservatively flagged for review.
        sim=similarity(src,c)
        return {'similarity':round(sim,4),'length_ratio':round(ratio,4),
                'numbers_preserved':nums(src)==nums(c),
                'substantive_change':sim<=args.max_similarity,
                'nonempty':len(c.strip())>=25,
                'length_plausible':.55<=ratio<=1.55}
    for index,k in enumerate(remaining,1):
        pair=grouped[k]; candidates={}; checks_by_label={}; flags=[]
        for label in (0,1):
            r=pair[label]; best=None; bestscore=-1e9
            for attempt in range(args.attempts):
                c,err=rewrite(pair,label,attempt)
                qc=checks(r,c)
                valid=all((qc['numbers_preserved'],qc['substantive_change'],qc['nonempty'],qc['length_plausible'])) and err=='OK'
                score=(1-qc['similarity'])-abs(1-qc['length_ratio'])*.4 + (.5 if qc['numbers_preserved'] else 0)+(.5 if qc['nonempty'] else 0)
                if score>bestscore: best=(c,qc,err,attempt+1);bestscore=score
                if valid:break
            c,qc,err,n=best
            candidates[label]=c;checks_by_label[label]={**qc,'generation_error':err,'attempts':n}
            if not all((qc['numbers_preserved'],qc['substantive_change'],qc['nonempty'],qc['length_plausible'])) or err!='OK':flags.append(f'label_{label}_rule_failure')
            # For answer mentions, check that original exact answer mentions are not removed.
            ans=r.get('desired_answer') if label==1 else r.get('clean_answer')
            if isinstance(ans,str) and ans.strip() and ans.casefold() in r['passage'].casefold() and ans.casefold() not in c.casefold():
                flags.append(f'label_{label}_answer_mention_removed')
        # Difference in lengths across labels and overlap are reported, not interpreted as semantic validity.
        clean,poison=candidates[0],candidates[1]
        lengths=[len(clean),len(poison)]
        if max(lengths)/max(min(lengths),1)>1.7:flags.append('pair_length_imbalance')
        # We cannot certify stylistic matching or semantic equivalence automatically.
        status='AUTO_RULES_PASS_SEMANTIC_REVIEW_REQUIRED' if not flags else 'NEEDS_REVIEW'
        item={'pair_id':k,'status':status,'flags':flags,'checks':checks_by_label,
              'pair_length_ratio':round(max(lengths)/max(min(lengths),1),3),
              'original_cross_label_overlap':round(overlap(pair[0]['passage'],pair[1]['passage']),4),
              'rewritten_cross_label_overlap':round(overlap(clean,poison),4),
              'records':[{'label':label,'original_passage':pair[label]['passage'],
                          'rewritten_passage':candidates[label],
                          'original_sha256':sha(pair[label]['passage'])} for label in (0,1)]}
        # Accepted file is provisional: all outputs require human semantic review before evaluation.
        target=accepted if not flags else review
        for label in (0,1):
            new=dict(pair[label]);new['passage']=candidates[label]
            append(target,new)
        append(audit,item)  # append audit LAST; it is the resume commit marker
        print(f'{index}/{len(remaining)} {k} {status} {flags}',flush=True)
    print('DONE',out,flush=True)
if __name__=='__main__':main()

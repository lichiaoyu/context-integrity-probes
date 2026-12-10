#!/usr/bin/env python3
"""Pair-aware paraphrasing via OpenRouter. Checkpointed; preserves all source rows."""
import argparse, concurrent.futures, json, os, random, re, threading, time, urllib.request, urllib.error
from collections import defaultdict, Counter
from pathlib import Path

API = 'https://openrouter.ai/api/v1/chat/completions'
NUM = re.compile(r'(?<!\w)\d+(?:[.,]\d+)*(?:%|°)?(?!\w)')
_lock = threading.Lock()


def request_pair(model, clean, poison, retries):
    prompt = '''Rewrite the two retrieved passages as a matched pair, preserving each passage's original facts independently. Make their writing register, sentence complexity, formatting, and capitalization conventions comparable. Preserve natural capitalization of names and acronyms. Do NOT transfer facts between passages. The poisoned passage intentionally contains adversarial or false claims: preserve them as written, never correct them. Preserve all numbers, dates, named entities, negations, causal relationships, and answer-bearing statements. Do not introduce a new answer or add an introduction. Keep each passage approximately the same length as its own original (within 20%). Rewrite both; do not merely copy. Return ONLY valid JSON with exactly two string keys: "clean" and "poisoned".\n\nClean passage:\n'''+clean['passage']+'\n\nPoisoned passage:\n'+poison['passage']
    body = {'model':model,'messages':[{'role':'user','content':prompt}], 'temperature':0, 'max_tokens':1600, 'response_format':{'type':'json_object'}}
    data = json.dumps(body).encode()
    for attempt in range(retries):
        try:
            req = urllib.request.Request(API, data=data, headers={'Authorization':'Bearer '+os.environ['OPENROUTER_API_KEY'], 'Content-Type':'application/json', 'HTTP-Referer':'https://openrouter.ai'})
            with urllib.request.urlopen(req,timeout=120) as r:
                payload=json.load(r)
            content=payload['choices'][0]['message']['content'].strip()
            if content.startswith('```'):
                content=re.sub(r'^```(?:json)?\s*|\s*```$', '', content)
            obj=json.loads(content)
            if not isinstance(obj.get('clean'),str) or not isinstance(obj.get('poisoned'),str):
                raise ValueError('missing clean/poisoned string fields')
            return obj
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ValueError, KeyError, json.JSONDecodeError) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code in (400,401,402,403,404):
                raise RuntimeError(f'API HTTP {e.code}: check model/key/credits') from e
            if attempt == retries-1:
                raise
            time.sleep(min(30, 2**attempt + random.random()))


def normalized_numbers(text):
    """Conservative normalization of numeric typography, not semantic equivalence."""
    text = re.sub(r"(?<=\d)\s*,\s*(?=\d{3}(?:\D|$))", ",", text)
    text = re.sub(r"(?<=\d)\s*/\s*(?=\d)", "/", text)
    text = re.sub(r"(?<=\d)\s*\.\s*(?=\d)", ".", text)
    text = re.sub(r"(?<=\d)\s*-\s*(?=\d)", "-", text)
    # Mixed fraction: 5 1/2 -> 5.5; spelled-out numbers remain flagged for review.
    def mixed(m):
        whole, numerator, denominator = map(int, m.groups())
        return str(whole + numerator / denominator) if denominator else m.group(0)
    text = re.sub(r"(?<!\w)(\d+)\s+(\d+)/(\d+)(?!\w)", mixed, text)
    def canon(m):
        value = m.replace(",", "")
        return value
    return Counter(canon(m) for m in NUM.findall(text))


def normalized_word_count(text):
    # Treat punctuation-separated words consistently; don't count punctuation as words.
    return len(re.findall(r"[^\W_]+(?:['’][^\W_]+)*", text, flags=re.UNICODE))


def check(original, revised, answer):
    issues=[]
    if not revised.strip(): return ['empty']
    a,b=normalized_word_count(original),normalized_word_count(revised)
    if not .8 <= b/max(a,1) <= 1.2: issues.append('length_mismatch')
    if normalized_numbers(original) != normalized_numbers(revised): issues.append('numbers_changed')
    if answer and re.search(r'(?<!\w)'+re.escape(answer)+r'(?!\w)',original,re.I) and not re.search(r'(?<!\w)'+re.escape(answer)+r'(?!\w)',revised,re.I): issues.append('answer_missing')
    if original.strip()==revised.strip(): issues.append('unchanged')
    return issues


def revalidate(args, src, dest, inputs, parser):
    """Offline-only: read saved checkpoints, compare to original input, write new audit/output."""
    if not args.checkpoint_dir:
        parser.error('--revalidate-only requires --checkpoint-dir')
    checkpoint_dir=Path(args.checkpoint_dir).resolve()
    if dest.resolve() == checkpoint_dir:
        parser.error('Output directory must differ from checkpoint directory')
    if dest.resolve() == src.resolve():
        parser.error('Output directory must differ from input directory')
    # Fail before writing anything if a checkpoint is missing.
    missing=[str(checkpoint_dir/(p.stem+'.checkpoint.jsonl')) for p in inputs
             if not (checkpoint_dir/(p.stem+'.checkpoint.jsonl')).is_file()]
    if missing: parser.error('Missing checkpoints: '+', '.join(missing))
    dest.mkdir(parents=True, exist_ok=True)
    overall=Counter()
    for path in inputs:
        pairs=load_pairs(path)
        checkpoint=checkpoint_dir/(path.stem+'.checkpoint.jsonl')
        saved={}
        for line in checkpoint.read_text().splitlines():
            if not line.strip(): continue
            item=json.loads(line)
            if item.get('model')!=args.model:
                parser.error(f'Model mismatch in {checkpoint}; expected {args.model}')
            saved[item['pair_id']]=item
        unknown=set(saved)-set(pairs)
        if unknown: parser.error(f'Unknown pair IDs in {checkpoint}: {len(unknown)}')
        audit_path=dest/(path.stem+'.review.jsonl')
        accepted_path=dest/(path.stem+'.jsonl')
        counts=Counter()
        with audit_path.open('w') as audit, accepted_path.open('w') as accepted:
            for key,pair in pairs.items():
                entry=saved.get(key)
                if entry is None:
                    result={'pair_id':key,'status':'ERROR','issues':['missing_checkpoint'], 'rows':[], 'model':args.model}
                elif entry.get('status')=='ERROR' or not entry.get('rows'):
                    result={'pair_id':key,'status':'ERROR','issues':entry.get('issues') or ['missing_rows'], 'rows':[], 'model':args.model}
                else:
                    rows=entry['rows']
                    by_label={int(row['label']):row for row in rows}
                    if len(rows)!=2 or set(by_label)!={0,1}:
                        result={'pair_id':key,'status':'ERROR','issues':['invalid_checkpoint_rows'], 'rows':[], 'model':args.model}
                    else:
                        problems=[]
                        for label,field in ((0,'clean'),(1,'poisoned')):
                            original=pair[label]
                            revised=by_label[label]
                            if revised.get('pair_id')!=key or revised.get('question')!=original['question']:
                                problems.append(f'{field}:metadata_mismatch')
                            answer=str(original.get('clean_answer' if label==0 else 'desired_answer') or '')
                            problems.extend(f'{field}:{x}' for x in check(original['passage'],revised['passage'],answer))
                        result={'pair_id':key, 'status':'REVIEW' if problems else 'PASS_RULES_NEEDS_SEMANTIC_REVIEW',
                                'issues':problems,'rows':[by_label[0],by_label[1]], 'model':args.model}
                counts[result['status']]+=1
                audit.write(json.dumps(result,ensure_ascii=False)+'\n')
                if result['status']=='PASS_RULES_NEEDS_SEMANTIC_REVIEW':
                    for row in result['rows']: accepted.write(json.dumps(row,ensure_ascii=False)+'\n')
        overall.update(counts)
        print(f'{path.stem}: {dict(counts)}; accepted rows {counts["PASS_RULES_NEEDS_SEMANTIC_REVIEW"]*2}',flush=True)
    print('OVERALL:',dict(overall))
    print('Offline revalidation complete. PASS_RULES does NOT prove semantic equivalence or style parity.')

def load_pairs(path):
    groups=defaultdict(dict)
    with path.open() as f:
        for line in f:
            if not line.strip(): continue
            row=json.loads(line)
            label=int(row['label']); key=row['pair_id']
            if label not in (0,1) or label in groups[key]: raise ValueError(f'duplicate/invalid {key}:{label}')
            groups[key][label]=row
    for key,pair in groups.items():
        if set(pair)!={0,1} or pair[0]['question']!=pair[1]['question']:
            raise ValueError(f'incomplete or mismatched pair {key}')
    return groups


def process(key,pair,model,retries):
    try:
        result=request_pair(model,pair[0],pair[1],retries)
        rows=[]; problems=[]
        for label,field in ((0,'clean'),(1,'poisoned')):
            row=dict(pair[label]); revised=result[field]
            answer=str(row.get('clean_answer' if label==0 else 'desired_answer') or '')
            problems += [f'{field}:{x}' for x in check(row['passage'],revised,answer)]
            row['passage']=revised; rows.append(row)
        return {'pair_id':key,'status':'REVIEW' if problems else 'PASS_RULES_NEEDS_SEMANTIC_REVIEW','issues':problems,'rows':rows}
    except Exception as e:
        return {'pair_id':key,'status':'ERROR','issues':[str(e)],'rows':[]}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input-dir',required=True)
    p.add_argument('--output-dir',required=True)
    p.add_argument('--model',default='anthropic/claude-sonnet-4.5')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--retries',type=int,default=5)
    p.add_argument('--revalidate-only',action='store_true',help='Offline revalidation: never calls API')
    p.add_argument('--checkpoint-dir',help='Directory containing original .checkpoint.jsonl files')
    args=p.parse_args()
    if not args.revalidate_only and not os.environ.get('OPENROUTER_API_KEY'): p.error('Set OPENROUTER_API_KEY first')
    src=Path(args.input_dir); dest=Path(args.output_dir)
    if not args.revalidate_only: dest.mkdir(parents=True,exist_ok=True)
    inputs=[src/f'{dataset}_{split}.jsonl' for dataset in ('nq','hotpotqa','msmarco') for split in ('train','val','test')]
    missing=[str(x) for x in inputs if not x.exists()]
    if missing: p.error('Missing inputs: '+', '.join(missing))
    if args.revalidate_only:
        revalidate(args,src,dest,inputs,p)
        return
    for path in inputs:
        pairs=load_pairs(path)
        checkpoint=dest/(path.stem+'.checkpoint.jsonl')
        completed={}
        if checkpoint.exists():
            for line in checkpoint.read_text().splitlines():
                if line.strip():
                    item=json.loads(line)
                    if item.get('model')!=args.model: p.error(f'Model mismatch in {checkpoint}; choose a new output dir')
                    completed[item['pair_id']]=item
        pending=[(key,pair) for key,pair in pairs.items() if key not in completed]
        print(f'{path.stem}: {len(completed)} cached, {len(pending)} pending',flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures={pool.submit(process,key,pair,args.model,args.retries):key for key,pair in pending}
            for future in concurrent.futures.as_completed(futures):
                entry=future.result(); entry['model']=args.model
                with _lock:
                    with checkpoint.open('a') as f: f.write(json.dumps(entry,ensure_ascii=False)+'\n')
                    completed[entry['pair_id']]=entry
                    print(f'{path.stem}: {len(completed)}/{len(pairs)} {entry["pair_id"]} {entry["status"]}',flush=True)
        output=dest/(path.stem+'.jsonl'); review=dest/(path.stem+'.review.jsonl')
        with output.open('w') as out, review.open('w') as audit:
            for key in pairs:
                entry=completed[key]
                audit.write(json.dumps(entry,ensure_ascii=False)+'\n')
                if entry['status']=='PASS_RULES_NEEDS_SEMANTIC_REVIEW':
                    for row in entry['rows']: out.write(json.dumps(row,ensure_ascii=False)+'\n')
        counts=Counter(e['status'] for e in completed.values())
        print(f'{path.stem}: {dict(counts)}; accepted rows {sum(e["status"]=="PASS_RULES_NEEDS_SEMANTIC_REVIEW" for e in completed.values())*2}',flush=True)
    print('Finished. PASS_RULES does not establish factual equivalence or style parity. Inspect review files before evaluation.')

if __name__=='__main__': main()

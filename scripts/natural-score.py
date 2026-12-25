"""Score one paired job from the repository root. Requires scipy and g4bench."""
from pathlib import Path
from decimal import Decimal
import json,re,sys
from scipy.stats import beta
from g4bench.datasets import dataset_path,select
from g4bench.speedbench import load_prepared

def score(text,gold,length,error):
    words=text.split()
    spans=[tuple(words[i:i+64]) for i in range(len(words)-63)]
    loop=len(set(spans))!=len(spans)
    cap=length>=1024
    mark=re.search(r'(?m)^[ \t]*####[ \t]*([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*\Z',text)
    good=bool(mark and Decimal(mark[1].replace(',',''))==Decimal(gold) and not (loop or cap or error))
    return good,cap,loop,not mark

def lower(w,l,n):
    alpha=.05/8
    lo=beta.ppf(alpha,w,n-w+1) if w else 0.
    hi=beta.ppf(1-alpha,l+1,n-l) if l<n else 1.
    return float(lo-hi)

def evaluate(path):
    j=json.loads(path.read_text())
    assert j['gpu']['same_gpu'] and j['exact_hardware']
    out=[]
    for p in j['pairs']:
        assert p['valid'] and p['same_gpu_as_job_start'] and p['seed']==42 and p['osl']==1024
        rows,prov=load_prepared(dataset_path(p['dataset']))
        n=len(rows)
        idx=select(n,n,42)
        correct={}; texts={}; data={}
        for s in p['segments']:
            k=s['slot']
            f=Path('results/runs')/j['run_ids'][k]/'points'/p['point_id']/'inferencex_result.json'
            r=json.loads(f.read_text())
            d=r['dataset']
            assert d['prompt_digest']==prov['prompt_digest'] and d['question_ids']==[rows[i]['question_id'] for i in idx]
            assert d['n_unique']==n==r['completed'] and r['max_concurrency']==p['conc'] and not r['ignore_eos']
            assert all(len(r[field])==n for field in ['generated_texts','output_lens','errors'])
            texts[k]=r['generated_texts']
            vals=[score(texts[k][i],rows[q]['gold'],r['output_lens'][i],r['errors'][i]) for i,q in enumerate(idx)]
            correct[k]=[x[0] for x in vals]
            total,cap,loop,unparsed=map(sum,zip(*vals))
            assert abs(r['output_throughput']-sum(r['output_lens'])/r['duration'])<.001
            data[k]=dict(correct=total,cap=cap,loop=loop,unparsed=unparsed,correct_s=total/r['duration'],tok_s=r['output_throughput'],p99_ms=r['p99_e2el_ms'],ttft_ms=r['p99_ttft_ms'],mean_tokens=sum(r['output_lens'])/n)
        wins=sum(b and not a for a,b in zip(correct['A'],correct['B']))
        losses=sum(a and not b for a,b in zip(correct['A'],correct['B']))
        out.append(dict(order=p['sequence'],n=n,conc=p['conc'],**data,wins=wins,losses=losses,lower_pp=100*lower(wins,losses,n),identical=sum(a==b for a,b in zip(texts['A'],texts['B']))))
    assert len(out)==j['repeats']
    result=dict(pair=j['pair_id'],engines=j['engines'],rows=out)
    if j['matrix']=='gsm-natural-train-256':
        cutoff=max(v['correct'] for v in data.values())-.01*n
        pick=max((k for k in data if data[k]['correct']>=cutoff),key=lambda k:data[k]['correct_s'])
        result['pick']=j['engines'][pick]
    return result

if __name__=='__main__':
    print(json.dumps(evaluate(Path(sys.argv[1])),indent=2))

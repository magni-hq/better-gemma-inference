"""Cross-check the four comparisons against the source answers and raw server records."""
from pathlib import Path
import json,sys,hashlib,math,re
from fractions import Fraction
from scipy.stats import binom
import numpy as np

source=Path(sys.argv[1]).read_bytes()
assert hashlib.sha256(source).hexdigest()=='3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14'
gold=[Fraction(json.loads(line)['answer'].split('####')[-1].strip().replace(',','')) for line in source.splitlines()]
def correct(answer,target,length,error):
    last=answer.strip().split('\n')[-1]
    if not last.startswith('####') or error or length>=1024:
        return False
    try:
        value=Fraction(last[4:].strip().replace(',',''))
    except (ValueError,ZeroDivisionError):
        return False
    words=answer.split()
    return value==target and len({tuple(words[i:i+64]) for i in range(len(words)-63)})==max(0,len(words)-63)

order=None
loads=set()
for report in sys.argv[2:]:
    j=json.loads(Path(report).read_text())
    raw=json.loads((Path('results/pairs')/j['pair']/'paired.json').read_text())
    assert raw['engines']=={'A':'vllm-0.33.0-mtp4','B':'vllm-0.33.0-natural-k4'}
    assert [x['order'] for x in j['rows']]==['AB','BA']
    assert raw['gpu']['uuid_start']==raw['gpu']['uuid_end'] and len(raw['gpu']['uuid_start'])==1
    for row,p in zip(j['rows'],raw['pairs'],strict=True):
        loads.add(row['conc'])
        assert p['sequence']==row['order'] and p['gpu_uuid']==raw['gpu']['uuid_start']
        marks={}
        for key,rid in raw['run_ids'].items():
            data=json.loads((Path('results/runs')/rid/'points'/p['point_id']/'inferencex_result.json').read_text())
            ids=data['dataset']['question_ids']
            if order is None: order=ids
            assert ids==order and len(set(ids))==1024 and all(i.startswith('test-') for i in ids)
            marks[key]=[correct(t,gold[int(i[5:])],l,e) for i,t,l,e in zip(ids,data['generated_texts'],data['output_lens'],data['errors'],strict=True)]
            assert sum(marks[key])==row[key]['correct']
            assert math.isclose(sum(marks[key])/data['duration'],row[key]['correct_s'])
            assert math.isclose(data['total_output_tokens']/data['duration'],row[key]['tok_s'])
            times=[t+sum(itl) for t,itl in zip(data['ttfts'],data['itls'],strict=True)]
            print(row['conc'],row['order'],key,sum(marks[key]),'prompt mean',round(np.mean(data['input_lens']),1),'p99 from stream',round(np.percentile(times,99),3),'reported',round(row[key]['p99_ms']/1000,3))
        w,l=[sum(a and not b for a,b in zip(marks[x],marks[y])) for x,y in ('BA','AB')]
        assert (w,l)==(row['wins'],row['losses'])
        # Bound check by inverting exact binomial tails on a grid.
        grid=np.arange(0,1.00001,.00001)
        lo=grid[binom.sf(w-1,1024,grid)>=.00625][0]
        hi=grid[binom.cdf(l,1024,grid)>=.00625][-1]
        assert abs((lo-hi)*100-row['lower_pp'])<.0021
assert loads=={256,512}

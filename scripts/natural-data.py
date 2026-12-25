from pathlib import Path
import hashlib,json,urllib.request
from g4bench.speedbench import _write,digest
import yaml
out=Path("data/natural")
seen=set()
for split,sha,n in [('train','17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465',512),('test','3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14',1024)]:
    url=f'https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/{split}.jsonl'
    path=Path(f'/tmp/gemma-gsm-{split}.jsonl')
    raw=path.read_bytes() if path.exists() else urllib.request.urlopen(url).read()
    assert hashlib.sha256(raw).hexdigest()==sha
    rows=[]
    for i,line in enumerate(raw.splitlines()):
        d=json.loads(line)
        if d['question'] in seen: continue
        seen.add(d['question'])
        rows.append(dict(question_id=f'{split}-{i}',prompt=d['question']+'\nExplain your calculation briefly. End with a separate line containing only #### followed by the numerical answer.',gold=d['answer'].split('#### ')[-1].replace(',','').strip()))
        if len(rows)==n:break
    assert len(rows)==n
    name='gsm-natural-'+split
    _write(out,name,rows,dict(dataset=name,source=url,sha256=sha,n_prompts=n,prompt_digest=digest([r['prompt'] for r in rows])))
    for c in ([256] if split=='train' else [256,512]):
        key=f'{name}-{c}'
        m=dict(name=key,dataset=name,isl=[0],osl=[1024],conc=[c],seeds=[42],trials_per_seed=1,ignore_eos=False,use_chat_template=True,num_prompts_per_conc=n//c,num_warmups_per_conc=1,max_model_len=10240,fresh_server_per_point=True)
        Path(f'configs/matrix/{key}.yaml').write_text(yaml.safe_dump(m))

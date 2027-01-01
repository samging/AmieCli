import json,re,collections,sys
rows=[json.loads(l) for l in open(sys.argv[1] if len(sys.argv)>1 else 'scratch/vision/results.jsonl')]
print(len(rows),'models'); c=collections.defaultdict(list)
def short(s):
    s=re.sub(r'converting \S+ \(.*?\) failed: (amieconv\.\S+ failed: )?','',s); ops=sorted(set(re.findall(r'op_type=(\w+)',s)))
    return 'no handler: '+','.join(ops) if ops else s[:330]
for r in rows:
    for t,v in r['variants'].items():
        o=v.get('ort',{}).get('INITMOD') or v.get('ort',{}).get('script_error') or v['import'].get('error') or v['import'].get('why') or str(v.get('ref'))[:200]
        if not o.startswith('OK'): c['INITMOD '+re.sub(r'initModel\(".*?it failed its check','',o)[:260]].append(r['repo'])
        for m,k in(('optim','OPTIM'),('shaped','SHAPED')):
            x=v.get(m)
            if x and not x.get(k,'').startswith('EXEC'): c[f'{t} {m} '+short(x.get('reason') or x.get(k) or x.get('script_error') or x.get('why') or '?')].append(r['repo'])
            elif x: c[f'{t} {m} EXECUTORCH'].append(r['repo'])
for k,v in sorted(c.items(),key=lambda x:-len(x[1])): print(len(v),k,'::',', '.join(v[:3]))

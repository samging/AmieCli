"""llama.cpp on the same .gguf and texts; compared with pteside.py's"""
import json,sys,numpy as np
from pathlib import Path
from llama_cpp import Llama
g,out=sys.argv[1],Path(sys.argv[2]); T=json.load(open(sys.argv[3])); P=json.load(open(out/"p.json"))
m=Llama(g,n_ctx=1024,logits_all=False,verbose=False,n_gpu_layers=0,n_threads=2)
other=[]; cos=[]; top=[]; five=[]
for i,t in enumerate(T):
    ids=m.tokenize(t.encode(),add_bos=True,special=True)
    if ids!=P[i]: other.append(t[:24]+f" {ids[:8]} {P[i][:8]}")
    m.reset(); m.eval(P[i]); a=np.array(m._ctx.get_logits_ith(-1)[:m.n_vocab()],dtype=np.float64); b=np.load(out/f"p{i}.npy").astype(np.float64); n=min(len(a),len(b))
    a,b=a[:n],b[:n]; cos.append(float(a@b/np.sqrt((a@a)*(b@b)))); top.append(int(a.argmax()==b.argmax())); five.append(int(b.argmax() in np.argsort(-a)[:5]))
print("@@\tLC-IDS\t"+("OK the same ids" if not other else "ERR other ids: "+"; ".join(other[:3])))
print("@@\tLC-OUT\t"+("OK" if min(cos)>.9 and sum(five)==len(five) else "ERR")+f" cosine lowest {min(cos):.4f} median {np.median(cos):.4f}; next token the same {sum(top)}/{len(top)}, among its best five {sum(five)}/{len(five)}")

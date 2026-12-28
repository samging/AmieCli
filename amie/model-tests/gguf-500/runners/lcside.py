"""llama.cpp on the same .gguf and texts; compared with pteside.py's"""
import json,os,sys,numpy as np
from pathlib import Path
from llama_cpp import Llama
g,out=sys.argv[1],Path(sys.argv[2]); T=json.load(open(sys.argv[3])); P=json.load(open(out/"p.json"))
m=Llama(g,n_ctx=1024,n_batch=1024,n_ubatch=1024,logits_all=False,verbose=False,n_gpu_layers=0,n_threads=2,n_threads_batch=3)
W=json.load(open(out/"w.json")) if (out/"w.json").exists() else None
def pair(read,written):
    """A T5's logits after [written] of the text [read]"""
    import llama_cpp as l, ctypes
    c=m._ctx.ctx; l.llama_memory_clear(l.llama_get_memory(c),True); b=l.llama_batch_init(1024,0,1)
    def fill(ids,every):
        b.n_tokens=len(ids)
        for k,x in enumerate(ids): b.token[k]=x; b.pos[k]=k; b.n_seq_id[k]=1; b.seq_id[k][0]=0; b.logits[k]=every or k==len(ids)-1
    fill(read,True); assert l.llama_encode(c,b)==0
    fill(written,False); assert l.llama_decode(c,b)==0
    a=np.array(np.ctypeslib.as_array(l.llama_get_logits_ith(c,-1),(m.n_vocab(),)),dtype=np.float64); l.llama_batch_free(b); return a
other=[]; cos=[]; top=[]; five=[]; cant=0
def cut(t):
    """llama.cpp's ids of [t], in a process of its own: with a vocabulary of no byte pieces it ends the whole program. None then"""
    r,w=os.pipe(); p=os.fork()
    if not p:
        os.dup2(os.open(os.devnull,os.O_WRONLY),2); os.write(w,json.dumps((m.tokenize(t.encode(),add_bos=True,special=True)+([m.token_eos()] if W and m.tokenize(t.encode(),add_bos=True,special=True)[-1]!=m.token_eos() else []))[:1000]).encode()); os._exit(0)
    os.close(w); s=b"".join(iter(lambda: os.read(r,65536),b"")); os.waitpid(p,0); os.close(r)
    return json.loads(s) if s else None
for i,t in enumerate(T):
    ids=cut(t)
    if ids is None: cant+=1
    elif ids!=P[i]: other.append(t[:24]+f" {ids[:8]} {P[i][:8]}")
    if W: a=pair(P[i],W[i])
    else: m.reset(); m.eval(P[i]); a=np.array(m._ctx.get_logits_ith(-1)[:m.n_vocab()],dtype=np.float64)
    if W: a=a-a.mean(); 
    b0=np.load(out/f"p{i}.npy").astype(np.float64); b0=b0-b0.mean() if W else b0; np.save(out/f"p{i}.npy",b0); b=np.load(out/f"p{i}.npy").astype(np.float64); n=min(len(a),len(b))
    a,b=a[:n],b[:n]; cos.append(float(a@b/np.sqrt((a@a)*(b@b)))); top.append(int(a.argmax()==b.argmax())); five.append(int(b.argmax() in np.argsort(-a)[:5]))
print("@@\tLC-IDS\t"+("OK the same ids"+(f"; llama.cpp ends on {cant} of the texts" if cant else "") if not other else "ERR other ids: "+"; ".join(other[:3])))
print("@@\tLC-OUT\t"+("OK" if min(cos)>.9 and sum(five)==len(five) else "ERR")+f" cosine lowest {min(cos):.4f} median {np.median(cos):.4f}; next token the same {sum(top)}/{len(top)}, among its best five {sum(five)}/{len(five)}")
print("@@\tLC-EACH\tOK "+"; ".join(f"text {i}: {len(P[i])} tokens, cosine {cos[i]:.4f}, same {top[i]}, five {five[i]}" for i in range(len(T))))

"""ids and last logits of the .pte Vektor kept, on eight texts"""
import json,sys,torch,numpy as np
from pathlib import Path
from tokenizers import Tokenizer
from executorch.extension.pybindings.portable_lib import _load_for_executorch
from executorch.kernels import quantized
import executorch.extension.llm.custom_ops.custom_ops
def joined(files):
    """Python's loader takes one .ptd: several as one, beside the results"""
    if len(files)<2: return files[0] if files else None
    import os
    os.environ["PATH"]=str(Path(sys.executable).parent)+os.pathsep+os.environ["PATH"]
    from executorch.exir._serialize._cord import Cord
    from executorch.exir._serialize.data_serializer import DataEntry,DataPayload
    from executorch.extension.flat_tensor.serialize.serialize import FlatTensorSerializer
    import mmap,gc
    plain=Cord.append
    def append(self,data):  # as amieconv's paged.py: a mapped weight is kept as it is
        if isinstance(data,memoryview): self._buffers.append(data); self._byte_size+=len(data)
        else: plain(self,data)
    Cord.append=append
    def kept(b):
        if len(b)<65536: return b
        q=Path(sys.argv[2])/"page"; q.write_bytes(b); h=open(q,"rb"); m=memoryview(mmap.mmap(h.fileno(),0,access=mmap.ACCESS_READ)); h.close(); q.unlink(); return m
    z=FlatTensorSerializer(); bufs=[]; named={}
    for f in files:
        x=z.deserialize(Cord(f.read_bytes())); n=len(bufs)
        while x.buffers: bufs.append(kept(x.buffers.pop(0)))
        gc.collect()
        for k,e in x.named_data.items(): named[k]=DataEntry(e.buffer_index+n,e.alignment,e.tensor_layout)
    to=Path(sys.argv[2])/"all.ptd"
    with open(to,"wb") as h: z.serialize(DataPayload(buffers=bufs,named_data=named)).write_to_file(h)
    return to
d=Path(sys.argv[1]); out=Path(sys.argv[2]); T=Tokenizer.from_file(str(d/"tokenizer.json")); p=next(d.glob("*.pte")); q=joined(sorted(d.glob("*.ptd")))
m=_load_for_executorch(str(p),str(q) if q else None); r=[]
c=json.load(open(d/"config.json"))
if c.get("model_type")=="t5":  # reads the text, writes four words of its own, and then the logits
    w=[]
    for i,t in enumerate(json.load(open(sys.argv[3]))):
        ids=T.encode(t).ids[:1000]; h=m.run_method("text_encoder",(torch.tensor([ids]),))[0].clone(); s=[c["decoder_start_token_id"]]
        for k in range(5):
            o=m.run_method("text_decoder",(torch.tensor([[s[k]]]),h,torch.tensor([k])))[0].clone().view(-1).numpy()
            if k<4: s.append(int(o.argmax()))
        np.save(out/f"p{i}.npy",o); r.append(ids); w.append(s)
    json.dump(r,open(out/"p.json","w")); json.dump(w,open(out/"w.json","w")); sys.exit()
for i,t in enumerate(json.load(open(sys.argv[3]))):
    ids=T.encode(t).ids[:1000]; o=[m.forward([torch.tensor([ids[k:k+128]]),torch.arange(k,min(k+128,len(ids)))])[0] for k in range(0,len(ids),128)][-1][0,-1].float().numpy(); np.save(out/f"p{i}.npy",o); r.append(ids)
json.dump(r,open(out/"p.json","w"))

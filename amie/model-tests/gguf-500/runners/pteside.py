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
    z=FlatTensorSerializer(); bufs=[]; named={}
    for f in files:
        x=z.deserialize(Cord(f.read_bytes())); n=len(bufs); bufs+=x.buffers
        for k,e in x.named_data.items(): named[k]=DataEntry(e.buffer_index+n,e.alignment,e.tensor_layout)
    to=Path(sys.argv[2])/"all.ptd"; to.write_bytes(bytes(z.serialize(DataPayload(buffers=bufs,named_data=named)))); return to
d=Path(sys.argv[1]); out=Path(sys.argv[2]); T=Tokenizer.from_file(str(d/"tokenizer.json")); p=next(d.glob("*.pte")); q=joined(sorted(d.glob("*.ptd")))
m=_load_for_executorch(str(p),str(q) if q else None); r=[]
for i,t in enumerate(json.load(open(sys.argv[3]))):
    ids=T.encode(t).ids[:1000]; o=[m.forward([torch.tensor([ids[k:k+128]]),torch.arange(k,min(k+128,len(ids)))])[0] for k in range(0,len(ids),128)][-1][0,-1].float().numpy(); np.save(out/f"p{i}.npy",o); r.append(ids)
json.dump(r,open(out/"p.json","w"))

"""Reference for one imported model: preprocessed photos -> feeds on disk, and what Python's ONNX Runtime answers."""
import sys,json,math,pathlib,numpy as np,onnxruntime as ort
from PIL import Image
folder,out=pathlib.Path(sys.argv[1]),pathlib.Path(sys.argv[2]); photos=sys.argv[3:]
out.mkdir(parents=True,exist_ok=True)
onnxf=sorted(folder.rglob('*.onnx'))[0]
pc=next(iter(folder.rglob('preprocessor_config.json')),None); cfg=json.loads(pc.read_text()) if pc else None
so=ort.SessionOptions(); so.log_severity_level=4; so.intra_op_num_threads=3
s=ort.InferenceSession(str(onnxf),so,providers=['CPUExecutionProvider'])
ins=s.get_inputs(); img=next((i for i in ins if len(i.shape)==4),None)
if img is None: print('NOIMG',[(i.name,i.shape,i.type) for i in ins]); sys.exit(3)
sh=[d if isinstance(d,int) and d>0 else None for d in img.shape]; last=sh[3]==3; ch=sh[3] if last else sh[1]
mc=next(iter(folder.rglob('config.json')),None)
if ch is None and mc: ch=json.loads(mc.read_text()).get('num_channels')
H,W=(sh[1],sh[2]) if last else (sh[2],sh[3])
def size():
    if H and W: return H,W,'fixed'
    if not cfg: return 640,640,'guess'
    z=cfg.get('size'); crop=cfg.get('crop_size')
    if cfg.get('do_center_crop') and crop: return (crop['height'],crop['width'],'crop') if isinstance(crop,dict) else (crop,crop,'crop')
    if isinstance(z,int): return z,z,'size'
    if isinstance(z,dict):
        if 'height' in z: return z['height'],z['width'],'size'
        if 'shortest_edge' in z and z.get('longest_edge'): return z['shortest_edge'],z['shortest_edge'],'square'   # DETR family: any size, a fixed square here
        if 'shortest_edge' in z: return z['shortest_edge'],z['shortest_edge'],'edge'
    return 224,224,'default'
h,w,how=size()
def prep(p):
    im=Image.open(p).convert('RGB'); R={0:0,1:1,2:2,3:3}.get((cfg or {}).get('resample',2),2)
    z=(cfg or {}).get('size'); edge=z.get('shortest_edge') if isinstance(z,dict) and not z.get('longest_edge') else None
    pct=(cfg or {}).get('crop_pct')
    if cfg and (cfg.get('do_center_crop') or (pct and edge and edge<384)):
        e=edge or (min(z.values()) if isinstance(z,dict) and 'height' in z else z) or h
        if pct and edge and edge<384: e=int(edge/pct)
        e=max(e,h,w); k=e/min(im.size); im=im.resize((max(w,round(im.size[0]*k)),max(h,round(im.size[1]*k))),R)
        l,t=(im.size[0]-w)//2,(im.size[1]-h)//2; im=im.crop((l,t,l+w,t+h))
    else: im=im.resize((w,h),R)
    a=np.asarray(im,dtype=np.float32)
    if ch==1: a=a.mean(2,keepdims=True)
    if 'uint8' in img.type: a=a.astype(np.uint8)
    else:
        if cfg is None or cfg.get('do_rescale',True): a=a*float((cfg or {}).get('rescale_factor',1/255))
        if cfg and cfg.get('do_normalize',cfg.get('image_mean') is not None):
            a=(a-np.array(cfg.get('image_mean',[.5]*3),np.float32)[:ch or 3])/np.array(cfg.get('image_std',[.5]*3),np.float32)[:ch or 3]
        a=a.astype(np.float32)
    return (a if last else a.transpose(2,0,1))[None]
NP={'float':np.float32,'float16':np.float16,'int64':np.int64,'int32':np.int32,'uint8':np.uint8,'bool':np.bool_,'double':np.float64}
def extra(i):
    t=NP[i.type[7:-1]]; d=[x if isinstance(x,int) and x>0 else None for x in i.shape]; n=i.name.lowercase() if hasattr(i.name,'lowercase') else i.name.lower()
    if 'mask' in n and len(d)==3: return np.ones([1,d[1] or h,d[2] or w],t)
    if 'size' in n or 'shape' in n: return (np.array([[h,w]],t) if len(d)==2 else np.array([h,w],t))
    if 'scale' in n: return np.ones([x or (1 if k==0 else 2) for k,x in enumerate(d)],t)
    if 'ids' in n: return np.ones([x or (1 if k==0 else 16) for k,x in enumerate(d)],t)
    return np.ones([x or 1 for x in d],t)
man=[]
for k,p in enumerate(photos):
    x=prep(p); feeds={i.name:(x.astype(NP[i.type[7:-1]]) if i is img else extra(i)) for i in ins}
    try: r=s.run(None,feeds)
    except Exception as e: print('REFFAIL',str(e)[:300].replace('\n',' ')); sys.exit(4)
    for j,i in enumerate(ins):
        v=feeds[i.name]; ty='f' if v.dtype.kind=='f' else 'i'; f=f'in{k}_{j}.bin'
        v.astype('<f4' if ty=='f' else '<i8').tofile(out/f); man.append(['IN',k,i.name,ty,','.join(map(str,v.shape)),f,'1' if i is img else '0'])
    # biggest float output first is not assumed: every output is compared
    for j,o in enumerate(s.get_outputs()):
        v=np.asarray(r[j]); 
        if v.dtype.kind not in 'fiub': continue
        f=f'out{k}_{j}.bin'; v.astype('<f4').tofile(out/f); man.append(['OUT',k,o.name,'f',','.join(map(str,v.shape)),f,'0'])
(out/'manifest.tsv').write_text('\n'.join('\t'.join(map(str,m)) for m in man)+'\n')
ops=sorted({n.op_type for n in __import__('onnx').load(str(onnxf),load_external_data=False).graph.node})
print('REF',json.dumps(dict(file=onnxf.name,mb=round(onnxf.stat().st_size/1e6,1),input=img.name,shape=[str(d) for d in img.shape],type=img.type,inputs=len(ins),h=h,w=w,how=how,cfg=bool(cfg),proc=(cfg or {}).get('image_processor_type') or (cfg or {}).get('feature_extractor_type'),crop=bool((cfg or {}).get('do_center_crop')),resample=(cfg or {}).get('resample'),ops=ops)))

import json, struct, hashlib, os, math
ROOT='/home/caseydigennaro/models/Dory2.0-4B-NVFP4'
OUT='/home/caseydigennaro/fleet-handoff/data/nvfp4-gemm-dory2/weights'
os.makedirs(OUT, exist_ok=True)
def e4m3_dec(b):
    s=b&0x7f; e=(s>>3)&0xf; m=s&7
    if e==0: return (m/8.0)*2.0**-6
    return (1+m/8.0)*2.0**(e-7)
targets=[('model.layers.0.mixer.q_proj','model-00001-of-00002.safetensors','q_proj_L0'),
         ('model.layers.0.mixer.v_proj','model-00001-of-00002.safetensors','v_proj_L0'),
         ('model.layers.1.mixer.down_proj','model-00001-of-00002.safetensors','down_proj_L1')]
for base, shard, name in targets:
    path=os.path.join(ROOT,shard)
    with open(path,'rb') as f:
        n=struct.unpack('<Q',f.read(8))[0]; hdr=json.loads(f.read(n)); data_start=8+n
        def get(k):
            t=hdr[k]; o0,o1=t['data_offsets']
            f.seek(data_start+o0); return f.read(o1-o0), t
        packed, tp = get(base+'.weight')
        sraw, ts = get(base+'.weight_scale')
        graw, tg = get(base+'.weight_scale_2')
    N, Khalf = tp['shape']; K = Khalf*2
    assert ts['shape']==[N, K//16], (ts['shape'], N, K)
    assert tg['shape']==[]
    gscale=struct.unpack('<f', graw)[0]
    sf=[e4m3_dec(b) for b in sraw]
    assert all(math.isfinite(v) for v in sf)
    d=os.path.join(OUT,name); os.makedirs(d, exist_ok=True)
    open(os.path.join(d,'packed.u8'),'wb').write(packed)
    open(os.path.join(d,'scale_raw.u8'),'wb').write(sraw)
    open(os.path.join(d,'scale_plain.f32'),'wb').write(struct.pack('<%df'%len(sf), *sf))
    open(os.path.join(d,'meta.json'),'w').write('{"N": %d, "K": %d, "global_scale": %.10e}\n'%(N,K,gscale))
    sha=hashlib.sha256(packed).hexdigest()
    amax=max(sf)*6.0*gscale
    print('%s: N=%d K=%d gscale=%.6e packed_sha256=%s scale_amax=%.4f weight_amax~=%.4f'%(name,N,K,gscale,sha[:16],max(sf),amax))
print('EXTRACT_OK')

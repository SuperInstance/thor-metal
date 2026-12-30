#!/usr/bin/env python3
"""Extract one real BF16 2D weight tensor from the on-disk Dory2.0-4B-NVFP4
checkpoint as raw little-endian float32 for the C++ harnesses. No download."""
import json, struct, os, hashlib
import numpy as np

ROOT = '/home/caseydigennaro/models/Dory2.0-4B-NVFP4'
SHARD = 'model-00001-of-00002.safetensors'
KEY = 'model.layers.26.mixer.v_proj.weight'
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(OUT_DIR, 'weights', 'dory2_l26_v_proj_bf16.f32')
META = os.path.join(OUT_DIR, 'weights', 'dory2_l26_v_proj_bf16.json')

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(os.path.join(ROOT, SHARD), 'rb') as f:
    n = struct.unpack('<Q', f.read(8))[0]
    hdr = json.loads(f.read(n))
    ds = 8 + n
    t = hdr[KEY]
    o0, o1 = t['data_offsets']
    f.seek(ds + o0)
    raw = f.read(o1 - o0)
assert t['dtype'] == 'BF16' and len(t['shape']) == 2
bf = np.frombuffer(raw, dtype=np.uint16)
f32 = (bf.astype(np.uint32) << 16).view(np.float32).reshape(t['shape'][0], t['shape'][1])
f32.astype('<f4').tofile(OUT)
meta = {
    'key': KEY, 'shard': SHARD, 'dtype': t['dtype'], 'shape': t['shape'],
    'absmax': float(np.abs(f32).max()), 'rms': float(np.sqrt((f32.astype(np.float64) ** 2).mean())),
    'std': float(f32.std()), 'min': float(f32.min()), 'max': float(f32.max()),
    'raw_bf16_sha256': hashlib.sha256(raw).hexdigest(),
    'f32_file': os.path.relpath(OUT, OUT_DIR), 'f32_sha256': hashlib.sha256(open(OUT, 'rb').read()).hexdigest(),
    'note': 'Values are the high 16 bits of float32; exact in f32.',
}
json.dump(meta, open(META, 'w'), indent=1)
print('WROTE', OUT, os.path.getsize(OUT), 'bytes')
print(json.dumps(meta, indent=1))

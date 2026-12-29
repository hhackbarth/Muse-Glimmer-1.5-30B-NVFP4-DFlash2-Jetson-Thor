#!/usr/bin/env python3
"""Prepare Meta's Muse Glimmer 1.5 NVFP4 checkpoint for the vLLM build in the Thor image.

  prepare_weights.py SOURCE TARGET

This vLLM (November 2026) loads the token embedding and the vision tower only as BF16; the checkpoint stores them as NVFP4 and
MXFP8. Exactly these tensors are written out as BF16, and their entries leave the quantization config. Everything else stays
bit for bit the same (untouched files become hard links). The source is only read.
"""
import json, os, shutil, sys
import torch
from safetensors import safe_open
from safetensors.torch import save_file

src, dst = sys.argv[1:3]
os.makedirs(dst, exist_ok=True)
index = json.load(open(f'{src}/model.safetensors.index.json')); where = index['weight_map']
EMBED = 'model.language_model.embed_tokens'
mine = lambda k: k.startswith((EMBED, 'model.vision'))
E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])

def nvfp4(w, scale, scale2):  # two codes a byte, low nibble first; an E4M3 scale per 16 values, one FP32 scale per tensor
    w = w.long(); v = torch.stack((E2M1[w & 15], E2M1[w >> 4]), -1).flatten(1)
    return (v.view(*scale.shape, 16) * (scale.float() * scale2.float())[..., None]).flatten(1)

def mxfp8(w, exp):  # E4M3 codes, a power-of-two scale (exponent biased by 127) per 32 values
    assert int(exp.max()) < 255
    return (w.float().view(*exp.shape, 32) * torch.exp2(exp.float() - 127)[..., None]).flatten(1)

new_map = dict(where); changed = {'NVFP4': 0, 'MXFP8': 0}
for shard in sorted(set(where.values())):
    if not any(mine(k) for k, s in where.items() if s == shard):
        if os.path.exists(f'{dst}/{shard}'): os.remove(f'{dst}/{shard}')
        os.link(f'{src}/{shard}', f'{dst}/{shard}'); continue
    out = {}
    with safe_open(f'{src}/{shard}', 'pt') as f:
        names = set(f.keys())
        for k in sorted(names):
            if mine(k) and k.endswith(('.weight_scale', '.weight_scale_2', '.weight_scale_inv')): new_map.pop(k); continue
            w = f.get_tensor(k)
            if mine(k) and w.dtype == torch.uint8:
                w = nvfp4(w, f.get_tensor(k + '_scale'), f.get_tensor(k + '_scale_2')); changed['NVFP4'] += 1
            elif mine(k) and w.dtype == torch.float8_e4m3fn:
                w = mxfp8(w, f.get_tensor(k + '_scale_inv')); changed['MXFP8'] += 1
            if mine(k):
                assert w.dtype in (torch.float32, torch.bfloat16) and bool(torch.isfinite(w).all()), k
                w = w.to(torch.bfloat16).contiguous()
            out[k] = w
    save_file(out, f'{dst}/{shard}.part', metadata={'format': 'pt'}); os.chmod(f'{dst}/{shard}.part', 0o644); os.replace(f'{dst}/{shard}.part', f'{dst}/{shard}')
    print(shard, len(names), '->', len(out), 'tensors', flush=True)
index['weight_map'] = new_map
index.setdefault('metadata', {})['total_size'] = sum(os.path.getsize(f'{dst}/{s}') for s in set(new_map.values()))
json.dump(index, open(f'{dst}/model.safetensors.index.json', 'w'), indent=1)

def drop(q):  # the quantization entries of what is BF16 now
    layers = q.get('quantized_layers') or {}
    gone = [k for k in layers if mine(k) or k.startswith(('model.vision', 'vision', 'embed_tokens'))]
    for k in gone: del layers[k]
    ex = q.setdefault('exclude_modules', []); ex += [k for k in gone if k not in ex]
    return len(gone)

for name in os.listdir(src):
    if name.endswith('.safetensors') or name == 'model.safetensors.index.json' or os.path.isdir(f'{src}/{name}'): continue
    if name in ('config.json', 'hf_quant_config.json'):
        c = json.load(open(f'{src}/{name}')); q = c['quantization_config'] if name == 'config.json' else c['quantization']
        print(name, 'entries removed:', drop(q)); json.dump(c, open(f'{dst}/{name}', 'w'), indent=1)
    else: shutil.copy2(f'{src}/{name}', f'{dst}/{name}')
print('expanded to BF16:', changed)

"""漱石 char モデル用サンプラー（頻度ペナルティ付き・tiktoken 非依存）

nanoGPT のリポジトリ直下に置いて実行する（configurator.py / model.py を使用）。

例:
  python sample_soseki.py --start=吾輩は --temperature=0.8 --rp_penalty=1.2 \
      --rp_window=64 --top_k=200 --device=cuda
"""
import os
import pickle
from collections import Counter
from contextlib import nullcontext
import torch
import torch.nn.functional as F
from model import GPTConfig, GPT

# ---- defaults (configurator で --key=val 上書き可) ----
out_dir = 'out-soseki-char'
start = "\n"                # "FILE:prompt.txt" で外部ファイルからも可
num_samples = 1
max_new_tokens = 300
temperature = 0.8
top_k = 200
rp_penalty = 0.0           # 0=無効。直近 rp_window 文字に出た文字の logit を (使用回数 * rp_penalty) 減点
rp_window = 64             # ペナルティ対象の直近文字数
seed = 1337
device = 'cpu'
dtype = 'float32'
exec(open('configurator.py').read())
# ------------------------------------------------------

torch.manual_seed(seed)
if 'cuda' in device:
    torch.cuda.manual_seed(seed)
device_type = 'cuda' if 'cuda' in device else 'cpu'
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

ckpt_path = os.path.join(out_dir, 'ckpt.pt')
checkpoint = torch.load(ckpt_path, map_location=device)
model = GPT(GPTConfig(**checkpoint['model_args']))
sd = checkpoint['model']
for k in list(sd.keys()):
    if k.startswith('_orig_mod.'):
        sd[k[len('_orig_mod.'):]] = sd.pop(k)
model.load_state_dict(sd)
model.eval().to(device)

# 文字レベルのエンコーダ/デコーダ（meta.pkl）を読み込む
meta_path = os.path.join('data', checkpoint['config']['dataset'], 'meta.pkl')
with open(meta_path, 'rb') as f:
    meta = pickle.load(f)
stoi, itos = meta['stoi'], meta['itos']
encode = lambda s: [stoi[c] for c in s if c in stoi]
decode = lambda l: ''.join(itos[i] for i in l)

if start.startswith('FILE:'):
    with open(start[5:], encoding='utf-8') as f:
        start = f.read()
x = torch.tensor(encode(start), dtype=torch.long, device=device)[None, ...]
bs = model.config.block_size

with torch.no_grad(), ctx:
    for _ in range(num_samples):
        idx = x.clone()
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= bs else idx[:, -bs:]
            logits, _ = model(idx_cond)
            logits = logits[:, -1, :] / temperature
            if rp_penalty > 0.0:
                # 直近 rp_window 文字の使用回数に応じて logit を減点（反復ループ抑制）
                for tok, c in Counter(idx[0, -rp_window:].tolist()).items():
                    logits[0, tok] -= rp_penalty * c
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            probs = F.softmax(logits, dim=-1)
            idx = torch.cat((idx, torch.multinomial(probs, num_samples=1)), dim=1)
        print(decode(idx[0].tolist()))
        print('---------------')

"""文字レベル前処理: soseki_corpus.txt -> train.bin / val.bin / meta.pkl

tools/build_corpus.py が生成した soseki_corpus.txt を、このファイルと同じ
ディレクトリ (data/soseki_char/) に置いてから実行する。
"""
import os
import pickle
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
INP = os.path.join(here, "soseki_corpus.txt")

data = open(INP, encoding="utf-8").read()
print(f"length in characters: {len(data):,}")

chars = sorted(list(set(data)))
vocab_size = len(chars)
print("vocab size:", vocab_size)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

n = len(data)
train_data = data[:int(n * 0.9)]
val_data = data[int(n * 0.9):]

# vocab < 65536 なので uint16 で保存できる
train_ids = np.array([stoi[c] for c in train_data], dtype=np.uint16)
val_ids = np.array([stoi[c] for c in val_data], dtype=np.uint16)
train_ids.tofile(os.path.join(here, "train.bin"))
val_ids.tofile(os.path.join(here, "val.bin"))

with open(os.path.join(here, "meta.pkl"), "wb") as f:
    pickle.dump({"vocab_size": vocab_size, "itos": itos, "stoi": stoi}, f)

print(f"train has {len(train_ids):,} tokens | val has {len(val_ids):,} tokens")

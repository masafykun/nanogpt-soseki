# 🖋️ nanogpt-soseki

> 青空文庫の夏目漱石作品だけで学習する、文字レベルの小さな GPT

[nanoGPT](https://github.com/karpathy/nanoGPT) をベースに、青空文庫から夏目漱石の全作品（新字新仮名）を取得・整形し、文字レベルの言語モデルとして学習・生成するための一式。約 332 万字・語彙 4,358 文字のコーパスで、単一 GPU 上で短時間の学習を行う。

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white) ![Base](https://img.shields.io/badge/based%20on-nanoGPT-000000?style=flat-square) ![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)

🔗 **ベース: [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT)** / **データ: [青空文庫](https://www.aozora.gr.jp/)**

---

## ✨ 特徴

- **単一作家コーパス** — 青空文庫の夏目漱石・新字新仮名 84 作品を自動取得し、ルビ・注記・凡例・底本を除去して結合する
- **文字レベル** — 語彙は本文に出現する文字（仮名＋漢字）4,358 種。サブワード分割器を必要としない
- **反復ペナルティ付きサンプラー** — 直近に生成した文字の確率を使用頻度に応じて減点し、文字レベルモデルで生じやすい反復ループを抑制する（`sample_soseki.py`）
- **再現スクリプトのみ** — 学習済み重みとコーパスは同梱せず、スクリプトで再構築する

---

## 🛠️ 技術スタック

| カテゴリ | 技術 |
|---|---|
| モデル | nanoGPT (Transformer, character-level) |
| フレームワーク | PyTorch |
| データ | 青空文庫（夏目漱石 / 新字新仮名） |
| 言語 | Python |

---

## 📁 ディレクトリ構成

```
nanogpt-soseki/
├── tools/
│   ├── list_soseki.py       # 青空文庫インデックスから対象作品を抽出
│   └── build_corpus.py      # テキスト取得・整形・結合 → soseki_corpus.txt
├── data/soseki_char/
│   └── prepare.py           # 文字レベル前処理 → train.bin / val.bin / meta.pkl
├── config/
│   └── train_soseki_char.py # 学習設定
├── sample_soseki.py         # 反復ペナルティ付きサンプラー
└── docs/samples.md          # 生成例
```

---

## 🚀 セットアップ

本リポジトリは nanoGPT への追加ファイル群として使う。

```bash
# 1. nanoGPT を取得
git clone https://github.com/karpathy/nanoGPT
cd nanoGPT
pip install torch numpy tiktoken   # tiktoken は sample 時に必要

# 2. 本リポジトリのファイルを対応する場所へ配置
#    tools/  data/soseki_char/prepare.py  config/train_soseki_char.py  sample_soseki.py

# 3. コーパスを構築（青空文庫から取得・整形）
python tools/list_soseki.py            # soseki_list.json を生成
python tools/build_corpus.py           # soseki_corpus.txt を生成
mv soseki_corpus.txt data/soseki_char/

# 4. 文字レベル前処理
python data/soseki_char/prepare.py     # train.bin / val.bin / meta.pkl

# 5. 学習（単一 GPU、約 1,230 万パラメータ、5,000 iterations）
python train.py config/train_soseki_char.py

# 6. 生成（反復ペナルティ付き）
python sample_soseki.py --start=吾輩は --temperature=0.8 --rp_penalty=1.2 --device=cuda
```

CPU で生成する場合は `--device=cpu` を指定する。

---

## 🎛️ 生成パラメータ

| 引数 | 既定 | 説明 |
|---|---|---|
| `--temperature` | 0.8 | 小さいほど無難、大きいほど多様 |
| `--top_k` | 200 | 上位 k 文字のみを候補にする |
| `--rp_penalty` | 0.0 | 反復ペナルティ強度（0 で無効） |
| `--rp_window` | 64 | ペナルティ対象とする直近文字数 |

生成例は [docs/samples.md](docs/samples.md) を参照。

---

## ライセンス

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](https://opensource.org/licenses/MIT)

このプロジェクトのコードは **MIT ライセンス** のもとで公開しています。学習コーパス（青空文庫）および学習済み重みは同梱していません。詳細は [NOTICE](NOTICE) を参照。

© 2026 masafykun (https://github.com/masafykun)

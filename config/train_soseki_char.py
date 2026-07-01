# 夏目漱石・文字レベル nanoGPT 学習設定
# data/soseki_char/ の train.bin / val.bin / meta.pkl を使用（vocab=4358）

out_dir = 'out-soseki-char'
eval_interval = 250
eval_iters = 200
log_interval = 10

# 毎evalでチェックポイント保存（途中サンプル/再開できるように）
always_save_checkpoint = True

wandb_log = False
wandb_project = 'soseki-char'
wandb_run_name = 'soseki-gpt'

dataset = 'soseki_char'
gradient_accumulation_steps = 1
batch_size = 64
block_size = 256          # 文脈長＝直前256文字から次の1文字を予測

# モデル（日本語・語彙4358に合わせShakespeareデモよりやや厚め）
n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.2

learning_rate = 1e-3
max_iters = 5000
lr_decay_iters = 5000
min_lr = 1e-4
beta2 = 0.99
warmup_iters = 100

# 環境依存の堅牢性優先（対応環境なら True で高速化可）
compile = False

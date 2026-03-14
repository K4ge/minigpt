import math
import os
import torch
from tokenizers import Tokenizer
from model import GPT

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

# =========================
# 路径
# =========================
data_path = "data/texts/trian_date.txt"
tokenizer_path = "data/texts/my_tokenizer.json"

save_dir = "checkpoints"
os.makedirs(save_dir, exist_ok=True)

best_model_path = os.path.join(save_dir, "minigpt_best.pt")
latest_model_path = os.path.join(save_dir, "minigpt_latest.pt")

# =========================
# 模型参数
# =========================
embed_dim = 384
num_heads = 6
n_layer = 6
block_size = 256
dropout = 0.1

# =========================
# 训练参数
# =========================
batch_size = 64
gradient_accumulation_steps = 4

lr = 3e-4
min_lr = 3e-5
weight_decay = 0.1
max_iters = 80000
warmup_iters = 1000

eval_interval = 200
eval_iters = 50
save_every = 1000
grad_clip = 1.0

resume_from_latest = False   # 想断点续训时改成 True

# =========================
# tokenizer
# =========================
tokenizer = Tokenizer.from_file(tokenizer_path)
vocab_size = tokenizer.get_vocab_size()
pad_token_id = tokenizer.token_to_id("[PAD]")
eos_token_id = tokenizer.token_to_id("<EOS>")

print("vocab_size =", vocab_size)
print("pad_token_id =", pad_token_id)
print("eos_token_id =", eos_token_id)

def encode(s):
    return tokenizer.encode(s).ids

def decode(ids):
    return tokenizer.decode(ids)

# =========================
# 读取纯文本语料
# =========================
with open(data_path, "r", encoding="utf-8") as f:
    raw_text = f.read()

print("文本前300个字符：")
print(raw_text[:300])
print("总字符数：", len(raw_text))

data_ids = encode(raw_text)
print("总 token 数：", len(data_ids))
print("前100个 token：", data_ids[:100])

data = torch.tensor(data_ids, dtype=torch.long)

split_idx = int(0.9 * len(data))
train_data = data[:split_idx]
val_data = data[split_idx:]

print("train tokens:", len(train_data))
print("val tokens:", len(val_data))

def get_batch(split):
    source = train_data if split == "train" else val_data
    ix = torch.randint(len(source) - block_size - 1, (batch_size,))
    x = torch.stack([source[i:i + block_size] for i in ix])
    y = torch.stack([source[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)

def get_lr(step):
    if step < warmup_iters:
        return lr * (step + 1) / warmup_iters

    if step > max_iters:
        return min_lr

    decay_ratio = (step - warmup_iters) / (max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (lr - min_lr)

# =========================
# 初始化模型
# =========================
model = GPT(
    vocab_size=vocab_size,
    embed_dim=embed_dim,
    block_size=block_size,
    n_layer=n_layer,
    num_heads=num_heads,
    dropout=dropout
).to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=lr,
    weight_decay=weight_decay,
    betas=(0.9, 0.95)
)

start_step = 0
best_val = 1e9

# =========================
# 断点续训
# =========================
if resume_from_latest and os.path.exists(latest_model_path):
    ckpt = torch.load(latest_model_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    start_step = ckpt["step"] + 1
    best_val = ckpt.get("best_val", 1e9)
    print(f"已从 latest 恢复训练，起始 step = {start_step}, best_val = {best_val:.4f}")

def estimate_loss():
    out = {}
    model.eval()
    with torch.no_grad():
        for split in ["train", "val"]:
            losses = torch.zeros(eval_iters)
            for k in range(eval_iters):
                xb, yb = get_batch(split)
                _, loss = model(xb, yb)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
    model.train()
    return out

def save_checkpoint(path, step, best_val):
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "best_val": best_val,
        "config": {
            "vocab_size": vocab_size,
            "embed_dim": embed_dim,
            "num_heads": num_heads,
            "n_layer": n_layer,
            "block_size": block_size,
            "dropout": dropout,
        }
    }, path)

# =========================
# 开始训练
# =========================
xb, yb = get_batch("train")
print("train x shape:", xb.shape)
print("train y shape:", yb.shape)

initial_losses = estimate_loss()
print("初始 loss:", initial_losses)

for step in range(start_step, max_iters):
    current_lr = get_lr(step)
    for param_group in optimizer.param_groups:
        param_group["lr"] = current_lr

    if step % eval_interval == 0:
        losses = estimate_loss()
        print(
            f"step {step}: "
            f"train loss {losses['train']:.4f}, "
            f"val loss {losses['val']:.4f}, "
            f"lr {current_lr:.6f}"
        )

        # 保存 best
        if losses["val"] < best_val:
            best_val = losses["val"]
            save_checkpoint(best_model_path, step, best_val)
            print(f"[BEST] 已保存: {best_model_path}")

        # 每次 eval 都覆盖 latest
        save_checkpoint(latest_model_path, step, best_val)
        print(f"[LATEST] 已保存: {latest_model_path}")

    # 每隔 save_every 额外存一个快照
    if step > 0 and step % save_every == 0:
        step_model_path = os.path.join(save_dir, f"minigpt_step_{step}.pt")
        save_checkpoint(step_model_path, step, best_val)
        print(f"[SNAPSHOT] 已保存: {step_model_path}")

    optimizer.zero_grad()

    for _ in range(gradient_accumulation_steps):
        xb, yb = get_batch("train")
        _, loss = model(xb, yb)
        loss = loss / gradient_accumulation_steps
        loss.backward()

    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()

print("训练完成！")

# 最后再存一次 latest
save_checkpoint(latest_model_path, max_iters - 1, best_val)
print(f"最终 latest 已保存到: {latest_model_path}")
print(f"best val loss = {best_val:.4f}")
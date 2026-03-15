import math
import os
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from model import GPT

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

# =========================
# 路径
# =========================
data_path = "data/texts/wechat_sft2.txt"
tokenizer_path = "data/texts/my_tokenizer.json"

# 这里仍然从续写底座开始
base_model_path = "checkpoints_sft/minigpt_sft_step_2000.pt"

# 单独存微信 SFT，别和 LCCC 混在一起
save_dir = "checkpoints_wechat_sft2"
os.makedirs(save_dir, exist_ok=True)

best_model_path = os.path.join(save_dir, "minigpt_wechat_sft_best.pt")
latest_model_path = os.path.join(save_dir, "minigpt_wechat_sft_latest.pt")

# =========================
# 模型参数（必须和底座一致）
# =========================
embed_dim = 384
num_heads = 6
n_layer = 6
block_size = 256
dropout = 0.1

# =========================
# 微信 SFT 训练参数
# =========================
batch_size = 32
gradient_accumulation_steps = 4

lr = 5e-5
min_lr = 5e-6
weight_decay = 0.01
max_iters = 8000
warmup_iters = 100

eval_interval = 100
eval_iters = 50
save_every = 500
grad_clip = 1.0


resume_from_latest = False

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

USER_TAG = "用户："
ASSISTANT_TAG = "助手："

assistant_prefix_ids = tokenizer.encode(ASSISTANT_TAG).ids
print("assistant_prefix_ids =", assistant_prefix_ids)

def encode(s):
    return tokenizer.encode(s).ids

def decode(ids):
    return tokenizer.decode(ids)

# =========================
# 读取 SFT 样本
# 格式：
# 用户：xxx
# 助手：yyy
#
# 用户：aaa
# 助手：bbb
# =========================
with open(data_path, "r", encoding="utf-8") as f:
    raw_text = f.read().strip()

samples = [x.strip() for x in raw_text.split("\n\n") if x.strip()]

print("样本数 =", len(samples))
print("前2条样本：")
for s in samples[:2]:
    print("-----")
    print(s)

# train / val split
split_idx = int(0.9 * len(samples))
train_samples = samples[:split_idx]
val_samples = samples[split_idx:]

print("train samples:", len(train_samples))
print("val samples:", len(val_samples))

def find_sublist(lst, sub):
    """在 lst 中查找 sub 的起始位置，找不到返回 -1"""
    n, m = len(lst), len(sub)
    for i in range(n - m + 1):
        if lst[i:i + m] == sub:
            return i
    return -1

def build_sample_tensors(sample):
    """
    把一条样本变成:
    x: 输入 token
    y: 标签 token
    loss_mask: 只在 assistant 内容部分为1，其余为0
    """
    ids = encode(sample)

    # 给句尾补 EOS，帮助模型学会停止
    ids = ids + [eos_token_id]

    # 过长截断
    ids = ids[:block_size + 1]

    if len(ids) < 2:
        return None

    x = ids[:-1]
    y = ids[1:]

    # 默认全不算 loss
    loss_mask = [0] * len(y)

    # 找 "助手：" 的起始位置
    pos = find_sublist(x, assistant_prefix_ids)
    if pos == -1:
        return None

    # assistant 内容从 "助手：" 标签之后开始算
    start = pos + len(assistant_prefix_ids)

    for i in range(start, len(loss_mask)):
        loss_mask[i] = 1

    # 如果 assistant 内容一个 token 都没有，也丢弃
    if sum(loss_mask) == 0:
        return None

    # pad 到固定长度
    pad_len = block_size - len(x)
    if pad_len > 0:
        x = x + [pad_token_id] * pad_len
        y = y + [pad_token_id] * pad_len
        loss_mask = loss_mask + [0] * pad_len

    return (
        torch.tensor(x, dtype=torch.long),
        torch.tensor(y, dtype=torch.long),
        torch.tensor(loss_mask, dtype=torch.float32),
    )

def get_batch(split):
    source = train_samples if split == "train" else val_samples

    xs, ys, ms = [], [], []
    while len(xs) < batch_size:
        idx = torch.randint(len(source), (1,)).item()
        item = build_sample_tensors(source[idx])
        if item is None:
            continue
        x, y, m = item
        xs.append(x)
        ys.append(y)
        ms.append(m)

    xb = torch.stack(xs).to(device)
    yb = torch.stack(ys).to(device)
    mb = torch.stack(ms).to(device)
    return xb, yb, mb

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

# 加载续写底座
base_ckpt = torch.load(base_model_path, map_location=device)
model.load_state_dict(base_ckpt["model"])
print(f"已加载底座模型: {base_model_path}, step={base_ckpt.get('step')}")

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=lr,
    weight_decay=weight_decay,
    betas=(0.9, 0.95)
)

start_step = 0
best_val = 1e9

if resume_from_latest and os.path.exists(latest_model_path):
    ckpt = torch.load(latest_model_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    start_step = ckpt["step"] + 1
    best_val = ckpt.get("best_val", 1e9)
    print(f"已从微信 SFT latest 恢复训练，step={start_step}")

def compute_masked_loss(logits, targets, loss_mask):
    """
    logits: (B, T, V)
    targets: (B, T)
    loss_mask: (B, T)
    """
    B, T, V = logits.shape
    loss_all = F.cross_entropy(
        logits.view(B * T, V),
        targets.view(B * T),
        reduction="none",
        ignore_index=pad_token_id
    ).view(B, T)

    masked_loss = loss_all * loss_mask
    denom = loss_mask.sum().clamp(min=1.0)
    return masked_loss.sum() / denom

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb, mb = get_batch(split)
            logits, _ = model(xb, None)
            loss = compute_masked_loss(logits, yb, mb)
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
xb, yb, mb = get_batch("train")
print("train x shape:", xb.shape)
print("train y shape:", yb.shape)
print("train mask shape:", mb.shape)
print("一个 batch 中参与loss的token数:", mb.sum().item())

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

        if losses["val"] < best_val:
            best_val = losses["val"]
            save_checkpoint(best_model_path, step, best_val)
            print(f"[BEST] 已保存: {best_model_path}")

        save_checkpoint(latest_model_path, step, best_val)
        print(f"[LATEST] 已保存: {latest_model_path}")

    if step > 0 and step % save_every == 0:
        step_model_path = os.path.join(save_dir, f"minigpt_wechat_sft_step_{step}.pt")
        save_checkpoint(step_model_path, step, best_val)
        print(f"[SNAPSHOT] 已保存: {step_model_path}")

    optimizer.zero_grad()

    for _ in range(gradient_accumulation_steps):
        xb, yb, mb = get_batch("train")
        logits, _ = model(xb, None)
        loss = compute_masked_loss(logits, yb, mb)
        loss = loss / gradient_accumulation_steps
        loss.backward()

    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()

print("微信 SFT 训练完成！")
save_checkpoint(latest_model_path, max_iters - 1, best_val)
print(f"最终 latest 已保存到: {latest_model_path}")
print(f"best val loss = {best_val:.4f}")
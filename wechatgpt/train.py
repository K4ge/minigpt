import random
import torch
from tokenizers import Tokenizer
from model import GPT

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

# =========================
# 配置
# =========================
data_path = "data/texts/wechat_sft.txt"
tokenizer_path = "data/texts/my_tokenizer.json"
save_model_path = "data/texts/minigpt_model_chat.pt"

embed_dim = 256
num_heads = 8
n_layer = 4
block_size = 192
batch_size = 64
dropout = 0.2
lr = 2e-4
weight_decay = 0.1

max_iters = 4000
eval_interval = 200
eval_iters = 50

temperature = 0.9
top_k = 50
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

# 读取样本
with open(data_path, "r", encoding="utf-8") as f:
    raw_text = f.read()

print("文本前200个字符：")
print(raw_text[:200])
print("总字符数：", len(raw_text))

all_samples = [x.strip() for x in raw_text.split("\n\n") if x.strip()]
print("总样本数：", len(all_samples))
print("前3条样本：")
for i in range(min(3, len(all_samples))):
    print("-----")
    print(all_samples[i])

# 按样本切分 train / val
split_idx = int(0.9 * len(all_samples))
train_samples = all_samples[:split_idx]
val_samples = all_samples[split_idx:]

print("train_samples:", len(train_samples))
print("val_samples:", len(val_samples))

def build_one_sample(text):
    """
    一条样本:
    <user> ...
    <assistant> ... <EOS>

    只对 assistant 回复部分算 loss
    """
    sep = "<assistant>"
    if sep not in text:
        return None

    prompt_text, answer_text = text.split(sep, 1)
    prompt_text = prompt_text + sep
    answer_text = answer_text.strip()

    if not answer_text:
        return None

    full_text = prompt_text + " " + answer_text + " <EOS>"
    full_ids = encode(full_text)

    if len(full_ids) < 2:
        return None

    full_ids = full_ids[: block_size + 1]

    x_ids = full_ids[:-1]
    y_ids = full_ids[1:]

    prompt_ids = encode(prompt_text)
    prompt_len = len(prompt_ids)

    mask_len = min(max(prompt_len - 1, 0), len(y_ids))
    for i in range(mask_len):
        y_ids[i] = -100

    return x_ids, y_ids

def pad_batch(batch_samples):
    x_list = []
    y_list = []

    for text in batch_samples:
        sample = build_one_sample(text)
        if sample is None:
            continue

        x_ids, y_ids = sample

        pad_len = block_size - len(x_ids)
        if pad_len < 0:
            continue

        x_ids = x_ids + [pad_token_id] * pad_len
        y_ids = y_ids + [-100] * pad_len

        x_list.append(torch.tensor(x_ids, dtype=torch.long))
        y_list.append(torch.tensor(y_ids, dtype=torch.long))

    while len(x_list) < batch_size:
        text = random.choice(train_samples)
        sample = build_one_sample(text)
        if sample is None:
            continue

        x_ids, y_ids = sample
        pad_len = block_size - len(x_ids)
        if pad_len < 0:
            continue

        x_ids = x_ids + [pad_token_id] * pad_len
        y_ids = y_ids + [-100] * pad_len

        x_list.append(torch.tensor(x_ids, dtype=torch.long))
        y_list.append(torch.tensor(y_ids, dtype=torch.long))

    x = torch.stack(x_list[:batch_size]).to(device)
    y = torch.stack(y_list[:batch_size]).to(device)
    return x, y


def get_batch(split):
    data_source = train_samples if split == "train" else val_samples
    batch_samples = random.sample(data_source, batch_size)
    return pad_batch(batch_samples)


# 初始化模型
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
    weight_decay=weight_decay
)

# 测试 batch
x, y = get_batch("train")
print("train x shape:", x.shape)
print("train y shape:", y.shape)

x, y = get_batch("val")
print("val x shape:", x.shape)
print("val y shape:", y.shape)

# 看看一条样本是否合理
debug_sample = build_one_sample(train_samples[0])
if debug_sample is not None:
    dx, dy = debug_sample
    print("debug x decode:")
    print(decode(dx[:80]))
    print("debug y first 40:", dy[:40])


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


losses = estimate_loss()
print("初始loss:", losses)

for step in range(max_iters):
    if step % eval_interval == 0:
        losses = estimate_loss()
        print(
            f"step {step}: "
            f"train loss {losses['train']:.4f}, "
            f"val loss {losses['val']:.4f}"
        )

    xb, yb = get_batch("train")
    _, loss = model(xb, yb)

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

model.eval()

# 训练完简单测试
start_text = "<user> 你是谁？\n<assistant>"
start_ids = torch.tensor([encode(start_text)], dtype=torch.long, device=device)

generated = model.generate(
    start_ids,
    max_new_tokens=80,
    temperature=temperature,
    top_k=top_k
)[0].cpu().tolist()

result = decode(generated)
print("生成结果：")
print(result)

torch.save(model.state_dict(), save_model_path)
print(f"模型已保存到 {save_model_path}")
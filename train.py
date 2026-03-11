import random
import torch
from tokenizers import Tokenizer
from model import GPT

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

# =========================
# 配置
# =========================
data_path = "data/lccc_zh_chat_80mb.txt"
tokenizer_path = "data/my_tokenizer.json"
save_model_path = "data/minigpt_model_chat.pt"

embed_dim = 384
num_heads = 6
n_layer = 6
block_size = 256
batch_size = 96
dropout = 0.1
lr = 2e-4
weight_decay = 0.1

max_iters = 12000
eval_interval = 300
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
    用户:...
    助手:...<EOS>

    构造:
    x = input_ids[:-1]
    y = input_ids[1:]   # 右移一位，预测下一个token

    并且把 prompt 部分在 y 中设成 -100
    只让模型学习 助手回答部分
    """
    if "助手：" not in text:
        return None
    if "助手:" not in text and "助手：" in text:
        pass

    # 注意 NFKC 可能把全角冒号转半角，所以这里都兼容一下
    if "助手：" in text:
        sep = "助手："
    elif "助手:" in text:
        sep = "助手:"
    else:
        return None

    prompt_text, answer_text = text.split(sep, 1)
    prompt_text = prompt_text + sep
    full_text = prompt_text + answer_text

    full_ids = encode(full_text)

    # 至少要有两个 token 才能做 next-token prediction
    if len(full_ids) < 2:
        return None

    # 为了后面 x=[:-1], y=[1:] 后长度不超过 block_size
    full_ids = full_ids[: block_size + 1]

    x_ids = full_ids[:-1]
    y_ids = full_ids[1:]

    # prompt 的 token 长度
    prompt_ids = encode(prompt_text)
    prompt_len = len(prompt_ids)

    # y 的前 prompt_len-1 个位置属于 prompt 区域，不参与loss
    # 因为 y 是右移后的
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
start_text = "用户：你是谁？\n助手："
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
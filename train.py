import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer
from model import GPT

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

# 读取文本
with open("data/lccc_zh_chat_150mb.txt", "r", encoding="utf-8") as f:
    text = f.read()

print("文本前200个字符：")
print(text[:200])
print("总字符数：", len(text))

# 去重
tokenizer = Tokenizer.from_file("data/my_tokenizer.json")

vocab_size = tokenizer.get_vocab_size()
print("词表大小 vocab_size =", vocab_size)

def encode(s):
    return tokenizer.encode(s).ids

def decode(ids):
    return tokenizer.decode(ids)

data = encode(text)
print("编码后前100个 token：", data[:100])

data = torch.tensor(data, dtype=torch.long)
print("data.shape:", data.shape)

n = int(0.9 * len(data))   # 前90%做训练集
train_data = data[:n]
val_data = data[n:]

print("train_data.shape:", train_data.shape)
print("val_data.shape:", val_data.shape)


embed_dim = 384
num_heads = 6
n_layer = 6
block_size = 384
batch_size = 32
temperature = 0.9
dropout = 0.1
top_k = 50
lr = 2e-4

# 初始化模型
model = GPT(
    vocab_size=vocab_size,
    embed_dim=embed_dim,
    block_size=block_size,
    n_layer=n_layer,
    num_heads=num_heads,
    dropout=dropout
).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)

# def get_batch(split):
#     data_source = train_data if split == "train" else val_data
#
#     ix = torch.randint(len(data_source) - block_size, (batch_size,))
#     x = torch.stack([data_source[i:i + block_size] for i in ix])
#     y = torch.stack([data_source[i + 1:i + block_size + 1] for i in ix])
#
#     x = x.to(device)
#     y = y.to(device)
#
#     return x, y

def get_batch(split):
    data_source = train_data if split == "train" else val_data

    ix = torch.randint(len(data_source) - block_size, (batch_size,))
    x = torch.stack([data_source[i:i + block_size] for i in ix])

    y = x.clone()

    # response-only mask
    for i in range(batch_size):

        text = decode(x[i].tolist())

        pos = text.find("助手：")

        if pos != -1:
            prompt_ids = encode(text[:pos + len("助手：")])

            y[i, :len(prompt_ids)] = -100

    x = x.to(device)
    y = y.to(device)

    return x, y
x, y = get_batch("train")
print("train x shape:", x.shape)
print("train y shape:", y.shape)

x, y = get_batch("val")
print("val x shape:", x.shape)
print("val y shape:", y.shape)

eval_iters = 50

def estimate_loss():
    out = {}

    model.eval()

    with torch.no_grad():
        for split in ["train", "val"]:
            losses = torch.zeros(eval_iters)

            for k in range(eval_iters):
                x, y = get_batch(split)
                logits, loss = model(x, y)
                losses[k] = loss.item()

            out[split] = losses.mean().item()

    model.train()
    return out

losses = estimate_loss()
print(losses)

max_iters = 15000
eval_interval = 300

for step in range(max_iters):

    if step % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {step}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    x, y = get_batch("train")
    logits, loss = model(x, y)

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

model.eval()

start_text = "用户：你是谁？\n助手："
start_ids = torch.tensor([encode(start_text)], dtype=torch.long, device=device)

generated = model.generate(
    start_ids,
    max_new_tokens=1000,
    temperature=0.9,
    top_k=100
)[0].cpu().tolist()

result = decode(generated)
print("生成结果：")
print(result)
torch.save(model.state_dict(), "data/minigpt_model_chat.pt")
print("模型已保存到 data/minigpt_model_chat.pt")
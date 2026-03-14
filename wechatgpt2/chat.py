import torch
from tokenizers import Tokenizer
from model import GPT

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

temperature = 0.9
top_k = 40
max_new_tokens = 120

tokenizer = Tokenizer.from_file("data/texts/my_tokenizer.json")
vocab_size = tokenizer.get_vocab_size()
eos_token_id = tokenizer.token_to_id("<EOS>")

print("vocab_size =", vocab_size)
print("eos_token_id =", eos_token_id)

def encode(s):
    return tokenizer.encode(s).ids

def decode(ids):
    return tokenizer.decode(ids)

def generate_text(model, start_ids, block_size, eos_token_id, max_new_tokens=120, temperature=0.9, top_k=40):
    idx = start_ids.clone()

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]
        logits, _ = model(idx_cond)

        logits = logits[:, -1, :] / temperature

        if top_k is not None:
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = float("-inf")

        probs = torch.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        next_token_id = next_token.item()

        idx = torch.cat((idx, next_token), dim=1)

        if next_token_id == eos_token_id:
            break

    return decode(idx[0].tolist()).replace("<EOS>", "").strip()

# ===== 加载 checkpoint =====
ckpt_path = "checkpoints/minigpt_best.pt"
ckpt = torch.load(ckpt_path, map_location=device)

config = ckpt["config"]
print("checkpoint step =", ckpt.get("step"))
print("best val =", ckpt.get("best_val"))

# 从 checkpoint 读取模型参数
embed_dim = config["embed_dim"]
num_heads = config["num_heads"]
n_layer = config["n_layer"]
block_size = config["block_size"]
dropout = config["dropout"]

print("embed_dim =", embed_dim)
print("num_heads =", num_heads)
print("n_layer =", n_layer)
print("block_size =", block_size)
print("dropout =", dropout)

model = GPT(
    vocab_size=vocab_size,
    embed_dim=embed_dim,
    block_size=block_size,
    n_layer=n_layer,
    num_heads=num_heads,
    dropout=dropout
).to(device)

model.load_state_dict(ckpt["model"])
model.eval()

print("模型加载完成！")

while True:
    prompt = input("\n请输入开头（直接回车退出）：").strip()
    if prompt == "":
        break

    start_ids = torch.tensor([encode(prompt)], dtype=torch.long, device=device)

    with torch.no_grad():
        result = generate_text(
            model,
            start_ids,
            block_size=block_size,
            eos_token_id=eos_token_id,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k
        )

    print("\n续写结果：")
    print(result)
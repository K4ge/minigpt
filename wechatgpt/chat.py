import torch
from tokenizers import Tokenizer
from model import GPT

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

# ====== 必须和训练保持一致 ======
embed_dim = 384
num_heads = 6
n_layer = 6
block_size = 256
dropout = 0.1
temperature = 0.8
top_k = 10

embed_dim = 256
num_heads = 8
n_layer = 4
block_size = 192
batch_size = 64
dropout = 0.2
lr = 2e-4
weight_decay = 0.1
# ================================

tokenizer = Tokenizer.from_file("../data/texts/my_tokenizer.json")
vocab_size = tokenizer.get_vocab_size()
eos_token_id = tokenizer.token_to_id("<EOS>")

print("vocab_size =", vocab_size)
print("eos_token_id =", eos_token_id)

def encode(s):
    return tokenizer.encode(s).ids

def decode(ids):
    return tokenizer.decode(ids)

def generate_reply(model, start_ids, max_new_tokens=100, temperature=0.9, top_k=20):
    idx = start_ids.clone()
    prompt_text = decode(start_ids[0].tolist())
    generated_part = ""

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

        # 先拼上
        idx = torch.cat((idx, next_token), dim=1)

        # 如果生成到 <EOS>，直接停
        if next_token_id == eos_token_id:
            full_text = decode(idx[0].tolist())
            generated_part = full_text[len(prompt_text):]
            generated_part = generated_part.replace("<EOS>", "")
            break

        full_text = decode(idx[0].tolist())
        generated_part = full_text[len(prompt_text):]

        # 兜底停止：如果生成出下一轮用户，也停
        if "<user>" in generated_part:
            generated_part = generated_part.split("<user>", 1)[0]
            break

    return generated_part.strip()

model = GPT(
    vocab_size=vocab_size,
    embed_dim=embed_dim,
    block_size=block_size,
    n_layer=n_layer,
    num_heads=num_heads,
    dropout=dropout
).to(device)

model.load_state_dict(torch.load("../data/texts/minigpt_model_chat.pt", map_location=device))
model.eval()

print("模型加载完成！")

while True:
    prompt = input("\n请输入提示词（直接回车退出）：").strip()
    if prompt == "":
        break

    prompt_text = f"<user> {prompt}\n<assistant> "
    start_ids = torch.tensor([encode(prompt_text)], dtype=torch.long, device=device)

    with torch.no_grad():
        answer = generate_reply(
            model,
            start_ids,
            max_new_tokens=80,
            temperature=temperature,
            top_k=top_k
        )

    print("\n生成结果：")
    print("助手：" + answer)
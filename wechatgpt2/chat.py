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

def strip_prompt_from_result(full_text: str, prompt: str) -> str:
    """
    把生成结果前面的 prompt 切掉，只保留模型新生成的部分
    """
    if full_text.startswith(prompt):
        return full_text[len(prompt):].strip()
    return full_text.strip()

def build_prompt_from_history(history, current_user_input):
    """
    history: [(user_text, assistant_text), ...]
    current_user_input: 当前用户输入
    """
    parts = []

    for u, a in history:
        parts.append(f"用户：{u}\n助手：{a}")

    parts.append(f"用户：{current_user_input}\n助手：")
    return "\n".join(parts)


def extract_assistant_reply(full_text: str, prompt_text: str) -> str:
    """
    从完整生成文本里裁出“助手”的新增回答部分
    """
    full_text = full_text.replace("<EOS>", "").strip()

    if full_text.startswith(prompt_text):
        reply = full_text[len(prompt_text):].strip()
    else:
        reply = full_text.strip()

    # 如果模型继续生成了下一轮“用户：”，就截断
    next_user_pos = reply.find("用户：")
    if next_user_pos != -1:
        reply = reply[:next_user_pos].strip()

    return reply.strip()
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
ckpt_path = "checkpoints_wechat_sft2/minigpt_wechat_sft_best.pt"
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
history = []   # 保存上下文：(用户, 助手)
while True:
    prompt = input("\n你：").strip()
    if prompt == "":
        break

    prompt_text = f"用户：{prompt}\n助手："
    start_ids = torch.tensor([encode(prompt_text)], dtype=torch.long, device=device)

    with torch.no_grad():
        full_result = generate_text(
            model,
            start_ids,
            block_size=block_size,
            eos_token_id=eos_token_id,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k
        )

    result = strip_prompt_from_result(full_result, prompt_text)

    print("\n助手：")
    print(result if result else "……")
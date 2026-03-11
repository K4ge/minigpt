import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)


# ====== 这里要和训练时保持一致 ======
embed_dim = 384
num_heads = 6
n_layer = 6
block_size = 256
dropout = 0.1
# ====================================
embed_dim = 384
num_heads = 6
n_layer = 6
block_size = 256
batch_size = 32
temperature = 0.9
dropout = 0.1
top_k = 20

tokenizer = Tokenizer.from_file("data/my_tokenizer.json")
vocab_size = tokenizer.get_vocab_size()


def encode(s):
    return tokenizer.encode(s).ids


def decode(ids):
    return tokenizer.decode(ids)


class SelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout):
        super().__init__()

        assert embed_dim % num_heads == 0

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)

        self.proj = nn.Linear(embed_dim, embed_dim)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape

        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        Q = Q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        score = Q @ K.transpose(-2, -1)
        score = score / (self.head_dim ** 0.5)

        mask = torch.tril(torch.ones(T, T, device=x.device))
        score = score.masked_fill(mask == 0, float('-inf'))

        att = torch.softmax(score, dim=-1)
        att = self.attn_dropout(att)

        out = att @ V
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.proj(out)
        out = self.resid_dropout(out)

        return out


class Block(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout):
        super().__init__()

        self.ln1 = nn.LayerNorm(embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim)

        self.attention = SelfAttention(embed_dim, num_heads, dropout)

        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, vocab_size, embed_dim, block_size, n_layer, num_heads, dropout):
        super().__init__()

        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(block_size, embed_dim)

        self.blocks = nn.Sequential(
            *[Block(embed_dim, num_heads, dropout) for _ in range(n_layer)]
        )

        self.ln_f = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size)

        self.block_size = block_size

    def forward(self, idx, targets=None):
        B, T = idx.shape

        tok_emb = self.token_embedding(idx)
        pos = torch.arange(T, device=idx.device)
        pos_emb = self.position_embedding(pos)

        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is not None:
            B, T, C = logits.shape
            logits_2d = logits.view(B * T, C)
            targets_1d = targets.view(B * T)
            loss = F.cross_entropy(logits_2d, targets_1d)
        else:
            loss = None

        return logits, loss

    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)

            logits = logits[:, -1, :]
            logits = logits / temperature

            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = float('-inf')

            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            idx = torch.cat((idx, next_token), dim=1)

        return idx


model = GPT(
    vocab_size=vocab_size,
    embed_dim=embed_dim,
    block_size=block_size,
    n_layer=n_layer,
    num_heads=num_heads,
    dropout=dropout
).to(device)

model.load_state_dict(torch.load("data/minigpt_model.pt", map_location=device))
model.eval()

print("模型加载完成！")

while True:
    prompt = input("\n请输入提示词（直接回车退出）：").strip()
    if prompt == "":
        break
    top_k
    start_ids = torch.tensor([encode(prompt)], dtype=torch.long, device=device)

    with torch.no_grad():
        generated = model.generate(
            start_ids,
            max_new_tokens=20,
            temperature=temperature,
            top_k=top_k
        )[0].cpu().tolist()

    result = decode(generated)
    print("\n生成结果：")
    print(result)
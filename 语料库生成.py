import os
from datasets import load_dataset

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

dataset = load_dataset(
    "thu-coai/lccc",
    "base",
    split="train",
    streaming=True,
    trust_remote_code=True
)

output_file = open("lccc_zh_50mb_clean.txt", "w", encoding="utf-8")

size_limit = 50 * 1024 * 1024
current_size = 0

for i, x in enumerate(dataset):
    dialog = x["dialog"]

    lines = []
    for j, sentence in enumerate(dialog):
        sentence = sentence.strip()
        if not sentence:
            continue

        # 去掉中文里被分开的空格
        sentence = sentence.replace(" ", "")

        role = "A" if j % 2 == 0 else "B"
        lines.append(f"{role}: {sentence}")

    text = "\n".join(lines).strip() + "\n\n"
    if not text:
        continue

    output_file.write(text)
    current_size += len(text.encode("utf-8"))

    if i % 1000 == 0:
        print(f"dialogs: {i}, size: {current_size / 1024 / 1024:.2f} MB")

    if current_size >= size_limit:
        break

output_file.close()
print("finished!")
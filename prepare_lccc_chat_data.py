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

os.makedirs("data", exist_ok=True)

output_path = "data/lccc_zh_chat_80mb.txt"
size_limit = 80 * 1024 * 1024  # 150MB

current_size = 0
sample_count = 0
stop_flag = False

with open(output_path, "w", encoding="utf-8") as f:
    for i, x in enumerate(dataset):
        if stop_flag:
            break

        dialog = x["dialog"]

        # 偶数轮当用户，奇数轮当助手
        for j in range(0, len(dialog) - 1, 2):
            user = dialog[j].strip().replace(" ", "")
            assistant = dialog[j + 1].strip().replace(" ", "")

            if not user or not assistant:
                continue

            # 每条样本加 <EOS>
            text = f"用户：{user}\n助手：{assistant}<EOS>\n\n"
            b = text.encode("utf-8")

            if current_size + len(b) > size_limit:
                stop_flag = True
                break

            f.write(text)
            current_size += len(b)
            sample_count += 1

        if i % 1000 == 0:
            print(
                f"dialogs: {i}, samples: {sample_count}, "
                f"size: {current_size / 1024 / 1024:.2f} MB"
            )

print("finished!")
print("output file:", output_path)
print("total samples:", sample_count)
print("final size: %.2f MB" % (current_size / 1024 / 1024))
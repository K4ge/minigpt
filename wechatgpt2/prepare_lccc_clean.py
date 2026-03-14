import re

INPUT = "data/texts/lccc.txt"
OUTPUT = "data/texts/lccc_clean.txt"

with open(INPUT, "r", encoding="utf-8") as f:
    lines = f.readlines()

clean_lines = []

for line in lines:
    line = line.strip()

    if not line:
        continue

    # 去掉 token 空格
    line = re.sub(r"\s+", "", line)

    # 标点压缩
    line = re.sub(r"。{2,}", "。", line)
    line = re.sub(r"\.{3,}", "...", line)

    clean_lines.append(line)

with open(OUTPUT, "w", encoding="utf-8") as f:
    for l in clean_lines:
        f.write(l + "\n")

print("done")
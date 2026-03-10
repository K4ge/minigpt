import re

input_path = "data/wiki_zh_10mb.txt"
output_path = "data/wiki_zh_10mb_clean2.txt"

drop_titles = {"参考文献", "外部链接", "参见", "注释"}

def is_mostly_ascii(line):
    if not line:
        return False

    ascii_like_count = sum(
        1 for ch in line
        if ord(ch) < 128
    )
    ratio = ascii_like_count / len(line)
    return ratio > 0.6

def has_chinese(line):
    return re.search(r'[\u4e00-\u9fff]', line) is not None

with open(input_path, "r", encoding="utf-8") as f:
    text = f.read()

# 1) 统一换行
text = text.replace("\r\n", "\n").replace("\r", "\n")

# 2) 按行处理
lines = text.split("\n")
clean_lines = []

for line in lines:
    line = line.strip()

    if line == "":
        clean_lines.append("")
        continue

    if line in drop_titles:
        continue

    if len(line) < 3:
        continue

    # 新规则1：整行几乎没中文，就丢
    if not has_chinese(line):
        continue

    # 新规则2：ASCII 占比太高，且行比较长，就丢
    if len(line) >= 20 and is_mostly_ascii(line):
        continue

    clean_lines.append(line)

text = "\n".join(clean_lines)

# 3) 压缩过多空行
text = re.sub(r"\n{3,}", "\n\n", text)

with open(output_path, "w", encoding="utf-8") as f:
    f.write(text)

print("清洗完成！")
print("输出文件：", output_path)
print("清洗后字符数：", len(text))
print("前500个字符：")
print(text[:500])
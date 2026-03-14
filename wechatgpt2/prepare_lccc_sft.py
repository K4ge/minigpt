import os
import re
from datasets import load_dataset

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

OUTPUT_PATH = "data/texts/lccc_sft.txt"

# 目标大小（可改）
SIZE_LIMIT_MB = 10
SIZE_LIMIT = SIZE_LIMIT_MB * 1024 * 1024

# 问句可以短
MIN_QUESTION_LEN = 1

# 回答必须相对长一点
MIN_ANSWER_LEN = 15

# 过滤一些特别短、体验差的回答
BAD_SHORT_ANSWERS = {
    "嗯", "嗯嗯", "哦", "哦哦", "好的", "好吧", "是吗", "哈哈",
    "哈哈哈", "呵呵", "行吧", "在吗", "是的", "不是", "有啊",
    "没有", "可以", "行啊", "好呀", "晚安", "早安", "心疼你",
    "那很好啊", "升了继续", "我瞎说的", "你也是哈", "好了咯"
}

REMOVE_INNER_SPACES = True

def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        return ""

    text = text.strip()

    # 压缩空白
    text = re.sub(r"\s+", " ", text)

    # 去掉内部空格
    if REMOVE_INNER_SPACES:
        text = text.replace(" ", "")

    # 压缩重复标点
    text = re.sub(r"。{2,}", "。", text)
    text = re.sub(r"！{3,}", "！！", text)
    text = re.sub(r"？{3,}", "？？", text)
    text = re.sub(r"\.{4,}", "...", text)

    return text.strip()
def is_noise(text: str) -> bool:
    if not text:
        return True

    noise_keywords = [
        "撤回了一条消息",
        "拍了拍",
        "加入了群聊",
        "移出了群聊",
        "邀请你加入群聊",
        "消息已发出，但被对方拒收了",
    ]
    for kw in noise_keywords:
        if kw in text:
            return True

    if re.fullmatch(r"[\W_]+", text):
        return True

    return False


def valid_question(text: str) -> bool:
    pure = re.sub(r"\s+", "", text)
    return len(pure) >= MIN_QUESTION_LEN


def valid_answer(text: str) -> bool:
    pure = re.sub(r"\s+", "", text)

    if len(pure) < MIN_ANSWER_LEN:
        return False

    if pure in BAD_SHORT_ANSWERS:
        return False

    return True


def build_samples_from_dialog(dialog):
    """
    只取严格相邻的一问一答：
    dialog[i] -> dialog[i+1]

    如果回答太短，就整对丢弃。
    不会跳成 dialog[i] -> dialog[i+2]
    """
    samples = []

    if not isinstance(dialog, list) or len(dialog) < 2:
        return samples

    cleaned = []
    for utt in dialog:
        if not isinstance(utt, str):
            continue

        utt = normalize_text(utt)
        if is_noise(utt):
            continue

        cleaned.append(utt)

    if len(cleaned) < 2:
        return samples

    # 严格只看相邻 pair，不做跳跃配对
    for i in range(len(cleaned) - 1):
        q = cleaned[i]
        a = cleaned[i + 1]

        # 只要这对里有一个不合格，就整对丢掉
        if not valid_question(q):
            continue
        if not valid_answer(a):
            continue

        sample = f"<user>{q}\n<assistant>{a}"
        samples.append(sample)

    return samples


def main():
    print("开始流式加载 LCCC...")
    dataset = load_dataset(
        "thu-coai/lccc",
        "base",
        split="train",
        streaming=True,
        trust_remote_code=True
    )

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    total_size = 0
    raw_dialog_count = 0
    kept_sample_count = 0

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for x in dataset:
            raw_dialog_count += 1
            dialog = x.get("dialog", [])

            # 每个 sample 单独处理，绝不跨 sample
            samples = build_samples_from_dialog(dialog)

            for s in samples:
                block = s + "\n\n"
                block_bytes = block.encode("utf-8")

                if total_size + len(block_bytes) > SIZE_LIMIT:
                    print("达到目标大小，停止写入。")
                    print(f"输出文件: {OUTPUT_PATH}")
                    print(f"最终大小: {total_size / 1024 / 1024:.2f} MB")
                    print(f"扫描 dialog 数: {raw_dialog_count}")
                    print(f"保留 sample 数: {kept_sample_count}")
                    return

                f.write(block)
                total_size += len(block_bytes)
                kept_sample_count += 1

            if raw_dialog_count % 5000 == 0:
                print(
                    f"已扫描 {raw_dialog_count} 条 dialog，"
                    f"保留 {kept_sample_count} 条 sample，"
                    f"当前大小 {total_size / 1024 / 1024:.2f} MB"
                )

    print("完成。")
    print(f"输出文件: {OUTPUT_PATH}")
    print(f"最终大小: {total_size / 1024 / 1024:.2f} MB")
    print(f"扫描 dialog 数: {raw_dialog_count}")
    print(f"保留 sample 数: {kept_sample_count}")


if __name__ == "__main__":
    main()
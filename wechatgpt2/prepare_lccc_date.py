import os
import re
from datasets import load_dataset

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# 输出文件
OUTPUT_PATH = "data/texts/lccc.txt"

# 目标大小：20MB
SIZE_LIMIT = 50 * 1024 * 1024

# ===== 过滤参数，可自己调 =====
MIN_UTT_LEN = 12          # 单句最少字数，小于这个就丢掉
MIN_DIALOG_TURNS = 4     # 一条对话至少保留多少句
MIN_DIALOG_CHARS = 50    # 一条对话总字数至少多少
MAX_DIALOG_TURNS = 30    # 最多保留前多少句，避免个别太长
AUTO_ADD_PUNCT = False   # LCCC 原始比较口语，建议先别乱补句号


def normalize_text(text: str) -> str:
    text = text.strip()

    # 压缩空白
    text = re.sub(r"\s+", " ", text)

    # 去掉一些常见占位
    bad_tokens = [
        "[图片]", "[视频]", "[语音]", "[动画表情]", "[表情]",
        "[文件]", "[链接]", "[位置]", "[通话]", "[语音通话]", "[视频通话]",
    ]
    for t in bad_tokens:
        text = text.replace(t, "")

    # 去掉 @所有人 / @某人
    text = re.sub(r"@所有人", "", text)
    text = re.sub(r"@[\w\u4e00-\u9fff·\-_]+", "", text)

    # 压缩空白
    text = re.sub(r"\s+", " ", text).strip()
    return text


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

    # 纯数字、纯符号、太短垃圾
    if re.fullmatch(r"[\W_]+", text):
        return True

    return False


def maybe_add_punct(text: str) -> str:
    if not text:
        return text
    if not AUTO_ADD_PUNCT:
        return text
    if text[-1] in "。！？!?，,；;：:…~～、】【）》」』’\"'":
        return text
    return text + "。"


def valid_utterance(text: str) -> bool:
    """
    判断一句话值不值得保留
    """
    if not text:
        return False

    # 去掉空格后看长度
    pure = re.sub(r"\s+", "", text)

    if len(pure) < MIN_UTT_LEN:
        return False

    # 过滤一些很水的短口头禅
    bad_short_set = {
        "嗯", "嗯嗯", "哦", "哦哦", "好的", "好吧", "是吗", "哈哈",
        "哈哈哈", "呵呵", "行吧", "在吗", "是的", "不是", "有啊",
        "没有", "可以", "行啊", "好呀", "晚安", "早安"
    }
    if pure in bad_short_set:
        return False

    return True


def build_dialog_text(dialog):
    """
    保留较长且较有信息量的对话
    输出格式示例：

    今天天气不错
    适合出去走走
    你下午有空吗
    我可能晚点有空
    """

    cleaned = []

    for utt in dialog[:MAX_DIALOG_TURNS]:
        if not isinstance(utt, str):
            continue

        utt = normalize_text(utt)
        if is_noise(utt):
            continue
        if not valid_utterance(utt):
            continue

        utt = maybe_add_punct(utt)
        cleaned.append(utt)

    if len(cleaned) < MIN_DIALOG_TURNS:
        return ""

    total_chars = sum(len(re.sub(r"\s+", "", x)) for x in cleaned)
    if total_chars < MIN_DIALOG_CHARS:
        return ""

    # 每句一行，对话之间空一行
    return "\n".join(cleaned).strip()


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

    current_size = 0
    raw_dialogs = 0
    kept_dialogs = 0

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for x in dataset:
            raw_dialogs += 1

            dialog = x.get("dialog", [])
            text = build_dialog_text(dialog)

            if not text:
                continue

            block = text + "\n\n"
            block_bytes = block.encode("utf-8")

            if current_size + len(block_bytes) > SIZE_LIMIT:
                break

            f.write(block)
            current_size += len(block_bytes)
            kept_dialogs += 1

            if raw_dialogs % 5000 == 0:
                print(
                    f"已扫描 {raw_dialogs} 条对话，"
                    f"保留 {kept_dialogs} 条，"
                    f"当前大小 {current_size / 1024 / 1024:.2f} MB"
                )

    print("\n完成。")
    print(f"输出文件: {OUTPUT_PATH}")
    print(f"最终大小: {current_size / 1024 / 1024:.2f} MB")
    print(f"扫描对话数: {raw_dialogs}")
    print(f"保留对话数: {kept_dialogs}")


if __name__ == "__main__":
    main()
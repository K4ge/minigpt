import re
from datetime import datetime
from pathlib import Path
from tokenizers import Tokenizer

# =========================
# 路径
# =========================
INPUT_DIR = Path("../data/texts")
OUTPUT_FILE = INPUT_DIR / "wechat_sft.txt"
TOKENIZER_PATH = INPUT_DIR / "my_tokenizer.json"

# =========================
# 合并与清洗参数
# =========================
MERGE_TIME_GAP_SECONDS = 1200
AUTO_ADD_PUNCT = True

# =========================
# SFT 过滤参数
# =========================
MIN_QUESTION_LEN = 1      # 问句可以很短
MIN_ANSWER_LEN = 6        # 回答不能太短，可改成 8 再严格一点
MAX_TEXT_LEN = 300        # 单条最长截断，防止极长消息

# tokenizer 兼容性过滤
MAX_TOKEN_CHAR_RATIO = 3.5
MIN_CHAR_LEN_FOR_RATIO = 4

# 特别短且很差的回答
BAD_SHORT_ANSWERS = {
    "蘩"
}

# =========================
# tokenizer
# =========================
tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
unk_token_id = tokenizer.token_to_id("[UNK]")


def remove_pat_pat(text: str) -> str:
    """
    删除“拍了拍”相关内容
    """
    text = text.strip()
    pattern = re.compile(r'[^。！？!\?\n]*拍了拍[^。！？!\?\n]*(?:[。！？!\?]|$)')
    text = re.sub(pattern, '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def remove_mentions(text: str) -> str:
    """
    删除 @所有人 / @某人
    """
    text = re.sub(r'@所有人', '', text)
    text = re.sub(r'@[\w\u4e00-\u9fff·\-_]+', '', text)
    text = re.sub(r'[ \t]+', ' ', text).strip()
    return text


def is_relay_or_link_message(text: str) -> bool:
    """
    判断是否是接龙 / 链接类垃圾消息
    """
    t = text.strip()

    if not t:
        return True

    if t.startswith("[链接]"):
        return True

    if "接龙" in t:
        return True

    numbered_items = re.findall(r'\b\d+\s*[\.、]\s*', t)
    if len(numbered_items) >= 3:
        return True

    return False


def normalize_text(text: str) -> str:
    """
    基础清理
    """
    text = text.strip()
    text = re.sub(r"[ \t]+", " ", text)

    text = remove_pat_pat(text)
    text = remove_mentions(text)

    text = re.sub(r"[ \t]+", " ", text).strip()
    return text

def looks_like_noise_message(text: str) -> bool:
    """
    判断是否为要过滤的无效消息
    """
    text = text.strip()

    if not text:
        return True

    # ===== 撤回 =====
    if "撤回了一条消息" in text:
        return True

    # ===== 红包 =====
    if "领取了你的红包" in text:
        return True
    if "领取了红包" in text:
        return True

    if "接龙" in text:
        return True

    # ===== 转发 =====
    if "[转发的聊天记录]" in text:
        return True

    # ===== URL / 广告 =====
    if "http://" in text or "https://"  in text or "://"  in text or ":/"  in text:
        return True

    if re.search(r'\b[a-zA-Z0-9\-]+\.(com|cn|top|net|org|ru|cc)\b', text):
        return True

    # ===== 淘宝诈骗模板 =====
    spam_keywords = [
        "点击链接",
        "點擊鏈接",
        "复制整句话",
        "復制整句话",
        "移步到",
        "桃宝",
        "淘宝",
        "匋寳"
        "接龙"
    ]
    for kw in spam_keywords:
        if kw in text:
            return True

    # ===== 纯方括号消息 =====
    if re.fullmatch(r"\[.*?\]", text):
        return True

    # ===== 通话类 =====
    if re.match(r"^\[(语音通话|视频通话|通话)\]", text):
        return True

    # ===== 系统消息 =====
    noise_keywords = [
        "加入了群聊",
        "移出了群聊",
        "邀请你加入群聊",
        "你邀请",
        "通过扫描",
        "已成为群管理员",
        "修改群名为",
        "群聊已被解散",
        "消息已发出，但被对方拒收了",
        "开启了朋友验证",
        "以下是新消息",
        "查看更多消息",
    ]
    for kw in noise_keywords:
        if kw in text:
            return True

    # ===== 符号比例异常 =====
    pure = re.sub(r"\s+", "", text)

    chinese_chars = re.findall(r'[\u4e00-\u9fff]', pure)
    letters = re.findall(r'[a-zA-Z]', pure)
    digits = re.findall(r'[0-9]', pure)
    symbols = re.findall(r'[^a-zA-Z0-9\u4e00-\u9fff]', pure)

    if len(symbols) > len(pure) * 0.4:
        return True

    if len(letters) > len(pure) * 0.5:
        return True

    # ===== 乱码字符 =====
    if "�" in text:
        return True

    # ===== 过短无意义 =====
    if len(pure) <= 1:
        return True

    return False


def maybe_add_punct(text: str) -> str:
    """
    如果句尾没标点，自动补标点
    """
    if not text:
        return text

    if not AUTO_ADD_PUNCT:
        return text

    if text[-1] in "。！？!?，,；;：:…~～、】【）》」』’\"'":
        return text

    return text + "。"


def smart_join_texts(texts):
    """
    把连续消息合并成更自然的一行
    """
    if not texts:
        return ""

    result = texts[0].strip()

    for nxt in texts[1:]:
        nxt = nxt.strip()
        if not nxt:
            continue

        if result and result[-1] in "。！？!?；;":
            result += " " + nxt
        else:
            result += nxt

    return result.strip()


def parse_wechat_file(filepath: Path):
    """
    解析单个微信导出 txt
    """
    time_line_pattern = re.compile(
        r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) '(.+?)'$"
    )

    with open(filepath, "r", encoding="utf-8") as f:
        lines = [line.rstrip("\n") for line in f]

    messages = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i].strip()
        match = time_line_pattern.match(line)

        if not match:
            i += 1
            continue

        time_str = match.group(1)
        name = match.group(2)

        i += 1
        content_lines = []

        while i < n and not time_line_pattern.match(lines[i].strip()):
            raw_line = lines[i].rstrip()
            if raw_line.strip() != "":
                content_lines.append(raw_line.strip())
            i += 1

        text = "\n".join(content_lines).strip()
        text = normalize_text(text)

        if looks_like_noise_message(text):
            continue

        try:
            dt = datetime.strptime(time_str, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue

        messages.append({
            "time": dt,
            "name": name,
            "text": text,
            "source_file": filepath.name,
        })

    return messages


def merge_consecutive_messages(messages, max_gap_seconds=1200):
    """
    连续同一人、时间间隔较短的消息合并
    """
    if not messages:
        return []

    merged = []

    current_name = messages[0]["name"]
    current_time = messages[0]["time"]
    current_texts = [messages[0]["text"]]
    current_source = messages[0]["source_file"]

    for msg in messages[1:]:
        msg_name = msg["name"]
        msg_time = msg["time"]
        msg_text = msg["text"]

        gap = (msg_time - current_time).total_seconds()

        if msg_name == current_name and gap <= max_gap_seconds:
            current_texts.append(msg_text)
            current_time = msg_time
        else:
            merged.append({
                "name": current_name,
                "time": current_time,
                "text": smart_join_texts(current_texts),
                "source_file": current_source,
            })

            current_name = msg_name
            current_time = msg_time
            current_texts = [msg_text]
            current_source = msg["source_file"]

    merged.append({
        "name": current_name,
        "time": current_time,
        "text": smart_join_texts(current_texts),
        "source_file": current_source,
    })

    return merged


def collect_target_files(input_dir: Path):
    """
    收集所有 私聊*.txt / 群聊*.txt
    """
    files = []
    for p in input_dir.glob("*.txt"):
        if p.name in {"wechat_all.txt", "wechat_sft.txt"}:
            continue
        if p.name.startswith("私聊") or p.name.startswith("群聊"):
            files.append(p)

    return sorted(files, key=lambda x: x.name)


def valid_question(text: str) -> bool:
    pure = re.sub(r"\s+", "", text)
    return len(pure) >= MIN_QUESTION_LEN


def valid_answer(text: str) -> bool:
    pure = re.sub(r"\s+", "", text)

    if len(pure) < MIN_ANSWER_LEN:
        return False

    if pure in BAD_SHORT_ANSWERS:
        return False

    # 至少包含1个中文
    if not re.search(r'[\u4e00-\u9fff]', pure):
        return False

    return True


def clamp_text(text: str) -> str:
    text = text.strip()
    if len(text) > MAX_TEXT_LEN:
        return text[:MAX_TEXT_LEN]
    return text


def tokenizer_text_ok(text: str) -> bool:
    """
    用 my_tokenizer.json 检查文本是否对当前 tokenizer 过于不友好。
    注意：不是删内部 token，而是整句通过/整句丢弃。
    """
    text = text.strip()
    if not text:
        return False

    try:
        enc = tokenizer.encode(text)
    except Exception:
        return False

    ids = enc.ids
    if not ids:
        return False

    # 如果出现 [UNK]，直接丢掉
    if unk_token_id is not None and unk_token_id in ids:
        return False

    char_len = len(re.sub(r"\s+", "", text))
    token_len = len(ids)

    if char_len >= MIN_CHAR_LEN_FOR_RATIO:
        ratio = token_len / max(char_len, 1)
        if ratio > MAX_TOKEN_CHAR_RATIO:
            return False

    return True


def build_sft_samples(messages):
    """
    从“已合并”的消息里，构建严格相邻的一问一答：
    - 只取相邻 pair
    - 必须是不同人
    - 绝不跳过中间消息
    - 如果回答不合格，整对丢掉
    - 如果文本对当前 tokenizer 太不友好，整对丢掉
    """
    samples = []

    for i in range(len(messages) - 1):
        a = messages[i]
        b = messages[i + 1]

        # 必须相邻、必须不同人
        if a["name"] == b["name"]:
            continue

        q = maybe_add_punct(clamp_text(a["text"]))
        ans = maybe_add_punct(clamp_text(b["text"]))

        # 基础长度过滤
        if not valid_question(q):
            continue
        if not valid_answer(ans):
            continue

        # tokenizer 兼容性过滤：整对丢掉，不做跳配
        if not tokenizer_text_ok(q):
            continue
        if not tokenizer_text_ok(ans):
            continue

        sample = f"用户：{q}\n助手：{ans}"
        samples.append(sample)

    return samples


def save_sft_samples(samples, output_file: Path):
    with open(output_file, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(s + "\n\n")


def main():
    files = collect_target_files(INPUT_DIR)

    if not files:
        print("没有找到要处理的 txt 文件，请检查目录。")
        return

    print(f"共找到 {len(files)} 个聊天文件：")
    for p in files:
        print(" -", p.name)

    all_merged_messages = []

    for fp in files:
        msgs = parse_wechat_file(fp)
        msgs = merge_consecutive_messages(msgs, max_gap_seconds=MERGE_TIME_GAP_SECONDS)
        print(f"{fp.name} -> 清洗并合并后保留 {len(msgs)} 条消息")
        all_merged_messages.extend(msgs)

    # 全局按时间排序
    all_merged_messages.sort(key=lambda x: x["time"])

    print(f"\n总合并消息数: {len(all_merged_messages)}")

    samples = build_sft_samples(all_merged_messages)
    print(f"SFT 样本数: {len(samples)}")

    save_sft_samples(samples, OUTPUT_FILE)

    print(f"已输出 SFT 文件: {OUTPUT_FILE}")

    print("\n前 20 条样本预览：")
    for i, s in enumerate(samples[:20], 1):
        print(f"\n----- sample {i} -----")
        print(s)


if __name__ == "__main__":
    main()
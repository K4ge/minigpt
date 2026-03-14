import re
from datetime import datetime
from pathlib import Path

# 输入目录：放所有微信 txt 的目录
INPUT_DIR = Path("../data/texts")

# 输出文件
OUTPUT_FILE = INPUT_DIR / "wechat_all.txt"

# 是否给句子末尾自动补标点
AUTO_ADD_PUNCT = True

# 是否在每条消息之间加换行
JOIN_WITH_NEWLINE = True


# 连续同一人发言，时间差小于这个值就合并
MERGE_TIME_GAP_SECONDS = 1200

# 是否自动补标点
AUTO_ADD_PUNCT = True

# 输出时每条之间是否换行
JOIN_WITH_NEWLINE = True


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
    例如：
    @雅雅。
    跑步打卡，本周最后一天了@所有人。
    """
    # 删 @所有人
    text = re.sub(r'@所有人', '', text)

    # 删普通 @某人
    # 匹配 @后面连续的非空白、非标点内容
    text = re.sub(r'@[\w\u4e00-\u9fff·\-_]+', '', text)

    # 清理多余空格
    text = re.sub(r'[ \t]+', ' ', text).strip()
    return text


def is_relay_or_link_message(text: str) -> bool:
    """
    判断是否是接龙 / 链接类垃圾消息
    """
    t = text.strip()

    if not t:
        return True

    # 以 [链接] 开头的大概率直接丢掉
    if t.startswith("[链接]"):
        return True

    # 含“接龙”
    if "接龙" in t:
        return True

    # 编号列表过于明显，像：
    # 1. xxx 2. xxx 3. xxx
    numbered_items = re.findall(r'\b\d+\s*[\.、]\s*', t)
    if len(numbered_items) >= 3:
        return True

    return False


def normalize_text(text: str) -> str:
    """
    基础清理：
    - 去首尾空白
    - 压缩空格
    - 删除拍了拍
    - 删除 @ 提及
    """
    text = text.strip()

    # 把多空白压一下，但保留换行拼接后的基本结构
    text = re.sub(r"[ \t]+", " ", text)

    text = remove_pat_pat(text)
    text = remove_mentions(text)

    # 再压一次
    text = re.sub(r"[ \t]+", " ", text).strip()

    return text


def looks_like_noise_message(text: str) -> bool:
    """
    判断是否为要过滤的无效消息
    """
    text = text.strip()

    if not text:
        return True

    # 撤回
    if "撤回了一条消息" in text:
        return True

    # 接龙 / 链接类
    if is_relay_or_link_message(text):
        return True

    # 纯方括号消息：[图片] [视频] [语音] [表情] [动画表情]
    if re.fullmatch(r"\[.*?\]", text):
        return True

    # 通话类
    if re.match(r"^\[(语音通话|视频通话|通话)\]", text):
        return True

    # 一些系统消息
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
    比如：
    是吗哈哈
    其实那天
    天气并不冷
    好像十几度

    -> 是吗哈哈 其实那天天气并不冷好像十几度
    """
    if not texts:
        return ""

    result = texts[0].strip()

    for nxt in texts[1:]:
        nxt = nxt.strip()
        if not nxt:
            continue

        # 前一个末尾如果已经是强标点，直接接空格
        if result and result[-1] in "。！？!?；;":
            result += " " + nxt
        else:
            # 普通情况直接拼接
            # 如果想更像口语续写，可以不加空格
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


def merge_consecutive_messages(messages, max_gap_seconds=120):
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
        if p.name == "wechat_all.txt":
            continue
        if p.name.startswith("私聊") or p.name.startswith("群聊"):
            files.append(p)

    return sorted(files, key=lambda x: x.name)


def save_all_corpus(messages, output_file: Path):
    sep = "\n" if JOIN_WITH_NEWLINE else ""

    with open(output_file, "w", encoding="utf-8") as f:
        for msg in messages:
            text = maybe_add_punct(msg["text"])
            if text.strip():
                f.write(text + sep)


def main():
    files = collect_target_files(INPUT_DIR)

    if not files:
        print("没有找到要处理的 txt 文件，请检查目录。")
        return

    print(f"共找到 {len(files)} 个聊天文件：")
    for p in files:
        print(" -", p.name)

    all_messages = []

    for fp in files:
        msgs = parse_wechat_file(fp)
        msgs = merge_consecutive_messages(msgs, max_gap_seconds=MERGE_TIME_GAP_SECONDS)
        print(f"{fp.name} -> 清洗并合并后保留 {len(msgs)} 条消息")
        all_messages.extend(msgs)

    # 全局按时间排序
    all_messages.sort(key=lambda x: x["time"])

    print(f"\n总保留消息数: {len(all_messages)}")

    save_all_corpus(all_messages, OUTPUT_FILE)

    print(f"已输出纯续写语料: {OUTPUT_FILE}")

    print("\n前 20 条预览：")
    for i, msg in enumerate(all_messages[:20], 1):
        print(f"{i:02d}. [{msg['time']}] {msg['source_file']} -> {msg['text']}")


if __name__ == "__main__":
    main()
import re
from datetime import datetime

INPUT_FILE = "../data/texts/wechat.txt"
OUTPUT_TURNS_FILE = "../data/texts/wechat_turns.txt"
OUTPUT_SFT_FILE = "../data/texts/wechat_sft.txt"

# 连续同一人发言，如果时间差 <= 300 秒（5分钟），就合并
MERGE_TIME_GAP_SECONDS = 30000

# 是否只保留 “别人 -> 我” 这种样本
ONLY_USER_TO_ASSISTANT = True

# 是否把句子拼接时自动补句号
AUTO_ADD_PUNCT = True

def remove_pat_pat(text: str) -> str:
    """
    删除“拍了拍”系统消息片段。
    """
    text = text.strip()

    # 先删掉整段“拍了拍 ...”
    # 尽量匹配到句号/感叹号/问号/文本结尾
    pattern = re.compile(
        r'[^。！？!\?\n]*拍了拍[^。！？!\?\n]*(?:[。！？!\?]|$)'
    )
    text = re.sub(pattern, '', text)

    # 删除清理后多余空格
    text = re.sub(r'\s+', ' ', text).strip()

    return text
def normalize_text(text: str) -> str:
    """基础清理：去首尾空白、压缩多余空格、删除拍了拍片段"""
    text = text.strip()
    text = re.sub(r"[ \t]+", " ", text)

    # 删除“拍了拍”片段
    text = remove_pat_pat(text)

    # 再压一次空格
    text = re.sub(r"[ \t]+", " ", text).strip()
    return text

def looks_like_noise_message(text: str) -> bool:
    """
    判断是否为要过滤的无效消息：
    - [图片]
    - [其他消息]
    - [语音通话] 05:58
    - [链接]xxxxx
    - [表情]
    - 撤回了一条消息
    - 拍了拍消息清理后为空
    """
    text = text.strip()

    if not text:
        return True

    if "撤回了一条消息" in text:
        return True

    if re.match(r"^\[.*?\]", text):
        return True

    return False


def maybe_add_punct(text: str) -> str:
    """可选：如果一句话末尾没标点，自动补个句号，便于合并后更自然"""
    if not text:
        return text
    if not AUTO_ADD_PUNCT:
        return text

    if text[-1] in "。！？!?,，；;…~～":
        return text

    # 很短的“好”“嗯”“是”这种，不强行补也行，但补了也问题不大
    return text + "。"


def parse_wechat_file(filepath: str):
    """
    解析微信导出文本。
    返回列表，每个元素：
    {
        "time": datetime对象,
        "name": 发言人,
        "text": 消息文本
    }

    假设格式是：
    2021-03-13 08:48:06 '老妈'
    嗯
    """
    time_line_pattern = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) '(.+?)'$")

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

        # 收集接下来的消息内容，直到遇到下一条时间行
        i += 1
        content_lines = []

        while i < n and not time_line_pattern.match(lines[i].strip()):
            content_lines.append(lines[i].strip())
            i += 1

        # 把多行内容合并为一个消息
        text = "\n".join([x for x in content_lines if x != ""]).strip()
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
            "text": text
        })

    return messages


def role_of(name: str) -> str:
    """把 '我' 映射成 assistant，其余人映射成 user"""
    return "<assistant>" if name == "我" else "<user>"


def merge_consecutive_messages(messages, max_gap_seconds=300):
    """
    把连续同一角色且时间间隔较短的消息合并为一个 turn
    """
    if not messages:
        return []

    turns = []

    current_role = role_of(messages[0]["name"])
    current_name = messages[0]["name"]
    current_time = messages[0]["time"]
    current_texts = [maybe_add_punct(messages[0]["text"])]

    for msg in messages[1:]:
        msg_role = role_of(msg["name"])
        msg_name = msg["name"]
        msg_time = msg["time"]
        msg_text = maybe_add_punct(msg["text"])

        gap = (msg_time - current_time).total_seconds()

        # 条件：同一角色 + 同一人 + 时间间隔不大 -> 合并
        if msg_role == current_role and msg_name == current_name and gap <= max_gap_seconds:
            current_texts.append(msg_text)
            current_time = msg_time
        else:
            turns.append({
                "role": current_role,
                "name": current_name,
                "time": current_time,
                "text": "".join(current_texts).strip()
            })

            current_role = msg_role
            current_name = msg_name
            current_time = msg_time
            current_texts = [msg_text]

    # 收尾
    turns.append({
        "role": current_role,
        "name": current_name,
        "time": current_time,
        "text": "".join(current_texts).strip()
    })

    return turns


def build_sft_samples(turns, only_user_to_assistant=True):
    """
    从 turn 列表构造训练样本。
    最基础版：取相邻两轮
    <user> xxx
    <assistant> yyy

    如果 only_user_to_assistant=True，只保留这种方向。
    """
    samples = []

    for i in range(len(turns) - 1):
        a = turns[i]
        b = turns[i + 1]

        if only_user_to_assistant:
            if a["role"] == "<user>" and b["role"] == "<assistant>":
                sample = f'{a["role"]} {a["text"]}\n{b["role"]} {b["text"]}'
                samples.append(sample)
        else:
            sample = f'{a["role"]} {a["text"]}\n{b["role"]} {b["text"]}'
            samples.append(sample)

    return samples


def save_turns(turns, filepath):
    with open(filepath, "w", encoding="utf-8") as f:
        for t in turns:
            f.write(f'{t["role"]} {t["text"]}\n')


def save_sft_samples(samples, filepath):
    with open(filepath, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(s + "\n\n")


def main():
    print("开始解析原始微信聊天记录...")
    messages = parse_wechat_file(INPUT_FILE)
    print(f"清洗后保留消息数: {len(messages)}")

    print("开始合并连续消息...")
    turns = merge_consecutive_messages(messages, max_gap_seconds=MERGE_TIME_GAP_SECONDS)
    print(f"合并后轮次数: {len(turns)}")

    print("开始构造 SFT 样本...")
    samples = build_sft_samples(turns, only_user_to_assistant=ONLY_USER_TO_ASSISTANT)
    print(f"SFT 样本数: {len(samples)}")

    save_turns(turns, OUTPUT_TURNS_FILE)
    save_sft_samples(samples, OUTPUT_SFT_FILE)

    print(f"已输出轮次文件: {OUTPUT_TURNS_FILE}")
    print(f"已输出训练样本文件: {OUTPUT_SFT_FILE}")

    print("\n前 5 条样本预览：")
    for idx, s in enumerate(samples[:5], 1):
        print(f"\n----- 样本 {idx} -----")
        print(s)


if __name__ == "__main__":
    main()
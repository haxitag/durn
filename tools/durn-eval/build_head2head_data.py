#!/usr/bin/env python3
"""Freeze the public head-to-head IME benchmark splits.

Prefix cases come from ranking-quality.tsv plus DDB readings.
A prefix is kept only when it is a strict incomplete spelling and the
prefix itself is not a dictionary reading (pure completion).
Splits are assigned by target reading, so the same word never leaks
across train / dev / test.
"""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DICT = ROOT / "mobile/android/app/src/main/assets/durn-base.ddb"
GATE = ROOT / "tests/data/ranking-quality.tsv"
OUT = ROOT / "tests/data/ime-head2head"


def load_readings(path: Path) -> set[str]:
    data = path.read_bytes()
    if data[:8] != b"DURNDB01":
        raise SystemExit(f"bad DDB magic: {path}")
    count = struct.unpack_from("<I", data, 12)[0]
    pool_size = struct.unpack_from("<I", data, 16)[0]
    pool = data[24 + count * 32 : 24 + count * 32 + pool_size]
    readings: set[str] = set()
    for i in range(count):
        off = 24 + i * 32
        reading_off, reading_len = struct.unpack_from("<I", data, off + 8)[0], struct.unpack_from(
            "<H", data, off + 12
        )[0]
        readings.add(pool[reading_off : reading_off + reading_len].decode("ascii", "replace"))
    return readings


def split_of(reading: str) -> str:
    bucket = int(hashlib.sha256(reading.encode("utf-8")).hexdigest(), 16) % 10
    if bucket <= 5:
        return "train"
    if bucket <= 7:
        return "dev"
    return "test"


def load_gate(path: Path) -> list[tuple[str, str, str]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) >= 2:
            rows.append((parts[0], parts[1], parts[2] if len(parts) > 2 else ""))
    return rows


def write_prefix(readings: set[str], gate: list[tuple[str, str, str]]) -> None:
    rows = []
    seen = set()
    for reading, word, category in gate:
        split = split_of(reading)
        for length in range(2, len(reading)):
            prefix = reading[:length]
            if prefix in readings:
                continue
            key = (prefix, word)
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "id": f"p{len(rows):04d}",
                    "split": split,
                    "input": prefix,
                    "expected": word,
                    "reading": reading,
                    "category": category,
                    "task": "prefix",
                }
            )
    path = OUT / "prefix.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts = {name: sum(1 for row in rows if row["split"] == name) for name in ("train", "dev", "test")}
    print(f"prefix cases={len(rows)} {counts}")


TEMPORAL_SCRIPT = [
    # Realistic Durn development / office typing stream. Gold words are
    # committed in order; evaluation at turn k may only use commits t < k.
    (" jintian", "今天"),
    ("women", "我们"),
    ("zai", "在"),
    ("tiaoshi", "调试"),
    ("qidu", "启椟"),
    ("shurufa", "输入法"),
    ("de", "的"),
    ("pinyin", "拼音"),
    ("yinqing", "引擎"),
    ("houxuan", "候选"),
    ("paixu", "排序"),
    ("hai", "还"),
    ("bu", "不"),
    ("wending", "稳定"),
    ("xuyao", "需要"),
    ("chongxin", "重新"),
    ("jiancha", "检查"),
    ("ciku", "词库"),
    ("he", "和"),
    ("cipin", "词频"),
    ("rengongzhineng", "人工智能"),
    ("xiangmu", "项目"),
    ("zhengzai", "正在"),
    ("tuijin", "推进"),
    ("bendi", "本地"),
    ("youxian", "优先"),
    ("de", "的"),
    ("shuru", "输入"),
    ("tiyan", "体验"),
    ("shujuku", "数据库"),
    ("chaxun", "查询"),
    ("yijing", "已经"),
    ("wancheng", "完成"),
    ("jintian", "今天"),
    ("women", "我们"),
    ("jixu", "继续"),
    ("youhua", "优化"),
    ("houxuan", "候选"),
    ("zhiliang", "质量"),
    ("rengongzhineng", "人工智能"),
    ("moxing", "模型"),
    ("bushi", "不是"),
    ("moren", "默认"),
    ("lujing", "路径"),
    ("qidu", "启椟"),
    ("de", "的"),
    ("hexin", "核心"),
    ("shishi", "实时"),
    ("shuru", "输入"),
    ("bubi", "不必"),
    ("lianwang", "联网"),
    ("tongbu", "同步"),
    ("shebei", "设备"),
    ("zhihou", "之后"),
    ("jianqieban", "剪贴板"),
    ("ye", "也"),
    ("keyi", "可以"),
    ("gengxin", "更新"),
    ("upan", "U盘"),
    ("li", "里"),
    ("de", "的"),
    ("wendang", "文档"),
    ("qing", "请"),
    ("ba", "把"),
    ("bendiyouxian", "Local-first 本地优先"),
    ("zhege", "这个"),
    ("duanyu", "短语"),
    ("jia", "加"),
    ("jin", "进"),
    ("changyongyu", "常用语"),
    ("mingtian", "明天"),
    ("women", "我们"),
    ("zai", "再"),
    ("kan", "看"),
    ("shurufa", "输入法"),
    ("de", "的"),
    ("yanchi", "延迟"),
    ("he", "和"),
    ("houxuan", "候选"),
    ("shifou", "是否"),
    ("geng", "更"),
    ("kaopu", "靠谱"),
    ("rengongzhineng", "人工智能"),
    ("xiangmu", "项目"),
    ("hai", "还"),
    ("yao", "要"),
    ("xie", "写"),
    ("yi", "一"),
    ("fen", "份"),
    ("jishu", "技术"),
    ("fangan", "方案"),
    ("shujuku", "数据库"),
    ("he", "和"),
    ("bendi", "本地"),
    ("cipin", "词频"),
    ("dou", "都"),
    ("yao", "要"),
    ("duibi", "对比"),
    ("qidu", "启椟"),
    ("xianzai", "现在"),
    ("keyi", "可以"),
    ("wending", "稳定"),
    ("shangping", "上屏"),
    ("changyong", "常用"),
    ("cihui", "词汇"),
    ("women", "我们"),
    ("buhui", "不会"),
    ("ba", "把"),
    ("yonghu", "用户"),
    ("shuru", "输入"),
    ("xie", "写"),
    ("jin", "进"),
    ("rizhi", "日志"),
]


def write_temporal() -> None:
    rows = []
    prev = ""
    n = len(TEMPORAL_SCRIPT)
    train_end = int(n * 0.60)
    dev_end = int(n * 0.75)
    for index, (pinyin, gold) in enumerate(TEMPORAL_SCRIPT, start=1):
        pinyin = pinyin.replace(" ", "")
        if index <= train_end:
            split = "train"
        elif index <= dev_end:
            split = "dev"
        else:
            split = "test"
        # Mix full pinyin with incomplete prefixes on later repeats.
        typed = pinyin
        if index > 20 and len(pinyin) >= 5 and index % 3 == 0:
            typed = pinyin[:-1]
        rows.append(
            {
                "id": f"t{index:03d}",
                "t": index,
                "split": split,
                "prev": prev,
                "input": typed,
                "reading": pinyin,
                "expected": gold,
                "task": "temporal",
            }
        )
        prev = gold
    path = OUT / "temporal.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts = {name: sum(1 for row in rows if row["split"] == name) for name in ("train", "dev", "test")}
    print(f"temporal turns={len(rows)} {counts}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    readings = load_readings(DICT)
    write_prefix(readings, load_gate(GATE))
    write_temporal()
    meta = {
        "schema": "durn.ime-head2head-v1",
        "dict": "mobile/android/app/src/main/assets/durn-base.ddb",
        "prefix_rule": "strict incomplete prefix whose spelling is not a DDB reading",
        "split_rule": "sha256(reading) train/dev/test = 60/20/20; temporal split is causal time order 60/15/25",
        "temporal_rule": "evaluate turn k using only commits t < k",
    }
    (OUT / "README.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(len(ordered) * p))
    return ordered[idx]


def durn_metrics(pred_path: Path, src_path: Path, split: str) -> dict:
    src = {row["id"]: row for row in load_jsonl(src_path)}
    rows = load_jsonl(pred_path)
    top1 = top3 = n = 0
    lats = []
    for row in rows:
        meta = src[row["id"]]
        if split != "all" and meta["split"] != split:
            continue
        n += 1
        top1 += row["rank"] == 1
        top3 += 1 <= row["rank"] <= 3
        lats.append(float(row["latency_ms"]))
    return {
        "n": n,
        "top1": 0.0 if n == 0 else 100.0 * top1 / n,
        "top3": 0.0 if n == 0 else 100.0 * top3 / n,
        "p50_ms": percentile(lats, 0.50),
        "p95_ms": percentile(lats, 0.95),
    }


def maybe_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--ollama-model", default="")
    args = parser.parse_args()
    out = Path(args.out_dir)
    root = Path(__file__).resolve().parents[2]
    prefix_src = root / "tests/data/ime-head2head/prefix.jsonl"
    temporal_src = root / "tests/data/ime-head2head/temporal.jsonl"

    rows = []

    def add(name, prefix, temporal, size, note=""):
        rows.append({
            "system": name,
            "prefix": prefix,
            "temporal": temporal,
            "size": size,
            "note": note,
        })

    add(
        "Durn baseline",
        durn_metrics(out / "prefix-durn-baseline.jsonl", prefix_src, args.split),
        durn_metrics(out / "temporal-durn-baseline.jsonl", temporal_src, args.split),
        "engine + 30MB DDB",
    )
    add(
        "Durn + compact HL",
        durn_metrics(out / "prefix-durn-hl.jsonl", prefix_src, args.split),
        durn_metrics(out / "temporal-durn-hl.jsonl", temporal_src, args.split),
        "engine + 30MB DDB + <3KB heuristics",
    )
    gpt_p = maybe_json(out / "prefix-gpt2-zh.json")
    gpt_t = maybe_json(out / "temporal-gpt2-zh.json")
    if gpt_p and gpt_t:
        add("uer/gpt2-chinese-cluecorpussmall", gpt_p, gpt_t, "102M / ~1.2GB repo")
    qwen_p = maybe_json(out / "prefix-qwen25-05b.json")
    qwen_t = maybe_json(out / "temporal-qwen25-05b.json")
    if qwen_p and qwen_t:
        add("Qwen/Qwen2.5-0.5B-Instruct", qwen_p, qwen_t, "494M / ~954MB")
    if args.ollama_model:
        oll_p = maybe_json(out / "prefix-ollama.json")
        oll_t = maybe_json(out / "temporal-ollama.json")
        if oll_p and oll_t:
            label = "Qwen3.5-9B (Ollama)" if "qwen3.5" in args.ollama_model else f"{args.ollama_model} (Ollama)"
            add(label, oll_p, oll_t, "local Ollama weights")

    report = {"split": args.split, "rows": rows}
    (out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"split={args.split}")
    print("| system | prefix Top-1 | prefix Top-3 | temporal Top-1 | temporal Top-3 | P50 ms | P95 ms | size |")
    print("|---|---:|---:|---:|---:|---:|---:|---|")
    for row in rows:
        p, t = row["prefix"], row["temporal"]
        # latency: report the slower of the two task P95s for neural; Durn uses prefix P95
        p50 = p.get("p50_ms", 0.0)
        p95 = p.get("p95_ms", 0.0)
        print(
            f"| {row['system']} | {p['top1']:.2f} | {p['top3']:.2f} | "
            f"{t['top1']:.2f} | {t['top3']:.2f} | {p50:.3f} | {p95:.3f} | {row['size']} |"
        )


if __name__ == "__main__":
    main()

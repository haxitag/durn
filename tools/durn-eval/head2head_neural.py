#!/usr/bin/env python3
"""Rerank Durn candidate lists with external neural / small-LLM / Ollama models.

The neural systems never see the gold label. They only reorder the exact
candidate list produced by Durn for the same query.
"""
from __future__ import annotations

import argparse
import json
import math
import time
import urllib.error
import urllib.request
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(len(ordered) * p))
    return ordered[idx]


def rank_of(words: list[str], expected: str) -> int:
    try:
        return words.index(expected) + 1
    except ValueError:
        return 0


class CausalLMReranker:
    def __init__(self, model_dir: str, kind: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BertTokenizer

        self.torch = torch
        self.kind = kind
        if kind == "gpt2-zh":
            self.tokenizer = BertTokenizer.from_pretrained(model_dir)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
        self.model.eval()
        self.param_count = sum(p.numel() for p in self.model.parameters())

    def _prompt(self, prev: str, pinyin: str, candidate: str) -> str:
        if self.kind == "gpt2-zh":
            return f"{prev}{candidate}" if prev else candidate
        return (
            "根据上文和拼音，判断候选词是否合适。\n"
            f"上文：{prev or '（无）'}\n"
            f"拼音：{pinyin}\n"
            f"候选：{candidate}"
        )

    def score_candidates(self, prev: str, pinyin: str, candidates: list[str]) -> list[float]:
        torch = self.torch
        if not candidates:
            return []
        prompts = [self._prompt(prev, pinyin, cand) for cand in candidates]
        encoded = self.tokenizer(prompts, return_tensors="pt", padding=True)
        with torch.no_grad():
            logits = self.model(**encoded).logits
        scores = []
        for i, cand in enumerate(candidates):
            cand_ids = self.tokenizer(cand, add_special_tokens=False)["input_ids"]
            if not cand_ids:
                scores.append(-1e9)
                continue
            input_ids = encoded["input_ids"][i]
            attn = encoded["attention_mask"][i]
            valid = int(attn.sum().item())
            # Score the candidate tokens at the end of the prompt.
            n = min(len(cand_ids), max(1, valid - 1))
            start = valid - n
            logprob = 0.0
            for offset in range(n):
                pos = start + offset
                if pos <= 0:
                    continue
                token_id = int(input_ids[pos].item())
                logprob += float(
                    torch.log_softmax(logits[i, pos - 1], dim=-1)[token_id].item()
                )
            scores.append(logprob / n)
        return scores

    def pick(self, prev: str, pinyin: str, candidates: list[str]) -> list[str]:
        numbered = "\n".join(f"{i+1}. {word}" for i, word in enumerate(candidates))
        messages = [{
            "role": "user",
            "content": (
                "你是中文输入法候选排序器。根据上文和拼音，从候选中选出最合适的一项。\n"
                "只输出候选原文，不要解释，不要编号。\n"
                f"上文：{prev or '（无）'}\n"
                f"拼音：{pinyin}\n"
                f"候选：\n{numbered}"
            ),
        }]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        encoded = self.tokenizer(text, return_tensors="pt")
        with self.torch.no_grad():
            output = self.model.generate(
                **encoded, max_new_tokens=16, do_sample=False
            )
        generated = self.tokenizer.decode(
            output[0][encoded["input_ids"].shape[-1] :], skip_special_tokens=True
        ).strip()
        chosen = None
        for word in candidates:
            if generated == word:
                chosen = word
                break
        if chosen is None:
            contained = [word for word in candidates if word and word in generated]
            if contained:
                chosen = max(contained, key=len)
        if chosen is None:
            return list(candidates)
        return [chosen] + [word for word in candidates if word != chosen]

    def rerank(self, prev: str, pinyin: str, candidates: list[str]) -> list[str]:
        if self.kind == "qwen25-05b":
            return self.pick(prev, pinyin, candidates)
        scores = self.score_candidates(prev, pinyin, candidates)
        order = sorted(range(len(candidates)), key=lambda i: (-scores[i], i))
        return [candidates[i] for i in order]


class OllamaReranker:
    def __init__(self, model: str, host: str):
        self.model = model
        self.host = host.rstrip("/")
        self.param_count = 0

    def _post(self, payload: dict) -> dict:
        req = urllib.request.Request(
            self.host + "/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def rerank(self, prev: str, pinyin: str, candidates: list[str]) -> list[str]:
        if not candidates:
            return []
        numbered = "\n".join(f"{i+1}. {word}" for i, word in enumerate(candidates))
        prompt = (
            "你是中文输入法候选排序器。根据上文和拼音，从候选中选出最合适的一项。\n"
            "只输出候选原文，不要解释，不要编号。\n"
            f"上文：{prev or '（无）'}\n"
            f"拼音：{pinyin}\n"
            f"候选：\n{numbered}"
        )
        payload = {
            "model": self.model,
            "stream": False,
            "think": False,
            "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": 0},
        }
        try:
            data = self._post(payload)
        except urllib.error.URLError as exc:
            raise SystemExit(f"无法连接 Ollama {self.host}: {exc}") from exc
        text = ((data.get("message") or {}).get("content") or "").strip()
        chosen = None
        for word in candidates:
            if text == word:
                chosen = word
                break
        if chosen is None:
            contained = [word for word in candidates if word and word in text]
            if contained:
                chosen = max(contained, key=len)
        if chosen is None:
            return list(candidates)
        rest = [word for word in candidates if word != chosen]
        return [chosen] + rest


def evaluate(rows: list[dict], src: dict[str, dict], reranker, split: str | None) -> dict:
    top1 = top3 = n = 0
    latencies = []
    details = []
    for row in rows:
        meta = src[row["id"]]
        if split and meta["split"] != split:
            continue
        candidates = list(row.get("candidates") or [])
        t0 = time.perf_counter()
        ranked = reranker.rerank(meta.get("prev", ""), meta["input"], candidates)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        rank = rank_of(ranked, meta["expected"])
        n += 1
        top1 += rank == 1
        top3 += 1 <= rank <= 3
        details.append({"id": row["id"], "rank": rank, "candidates": ranked})
    return {
        "n": n,
        "top1": 0.0 if n == 0 else 100.0 * top1 / n,
        "top3": 0.0 if n == 0 else 100.0 * top3 / n,
        "p50_ms": percentile(latencies, 0.50),
        "p95_ms": percentile(latencies, 0.95),
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--backend", choices=["gpt2-zh", "qwen25-05b", "ollama"], required=True)
    parser.add_argument("--model-dir", default="")
    parser.add_argument("--ollama-model", default="")
    parser.add_argument("--ollama-host", default="http://localhost:11434")
    args = parser.parse_args()

    rows = load_jsonl(Path(args.candidates))
    src = {row["id"]: row for row in load_jsonl(Path(args.source))}
    if args.backend == "ollama":
        if not args.ollama_model:
            raise SystemExit("--ollama-model is required for backend=ollama")
        reranker = OllamaReranker(args.ollama_model, args.ollama_host)
        model_id = args.ollama_model
        size_mb = None
    else:
        reranker = CausalLMReranker(args.model_dir, args.backend)
        model_id = args.model_dir
        size_mb = None
    result = evaluate(rows, src, reranker, None if args.split == "all" else args.split)
    payload = {
        "backend": args.backend,
        "model": model_id,
        "param_count": getattr(reranker, "param_count", 0),
        "split": args.split,
        "n": result["n"],
        "top1": result["top1"],
        "top3": result["top3"],
        "p50_ms": result["p50_ms"],
        "p95_ms": result["p95_ms"],
        "size_mb": size_mb,
        "details": result["details"],
    }
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"{args.backend} split={args.split} n={result['n']} "
        f"top1={result['top1']:.2f} top3={result['top3']:.2f} "
        f"p50={result['p50_ms']:.1f} p95={result['p95_ms']:.1f}"
    )


if __name__ == "__main__":
    main()

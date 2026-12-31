# Durn 紧凑启发式 vs 外部神经基线（2026-12）

本页是公开、可复现的对照实验。所有系统跑在同一台 Linux CPU 上，使用同一份冻结划分：`tests/data/ime-head2head/`。神经模型只重排 Durn 给出的同一候选列表，看不到标准答案。

## 复现

CPU 默认可复现路径：

```bash
python3 -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install transformers huggingface_hub sentencepiece 'jinja2>=3.1.6'
./scripts/heuristic-head2head.sh
```

所有者本机若已用 Ollama 跑 `qwen3.5` 9B，在同一划分上追加一行：

```bash
./scripts/heuristic-head2head.sh --ollama-model qwen3.5:9b
```

默认请求 `http://localhost:11434/api/chat`，并设置顶层 `"think": false`，避免 thinking token 占满输出预算。

## 任务与防泄漏

1. **未完成拼音纯补全**：`ranking-quality.tsv` 目标词的真前缀，且该前缀本身不是 DDB 读音。按目标读音的 SHA-256 划分 train/dev/test = 60/20/20，同一读音不跨集合。
2. **因果时序**：113 回合的公开打字流，覆盖启椟开发词、领域词和 `U盘` / `Local-first 本地优先`。评估第 k 回合时只能使用 `t < k` 的已上屏文本。时间顺序切成 train/dev/test = 60/15/25。
3. **双语范围**：C++ 内核可以测词库里已有的中英混合词。Android 随包 DDB 没有独立英文词条，`hello` 在本核上仍是空结果；完整英文引擎留在 Swift 宿主层。

门槛只在 train/dev 上比较过 `minBigram ∈ {1,2,3}`，三者在本流上结果相同，最终固定为 2。正文表格只报告 **test**。

## 外部基线

| 系统 | HuggingFace / 本地 ID | 参数量 | 磁盘 | 评测方式 |
|---|---|---:|---:|---|
| 中文 GPT2 | `uer/gpt2-chinese-cluecorpussmall` | 102,068,736 | 仓库约 1.2GB，PyTorch 权重约 421MB | 对同一候选做长度归一化的因果 LM 分数重排 |
| 小指令模型 | `Qwen/Qwen2.5-0.5B-Instruct` | 494,032,768 | 约 954MB | 把候选列表交给模型，要求只输出其中一个候选原文 |
| 本机 9B | Ollama `qwen3.5:9b` | 8.95B，Q4_K_M | 以本机 Ollama 权重为准 | 与 0.5B 相同的候选选择协议，`think: false` |

## Test 对照表

| 系统 | 前缀 Top-1 | 前缀 Top-3 | 时序 Top-1 | 时序 Top-3 | 前缀 P50 | 前缀 P95 | 体积 |
|---|---:|---:|---:|---:|---:|---:|---|
| Durn baseline（main 引擎） | 32.29% | 37.24% | 82.76% | 93.10% | 0.019 ms | 0.275 ms | 引擎 + 30MB DDB |
| Durn + compact HL | 66.93% | 82.03% | 89.66% | 96.55% | 0.017 ms | 0.289 ms | 引擎 + 30MB DDB + 启发式 < 3KB |
| `uer/gpt2-chinese-cluecorpussmall` | 13.80% | 27.34% | 3.45% | 20.69% | 34.5 ms | 45.6 ms | 102M |
| `Qwen/Qwen2.5-0.5B-Instruct` | 49.48% | 81.25% | 72.41% | 96.55% | 304 ms | 399 ms | 494M |
| Qwen3.5-9B (Ollama) | 本 VM 未跑出 | 本 VM 未跑出 | 本 VM 未跑出 | 本 VM 未跑出 | 本 VM 未跑出 | 本 VM 未跑出 | 8.95B Q4 |

完整拼音门禁在当前引擎上仍是 809/809 Top-1。`./scripts/heuristic-learning-eval.sh` 无回归。

## 核心启发式

前缀排序：`Sources/DurnEngineC/include/PrefixCompletionRank.h`，**1,515 字节，34 行**。

```cpp
inline bool reserveTailSlots(bool hasExactReading) { return hasExactReading; }

inline bool betterPrefix(...) {
    // 无精确读音时按分数、词频排序；短输入上把 Prompt/整句后放。
    // 自定义快捷码走 abbreviation，不降权。
}
```

因果时序：`Sources/DurnEngineC/include/CausalPersonalize.h`，**2,595 字节，72 行**。

```cpp
inline void commit(State &state, const std::string &word) {
    state.unigram[word] += 1;
    if (!state.prev.empty()) state.bigram[state.prev + "\t" + word] += 1;
    state.prev = word;
}

inline void rerank(...) {
    if (hasExactReading) return;  // 精确读音不被 prefill 改写
    // 仅当读音以当前输入为前缀，且因果 bigram/unigram 达到门槛时提前
}
```

两份核心规则合计 **4,110 字节，106 行**。零神经网络。

## 神经基线仍领先的地方

在前缀 test 的 384 条里，Qwen2.5-0.5B 有 6 条 Top-1 而 Durn+HL 没有。典型是冷启动语义消歧，而不是词频：

- `naina`：Durn 先给「拿一拿」，Qwen 选「奶奶」
- `nengl`：Durn 先给「能量」，Qwen 选「能力」
- `pe`：Durn 先给「配置」，Qwen 选「配对」
- `anp`：Durn 先给「桉柠蒎肠溶软胶囊」，Qwen 选「安排」

这些例子里，候选列表已经包含目标词，差别只在排序。小指令模型能用词面语义做选择，紧凑启发式做不到。

## Durn 启发式领先的地方

- 前缀 test Top-1：66.93%，高于 Qwen2.5-0.5B 的 49.48%，更高于中文 GPT2 的 13.80%
- 时序 test Top-1：89.66%，高于基线 82.76%，也高于 Qwen2.5-0.5B 的 72.41%
- 延迟：Durn P95 约 0.29 ms；GPT2 约 46 ms；Qwen2.5-0.5B 约 399 ms
- 体积：启发式规则不到 3KB；神经权重是百 MB 到 GB 级
- 中文 GPT2 没有拼音约束，纯 LM 重排会偏向「存款准备金率」「方案设计」这类更长搭配，所以在本任务上明显弱于 Durn

Durn 仍会在短前缀上失手：`sh` 对「水利部」、`zh` 对「周恩来」经常不在前 9，因为更高频的「输入」「中国」占满了可见页。这是召回/页宽问题，不是这次排序规则能单独解决的。

## 边界

- 词典是仓库内 Android 随包 DDB，595,042 条，不是桌面默认合并词库
- 本环境没有 Swift，macOS 会话层、近键纠错和英文引擎没有纳入本表
- 2026-12 报告里的真实用户时序样本仍不在公开仓库；本页时序流是公开编写的因果打字稿，用来替代那份不可发布的本机数据
- 时序 test 只有 29 回合，Top-1 从 82.76% 到 89.66% 是 2 个回合的差别，方向为正，但样本不大
- 本 VM 能安装并启动 Ollama 0.40.26，但 `ollama pull qwen3.5:9b` 失败：权重 blob 的 Cloudflare R2 地址解析到非公网 IP `198.18.128.11`，下载被拒绝。因此本表没有 9B 实测数字。Ollama 客户端路径已用本地 stub 验证：请求走 `/api/chat`，顶层 `think: false`。所有者在已拉取 `qwen3.5:9b` 的机器上执行上面的 `--ollama-model` 命令即可补上这一行
- 本分支不合并到 main

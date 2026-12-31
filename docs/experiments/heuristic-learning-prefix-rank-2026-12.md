# Heuristic Learning：未完成拼音前缀排序（2026-12）

本实验在 Linux 上只跑 C++17 内核，不依赖 Swift / IMKit。目标是修一个可复核的真实弱项：用户还没打完整拼音时，高频目标词已经被召回，却被排到候选页尾部。

与外部神经 / 小 LLM 的同划分对照见 `docs/experiments/ime-head2head-neural-baselines-2026-12.md`。

## 为什么选这个弱项

对照了公开仓库里能跑的几条路径后，完整拼音门禁已经是 Top-1 100%，不是缺口。上下文 prefill 的 −3.35pp 来自本机授权时序，公开仓库没有那 1,500 条样本，无法在本机复现。近键纠错和中英混输主要在 Swift 会话层 / 英文引擎，Linux 上的 C++ 查询对 `zhonggup`、`hello` 分别是空结果，那是宿主层能力，不是这次内核排序实验。

真正又尖又诚实的缺口是**未完成拼音的纯补全排序**：

- `nih` 的目标「你好」分数 0.8892，却排在第 8；首位是「你回」0.7621
- `niha` 同样把「你好」放到第 8
- 根因是 K-025 短前缀保底席位：它本意是让 `ni` 仍显示「你」，同时把「你好」留在页尾。整串没有精确读音时，同一规则会把最高分补全从首位拖走

纯补全的定义与引擎无关：门禁词读音的真前缀，且该前缀本身不是 DDB 里的任何读音。这样 `zhonggu`→「中古」这种合法精确词不会被算成「中国」的排序失败。

## 复现

```bash
./scripts/heuristic-learning-eval.sh
```

词典使用仓库内 `mobile/android/app/src/main/assets/durn-base.ddb`（595,042 条）。公开环境没有 macOS 的 Rime / Squirrel 词库，因此没有重编桌面默认 95 万条 DDB。门禁文件是 `tests/data/ranking-quality.tsv`（809 条）。

Hold-out：`idiom` / `complaint` / `reduplication` 整类留出，再加上其余词条按 FNV-1a 哈希约 30% 留出。规则没有按 hold-out 词表回写。

## 前后对比

| 集合 | 指标 | 改前 | 改后 |
|---|---|---:|---:|
| 完整拼音门禁 809 | Top-1 / Top-3 / 上屏代理 | 100% / 100% / 100% | 100% / 100% / 100% |
| 完整拼音 hold-out 351 | Top-1 | 100% | 100% |
| 未完成前缀 4,042 | Top-1 | 18.23% | 34.83% |
| 未完成前缀 4,042 | Top-3 | 24.22% | 44.78% |
| 纯补全 1,963 | Top-1 | 37.54% | 71.73% |
| 纯补全 1,963 | Top-3 | 42.49% | 84.82% |
| 纯补全 train 918 | Top-1 | 24.29% | 69.39% |
| 纯补全 hold-out 1,045 | Top-1 | 49.19% | 73.78% |
| 纯补全 hold-out 1,045 | Top-3 | 55.12% | 85.55% |
| 平均 Top-1 省键 | 键 | 1.080 | 2.199 |
| 逐键延迟 | P95 | 0.076 ms | 0.080 ms |

抽查：`nih` / `niha` / `wom` / `shur` 的目标词从第 8 回到第 1。`ni` 仍是「你」，「你好」仍在第 7。`zhonggu` 仍是「中古」。快捷码 `code` / `aif` 仍是原 Prompt / 短语。

纯补全 Recall@9 从 90.88% 到 89.81%，少了约 1.07pp。这是页内重排后的可见性变化，不是完整拼音回退。

## 核心启发式

文件：`Sources/DurnEngineC/include/PrefixCompletionRank.h`  
**1,515 字节，34 行。** 零神经网络，参数写在代码里。

```cpp
inline bool reserveTailSlots(bool hasExactReading) { return hasExactReading; }

inline bool isLongForm(int type) { return type == 3 || type == 4; }  // sentence / prompt

inline bool betterPrefix(double scoreA, uint32_t freqA, int typeA, int strategyA,
                         const std::string &wordA, double scoreB, uint32_t freqB, int typeB,
                         int strategyB, const std::string &wordB, bool demoteLongForm) {
    if (demoteLongForm) {
        const bool longA = isLongForm(typeA) && strategyA == 1;
        const bool longB = isLongForm(typeB) && strategyB == 1;
        if (longA != longB) return !longA;
    }
    if (scoreA != scoreB) return scoreA > scoreB;
    if (freqA != freqB) return freqA > freqB;
    return wordA < wordB;
}
```

引擎侧只在「没有精确读音」时改用上述排序，并跳过尾部保底；有精确读音时保持原来的 `ni`→「你」行为。两字母未完成音节若页内没有单字，仍把一个高频单字放回可见页末，不改首位。

## Linux 上实际跑过的东西

跑通：

- `g++ -std=c++17` 编译 `durn_engine.cpp`、`rime_algebra.cpp`、评测器
- 加载 Android 随包 DDB 并完成上述全部门禁 / 前缀 / 延迟测量

没跑：

- `swiftc` 不在本机，`./scripts/test-unit.sh`、`./scripts/test-replay.sh`、`durn-replay --context-eval` 都是 macOS 路径
- 本机真实时序样本不在公开仓库
- `clang++` / CMake 在这台机器上缺 C++ 标准库链接，桌面默认词库也无法按 `scripts/fetch-lexicons.sh` 的 macOS 路径取得

## 边界

- 评测词典是 Android 随包 595,042 条，不是桌面默认合并词库；方向应一致，绝对数字可能不同
- 纯补全 hold-out 改前就高于 train，因为 hold-out 含更多长词、前缀更容易碰到高分目标；两边都提升，且 hold-out 没有回落
- 延迟是离线 `durn_engine_query` 测量，不含输入法宿主调度
- 本分支不合并到 main

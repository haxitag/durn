// 因果时序个性化 + 门控上下文 prefill（零神经网络、确定性）。
//
// 只使用已经上屏的过去回合 t < k。完整精确读音不被 prefill 改写，
// 避免 2026-12 报告里「真实时序 Top-1 −3.35pp」那种排序干扰。
// 未完成拼音时，若上一词到候选的因果共现达到门槛，才把该候选提前。
#pragma once

#include <stdint.h>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace durn {
namespace causal {

struct State {
    std::string prev;
    std::unordered_map<std::string, uint32_t> unigram;
    std::unordered_map<std::string, uint32_t> bigram;
    uint32_t minBigram = 2;
};

inline std::string bigramKey(const std::string &prev, const std::string &word) {
    return prev + "\t" + word;
}

inline void commit(State &state, const std::string &word) {
    if (word.empty()) return;
    state.unigram[word] += 1;
    if (!state.prev.empty()) state.bigram[bigramKey(state.prev, word)] += 1;
    state.prev = word;
}

inline uint32_t bigramCount(const State &state, const std::string &word) {
    if (state.prev.empty()) return 0;
    auto found = state.bigram.find(bigramKey(state.prev, word));
    return found == state.bigram.end() ? 0 : found->second;
}

inline uint32_t unigramCount(const State &state, const std::string &word) {
    auto found = state.unigram.find(word);
    return found == state.unigram.end() ? 0 : found->second;
}

// candidates: word, reading, exact-reading flag. Returns reordered words.
inline void rerank(const State &state, const std::string &input, bool hasExactReading,
                   std::vector<std::string> &words, const std::vector<std::string> &readings) {
    if (words.size() != readings.size() || words.empty()) return;
    if (hasExactReading) return;
    int best = -1;
    uint32_t bestScore = 0;
    for (size_t i = 0; i < words.size(); ++i) {
        if (readings[i].size() < input.size()) continue;
        if (readings[i].compare(0, input.size(), input) != 0) continue;
        const uint32_t bi = bigramCount(state, words[i]);
        const uint32_t uni = unigramCount(state, words[i]);
        if (bi < state.minBigram && uni < 2) continue;
        const uint32_t score = bi * 8u + uni;
        if (score > bestScore) {
            bestScore = score;
            best = static_cast<int>(i);
        }
    }
    if (best <= 0) return;
    const std::string chosen = words[static_cast<size_t>(best)];
    words.erase(words.begin() + best);
    words.insert(words.begin(), chosen);
}

}  // namespace causal
}  // namespace durn

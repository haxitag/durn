// 未完成拼音补全排序（零神经网络、确定性、约 1KB）。
//
// 旧逻辑把高频前缀补全固定塞进候选尾部，保证 ni→你 时「你好」仍可见。
// 同一规则在 nih / niha 这类「整串没有精确读音」的输入上，会把「你好」
// 从第 1 位挤到第 8 位。本规则只在存在精确读音时保留尾部保底；否则按
// 分数与词频排序。短输入上把 Prompt / 整句往后放，避免「sh」被长提示句占首位。
#pragma once

#include <stdint.h>
#include <string>

namespace durn {
namespace prefix_rank {

inline bool reserveTailSlots(bool hasExactReading) { return hasExactReading; }

inline bool isLongForm(int type) { return type == 3 || type == 4; }  // sentence / prompt

inline bool betterPrefix(double scoreA, uint32_t freqA, int typeA, int strategyA,
                         const std::string &wordA, double scoreB, uint32_t freqB, int typeB,
                         int strategyB, const std::string &wordB, bool demoteLongForm) {
    if (demoteLongForm) {
        // 只压前缀补全里的长句 / Prompt；自定义快捷码走 abbreviation，必须保留首位。
        const bool longA = isLongForm(typeA) && strategyA == 1;
        const bool longB = isLongForm(typeB) && strategyB == 1;
        if (longA != longB) return !longA;
    }
    if (scoreA != scoreB) return scoreA > scoreB;
    if (freqA != freqB) return freqA > freqB;
    return wordA < wordB;
}

}  // namespace prefix_rank
}  // namespace durn

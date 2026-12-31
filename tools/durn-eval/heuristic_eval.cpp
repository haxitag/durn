// Linux 可复现评测：完整拼音门禁 + 未完成拼音纯补全排序 + 延迟。
// 不依赖 Swift / IMKit。词典默认使用仓库内 Android 随包 DDB。
#include "DurnEngineC.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

struct GateRow {
    std::string input;
    std::string expected;
    std::string category;
};

struct QueryScore {
    int n = 0;
    int top1 = 0;
    int top3 = 0;
    int recall9 = 0;
};

uint32_t readU32(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

uint16_t readU16(const uint8_t *p) {
    return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
}

bool loadReadings(const char *path, std::unordered_set<std::string> &readings) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(in)),
                              std::istreambuf_iterator<char>());
    if (data.size() < 24 || std::memcmp(data.data(), "DURNDB01", 8) != 0) return false;
    const uint32_t count = readU32(data.data() + 12);
    const uint32_t poolSize = readU32(data.data() + 16);
    const size_t poolOff = 24 + static_cast<size_t>(count) * 32;
    if (poolOff + poolSize > data.size()) return false;
    const char *pool = reinterpret_cast<const char *>(data.data() + poolOff);
    readings.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        const uint8_t *entry = data.data() + 24 + static_cast<size_t>(i) * 32;
        const uint32_t readingOff = readU32(entry + 8);
        const uint16_t readingLen = readU16(entry + 12);
        if (readingOff + readingLen > poolSize) continue;
        readings.emplace(pool + readingOff, pool + readingOff + readingLen);
    }
    return true;
}

std::vector<GateRow> loadGate(const char *path) {
    std::ifstream in(path);
    std::vector<GateRow> rows;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::stringstream ss(line);
        GateRow row;
        if (!std::getline(ss, row.input, '\t')) continue;
        if (!std::getline(ss, row.expected, '\t')) continue;
        std::getline(ss, row.category, '\t');
        if (!row.input.empty() && !row.expected.empty()) rows.push_back(std::move(row));
    }
    return rows;
}

uint32_t fnv1a(const std::string &text) {
    uint32_t hash = 2166136261u;
    for (unsigned char ch : text) {
        hash ^= ch;
        hash *= 16777619u;
    }
    return hash;
}

bool isHoldout(const GateRow &row) {
    if (row.category == "idiom" || row.category == "complaint" ||
        row.category == "reduplication") {
        return true;
    }
    return (fnv1a(row.input) % 100u) < 30u;
}

int rankOf(durn_engine_t *engine, const std::string &input, const std::string &expected,
           int limit, double *elapsedUs) {
    durn_candidate_t out[32];
    if (limit > 32) limit = 32;
    const auto start = std::chrono::steady_clock::now();
    const int n = durn_engine_query(engine, input.c_str(), out, limit);
    const auto end = std::chrono::steady_clock::now();
    if (elapsedUs != nullptr) {
        *elapsedUs = std::chrono::duration<double, std::micro>(end - start).count();
    }
    for (int i = 0; i < n; ++i) {
        if (expected == out[i].word) return i + 1;
    }
    return 0;
}

void addRank(QueryScore &score, int rank) {
    ++score.n;
    if (rank == 1) ++score.top1;
    if (rank >= 1 && rank <= 3) ++score.top3;
    if (rank >= 1 && rank <= 9) ++score.recall9;
}

double pct(int hit, int n) { return n <= 0 ? 0.0 : 100.0 * hit / n; }

double percentile(std::vector<double> values, double p) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const size_t idx = std::min(values.size() - 1,
                                static_cast<size_t>(values.size() * p));
    return values[idx];
}

void printScore(const char *name, const QueryScore &score) {
    std::printf("%s n=%d top1=%.2f top3=%.2f recall9=%.2f\n", name, score.n,
                pct(score.top1, score.n), pct(score.top3, score.n),
                pct(score.recall9, score.n));
}

}  // namespace

int main(int argc, char **argv) {
    const char *dict = argc > 1 ? argv[1]
                                : "mobile/android/app/src/main/assets/durn-base.ddb";
    const char *gatePath = argc > 2 ? argv[2] : "tests/data/ranking-quality.tsv";
    const char *jsonPath = argc > 3 ? argv[3] : nullptr;

    std::unordered_set<std::string> readings;
    if (!loadReadings(dict, readings)) {
        std::fprintf(stderr, "failed to read DDB readings: %s\n", dict);
        return 1;
    }
    const auto rows = loadGate(gatePath);
    if (rows.size() < 300) {
        std::fprintf(stderr, "ranking gate too small: %zu\n", rows.size());
        return 1;
    }

    durn_engine_t *engine = durn_engine_create(dict);
    if (engine == nullptr) {
        std::fprintf(stderr, "engine create failed: %s\n", durn_engine_last_error());
        return 1;
    }

    QueryScore gateAll, gateHold;
    QueryScore prefixAll, prefixTrain, prefixHold;
    QueryScore pureAll, pureTrain, pureHold;
    double saveSum = 0.0;
    int saveN = 0;
    std::vector<double> latencyUs;
    latencyUs.reserve(rows.size() * 8);

    for (const auto &row : rows) {
        double us = 0.0;
        const int fullRank = rankOf(engine, row.input, row.expected, 9, &us);
        latencyUs.push_back(us);
        addRank(gateAll, fullRank);
        if (isHoldout(row)) addRank(gateHold, fullRank);

        int firstTop1 = 0;
        for (size_t len = 2; len < row.input.size(); ++len) {
            const std::string prefix = row.input.substr(0, len);
            const int rank = rankOf(engine, prefix, row.expected, 9, &us);
            latencyUs.push_back(us);
            addRank(prefixAll, rank);
            if (isHoldout(row)) addRank(prefixHold, rank);
            else addRank(prefixTrain, rank);

            const bool pure = readings.count(prefix) == 0;
            if (pure) {
                addRank(pureAll, rank);
                if (isHoldout(row)) addRank(pureHold, rank);
                else addRank(pureTrain, rank);
            }
            if (firstTop1 == 0 && rank == 1) firstTop1 = static_cast<int>(len);
        }
        if (firstTop1 == 0 && fullRank == 1) firstTop1 = static_cast<int>(row.input.size());
        if (firstTop1 > 0) {
            saveSum += static_cast<double>(row.input.size() - static_cast<size_t>(firstTop1));
            ++saveN;
        }
    }

    // 回归锚点：完整拼音、合法短串、单字前缀可见性。
    struct Anchor {
        const char *input;
        const char *expected;
        bool top1;
    };
    const Anchor anchors[] = {
        {"nihao", "你好", true},     {"zhongguo", "中国", true},
        {"women", "我们", true},     {"shurufa", "输入法", true},
        {"ni", "你", true},          {"zhong", "中", true},
        {"zhonggu", "中古", true},   {"wome", "我么", true},
        {"nihai", "你还", true},             {"nih", "你好", true},
        {"niha", "你好", true},      {"shur", "输入", true},
        {"wom", "我们", true},       {"code", "请审查以下代码并给出改进建议", true},
        {"aif", "人工智能转型", true},
    };
    int anchorFail = 0;
    std::printf("anchors\n");
    for (const auto &anchor : anchors) {
        durn_candidate_t out[9];
        const int n = durn_engine_query(engine, anchor.input, out, 9);
        const std::string first = n > 0 ? out[0].word : "";
        bool visible = false;
        int rank = 0;
        for (int i = 0; i < n; ++i) {
            if (anchor.expected == std::string(out[i].word)) {
                visible = true;
                rank = i + 1;
                break;
            }
        }
        const bool pass = anchor.top1 ? first == anchor.expected : visible;
        if (!pass) ++anchorFail;
        std::printf("  %s -> %s rank=%d %s\n", anchor.input,
                    first.empty() ? "<none>" : first.c_str(), rank,
                    pass ? "PASS" : "FAIL");
    }

    const double p50 = percentile(latencyUs, 0.50) / 1000.0;
    const double p95 = percentile(latencyUs, 0.95) / 1000.0;
    const double p99 = percentile(latencyUs, 0.99) / 1000.0;
    const double meanSave = saveN ? saveSum / saveN : 0.0;

    std::printf("entries=%d gate_rows=%zu\n", durn_engine_entry_count(engine), rows.size());
    printScore("gate_full", gateAll);
    printScore("gate_full_holdout", gateHold);
    printScore("prefix_incomplete", prefixAll);
    printScore("prefix_incomplete_train", prefixTrain);
    printScore("prefix_incomplete_holdout", prefixHold);
    printScore("pure_completion", pureAll);
    printScore("pure_completion_train", pureTrain);
    printScore("pure_completion_holdout", pureHold);
    std::printf("mean_top1_keystroke_save=%.3f\n", meanSave);
    std::printf("latency_ms p50=%.3f p95=%.3f p99=%.3f queries=%zu\n", p50, p95, p99,
                latencyUs.size());
    std::printf("anchor_fail=%d\n", anchorFail);

    if (jsonPath != nullptr) {
        std::ofstream out(jsonPath);
        out << "{\n";
        out << "  \"entries\": " << durn_engine_entry_count(engine) << ",\n";
        out << "  \"gate_rows\": " << rows.size() << ",\n";
        auto dump = [&](const char *name, const QueryScore &score, bool comma) {
            out << "  \"" << name << "\": {\"n\": " << score.n
                << ", \"top1\": " << pct(score.top1, score.n)
                << ", \"top3\": " << pct(score.top3, score.n)
                << ", \"recall9\": " << pct(score.recall9, score.n) << "}"
                << (comma ? ",\n" : "\n");
        };
        dump("gate_full", gateAll, true);
        dump("gate_full_holdout", gateHold, true);
        dump("prefix_incomplete", prefixAll, true);
        dump("prefix_incomplete_train", prefixTrain, true);
        dump("prefix_incomplete_holdout", prefixHold, true);
        dump("pure_completion", pureAll, true);
        dump("pure_completion_train", pureTrain, true);
        dump("pure_completion_holdout", pureHold, true);
        out << "  \"mean_top1_keystroke_save\": " << meanSave << ",\n";
        out << "  \"latency_ms\": {\"p50\": " << p50 << ", \"p95\": " << p95
            << ", \"p99\": " << p99 << "},\n";
        out << "  \"anchor_fail\": " << anchorFail << "\n";
        out << "}\n";
    }

    durn_engine_destroy(engine);
    return anchorFail == 0 ? 0 : 2;
}

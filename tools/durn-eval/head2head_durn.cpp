// Dump Durn rankings for the frozen head-to-head splits.
// Modes:
//   --mode baseline   current engine, no temporal adaptation
//   --mode heuristic  current engine + causal personalize / gated prefill
#include "CausalPersonalize.h"
#include "DurnEngineC.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct Case {
    std::string id;
    std::string split;
    std::string prev;
    std::string input;
    std::string expected;
    std::string task;
};

std::string jsonEscape(const std::string &text) {
    std::string out;
    out.reserve(text.size());
    for (unsigned char ch : text) {
        if (ch == '"' || ch == '\\') {
            out.push_back('\\');
            out.push_back(static_cast<char>(ch));
        } else {
            out.push_back(static_cast<char>(ch));
        }
    }
    return out;
}

std::string field(const std::string &line, const char *key) {
    const std::string needle = std::string("\"") + key + "\":";
    auto pos = line.find(needle);
    if (pos == std::string::npos) return "";
    pos += needle.size();
    while (pos < line.size() && (line[pos] == ' ')) ++pos;
    if (pos < line.size() && line[pos] == '"') {
        ++pos;
        std::string value;
        while (pos < line.size() && line[pos] != '"') {
            if (line[pos] == '\\' && pos + 1 < line.size()) {
                value.push_back(line[pos + 1]);
                pos += 2;
                continue;
            }
            value.push_back(line[pos++]);
        }
        return value;
    }
    return "";
}

std::vector<Case> loadJsonl(const char *path) {
    std::ifstream in(path);
    std::vector<Case> rows;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        Case row;
        row.id = field(line, "id");
        row.split = field(line, "split");
        row.prev = field(line, "prev");
        row.input = field(line, "input");
        row.expected = field(line, "expected");
        row.task = field(line, "task");
        if (!row.id.empty() && !row.input.empty()) rows.push_back(std::move(row));
    }
    return rows;
}

int rankOf(const std::vector<std::string> &words, const std::string &expected) {
    for (size_t i = 0; i < words.size(); ++i) {
        if (words[i] == expected) return static_cast<int>(i) + 1;
    }
    return 0;
}

}  // namespace

int main(int argc, char **argv) {
    const char *dict = nullptr;
    const char *data = nullptr;
    const char *outPath = nullptr;
    std::string mode = "heuristic";
    uint32_t minBigram = 2;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--dict" && i + 1 < argc) dict = argv[++i];
        else if (arg == "--data" && i + 1 < argc) data = argv[++i];
        else if (arg == "--out" && i + 1 < argc) outPath = argv[++i];
        else if (arg == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (arg == "--min-bigram" && i + 1 < argc) minBigram = static_cast<uint32_t>(std::atoi(argv[++i]));
    }
    if (dict == nullptr || data == nullptr || outPath == nullptr) {
        std::fprintf(stderr, "usage: head2head_durn --dict DDB --data JSONL --out JSONL [--mode baseline|heuristic] [--min-bigram N]\n");
        return 2;
    }

    durn_engine_t *engine = durn_engine_create(dict);
    if (engine == nullptr) {
        std::fprintf(stderr, "%s\n", durn_engine_last_error());
        return 1;
    }
    const auto rows = loadJsonl(data);
    std::ofstream out(outPath);
    durn::causal::State state;
    state.minBigram = minBigram;
    const bool temporal = !rows.empty() && rows.front().task == "temporal";
    std::vector<double> latencyMs;
    int top1 = 0, top3 = 0, n = 0;

    for (const auto &row : rows) {
        durn_candidate_t cand[16];
        const auto start = std::chrono::steady_clock::now();
        const int got = durn_engine_query(engine, row.input.c_str(), cand, 9);
        std::vector<std::string> words;
        std::vector<std::string> readings;
        bool hasExact = false;
        for (int i = 0; i < got; ++i) {
            words.emplace_back(cand[i].word);
            readings.emplace_back(cand[i].reading);
            if (cand[i].strategy == DURN_STRATEGY_EXACT) hasExact = true;
        }
        if (mode == "heuristic" && temporal) {
            durn::causal::rerank(state, row.input, hasExact, words, readings);
        }
        const auto end = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(end - start).count();
        latencyMs.push_back(ms);
        const int rank = rankOf(words, row.expected);
        ++n;
        if (rank == 1) ++top1;
        if (rank >= 1 && rank <= 3) ++top3;

        out << "{\"id\":\"" << jsonEscape(row.id) << "\",\"split\":\"" << jsonEscape(row.split)
            << "\",\"input\":\"" << jsonEscape(row.input) << "\",\"expected\":\""
            << jsonEscape(row.expected) << "\",\"rank\":" << rank << ",\"latency_ms\":" << ms
            << ",\"candidates\":[";
        for (size_t i = 0; i < words.size(); ++i) {
            if (i) out << ",";
            out << "\"" << jsonEscape(words[i]) << "\"";
        }
        out << "],\"readings\":[";
        for (size_t i = 0; i < readings.size(); ++i) {
            if (i) out << ",";
            out << "\"" << jsonEscape(readings[i]) << "\"";
        }
        out << "]}\n";

        if (temporal && mode == "heuristic") {
            durn_engine_learn(engine, row.expected.c_str());
            durn::causal::commit(state, row.expected);
        } else if (temporal && mode == "baseline") {
            // Baseline still walks the same causal stream, but does not adapt.
        }
    }

    auto percentile = [](std::vector<double> values, double p) {
        if (values.empty()) return 0.0;
        std::sort(values.begin(), values.end());
        const size_t idx = std::min(values.size() - 1, static_cast<size_t>(values.size() * p));
        return values[idx];
    };
    std::printf("mode=%s n=%d top1=%.2f top3=%.2f p50=%.3f p95=%.3f\n", mode.c_str(), n,
                n ? 100.0 * top1 / n : 0.0, n ? 100.0 * top3 / n : 0.0,
                percentile(latencyMs, 0.50), percentile(latencyMs, 0.95));
    durn_engine_destroy(engine);
    return 0;
}

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <locale>
#include <sstream>
#include <utility>
#include <vector>

namespace tintero {

struct SpecWindow {
    int proposed = 0;
    int accepted = 0;
    bool rejected = false;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
};

struct SpecMetrics {
    uint64_t rounds = 0, zero_proposal_rounds = 0, full_accept_rounds = 0, censored_rounds = 0;
    uint64_t emitted_accepted = 0, emitted_target = 0;
    double draft_ms = 0.0, verify_ms = 0.0;
    std::vector<uint64_t> proposed, accepted, first_reject;

    void record(const SpecWindow& window) {
        ++rounds;
        if (window.proposed == 0) ++zero_proposal_rounds;
        else if (window.accepted == window.proposed) ++full_accept_rounds;
        else if (!window.rejected) ++censored_rounds;
        draft_ms += window.draft_ms;
        verify_ms += window.verify_ms;
        if (proposed.size() < static_cast<std::size_t>(window.proposed)) {
            proposed.resize(window.proposed);
            accepted.resize(window.proposed);
            first_reject.resize(window.proposed);
        }
        for (int i = 0; i < window.proposed; ++i) ++proposed[i];
        for (int i = 0; i < window.accepted; ++i) ++accepted[i];
        if (window.rejected) ++first_reject[window.accepted];
    }

    void emit_prefix(const SpecWindow& window, int count) {
        const int matched = std::min(count, window.accepted);
        emitted_accepted += matched;
        emitted_target += count - matched;
    }
};

struct PendingSpecEmission {
    SpecMetrics* mode = nullptr;
    bool accepted = false;

    void set(SpecMetrics& metrics, const SpecWindow& window, int already_emitted) {
        mode = &metrics;
        accepted = already_emitted < window.accepted;
    }

    void emit() {
        if (!mode) return;
        if (accepted) ++mode->emitted_accepted;
        else ++mode->emitted_target;
        mode = nullptr;
    }
};

// Each line describes one request. The names come from fixed engine strings.
inline void write_spec_metrics(std::FILE* file, const char* engine, const char* path, std::size_t emitted,
                               std::initializer_list<std::pair<const char*, const SpecMetrics*>> modes) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out.precision(12);
    out << "SPEC_METRICS {\"version\":1,\"engine\":\"" << engine << "\",\"path\":\"" << path
        << "\",\"emitted\":" << emitted << ",\"modes\":{";
    auto histogram = [&](const std::vector<uint64_t>& bins) {
        out << '[';
        for (std::size_t i = 0; i < bins.size(); ++i) {
            if (i) out << ',';
            out << bins[i];
        }
        out << ']';
    };
    bool first = true;
    for (const auto& [mode, m] : modes) {
        if (!m->rounds) continue;
        if (!first) out << ',';
        first = false;
        out << '"' << mode << "\":{\"rounds\":" << m->rounds
            << ",\"zero_proposal_rounds\":" << m->zero_proposal_rounds
            << ",\"full_accept_rounds\":" << m->full_accept_rounds
            << ",\"censored_rounds\":" << m->censored_rounds
            << ",\"emitted_accepted\":" << m->emitted_accepted << ",\"emitted_target\":" << m->emitted_target
            << ",\"draft_ms\":" << m->draft_ms << ",\"verify_ms\":" << m->verify_ms << ",\"proposed\":";
        histogram(m->proposed);
        out << ",\"accepted\":";
        histogram(m->accepted);
        out << ",\"first_reject\":";
        histogram(m->first_reject);
        out << '}';
    }
    out << "}}\n";
    std::fputs(out.str().c_str(), file);
}

} // namespace tintero

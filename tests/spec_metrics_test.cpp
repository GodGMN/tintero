#include "spec_metrics.hpp"

#include <cstdlib>
#include <string_view>

namespace {

void check(bool ok, const char* message) {
    if (ok) return;
    std::fprintf(stderr, "%s\n", message);
    std::exit(1);
}

} // namespace

int main() {
    using namespace tintero;
    SpecMetrics metrics;
    PendingSpecEmission pending;

    const SpecWindow full{3, 3, false, 2, 4};
    metrics.record(full);
    metrics.emit_prefix(full, 3);
    pending.set(metrics, full, 3);
    pending.emit();
    pending.emit();

    const SpecWindow mismatch{4, 1, true, 3, 6};
    metrics.record(mismatch);
    metrics.emit_prefix(mismatch, 2);

    const SpecWindow stop{4, 2, false, 2, 7};
    metrics.record(stop);
    metrics.emit_prefix(stop, 1);
    pending.set(metrics, stop, 1);
    pending.emit();

    const SpecWindow cancelled{3, 0, true, 1, 1};
    metrics.record(cancelled);
    pending.set(metrics, cancelled, 0);

    const SpecWindow tail{0, 0, false, 0, 2};
    metrics.record(tail);
    metrics.emit_prefix(tail, 1);

    const SpecMetrics unused;
    std::FILE* log = std::tmpfile();
    check(log != nullptr, "could not open a temporary log");
    write_spec_metrics(log, "ik2", "serve", 12, {{"draft", &metrics}, {"unused", &unused}});
    std::rewind(log);
    char line[1024];
    check(std::fgets(line, sizeof(line), log) != nullptr, "missing metrics record");
    check(std::string_view(line) ==
          "SPEC_METRICS {\"version\":1,\"engine\":\"ik2\",\"path\":\"serve\",\"emitted\":12,\"modes\":"
          "{\"draft\":{\"rounds\":5,\"zero_proposal_rounds\":1,\"full_accept_rounds\":1,\"censored_rounds\":1,"
          "\"emitted_accepted\":6,\"emitted_target\":3,\"draft_ms\":8,\"verify_ms\":20,"
          "\"proposed\":[4,4,4,2],\"accepted\":[3,2,1,0],\"first_reject\":[1,1,0,0]}}}\n",
          "metrics differ after full acceptance, rejection, stop, cancellation and a zero-proposal tail");
    check(std::fgetc(log) == EOF, "expected one record per request");
    std::fclose(log);

    SpecMetrics suffix;
    suffix.record({31, 30, true, 0, 0});
    check(suffix.proposed.size() == 31 && suffix.accepted[29] == 1 && suffix.first_reject[30] == 1,
          "long suffix position was lost");
}

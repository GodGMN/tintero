#pragma once

namespace qwen4 {

// One controller per request. Probe adjacent depths in windows of eight
// comparable rounds. Revisit both directions as the generated text changes.
class MtpDepth {
    int ceiling, current, best, direction = -1;
    int rounds = 0, tokens = 0;
    double elapsed = 0, baseline = 0;
    bool probing = false;

public:
    explicit MtpDepth(int maximum) : ceiling(maximum), current(maximum), best(maximum) {}
    int depth() const { return current; }

    void observe(int accepted, double ms) {
        if (ceiling <= 1 || !(ms > 0)) return;
        tokens += 1 + accepted;
        elapsed += ms;
        if (++rounds < 8) return;
        const double cost = elapsed / tokens;
        rounds = tokens = 0;
        elapsed = 0;
        if (probing) {
            if (cost <= baseline * 0.97) best = current;
            else direction = -direction;
            current = best;
        } else {
            baseline = cost;
            if (best + direction < 1 || best + direction > ceiling) direction = -direction;
            current = best + direction;
        }
        probing = !probing;
    }
};

}  // namespace qwen4

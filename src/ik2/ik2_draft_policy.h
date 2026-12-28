#pragma once

// Count tokens saved per drafter call, including calls trimmed to zero.
// A high acceptance percentage alone can hide expensive empty calls.
class DraftPolicy {
public:
    bool skip() {
        if (!remaining_) return false;
        --remaining_;
        ++skipped_;
        return true;
    }

    void observe(int accepted) {
        saved_ += accepted;
        if (++attempts_ < 6) return;
        if (saved_ < attempts_) {
            remaining_ = pause_;
            if (pause_ < 48) pause_ *= 2;
        } else {
            pause_ = 12;
        }
        attempts_ = saved_ = 0;
    }

    int skipped() const { return skipped_; }

private:
    int attempts_ = 0, saved_ = 0, remaining_ = 0, pause_ = 12, skipped_ = 0;
};

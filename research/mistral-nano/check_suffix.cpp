// CPU control for one-ID destinations. Run under ASan and UBSan.
#include "spec_pace.hpp"

#include <cstdio>
#include <random>
#include <vector>

int main() {
    std::mt19937 rng(43);
    int attempts = 0, proposed = 0;
    for (int i = 0; i < 1000; ++i) {
        const int n = 16 + rng() % 80;
        std::vector<int> input(n);
        for (auto& x : input) x = rng() % 7;
        tintero::SuffixDraft suffix;
        suffix.append(input.data(), n);
        suffix.enable_edit_tracking();
        for (int j = 0; j < 2*n; ++j) {
            suffix.append(j % 16 == 7 ? 8 : input[j % n]);
            int next = -1;
            const int count = suffix.propose_direct(&next, 1, 4);
            if (count < 0 || count > 1 || (count ? next < 0 || next > 8 : next != -1)) return 1;
            ++attempts;
            proposed += count;
        }
    }
    std::printf("%d attempts %d proposed\n", attempts, proposed);
    return attempts != 111108 || proposed != 87482;
}

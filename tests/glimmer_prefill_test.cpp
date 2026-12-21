#include "../src/glimmer/prefill.hpp"

#include <iostream>
#include <string>

using namespace glimmer;

static void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

int main() try {
    auto defaults = [](int context) { return prefill_config(true, true, context, nullptr, nullptr, nullptr); };
    const auto normal = defaults(40960);
    check(normal.rows == 256 && normal.local_flash && normal.global_flash, "R9700 defaults");
    check(defaults(65536).rows == 256 && defaults(65537).rows == 128, "long-context threshold");
    const auto long_ctx = defaults(1048576);
    check(long_ctx.local_flash && long_ctx.global_flash && long_ctx.rows == 128, "1M defaults");
    const auto other = prefill_config(false, true, 40960, "512", "1", "1");
    check(other.rows == 128 && !other.local_flash && !other.global_flash, "other architectures");
    const auto dp4a = prefill_config(true, false, 40960, "512", nullptr, nullptr);
    check(dp4a.rows == 128 && !dp4a.local_flash && !dp4a.global_flash, "DP4A defaults");
    const auto legacy = prefill_config(true, true, 40960, "128", "0", "0");
    check(legacy.rows == 128 && attention_workspace_tiles(legacy, 40960) == 0, "legacy settings");
    check(attention_splits(1023, 1) == 0 && attention_splits(1024, 1) == 256, "global WMMA threshold");

    for (auto invalid : {"", "0", "64", "-256", "129", "1024x", "2048"}) {
        try {
            prefill_config(true, true, 40960, invalid, nullptr, nullptr);
            throw std::logic_error("accepted invalid prefill size");
        } catch (const std::runtime_error&) {}
    }
    for (int rows : {128, 256, 512, 1024}) {
        for (int flags = 0; flags < 4; ++flags) {
            for (int ctx : {512, 1024, 1025, 8192, 8193, 16385, 32769, 40960, 65536, 65537, 1048576}) {
                const auto config = prefill_config(true, true, ctx, std::to_string(rows).c_str(),
                                                   flags & 1 ? "1" : "0", flags & 2 ? "1" : "0");
                check(config.rows == rows && config.global_flash == bool(flags & 1) &&
                      config.local_flash == bool(flags & 2), "independent overrides");
                const int tiles = attention_workspace_tiles(config, ctx);
                for (int n = 1; n <= std::min(rows, ctx); ++n) {
                    if (config.local_flash && n > 16) check(16 * n <= tiles, "local attention overflow");
                    if (config.global_flash)
                        check(n * attention_splits(ctx - n, n) <= tiles, "global attention overflow");
                }
            }
        }
    }
    std::cout << "Glimmer prefill defaults, overrides and workspace bounds passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

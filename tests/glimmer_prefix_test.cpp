#include "../src/glimmer/prefix.hpp"

#include <cstdio>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <unistd.h>

using namespace glimmer;

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

struct TempFile {
    std::string path = (std::filesystem::temp_directory_path() / ("glimmer-prefix-" + std::to_string(getpid()))).string();
    ~TempFile() { std::remove(path.c_str()); }

    void write(std::initializer_list<std::pair<int, float>> images, int extra = 0) const {
        std::ofstream out(path, std::ios::binary);
        for (auto [count, value] : images) {
            const int32_t h[5] = {0x31455653, count, count, 1, width};
            std::vector<float> rows(size_t(count) * width);
            rows.back() = value;
            out.write(reinterpret_cast<const char*>(h), sizeof(h));
            out.write(reinterpret_cast<const char*>(rows.data()), rows.size() * sizeof(float));
        }
        out.write("junk", extra);
    }
    ImageRows read(const std::vector<int>& prompt, bool valid = true) const {
        ImageRows images;
        require(images.read(path, prompt) == valid, "unexpected image frame validation");
        return images;
    }
};

int main() try {
    constexpr int patch = ImageRows::patch, chunk = prefill;
    TempFile file;
    std::vector<int> prompt(130, 7);
    prompt.insert(prompt.end(), 140, patch);
    prompt.insert(prompt.end(), 60, 8);

    file.write({{140, 1.f}});
    const auto a = file.read(prompt).key(prompt);
    require(a == file.read(prompt).key(prompt), "the same picture changed its key");
    file.write({{140, 2.f}});
    const auto b = file.read(prompt).key(prompt);
    for (int i = 0; i < int(prompt.size()); ++i) {
        if (prompt[i] == patch) require(a[i] < 0 && b[i] < 0 && a[i] != b[i], "pictures share a patch key");
        else require(a[i] == prompt[i] && b[i] == prompt[i], "text IDs changed");
    }
    require(ImageRows{}.key(prompt) == prompt, "a text prompt changed its key");

    PromptKey saved{a, 5, 0};
    require(saved.match(a, chunk) == int(a.size()), "an exact image repeat was not reused");
    require(saved.match(b, chunk) == chunk, "another picture must only share the text before it");
    require(saved.match(prompt, chunk) == chunk, "bare patch IDs matched a picture");
    auto longer = a;
    longer.insert(longer.end(), 200, 9);
    require(saved.match(longer, chunk) == 2 * chunk, "a follow-up after the picture was not reused");
    // The local rings of a longer conversation no longer hold an early prefix.
    require(PromptKey{a, 5, 100}.match(b, chunk) == 0, "reused rows evicted from the local window");

    // Slot choice: keep growing or edited prompts, not short shared starts.
    const std::vector<int> start(256, 7);
    auto grown = start, other = start;
    grown.insert(grown.end(), 900, 1);
    other.insert(other.end(), 900, 2);
    auto edited = grown;
    edited[1000] = 3;
    const PromptKey resident{grown, 5, 0};
    require(resident.gain(grown, chunk) == int(grown.size()), "exact repeat gain");
    require(resident.gain(edited, chunk) == 2 * 896 - int(grown.size()), "edit gain");
    require(resident.gain(other, chunk) == 0 && PromptKey{}.gain(other, chunk) == 0, "shared start gain");

    // Two pictures swap places.
    const std::vector<int> two = {1, patch, patch, 2, patch, patch, 3};
    file.write({{2, 1.f}, {2, 2.f}});
    const auto ab = file.read(two).key(two);
    file.write({{2, 2.f}, {2, 1.f}});
    const auto ba = file.read(two).key(two);
    require(ab[1] == ba[4] && ab[4] == ba[1] && ab[1] != ab[4], "picture order lost in the key");

    file.write({{2, 1.f}});
    file.read(two, false);
    file.write({{2, 1.f}, {2, 2.f}}, 4);
    file.read(two, false);
    file.write({{3, 1.f}, {2, 2.f}});
    file.read(two, false);
    std::remove(file.path.c_str());
    file.read(two, false);
    std::cout << "Glimmer image keys and prefix matching passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

// The engine opens the image rows by the UTF-8 name the server sends, whatever the folder is called.
#include "../src/utf8_path.hpp"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>

static void check(bool ok, const std::string& what) {
    if (ok) return;
    std::cerr << "FAIL: " << what << "\n";
    std::exit(1);
}

int main() {
    namespace fs = std::filesystem;
    const fs::path root = fs::current_path() / "utf8_path_test_files";
    fs::remove_all(root);
    // plain, with spaces, U+00F1 and U+00E9 (in most ANSI code pages), U+65E5 (in few)
    for (const std::u8string folder : {u8"plain", u8"with spaces", u8"tmp \u00f1 \u00e9", u8"\u65e5"}) {
        const fs::path dir = root / fs::path(folder);
        fs::create_directories(dir);
        const std::string rows = "SVE1 rows";
        std::ofstream(dir / "image.sve", std::ios::binary) << rows;

        const std::u8string wide = (dir / "image.sve").u8string();
        const std::string name(wide.begin(), wide.end());
        std::ifstream in(tintero::utf8_path(name), std::ios::binary);
        check(bool(in), "stream does not open " + name);
        check(std::string(std::istreambuf_iterator<char>(in), {}) == rows, "stream reads other bytes from " + name);

        std::FILE* file = tintero::open_utf8_file(name);
        check(file != nullptr, "file does not open " + name);
        std::string read(rows.size() + 1, '\0');
        read.resize(std::fread(read.data(), 1, read.size(), file));
        std::fclose(file);
        check(read == rows, "file reads other bytes from " + name);
    }
    check(tintero::open_utf8_file("utf8_path_test_files/missing.sve") == nullptr, "a missing file opens");
    fs::remove_all(root);
    std::cout << "utf8 path tests passed\n";
}

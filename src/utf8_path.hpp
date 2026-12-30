#pragma once

#include <cstdio>
#include <filesystem>
#include <string>
#include <string_view>

namespace tintero {

// The server writes file names to the engine in UTF-8. On Windows a narrow file name is read in the ANSI code page,
// so a folder with an accent is not found: go through the wide path instead.
inline std::filesystem::path utf8_path(std::string_view name) {
    return std::filesystem::path(std::u8string(name.begin(), name.end()));
}

inline std::FILE* open_utf8_file(std::string_view name) {
#ifdef _WIN32
    return ::_wfopen(utf8_path(name).c_str(), L"rb");
#else
    return std::fopen(std::string(name).c_str(), "rb");
#endif
}

}  // namespace tintero

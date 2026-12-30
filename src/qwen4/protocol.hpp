#pragma once

#include <string>
#include <vector>

namespace qwen4 {

// draft_path: the MTP head GGUF, or empty to decode without drafts.
int run(const std::string& path, const std::string& draft_path, const std::string& tokens, int generate,
        int context, bool serve, const std::vector<int>& eos, const std::vector<std::string>& lora_args, int gpus,
        bool decision = false);

} // namespace qwen4

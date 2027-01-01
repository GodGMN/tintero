#pragma once

#include <string>
#include <vector>

#ifdef TINTERO_HAVE_MONGRELKV
#include "../mongrelkv.hpp"
#endif

namespace qwen4 {

// draft_path: the MTP head GGUF, or empty to decode without drafts.
int run(const std::string& path, const std::string& draft_path, const std::string& tokens, int generate,
        int context, bool serve, const std::vector<int>& eos, const std::vector<std::string>& lora_args, int gpus,
        bool decision = false, const std::string& mmproj = "", int vision_max_tokens = 0
#ifdef TINTERO_HAVE_MONGRELKV
        , const tintero::mongrelkv::Policy* mk_policy = nullptr
#endif
);

} // namespace qwen4

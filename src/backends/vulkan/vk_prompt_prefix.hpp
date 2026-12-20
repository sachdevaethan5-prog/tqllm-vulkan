#pragma once

#include <algorithm>
#include <cstdint>
#include <span>

namespace tqllm::vk {

// A recurrent snapshot can only be reused in full. Leave the query's last token
// to the sampling step, even if the snapshot includes it.
inline uint32_t reusable_prompt_prefix(std::span<const uint32_t> saved, std::span<const uint32_t> prompt) {
    if (saved.size() >= prompt.size() || !std::equal(saved.begin(), saved.end(), prompt.begin())) return 0;
    return static_cast<uint32_t>(saved.size());
}

} // namespace tqllm::vk

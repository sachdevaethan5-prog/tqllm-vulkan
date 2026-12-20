#include "vk_prompt_prefix.hpp"

#include <array>
#include <iostream>

int main() {
    using tqllm::vk::reusable_prompt_prefix;
    const std::array<uint32_t, 3> saved{1, 2, 3};
    const std::array<uint32_t, 4> extension{1, 2, 3, 4};
    const std::array<uint32_t, 4> edited{1, 2, 5, 4};
    const std::array<uint32_t, 2> shorter{1, 2};
    const std::array<uint32_t, 4> other{6, 7, 8, 9};
    if (reusable_prompt_prefix(saved, extension) != 3 || reusable_prompt_prefix(saved, edited) != 0 ||
        reusable_prompt_prefix(saved, shorter) != 0 || reusable_prompt_prefix(saved, saved) != 0 ||
        reusable_prompt_prefix(saved, other) != 0 || reusable_prompt_prefix(saved, {}) != 0) {
        std::cerr << "Vulkan reused a non-extending prefix or lost an exact extension\n";
        return 1;
    }
}

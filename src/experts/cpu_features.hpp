#pragma once

#if defined(_WIN32) && defined(__x86_64__) && defined(__clang__)
#include <intrin.h>
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
namespace tqllm::cpu {

#if defined(_WIN32) && defined(__clang__)
namespace detail {
struct AvxFeatures {
    bool avx2;
    bool fma;
    bool f16c;
};

// On clang-cl, the GNU CPU builtins can require runtime symbols the MSVC ABI lacks.
__attribute__((target("xsave"))) inline AvxFeatures detect_avx_features() {
    int registers[4];
    __cpuid(registers, 0);
    if (registers[0] < 7) return {};

    __cpuid(registers, 1);
    const unsigned features = static_cast<unsigned>(registers[2]);
    constexpr unsigned avx_osxsave = (1u << 28) | (1u << 27);
    if ((features & avx_osxsave) != avx_osxsave || (_xgetbv(0) & 6) != 6) return {};

    __cpuidex(registers, 7, 0);
    return {(registers[1] & (1 << 5)) != 0,
            (features & (1u << 12)) != 0,
            (features & (1u << 29)) != 0};
}

inline const AvxFeatures & avx_features() {
    static const auto features = detect_avx_features();
    return features;
}
} // namespace detail

inline bool supports_avx2() { return detail::avx_features().avx2; }
inline bool supports_avx2_fma() {
    const auto & features = detail::avx_features();
    return features.avx2 && features.fma;
}
inline bool supports_avx2_fma_f16c() { return supports_avx2_fma() && detail::avx_features().f16c; }
#else
inline bool supports_avx2() { return __builtin_cpu_supports("avx2"); }
inline bool supports_avx2_fma() { return supports_avx2() && __builtin_cpu_supports("fma"); }
inline bool supports_avx2_fma_f16c() { return supports_avx2_fma() && __builtin_cpu_supports("f16c"); }
#endif

} // namespace tqllm::cpu
#endif

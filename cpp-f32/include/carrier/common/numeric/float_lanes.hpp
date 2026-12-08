#pragma once
#include "carrier/common/numeric/number.hpp"
#include "carrier/contraction/deferred/back/packed-fma/command.hpp"
#include "carrier/contraction/deferred/back/simd-isa-cache/proxy.hpp"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#if defined(__SSE2__) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif
namespace carrier {
// Independent cells: never reassociate additions across lanes.
template <std::size_t Width> struct alignas(Width * 4) FloatBatchLanes {
    static_assert(Width == 4 || Width == 8 || Width == 16);
    std::array<Real, Width> real{}, imag{};
    static FloatBatchLanes multiply(const FloatBatchLanes &a, const FloatBatchLanes &b, bool cache_isa = true) {
        FloatBatchLanes out;
#ifdef CARRIER_FMA
        optimization::FusedPackedProduct::apply(a, b, out);
#elif defined(__SSE2__)
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
        if constexpr (Width == 16) {
            static const optimization::IsaProbeCache<bool> available16;
            if (available16.get(cache_isa, [] { return bool(__builtin_cpu_supports("avx512f")); })) {
                wide16(a, b, out);
                return checked(a, b, out);
            }
        }
        if constexpr (Width >= 8) {
            static const optimization::IsaProbeCache<bool> available8;
            if (available8.get(cache_isa, [] { return bool(__builtin_cpu_supports("avx2")); })) {
                wide8(a, b, out);
                return checked(a, b, out);
            }
        }
#endif
        for (std::size_t offset = 0; offset < Width; offset += 4) {
            const auto ar = _mm_loadu_ps(a.real.data() + offset), ai = _mm_loadu_ps(a.imag.data() + offset);
            const auto br = _mm_loadu_ps(b.real.data() + offset), bi = _mm_loadu_ps(b.imag.data() + offset);
            _mm_storeu_ps(out.real.data() + offset, _mm_sub_ps(_mm_mul_ps(ar, br), _mm_mul_ps(ai, bi)));
            _mm_storeu_ps(out.imag.data() + offset, _mm_add_ps(_mm_mul_ps(ar, bi), _mm_mul_ps(ai, br)));
        }
#elif defined(__ARM_NEON)
        for (std::size_t offset = 0; offset < Width; offset += 4) {
            const auto ar = vld1q_f32(a.real.data() + offset), ai = vld1q_f32(a.imag.data() + offset);
            const auto br = vld1q_f32(b.real.data() + offset), bi = vld1q_f32(b.imag.data() + offset);
            vst1q_f32(out.real.data() + offset, vsubq_f32(vmulq_f32(ar, br), vmulq_f32(ai, bi)));
            vst1q_f32(out.imag.data() + offset, vaddq_f32(vmulq_f32(ar, bi), vmulq_f32(ai, br)));
        }
#else
        for (std::size_t i = 0; i < Width; ++i) {
            out.real[i] = a.real[i] * b.real[i] - a.imag[i] * b.imag[i];
            out.imag[i] = a.real[i] * b.imag[i] + a.imag[i] * b.real[i];
        }
#endif
        return checked(a, b, out);
    }
    static FloatBatchLanes checked(const FloatBatchLanes &a, const FloatBatchLanes &b, FloatBatchLanes out) {
        for (std::size_t i = 0; i < Width; ++i) {
            // Match Number's existing structural-zero/one rules, including signed zero.
            if ((a.real[i] == 0 && a.imag[i] == 0) || (b.real[i] == 0 && b.imag[i] == 0))
                out.real[i] = out.imag[i] = 0;
            else if (a.real[i] == 1 && a.imag[i] == 0) {
                out.real[i] = b.real[i];
                out.imag[i] = b.imag[i];
            } else if (b.real[i] == 1 && b.imag[i] == 0) {
                out.real[i] = a.real[i];
                out.imag[i] = a.imag[i];
            }
            if (!std::isfinite(out.real[i]) || !std::isfinite(out.imag[i]))
                throw std::overflow_error("non-finite packed product");
        }
        return out;
    }
    static std::size_t preferred(bool cache_isa = true) {
        // The environment is a process configuration, not a mutable ISA probe.
        static const auto requested = [] {
            if (const char* setting = std::getenv("CARRIER_SIMD_LANES")) {
                const std::string_view text(setting);
                if (text == "4") return std::size_t(4);
                if (text == "8") return std::size_t(8);
                if (text == "16") return std::size_t(16);
                throw std::invalid_argument("CARRIER_SIMD_LANES must be 4, 8 or 16");
            }
            return std::size_t(16);
        }();
        static const optimization::IsaProbeCache<std::size_t> width;
        return width.get(cache_isa, [] {
            std::size_t native = 4;
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
            if (__builtin_cpu_supports("avx512f")) native = 16;
            else if (__builtin_cpu_supports("avx2")) native = 8;
#endif
            return std::min(native, requested);
        });
    }

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
  private:
    __attribute__((target("avx2"))) static void wide8(const FloatBatchLanes &a, const FloatBatchLanes &b,
                                                      FloatBatchLanes &out) {
        for (std::size_t i = 0; i < Width; i += 8) {
            const auto ar = _mm256_loadu_ps(a.real.data() + i), ai = _mm256_loadu_ps(a.imag.data() + i);
            const auto br = _mm256_loadu_ps(b.real.data() + i), bi = _mm256_loadu_ps(b.imag.data() + i);
            _mm256_storeu_ps(out.real.data() + i,
                             _mm256_sub_ps(_mm256_mul_ps(ar, br), _mm256_mul_ps(ai, bi)));
            _mm256_storeu_ps(out.imag.data() + i,
                             _mm256_add_ps(_mm256_mul_ps(ar, bi), _mm256_mul_ps(ai, br)));
        }
    }
    __attribute__((target("avx512f"))) static void wide16(const FloatBatchLanes &a, const FloatBatchLanes &b,
                                                          FloatBatchLanes &out) {
        if constexpr (Width == 16) {
            const auto ar = _mm512_loadu_ps(a.real.data()), ai = _mm512_loadu_ps(a.imag.data());
            const auto br = _mm512_loadu_ps(b.real.data()), bi = _mm512_loadu_ps(b.imag.data());
            _mm512_storeu_ps(out.real.data(), _mm512_sub_ps(_mm512_mul_ps(ar, br), _mm512_mul_ps(ai, bi)));
            _mm512_storeu_ps(out.imag.data(), _mm512_add_ps(_mm512_mul_ps(ar, bi), _mm512_mul_ps(ai, br)));
        }
    }
#endif
  public:
    static void butterfly(Real *left, Real *right) {
#if defined(__SSE2__)
        for (std::size_t i = 0; i < Width; i += 4) {
            const auto a = _mm_loadu_ps(left + i), b = _mm_loadu_ps(right + i);
            _mm_storeu_ps(left + i, _mm_add_ps(a, b));
            _mm_storeu_ps(right + i, _mm_sub_ps(a, b));
        }
#elif defined(__ARM_NEON)
        for (std::size_t i = 0; i < Width; i += 4) {
            const auto a = vld1q_f32(left + i), b = vld1q_f32(right + i);
            vst1q_f32(left + i, vaddq_f32(a, b));
            vst1q_f32(right + i, vsubq_f32(a, b));
        }
#else
        for (std::size_t i = 0; i < Width; ++i) {
            const auto a = left[i], b = right[i];
            left[i] = a + b;
            right[i] = a - b;
        }
#endif
    }
};
using FloatLanes = FloatBatchLanes<4>;
} // namespace carrier

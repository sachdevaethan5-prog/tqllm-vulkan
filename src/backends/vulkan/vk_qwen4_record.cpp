// The Vulkan Qwen4 engine's graph recording: matmul dispatch rules, attention, GDN, PLE, the per-layer decode and
// verify graphs, and the batched / layer-major prefill (class in vk_qwen4.hpp).
#include "vk_qwen4.hpp"

namespace tqllm {
namespace qwen4vk {

void VulkanQwen4::matvec(Graph & g, const Mat & m, const Arg & in, const Arg & out, bool accumulate) {
    const uint32_t acc = accumulate ? 1u : 0u;
    auto groups2 = [](uint32_t groups, uint32_t & gx, uint32_t & gy) { gx = groups <= 65535 ? groups : 32768; gy = (groups + gx - 1) / gx; };
    uint32_t gx, gy;
    if (m.type == GGML_Q6_K) {
        const uint32_t per = m.cols >= 8192 ? 2 : 4;
        groups2((m.rows + per - 1) / per, gx, gy);
        const uint32_t push[5] = {m.cols, m.rows, m.scales_word, m.d_word, acc};
        g.dispatch(dev_.pipeline("mvq6_r" + std::to_string(per)), {m.buf, in, out, m.buf}, push, sizeof(push), gx, gy);
        return;
    }
    if (m.type == GGML_Q8_0) {
        const uint32_t per = m.rows < 256 ? 1 : (m.rows >= 512 && m.cols <= 2048 ? 4 : 2);
        groups2((m.rows + per - 1) / per, gx, gy);
        const uint32_t push[4] = {m.cols, m.rows, m.d_word, acc};
        g.dispatch(dev_.pipeline("mvq8_r" + std::to_string(per)), {m.buf, in, out, m.buf}, push, sizeof(push), gx, gy);
        return;
    }
    const uint32_t push[4] = {m.cols, m.rows, m.words, acc};
    if (m.type == GGML_Q4_K || m.type == GGML_Q5_K) {
        groups2((m.rows + 3) / 4, gx, gy);
        g.dispatch(dev_.pipeline(std::string("mvk_") + mat_suffix(m.type) + "_r4"), {m.buf, in, out, m.buf}, push, sizeof(push), gx, gy);
        return;
    }
    if (m.type == GGML_IQ4_XS) {
        const uint32_t per = 4;
        groups2((m.rows + per - 1) / per, gx, gy);
        const uint32_t push4[4] = {m.cols, m.rows, uint32_t(row_bytes(m.type, m.cols) / 4), acc};
        g.dispatch(dev_.pipeline("mviq4_r4"), {m.buf, in, out}, push4, sizeof(push4), gx, gy);
        return;
    }
    groups2(m.rows, gx, gy);
    if (vk::iq_type(m.type))
        g.dispatch(dev_.pipeline("matvec_" + vk::iq_suffix(m.type)), {m.buf, in, out, tables_}, push, sizeof(push), gx, gy);
    else
        g.dispatch(dev_.pipeline(std::string("matvec_") + mat_suffix(m.type)), {m.buf, in, out}, push, sizeof(push), gx, gy);
}

uint32_t VulkanQwen4::quant_act(Graph & g, const Arg & in, uint32_t cols, uint32_t rows) {
    for (uint32_t i = 0; i < kXqSlots; ++i) {
        const auto & s = xq_slots_[i];
        if (s.graph == g.id() && s.disp == g.dispatches() && s.src == in.b->buffer && s.off == in.offset && s.cols == cols && s.rows == rows) return i;
    }
    if (!xq_.buffer) xq_ = dev_.device_buffer(kXqSlots * kXqSlot);
    const uint32_t slot = xq_next_++ % kXqSlots;
    auto & s = xq_slots_[slot];
    // its last reader may still run (the caller grouped dispatches with parallel()): wait for it before overwriting
    if (s.graph == g.id() && s.barriers == g.barriers()) g.barrier();
    const uint32_t push[2] = {cols, rows};
    g.dispatch(dev_.pipeline("q8act"), {xq_codes(xq_, slot, rows, cols), in, xq_scales(xq_, slot, rows, cols)},
               push, sizeof(push), (rows * (cols / 32) + 63) / 64);
    s.graph = g.id(); s.src = in.b->buffer; s.off = in.offset; s.cols = cols; s.rows = rows;
    return slot;
}

void VulkanQwen4::matvec_b8(Graph & g, const Mat & m, const Arg & in, const Arg & out, bool accumulate) {
    g.label(" " + std::to_string(m.cols) + "x" + std::to_string(m.rows));
    const uint32_t acc = accumulate ? 1u : 0u;
    auto groups2 = [](uint32_t groups, uint32_t & gx, uint32_t & gy) { gx = groups <= 65535 ? groups : 32768; gy = (groups + gx - 1) / gx; };
    uint32_t gx, gy;
    // matmul8q.comp: activations quantized to int8 in LDS and packed int8 dots, where the GPU has them
    const std::string b8 = dev_.int_dot() ? "b8q_" : "b8_";
    if (m.type == GGML_Q6_K) {  // 32 rows a workgroup on one shared activation tile (matmul8.comp FMT 14)
        groups2((m.rows + 31) / 32, gx, gy);
        const uint32_t push[5] = {m.cols, m.rows, m.scales_word, m.d_word, acc};
        g.dispatch(dev_.pipeline(b8 + "q6_k"), {m.buf, in, out, m.buf}, push, sizeof(push), gx, gy);
        return;
    }
    if (m.type == GGML_Q8_0 && dev_.int_dot() && m.rows <= 2048 && m.cols <= kXqCols && m.cols % 32 == 0) {
        // few rows: matmul8x.comp, LX lanes a row on activations quantized once (q8act.comp)
        const uint32_t slot = quant_act(g, in, m.cols);
        const uint32_t lanes = (m.rows <= 1024 && dev_.subgroup() >= 64) ? 64 : 32;
        groups2((m.rows + 256 / lanes - 1) / (256 / lanes), gx, gy);
        const uint32_t push[4] = {m.cols, m.rows, m.d_word, acc};
        g.label(" " + std::to_string(m.cols) + "x" + std::to_string(m.rows));
        g.dispatch(dev_.pipeline(lanes == 64 ? "b8x64_q8" : "b8x_q8"),
                   {m.buf, xq_codes(xq_, slot, kBatch, m.cols), out, m.buf, xq_scales(xq_, slot, kBatch, m.cols)},
                   push, sizeof(push), gx, gy);
        auto & s = xq_slots_[slot];
        s.disp = g.dispatches(); s.barriers = g.barriers();
        return;
    }
    if (m.type == GGML_Q8_0) {
        groups2((m.rows + 31) / 32, gx, gy);
        const uint32_t push[4] = {m.cols, m.rows, m.d_word, acc};
        g.dispatch(dev_.pipeline(b8 + "q8"), {m.buf, in, out, m.buf}, push, sizeof(push), gx, gy);
        return;
    }
    const uint32_t push[4] = {m.cols, m.rows, m.words, acc};
    if (m.type == GGML_Q4_K || m.type == GGML_Q5_K) {
        groups2((m.rows + 31) / 32, gx, gy);
        g.dispatch(dev_.pipeline(b8 + mat_suffix(m.type)), {m.buf, in, out, m.buf}, push, sizeof(push), gx, gy);
        return;
    }
    if (m.type == GGML_IQ4_XS) {
        groups2((m.rows + 31) / 32, gx, gy);
        const uint32_t push4[4] = {m.cols, m.rows, uint32_t(row_bytes(m.type, m.cols) / 4), acc};
        g.dispatch(dev_.pipeline("b8_iq4_xs"), {m.buf, in, out}, push4, sizeof(push4), gx, gy);
        return;
    }
    if (m.type == GGML_F32 || m.type == GGML_BF16) {
        groups2(m.rows, gx, gy);
        g.dispatch(dev_.pipeline(std::string("matvec_") + mat_suffix(m.type) + "_q8"), {m.buf, in, out}, push, sizeof(push), gx, gy);
        return;
    }
    throw std::invalid_argument("qwen4exp batch-8: unsupported dense matrix type " + std::to_string(m.type));
}

void VulkanQwen4::matvec_batch(Graph & g, const Mat & m, const Buffer & in, const Buffer & out, bool accumulate, uint32_t B) {
    if (B == kBatch) { matvec_b8(g, m, in, out, accumulate); return; }
    const uint32_t acc = accumulate ? 1u : 0u;
    auto groups2 = [](uint32_t groups, uint32_t & gx, uint32_t & gy) { gx = groups <= 65535 ? groups : 32768; gy = (groups + gx - 1) / gx; };
    uint32_t gx, gy;
    if (B >= kPrefill64) {
        // Small-row matrices (< 128: ba 64, hc 4..36) and F32/BF16 <= 256 (router 256): use b16 (grid.z = B/16)
        // or mms (32x4) for full 36-CU saturation. Medium rows (128..2048: sh_gate, sh_up, k, v, out, o, sh_down)
        // use gemm64 (128x64, 4x fewer weight reads than b16 and 32-64 WGs across parallel ops); large rows (> 2048)
        // use gemm (128x128, peak 3.7 TFLOP/s).
        if (dev_.int_dot() && (m.type == GGML_Q8_0 || m.type == GGML_Q4_K || m.type == GGML_Q5_K || m.type == GGML_Q6_K) && m.rows >= 128 &&
            m.cols % 32 == 0 && m.cols <= kXqCols && B <= kXqTok) {
            // gemmq.comp: packed int8 dot products on activations quantized once (q8act.comp); 64-token tiles (the
            // 128-token tile needs 128 accumulators a lane and spills)
            const uint32_t slot = quant_act(g, Arg(in), m.cols, B);
            const uint32_t push[7] = {m.cols, m.rows, m.words, B, acc, m.scales_word, m.d_word};
            const std::string sfx = m.type == GGML_Q8_0 ? "q8s" : m.type == GGML_Q6_K ? "q6s" : mat_suffix(m.type);
            g.label(" " + std::to_string(m.cols) + "x" + std::to_string(m.rows));
            // too few tiles for the GPU's CUs (the 8192 x 260 hyper-connection projection: 12): split the columns into
            // up to 8 slices of at least 16 blocks, then add the slices
            const uint32_t tiles = ((m.rows + 127) / 128) * ((B + 63) / 64), steps = m.cols / 32;
            uint32_t parts = 1;
            if (tiles < 56 && m.rows <= kKSplitRows) {
                parts = std::min<uint32_t>(kKSplit, (112 + tiles - 1) / tiles);
                while (parts > 1 && steps / parts < 16) --parts;
            }
            if (parts > 1) {
                if (!ksplit_.buffer) ksplit_ = dev_.device_buffer(size_t(kKSplit) * kXqTok * kKSplitRows * 4);
                g.barrier();  // the slices' last reader (an earlier sum, maybe in a parallel() group) is done
                g.dispatch(dev_.pipeline("gemmqk64_" + sfx), {m.buf, xq_codes(xq_, slot, B, m.cols), ksplit_, xq_scales(xq_, slot, B, m.cols)},
                           push, sizeof(push), (m.rows + 127) / 128, (B + 63) / 64, parts);
                g.barrier();
                const uint32_t pk[3] = {B * m.rows, parts, acc};
                g.dispatch(dev_.pipeline("ksum"), {ksplit_, out}, pk, sizeof(pk), (B * m.rows + 255) / 256);
                auto & s = xq_slots_[slot];
                s.disp = g.dispatches(); s.barriers = g.barriers();
                return;
            }
            g.dispatch(dev_.pipeline("gemmq64_" + sfx), {m.buf, xq_codes(xq_, slot, B, m.cols), out, xq_scales(xq_, slot, B, m.cols)},
                       push, sizeof(push), (m.rows + 127) / 128, (B + 63) / 64);
            auto & s = xq_slots_[slot];
            s.disp = g.dispatches(); s.barriers = g.barriers();
            return;
        }
        if (m.rows <= 512) {
            if (m.type == GGML_Q8_0) {
                groups2((m.rows + 31) / 32, gx, gy);
                const uint32_t push[4] = {m.cols, m.rows, m.d_word, acc};
                g.dispatch(dev_.pipeline("b16_q8"), {m.buf, in, out, m.buf}, push, sizeof(push), gx, gy, B / kPrefill16);
                return;
            }
            if (m.type == GGML_Q4_K || m.type == GGML_Q5_K) {
                groups2((m.rows + 31) / 32, gx, gy);
                const uint32_t push[4] = {m.cols, m.rows, m.words, acc};
                g.dispatch(dev_.pipeline(std::string("b16_") + mat_suffix(m.type)), {m.buf, in, out, m.buf}, push, sizeof(push), gx, gy, B / kPrefill16);
                return;
            }
            if (m.type == GGML_IQ4_XS) {
                groups2((m.rows + 31) / 32, gx, gy);
                const uint32_t push4[4] = {m.cols, m.rows, uint32_t(row_bytes(m.type, m.cols) / 4), acc};
                g.dispatch(dev_.pipeline("b16_iq4_xs"), {m.buf, in, out}, push4, sizeof(push4), gx, gy, B / kPrefill16);
                return;
            }
        }
        if ((m.type == GGML_F32 || m.type == GGML_BF16) && m.rows < 128) {
            const uint32_t push[7] = {m.cols, m.rows, m.words, B, acc, m.scales_word, m.d_word};
            g.dispatch(dev_.pipeline(std::string("mms_") + mat_suffix(m.type)), {m.buf, in, out}, push, sizeof(push), (m.rows + 31) / 32, (B + 3) / 4);
            return;
        }
        if (m.type == GGML_Q8_0 || m.type == GGML_Q4_K || m.type == GGML_Q5_K || m.type == GGML_Q6_K ||
            m.type == GGML_F32 || m.type == GGML_BF16) {
            const uint32_t push[7] = {m.cols, m.rows, m.words, B, acc, m.scales_word, m.d_word};
            const std::string sfx = m.type == GGML_Q6_K ? "q6s" : m.type == GGML_Q8_0 ? "q8s" : mat_suffix(m.type);
            const bool use_g128 = (B >= kPrefill128) && (m.rows > 2048 || (B >= kPrefill && m.rows >= 2048));
            if (use_g128)
                g.dispatch(dev_.pipeline("gemm_" + sfx), {m.buf, in, out}, push, sizeof(push), (m.rows + 127) / 128, (B + 127) / 128);
            else if (m.rows >= 128)
                g.dispatch(dev_.pipeline("gemm64_" + sfx), {m.buf, in, out}, push, sizeof(push), (m.rows + 127) / 128, (B + 63) / 64);
            else
                g.dispatch(dev_.pipeline("mms_" + sfx), {m.buf, in, out}, push, sizeof(push), (m.rows + 31) / 32, (B + 3) / 4);
            return;
        }
        if (m.type == GGML_IQ4_XS) {
            const uint32_t push[7] = {m.cols, m.rows, uint32_t(row_bytes(m.type, m.cols) / 4), B, acc, 0u, 0u};
            const bool use_g128 = (B >= kPrefill128) && (m.rows > 2048 || (B >= kPrefill && m.rows >= 2048));
            if (use_g128)
                g.dispatch(dev_.pipeline("gemm_iq4_xs"), {m.buf, in, out}, push, sizeof(push), (m.rows + 127) / 128, (B + 127) / 128);
            else
                g.dispatch(dev_.pipeline("gemm64_iq4_xs"), {m.buf, in, out}, push, sizeof(push), (m.rows + 127) / 128, (B + 63) / 64);
            return;
        }
        for (uint32_t off = 0; off < B; off += kBatch) {
            if (off) g.parallel();
            matvec_b8(g, m, Arg(in, size_t(off) * m.cols * 4, 0), Arg(out, size_t(off) * m.rows * 4, 0), accumulate);
        }
        return;
    }
    if (m.type == GGML_Q8_0) {
        groups2((m.rows + 31) / 32, gx, gy);
        const uint32_t push[4] = {m.cols, m.rows, m.d_word, acc};
        g.dispatch(dev_.pipeline("b16_q8"), {m.buf, in, out, m.buf}, push, sizeof(push), gx, gy);
        return;
    }
    const uint32_t push[4] = {m.cols, m.rows, m.words, acc};
    if (m.type == GGML_Q4_K || m.type == GGML_Q5_K) {
        groups2((m.rows + 31) / 32, gx, gy);
        g.dispatch(dev_.pipeline(std::string("b16_") + mat_suffix(m.type)), {m.buf, in, out, m.buf}, push, sizeof(push), gx, gy);
        return;
    }
    if (m.type == GGML_IQ4_XS) {
        groups2((m.rows + 31) / 32, gx, gy);
        const uint32_t push4[4] = {m.cols, m.rows, uint32_t(row_bytes(m.type, m.cols) / 4), acc};
        g.dispatch(dev_.pipeline("b16_iq4_xs"), {m.buf, in, out}, push4, sizeof(push4), gx, gy);
        return;
    }
    // Small / rare formats (F32 router, BF16 hc_up, Q6_K): two parallel 8-token slices
    matvec_b8(g, m, Arg(in, 0, 0), Arg(out, 0, 0), accumulate);
    g.parallel();
    matvec_b8(g, m, Arg(in, size_t(kBatch) * m.cols * 4, 0), Arg(out, size_t(kBatch) * m.rows * 4, 0), accumulate);
}

void VulkanQwen4::experts(Graph & g, Layer & L, int i, const Buffer & in, const Buffer & out, uint32_t x_stride) {
    const auto & pt = L.part[i];
    const uint32_t push[5] = {pt.cols, pt.rows, row_words(pt.type, pt.cols), 0u, x_stride};
    g.dispatch(dev_.pipeline("mvx_" + expert_suffix(pt.type)), {L.pool, in, out, tables_, Arg(L.table, size_t(i) * 32, 32)}, push,
               sizeof(push), pt.rows, 1, uint32_t(topk_));
}

void VulkanQwen4::q4op(Graph & g, const char * name, std::vector<Arg> args, uint32_t h, uint32_t c, uint32_t n, uint32_t groups, uint32_t gy) {
    struct { uint32_t h, c, n; float eps; } push{h, c, n, eps_};
    g.dispatch(dev_.pipeline(std::string("q4_") + name), args, &push, sizeof(push), groups, gy);
}

void VulkanQwen4::norm(Graph & g, const Buffer & in, const Buffer & out, const Buffer & w, uint32_t n, uint32_t segments, uint32_t in_stride,
          uint32_t out_stride, uint32_t mode, float eps, float scale, size_t in_off, uint32_t gy, uint32_t tok_in, uint32_t tok_out) {
    struct { uint32_t n, in_stride, out_stride, mode; float eps, scale; uint32_t tok_in, tok_out; } push{
        n, in_stride, out_stride, mode, eps, scale, tok_in, tok_out};
    g.dispatch(dev_.pipeline("norm"), {Arg(in, in_off * 4, 0), Arg(out, in_off * 4, 0), w}, &push, sizeof(push), segments, gy);
}

void VulkanQwen4::rope_table() {
    const uint32_t half = uint32_t(rot_ / 2), rows = context_ + kBatch;
    std::vector<float> t(size_t(rows) * half * 2);
    for (uint32_t p = 0; p < rows; ++p)
        for (uint32_t i = 0; i < half; ++i) {
            const double angle = double(p) / std::pow(double(theta_), double(2 * i) / rot_);
            t[(size_t(p) * half + i) * 2] = float(std::cos(angle));
            t[(size_t(p) * half + i) * 2 + 1] = float(std::sin(angle));
        }
    rtab_ = dev_.device_buffer(t.size() * 4);
    dev_.upload(rtab_, 0, t.data(), t.size() * 4);
}

void VulkanQwen4::rope(Graph & g, const Buffer & x, uint32_t heads, uint32_t stride) {
    struct { uint32_t heads, stride, rot; float log2_theta; } push{heads, stride, uint32_t(rot_), std::log2(theta_)};
    g.dispatch(dev_.pipeline("rope_tab"), {x, step_in_, rtab_}, &push, sizeof(push), (heads * rot_ / 2 + 63) / 64);
}

void VulkanQwen4::rope_batch(Graph & g, const Buffer & x, uint32_t heads, uint32_t stride, uint32_t token_stride, uint32_t B) {
    struct { uint32_t heads, stride, rot; float log2_theta; uint32_t n, token_stride; } push{
        heads, stride, uint32_t(rot_), std::log2(theta_), B, token_stride};
    g.dispatch(dev_.pipeline("rope_batch_tab"), {x, step_in_, rtab_}, &push, sizeof(push), (heads * rot_ / 2 + 63) / 64, B);
}

void VulkanQwen4::hc_in(Graph & g, const Buffer & gamma, const Mat & di, const Mat & up, bool inject) {
    const uint32_t H = uint32_t(hidden_), C = uint32_t(hc_), low = uint32_t(low_);
    q4op(g, "hc_norm", {res_, gamma, nrm_}, H, C, 0, C); g.barrier();
    matvec(g, di, nrm_, hy_, false); g.barrier();
    q4op(g, "hc_low", {hy_, hl_in_}, inject ? (low + C) : low, C, low, (low + 255) / 256); g.barrier();
    matvec(g, up, hl_in_, hl_, false); g.barrier();
    q4op(g, "hc_mix", {nrm_, hl_, mix_}, H, C, 0, (H + 255) / 256); g.barrier();
}

void VulkanQwen4::hc_in_batch(Graph & g, const Buffer & gamma, const Mat & di, const Mat & up, bool inject, uint32_t B) {
    const uint32_t H = uint32_t(hidden_), C = uint32_t(hc_), low = uint32_t(low_);
    q4op(g, "hc_norm", {res_, gamma, nrm_}, H, C, 0, C, B); g.barrier();
    matvec_batch(g, di, nrm_, hy_, false, B); g.barrier();
    q4op(g, "hc_low", {hy_, hl_in_}, inject ? (low + C) : low, C, low, (low + 255) / 256, B); g.barrier();
    matvec_batch(g, up, hl_in_, hl_, false, B); g.barrier();
    q4op(g, "hc_mix", {nrm_, hl_, mix_}, H, C, 0, (H + 255) / 256, B); g.barrier();
}

void VulkanQwen4::hc_out(Graph & g, uint32_t gy) {
    const uint32_t H = uint32_t(hidden_), C = uint32_t(hc_), low = uint32_t(low_);
    q4op(g, "hc_combine", {res_, blk_, Arg(hy_, size_t(low) * 4, 0)}, H, C, low + C, (H * C + 255) / 256, gy); g.barrier();
}

void VulkanQwen4::qsa_select(Graph & g, Layer & L, uint32_t n) {
    struct { uint32_t dim, ring, n, ratio, rot, blocks, width, need_cap; float eps; } push{
        kQsaDim, kQsaRing, n, qratio_, uint32_t(rot_), qblocks_, qwidth_, qneed_, eps_};
    g.dispatch(dev_.pipeline("qsa_key_store"), {step_in_, ikb_, L.ik_ring}, &push, sizeof(push), (n * kQsaDim + 255) / 256);
    g.parallel();
    g.dispatch(dev_.pipeline("qsa_query"), {step_in_, iqb_, L.iq_norm, rtab_}, &push, sizeof(push), kQsaHeads, n);
    g.barrier();
    g.dispatch(dev_.pipeline("qsa_pool"), {step_in_, L.ik_ring, L.ik_norm, rtab_, L.ik_blk}, &push, sizeof(push), n / qratio_ + 1);
    g.barrier();
    g.dispatch(dev_.pipeline("qsa_score"), {step_in_, L.ik_blk, iqb_, isc_}, &push, sizeof(push), (qblocks_ + 255) / 256, (n + 3) / 4);
    g.barrier();
    g.dispatch(dev_.pipeline("qsa_topk"), {step_in_, isc_, isel_}, &push, sizeof(push), 1, n);
    g.barrier();
}

void VulkanQwen4::attention(Graph & g, Layer & L) {
    matvec(g, L.q, mix_, qg_, false); g.parallel();
    matvec(g, L.k, mix_, kb_, false); g.parallel();
    matvec(g, L.v, mix_, vb_, false);
    if (L.qsa) {
        g.parallel(); matvec(g, L.ik, mix_, ikb_, false);
        g.parallel(); matvec(g, L.iq, mix_, iqb_, false);
    }
    g.barrier();
    if (L.qsa) qsa_select(g, L, 1);
    norm(g, qg_, qg_, L.q_norm, uint32_t(hd_), uint32_t(heads_), uint32_t(2 * hd_), uint32_t(2 * hd_), 1, eps_, 1.f); g.parallel();
    norm(g, kb_, kb_, L.k_norm, uint32_t(hd_), uint32_t(kv_heads_), uint32_t(hd_), uint32_t(hd_), 1, eps_, 1.f);
    g.barrier();
    rope(g, qg_, uint32_t(heads_), uint32_t(2 * hd_)); g.parallel();
    rope(g, kb_, uint32_t(kv_heads_), uint32_t(hd_));
    g.barrier();
    const uint32_t width = uint32_t(kv_heads_ * hd_);
    g.dispatch(dev_.pipeline("kv_store"), {kb_, vb_, L.kc, L.vc, step_in_}, &width, 4, (width + 63) / 64);
    g.barrier();
    struct { uint32_t heads, kv_heads, hd, q_stride, chunks; float scale; } push{uint32_t(heads_), uint32_t(kv_heads_), uint32_t(hd_),
                                                                                 uint32_t(2 * hd_), chunks_, 1.f / std::sqrt(float(hd_))};
    if (L.qsa) {
        struct { uint32_t heads, kv_heads, hd, q_stride, chunks; float scale; uint32_t width, ratio; } qp{
            push.heads, push.kv_heads, push.hd, push.q_stride, push.chunks, push.scale, qwidth_, qratio_};
        g.dispatch(dev_.pipeline("attention_split_qsa"), {qg_, L.kc, L.vc, part_, step_in_, isel_}, &qp, sizeof(qp), uint32_t(heads_), chunks_);
        g.barrier();
        const uint32_t mp[5] = {uint32_t(heads_), uint32_t(hd_), uint32_t(2 * hd_), chunks_, qwidth_};
        g.dispatch(dev_.pipeline("attention_merge_qsa"), {qg_, part_, ao_, step_in_}, mp, sizeof(mp), uint32_t(heads_));
    } else {
        g.dispatch(dev_.pipeline("attention_split"), {qg_, L.kc, L.vc, part_, step_in_}, &push, sizeof(push), uint32_t(heads_), chunks_);
        g.barrier();
        const uint32_t mp[4] = {uint32_t(heads_), uint32_t(hd_), uint32_t(2 * hd_), chunks_};
        g.dispatch(dev_.pipeline("attention_merge"), {qg_, part_, ao_, step_in_}, mp, sizeof(mp), uint32_t(heads_));
    }
    g.barrier();
    matvec(g, L.o, ao_, blk_, false);
}

void VulkanQwen4::gdn(Graph & g, Layer & L) {
    const size_t vz = size_t(vh_) * dv_;
    matvec(g, L.qkvz, mix_, qkvz_, false); g.parallel();
    matvec(g, L.ba, mix_, ba_, false);
    g.barrier();
    const Arg qkv(qkvz_, 0, size_t(width_) * 4), z(qkvz_, size_t(width_) * 4, vz * 4);
    const Arg beta(ba_, 0, size_t(vh_) * 4), alpha(ba_, size_t(vh_) * 4, size_t(vh_) * 4);
    const uint32_t cp[2] = {width_, uint32_t(conv_)};
    g.dispatch(dev_.pipeline("gdn_conv"), {qkv, L.hist, L.conv_w, filt_}, cp, sizeof(cp), (width_ + 63) / 64);
    g.barrier();
    norm(g, filt_, filt_, filt_, uint32_t(dk_), uint32_t(kh_), uint32_t(dk_), uint32_t(dk_), 2, eps_ * eps_, 1.f / std::sqrt(float(dk_))); g.parallel();
    norm(g, filt_, filt_, filt_, uint32_t(dk_), uint32_t(kh_), uint32_t(dk_), uint32_t(dk_), 2, eps_ * eps_, 1.f, size_t(kh_) * dk_);
    g.barrier();
    constexpr uint32_t rows = 8;
    const uint32_t dp[5] = {uint32_t(kh_), uint32_t(vh_), uint32_t(dk_), uint32_t(dv_), rows};
    g.dispatch(dev_.pipeline("gdn_delta"), {filt_, alpha, beta, L.a, L.dt_bias, L.state, go_}, dp, sizeof(dp), uint32_t(vh_), uint32_t(dv_) / rows);
    g.barrier();
    q4op(g, "gdn_out", {go_, z, L.ssm_norm}, uint32_t(dv_), uint32_t(vh_), 0, uint32_t(vh_));
    g.barrier();
    matvec(g, L.out, go_, blk_, false);
}

void VulkanQwen4::attention_batch(Graph & g, Layer & L, uint32_t B) {
    matvec_batch(g, L.q, mix_, qg_, false, B); g.parallel();
    matvec_batch(g, L.k, mix_, kb_, false, B); g.parallel();
    matvec_batch(g, L.v, mix_, vb_, false, B);
    if (L.qsa) {
        g.parallel(); matvec_batch(g, L.ik, mix_, ikb_, false, B);
        g.parallel(); matvec_batch(g, L.iq, mix_, iqb_, false, B);
    }
    g.barrier();
    if (L.qsa) qsa_select(g, L, B);
    const uint32_t q_tok = uint32_t(2 * heads_ * hd_), kv_tok = uint32_t(kv_heads_ * hd_);
    norm(g, qg_, qg_, L.q_norm, uint32_t(hd_), uint32_t(heads_), uint32_t(2 * hd_), uint32_t(2 * hd_), 1, eps_, 1.f, 0, B, q_tok, q_tok); g.parallel();
    norm(g, kb_, kb_, L.k_norm, uint32_t(hd_), uint32_t(kv_heads_), uint32_t(hd_), uint32_t(hd_), 1, eps_, 1.f, 0, B, kv_tok, kv_tok);
    g.barrier();
    rope_batch(g, qg_, uint32_t(heads_), uint32_t(2 * hd_), q_tok, B); g.parallel();
    rope_batch(g, kb_, uint32_t(kv_heads_), uint32_t(hd_), kv_tok, B);
    g.barrier();
    const uint32_t kvp[2] = {kv_tok, B};
    g.dispatch(dev_.pipeline("kv_store_batch"), {kb_, vb_, L.kc, L.vc, step_in_}, kvp, sizeof(kvp), (kv_tok * B + 63) / 64);
    g.barrier();
    struct { uint32_t heads, kv_heads, hd, q_stride; float scale; } push{
        uint32_t(heads_), uint32_t(kv_heads_), uint32_t(hd_), uint32_t(2 * hd_), 1.f / std::sqrt(float(hd_))};
    // head dim 256 and up to 8 query heads per KV head: one workgroup per (KV head, token) reads each K / V row once
    // for the group (attention_gqa); else one per (head, token)
    const bool gqa = hd_ == 256 && heads_ / kv_heads_ <= 8;
    const std::string kernel = gqa ? "attention_gqa" : "attention_prefill";
    const uint32_t gx = uint32_t(gqa ? kv_heads_ : heads_);
    if (gqa && B <= kBatch) {
        // a verify step makes only kv_heads x B workgroups: split each token's entries over kAttnSplits of them and
        // merge (attention_merge.comp BATCH)
        const size_t pb = size_t(kBatch) * heads_ * kAttnSplits * (2 + hd_) * 4;
        if (!attn_part_.buffer) attn_part_ = dev_.device_buffer(pb);
        if (L.qsa) {
            struct { uint32_t heads, kv_heads, hd, q_stride; float scale; uint32_t width, ratio, need_cap; } qp{
                push.heads, push.kv_heads, push.hd, push.q_stride, push.scale, qwidth_, qratio_, qneed_};
            g.dispatch(dev_.pipeline("attention_gqa_qsa_split"), {qg_, L.kc, L.vc, ao_, step_in_, isel_, attn_part_}, &qp, sizeof(qp), gx, B, kAttnSplits);
        } else {
            g.dispatch(dev_.pipeline("attention_gqa_split"), {qg_, L.kc, L.vc, ao_, step_in_, attn_part_}, &push, sizeof(push), gx, B, kAttnSplits);
        }
        g.barrier();
        const uint32_t mp[4] = {uint32_t(heads_), uint32_t(hd_), uint32_t(2 * hd_), kAttnSplits};
        g.dispatch(dev_.pipeline("attention_merge_b"), {qg_, attn_part_, ao_, step_in_}, mp, sizeof(mp), uint32_t(heads_) * B);
    } else if (L.qsa) {
        struct { uint32_t heads, kv_heads, hd, q_stride; float scale; uint32_t width, ratio, need_cap; } qp{
            push.heads, push.kv_heads, push.hd, push.q_stride, push.scale, qwidth_, qratio_, qneed_};
        g.dispatch(dev_.pipeline(kernel + "_qsa"), {qg_, L.kc, L.vc, ao_, step_in_, isel_}, &qp, sizeof(qp), gx, B);
    } else {
        g.dispatch(dev_.pipeline(kernel), {qg_, L.kc, L.vc, ao_, step_in_}, &push, sizeof(push), gx, B);
    }
    g.barrier();
    matvec_batch(g, L.o, ao_, blk_, false, B);
}

void VulkanQwen4::gdn_batch(Graph & g, Layer & L, uint32_t B, bool save_snap) {
    const uint32_t vz = uint32_t(vh_ * dv_);
    matvec_batch(g, L.qkvz, mix_, qkvz_, false, B); g.parallel();
    matvec_batch(g, L.ba, mix_, ba_, false, B);
    g.barrier();
    q4op(g, "split2", {qkvz_, qkv_b_, z_b_}, width_, vz, 0, (width_ + vz + 255) / 256, B); g.parallel();
    q4op(g, "split2", {ba_, beta_b_, alpha_b_}, uint32_t(vh_), uint32_t(vh_), 0, (uint32_t(2 * vh_) + 255) / 256, B);
    g.barrier();
    if (save_snap) {
        g.copy(L.hist, 0, L.hist_snap, 0, L.hist.bytes); g.parallel();
        g.copy(L.state, 0, L.state_snap, 0, L.state.bytes); g.parallel();
        g.copy(qkv_b_, 0, L.qkv_snap, 0, size_t(B) * width_ * 4); g.parallel();
        g.copy(beta_b_, 0, L.beta_snap, 0, size_t(B) * vh_ * 4); g.parallel();
        g.copy(alpha_b_, 0, L.alpha_snap, 0, size_t(B) * vh_ * 4);
        g.barrier();
    }
    const uint32_t cp[3] = {width_, uint32_t(conv_), B};
    g.dispatch(dev_.pipeline("gdn_conv_batch"), {qkv_b_, L.hist, L.conv_w, filt_}, cp, sizeof(cp), (width_ + 63) / 64);
    g.barrier();
    norm(g, filt_, filt_, filt_, uint32_t(dk_), uint32_t(kh_), uint32_t(dk_), uint32_t(dk_), 2, eps_ * eps_, 1.f / std::sqrt(float(dk_)), 0, B, width_, width_); g.parallel();
    norm(g, filt_, filt_, filt_, uint32_t(dk_), uint32_t(kh_), uint32_t(dk_), uint32_t(dk_), 2, eps_ * eps_, 1.f, size_t(kh_) * dk_, B, width_, width_);
    g.barrier();
    constexpr uint32_t rows = 4;
    const uint32_t dp[7] = {uint32_t(kh_), uint32_t(vh_), uint32_t(dk_), uint32_t(dv_), rows, B, width_};
    g.dispatch(dev_.pipeline("gdn_delta_batch"), {filt_, alpha_b_, beta_b_, L.a, L.dt_bias, L.state, go_}, dp, sizeof(dp), uint32_t(vh_), uint32_t(dv_) / rows);
    g.barrier();
    q4op(g, "gdn_out", {go_, z_b_, L.ssm_norm}, uint32_t(dv_), uint32_t(vh_), 0, uint32_t(vh_), B);
    g.barrier();
    matvec_batch(g, L.out, go_, blk_, false, B);
}

void VulkanQwen4::ple_batch(Graph & g, Layer & L, uint32_t B, bool save_snap) {
    const uint32_t H = uint32_t(hidden_), C = uint32_t(hc_), HC = H * C;
    matvec_batch(g, L.ple_key, ple_in_, pk_, false, B); g.parallel();
    matvec_batch(g, L.ple_value, ple_in_, pval_, false, B); g.parallel();
    q4op(g, "hc_norm", {res_, L.ple_norm_query, pqn_}, H, C, 0, C, B);
    g.barrier();
    q4op(g, "hc_norm", {pk_, L.ple_norm_key, pkn_}, H, C, 0, C, B); g.barrier();
    q4op(g, "ple_gate", {pkn_, pqn_, pval_, pgate_}, H, C, 0, C, B); g.barrier();
    q4op(g, "hc_norm", {pgate_, L.ple_norm_conv, pgn_}, H, C, 0, C, B); g.barrier();
    if (save_snap) {
        g.copy(L.ple_ring, 0, L.ple_ring_snap, 0, L.ple_ring.bytes); g.parallel();
        g.copy(pgn_, 0, L.pgn_snap, 0, size_t(B) * HC * 4);
        g.barrier();
    }
    q4op(g, "ple_conv", {res_, pgate_, pgn_, L.ple_ring, L.ple_conv, step_in_}, HC, uint32_t(cfg_.ple_kernel), uint32_t(cfg_.ple.ngram),
         (HC + 255) / 256);
    g.barrier();
}

void VulkanQwen4::ple(Graph & g, Layer & L) {
    const uint32_t H = uint32_t(hidden_), C = uint32_t(hc_), HC = H * C;
    matvec(g, L.ple_key, ple_in_, pk_, false); g.parallel();
    matvec(g, L.ple_value, ple_in_, pval_, false); g.parallel();
    q4op(g, "hc_norm", {res_, L.ple_norm_query, pqn_}, H, C, 0, C);
    g.barrier();
    q4op(g, "hc_norm", {pk_, L.ple_norm_key, pkn_}, H, C, 0, C); g.barrier();
    q4op(g, "ple_gate", {pkn_, pqn_, pval_, pgate_}, H, C, 0, C); g.barrier();
    q4op(g, "hc_norm", {pgate_, L.ple_norm_conv, pgn_}, H, C, 0, C); g.barrier();
    q4op(g, "ple_conv", {res_, pgate_, pgn_, L.ple_ring, L.ple_conv, step_in_}, HC, uint32_t(cfg_.ple_kernel), uint32_t(cfg_.ple.ngram),
         (HC + 255) / 256);
    g.barrier();
}

std::unique_ptr<Graph> VulkanQwen4::record(int l, bool profile_gpu) {
    auto g = std::make_unique<Graph>(dev_);
    if (profile_gpu) g->profile();
    const uint32_t H = uint32_t(hidden_), C = uint32_t(hc_);
    if (l == 0) {
        for (uint32_t s = 0; s < C; ++s) g->copy(emb_in_, 0, res_, size_t(s) * H * 4, size_t(H) * 4);
        g->barrier();
    } else {
        Layer & P = L_[size_t(l - 1)];
        experts(*g, P, 0, mix_, eg_, 0); g->parallel();
        experts(*g, P, 1, mix_, eu_, 0);
        g->barrier();
        const uint32_t n = uint32_t(topk_ * eff_);
        g->dispatch(dev_.pipeline("silu_mul"), {eg_, eu_}, &n, 4, (n + 63) / 64);
        g->barrier();
        experts(*g, P, 2, eg_, ey_, uint32_t(eff_));
        g->barrier();
        q4op(*g, "moe_sum", {ey_, P.weights, sd_, blk_}, H, C, uint32_t(topk_), (H + 255) / 256);
        g->barrier();
        hc_out(*g);
    }
    if (l == layers_) {
        const uint32_t low = uint32_t(low_);
        q4op(*g, "hc_norm", {res_, out_hc_norm_, nrm_}, H, C, 0, C); g->barrier();
        matvec(*g, out_di_, nrm_, hy_, false); g->barrier();
        q4op(*g, "hc_low", {hy_, hl_in_}, low, C, low, (low + 255) / 256); g->barrier();
        matvec(*g, out_up_, hl_in_, hl_, false); g->barrier();
        q4op(*g, "hc_mix", {nrm_, hl_, mix_}, H, C, 0, (H + 255) / 256); g->barrier();
        matvec(*g, head_, mix_, logits_, false);
        g->barrier();
        const uint32_t a0[3] = {vocab_, kSpan, 0}, a1[3] = {parts_, 0, 1};
        g->dispatch(dev_.pipeline("argmax"), {logits_, pv_, pi_, result_}, a0, sizeof(a0), parts_);
        g->barrier();
        g->dispatch(dev_.pipeline("argmax"), {logits_, pv_, pi_, result_}, a1, sizeof(a1), 1);
        g->finish();
        return g;
    }
    Layer & L = L_[size_t(l)];
    if (L.ple) ple(*g, L);
    hc_in(*g, L.hc_attn_norm, L.attn_di, L.attn_up, true);
    if (drafter_ && drafter_->next_attn_mix() && l > 0) {
        const auto & tl = drafter_->target_layers();
        for (size_t ci = 0; ci < tl.size(); ++ci)
            if (tl[ci] == l - 1) {
                g->copy(mix_, 0, feat_, ci * size_t(H) * 4, size_t(H) * 4);
                g->barrier();
            }
    }
    if (L.attention) attention(*g, L); else gdn(*g, L);
    g->barrier();
    hc_out(*g);
    hc_in(*g, L.hc_ffn_norm, L.ffn_di, L.ffn_up, true);
    matvec(*g, L.router, mix_, rlog_, false); g->parallel();
    matvec(*g, L.sh_gate, mix_, sg_, false); g->parallel();
    matvec(*g, L.sh_up, mix_, su_, false);
    g->barrier();
    const uint32_t n = uint32_t(sff_);
    g->dispatch(dev_.pipeline("silu_mul"), {sg_, su_}, &n, 4, (n + 63) / 64);
    g->barrier();
    matvec(*g, L.sh_down, sg_, sd_, false);
    g->finish();
    return g;
}

std::unique_ptr<Graph> VulkanQwen4::record_batch(int l, uint32_t B, bool save_snap, bool stamp, int part) {
    auto g = std::make_unique<Graph>(dev_);
    if (stamp) g->profile();
    const uint32_t H = uint32_t(hidden_), C = uint32_t(hc_);
    if (l == 0) {
        for (uint32_t t = 0; t < B; ++t)
            for (uint32_t s = 0; s < C; ++s) {
                if (t || s) g->parallel();
                g->copy(emb_in_, size_t(t) * H * 4, res_, (size_t(t) * C + s) * H * 4, size_t(H) * 4);
            }
        g->barrier();
    } else {
        Layer & P = L_[size_t(l - 1)];
        if (part != 2) {
            experts_batch(*g, P, 0, mix_, eg_, H, B); g->parallel();
            experts_batch(*g, P, 1, mix_, eu_, H, B);
            g->barrier();
            const uint32_t n = uint32_t(B * 8 * eff_);
            g->dispatch(dev_.pipeline("silu_mul"), {eg_, eu_}, &n, 4, (n + 63) / 64);
            g->barrier();
            experts_batch(*g, P, 2, eg_, ey_, uint32_t(eff_), B);
            g->barrier();
            q4op(*g, "moe_sum", {ey_, P.weights, sd_, blk_}, H, C, uint32_t(topk_), (H + 255) / 256, B);
            if (part == 1) {
                g->finish();
                return g;
            }
        } else {
            // the card's half ran in its own submission on this queue
            g->barrier();
            q4op(*g, "add", {blk_, cpu_blk_}, H, C, 0, (H + 255) / 256, B);
        }
        g->barrier();
        hc_out(*g, B);
    }
    if (l == layers_) {
        const uint32_t low = uint32_t(low_);
        q4op(*g, "hc_norm", {res_, out_hc_norm_, nrm_}, H, C, 0, C, B); g->barrier();
        matvec_batch(*g, out_di_, nrm_, hy_, false, B); g->barrier();
        q4op(*g, "hc_low", {hy_, hl_in_}, low, C, low, (low + 255) / 256, B); g->barrier();
        matvec_batch(*g, out_up_, hl_in_, hl_, false, B); g->barrier();
        q4op(*g, "hc_mix", {nrm_, hl_, mix_}, H, C, 0, (H + 255) / 256, B); g->barrier();
        matvec_batch(*g, head_, mix_, logits_, false, B);
        g->barrier();
        const uint32_t a0[3] = {vocab_, kSpan, 0}, a1[3] = {parts_, 0, 1};
        g->dispatch(dev_.pipeline("argmax"), {logits_, pv_, pi_, result_}, a0, sizeof(a0), parts_, B);
        g->barrier();
        g->dispatch(dev_.pipeline("argmax"), {logits_, pv_, pi_, result_}, a1, sizeof(a1), 1, B);
        g->finish();
        return g;
    }
    Layer & L = L_[size_t(l)];
    if (L.ple) ple_batch(*g, L, B, save_snap);
    hc_in_batch(*g, L.hc_attn_norm, L.attn_di, L.attn_up, true, B);
    if (drafter_ && drafter_->next_attn_mix() && l > 0) {
        const auto & tl = drafter_->target_layers();
        const size_t nf = tl.size();
        for (size_t ci = 0; ci < nf; ++ci)
            if (tl[ci] == l - 1) {
                for (uint32_t t = 0; t < B; ++t) {
                    if (t) g->parallel();
                    g->copy(mix_, size_t(t) * H * 4, feat_, (size_t(t) * nf + ci) * H * 4, size_t(H) * 4);
                }
                g->barrier();
            }
    }
    if (L.attention) attention_batch(*g, L, B); else gdn_batch(*g, L, B, save_snap);
    g->barrier();
    hc_out(*g, B);
    hc_in_batch(*g, L.hc_ffn_norm, L.ffn_di, L.ffn_up, true, B);
    matvec_batch(*g, L.router, mix_, rlog_, false, B); g->parallel();
    matvec_batch(*g, L.sh_gate, mix_, sg_, false, B); g->parallel();
    matvec_batch(*g, L.sh_up, mix_, su_, false, B);
    if (cpu_miss_ && B == kBatch) { g->parallel(); g->copy(mix_, 0, mix_host_, 0, size_t(B) * H * 4); }
    g->barrier();
    const uint32_t n = uint32_t(B * sff_);
    g->dispatch(dev_.pipeline("silu_mul"), {sg_, su_}, &n, 4, (n + 63) / 64);
    g->barrier();
    matvec_batch(*g, L.sh_down, sg_, sd_, false, B);
    g->finish();
    return g;
}

void VulkanQwen4::step_batch(const uint32_t * tokens, uint32_t n, uint32_t pos0, uint32_t B, bool sample, bool save_snap, uint32_t * out_ids) {
    using clk = std::chrono::steady_clock;
    const auto t0 = stats_on_ ? clk::now() : clk::time_point{};
    const uint32_t in[4] = {tokens[0], pos0, B, 0u};
    std::memcpy(step_in_.mapped, in, sizeof(in));
    const char * emb_base = map_.tensor("token_embd.weight").data;
    const size_t erb = row_bytes(embed_type_, uint32_t(hidden_));
    float * eout = static_cast<float *>(emb_in_.mapped);
    for (uint32_t t = 0; t < B; ++t) {
        const uint32_t tok = tokens[t < n ? t : n - 1];
        dequantize_host(embed_type_, emb_base + erb * tok, eout + size_t(t) * hidden_, hidden_);
    }
    std::vector<int32_t> ple_rows;
    bool ple_pending = false;
    if (ple_hist_) {
        const size_t nheads = cfg_.ple.offsets.size();
        ple_rows.reserve(size_t(B) * nheads);
        std::vector<int32_t> last_rows;
        for (uint32_t t = 0; t < B; ++t) {
            if (t < n) last_rows = ple_hist_->append(int32_t(tokens[t]));
            ple_rows.insert(ple_rows.end(), last_rows.begin(), last_rows.end());
        }
        advise_ple_rows(ple_rows);  // start sorted-LBA readahead before Layer 0 runs on GPU
        ple_pending = true;
    }
    if (stats_on_) t_ple_ms_ += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    auto & gs = (B == kPrefill16) ? graphs_p16_ : (save_snap ? graphs_v8_ : graphs_b8_);
    auto & gx = save_snap ? graphs_v8x_ : graphs_b8x_;
    const bool split = cpu_miss_ && B == kBatch;
    const int end_l = sample ? layers_ : (layers_ - 1);
    if (int(gs.size()) <= end_l) {
        const int start_g = int(gs.size());
        for (int l = start_g; l <= end_l; ++l) {
            gs.push_back(record_batch(l, B, save_snap, false, split && l > 0 ? 2 : 0));
            if (split) gx.push_back(l > 0 ? record_batch(l, B, save_snap, false, 1) : nullptr);
        }
    }
    cpu_n_ = 0;
    for (int l = 0; l <= end_l; ++l) {
        if (ple_pending && l < layers_ && L_[size_t(l)].ple) {
            const auto tp = stats_on_ ? clk::now() : clk::time_point{};
            dequant_ple_rows(ple_rows, static_cast<float *>(ple_in_.mapped));
            if (stats_on_) t_ple_ms_ += std::chrono::duration<double, std::milli>(clk::now() - tp).count();
            ple_pending = false;
        }
        const auto tg = stats_on_ ? clk::now() : clk::time_point{};
        if (split && l > 0) {
            // the card's experts in flight while the CPU runs the misses routed to it
            gx[size_t(l)]->submit();
            cpu_experts();
        }
        gs[size_t(l)]->run();
        if (stats_on_) t_gpu_ms_ += std::chrono::duration<double, std::milli>(clk::now() - tg).count();
        if (l < end_l) {
            const auto tr = stats_on_ ? clk::now() : clk::time_point{};
            route_batch(L_[size_t(l)], n, B * 8u, cpu_miss_ && B == kBatch);
            if (stats_on_) t_route_ms_ += std::chrono::duration<double, std::milli>(clk::now() - tr).count();
        }
    }
    step_calls_ += n;
    if (sample && out_ids) std::memcpy(out_ids, result_.mapped, size_t(n) * 4);
}

std::unique_ptr<Graph> VulkanQwen4::record_p_layer(int l, uint32_t B, bool stamp) {
    auto g = std::make_unique<Graph>(dev_);
    if (stamp) g->profile();
    const uint32_t H = uint32_t(hidden_), C = uint32_t(hc_);
    if (l == 0) {
        for (uint32_t t = 0; t < B; ++t)
            for (uint32_t s = 0; s < C; ++s) {
                if (t || s) g->parallel();
                g->copy(emb_in_, size_t(t) * H * 4, res_, (size_t(t) * C + s) * H * 4, size_t(H) * 4);
            }
        g->barrier();
    } else {
        Layer & P = L_[size_t(l - 1)];
        q4op(*g, "moe_sum", {ey_, P.weights, sd_, blk_}, H, C, uint32_t(topk_), (H + 255) / 256, B);
        g->barrier();
        hc_out(*g, B);
    }
    Layer & L = L_[size_t(l)];
    if (L.ple) ple_batch(*g, L, B, false);
    hc_in_batch(*g, L.hc_attn_norm, L.attn_di, L.attn_up, true, B);
    if (drafter_ && drafter_->next_attn_mix() && l > 0) {
        const auto & tl = drafter_->target_layers();
        const size_t nf = tl.size();
        for (size_t ci = 0; ci < nf; ++ci)
            if (tl[ci] == l - 1) {
                for (uint32_t t = 0; t < B; ++t) {
                    if (t) g->parallel();
                    g->copy(mix_, size_t(t) * H * 4, feat_, (size_t(t) * nf + ci) * H * 4, size_t(H) * 4);
                }
                g->barrier();
            }
    }
    if (L.attention) attention_batch(*g, L, B); else gdn_batch(*g, L, B, false);
    g->barrier();
    if (l + 1 < layers_) {
        hc_out(*g, B);
        hc_in_batch(*g, L.hc_ffn_norm, L.ffn_di, L.ffn_up, true, B);
        matvec_batch(*g, L.router, mix_, rlog_, false, B); g->parallel();
        matvec_batch(*g, L.sh_gate, mix_, sg_, false, B); g->parallel();
        matvec_batch(*g, L.sh_up, mix_, su_, false, B);
        g->barrier();
        const uint32_t n = uint32_t(B * sff_);
        g->dispatch(dev_.pipeline("silu_mul"), {sg_, su_}, &n, 4, (n + 63) / 64);
        g->barrier();
        matvec_batch(*g, L.sh_down, sg_, sd_, false, B);
    }
    g->finish();
    return g;
}

std::unique_ptr<Graph> VulkanQwen4::record_p_exp(int l, uint32_t B, bool stamp) {
    auto g = std::make_unique<Graph>(dev_);
    if (stamp) g->profile();
    const uint32_t H = uint32_t(hidden_);
    Layer & L = L_[size_t(l)];
    const bool q8 = experts_int8(L, B);
    if (q8) {  // xqm_ holds mix_ quantized: quant_mix_graph, once a layer before the passes
        if (!xqm_.buffer) xqm_ = dev_.device_buffer(xq_codes_bytes(kBanks * kPrefill, H) + size_t(2) * kBanks * kPrefill * (H / 32) * 4);
        experts_batch_q(*g, L, 0, xqm_, B, kBanks * kPrefill, eg_, B); g->parallel();
        experts_batch_q(*g, L, 1, xqm_, B, kBanks * kPrefill, eu_, B);
    } else {
        experts_batch(*g, L, 0, mix_, eg_, H, B, group_cap(B)); g->parallel();
        experts_batch(*g, L, 1, mix_, eu_, H, B, group_cap(B));
    }
    g->barrier();
    if (q8) {
        // SwiGLU and its quantization on the pass's rows only (the down table lists them)
        const uint32_t E = uint32_t(eff_), rows = B * 8u, max_rows = kBanks * kPrefill * 8u;
        const size_t codes = xq_codes_bytes(max_rows, E);
        if (!xqg_.buffer) xqg_ = dev_.device_buffer(codes + size_t(2) * max_rows * (E / 32) * 4);
        const uint32_t push[2] = {E, rows};
        g->dispatch(dev_.pipeline("silu_q8g"), {Arg(xqg_, 0, size_t(rows) * E), eg_, eu_, Arg(xqg_, codes, size_t(2) * rows * (E / 32) * 4),
                                                Arg(L.grp_table, size_t(2) * kMaxGroups * 36 * 4, size_t(group_cap(B)) * 36 * 4)},
                    push, sizeof(push), group_cap(B));
        g->barrier();
        experts_batch_q(*g, L, 2, xqg_, rows, max_rows, ey_, B);
    } else {
        // a 2D grid past 65535 workgroups (a dispatch's limit): 1024 tokens x 8 x 512 is 65536
        const uint32_t n = uint32_t(B * 8 * eff_), groups = (n + 63) / 64;
        const uint32_t gx = groups <= 65535 ? groups : 32768, gy = (groups + gx - 1) / gx;
        g->dispatch(dev_.pipeline("silu_mul"), {eg_, eu_}, &n, 4, gx, gy);
        g->barrier();
        experts_batch(*g, L, 2, eg_, ey_, uint32_t(eff_), B, group_cap(B));
    }
    g->finish();
    return g;
}

void VulkanQwen4::step_prefill_gemm(const uint32_t * tokens, uint32_t B, uint32_t pos0) {
    using clk = std::chrono::steady_clock;
    const auto t0 = stats_on_ ? clk::now() : clk::time_point{};
    const uint32_t in[4] = {tokens[0], pos0, B, 0u};
    std::memcpy(step_in_.mapped, in, sizeof(in));
    const char * emb_base = map_.tensor("token_embd.weight").data;
    const size_t erb = row_bytes(embed_type_, uint32_t(hidden_));
    float * eout = static_cast<float *>(emb_in_.mapped);
    for (uint32_t t = 0; t < B; ++t)
        dequantize_host(embed_type_, emb_base + erb * tokens[t], eout + size_t(t) * hidden_, hidden_);
    std::vector<int32_t> ple_rows;
    bool ple_pending = false;
    if (ple_hist_) {
        const size_t nheads = cfg_.ple.offsets.size();
        ple_rows.reserve(size_t(B) * nheads);
        for (uint32_t t = 0; t < B; ++t) {
            const auto rows = ple_hist_->append(int32_t(tokens[t]));
            ple_rows.insert(ple_rows.end(), rows.begin(), rows.end());
        }
        advise_ple_rows(ple_rows);
        ple_pending = true;
    }
    if (stats_on_) t_ple_ms_ += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    auto & gl = (B == kPrefill) ? graphs_p256_layer_ : (B == kPrefill128) ? graphs_p128_layer_ : graphs_p64_layer_;
    auto & ge = (B == kPrefill) ? graphs_p256_exp_   : (B == kPrefill128) ? graphs_p128_exp_   : graphs_p64_exp_;
    if (gl.empty()) {
        for (int l = 0; l < layers_; ++l) gl.push_back(record_p_layer(l, B));
        for (int l = 0; l + 1 < layers_; ++l) ge.push_back(record_p_exp(l, B));
    }
    for (int l = 0; l < layers_; ++l) {
        if (ple_pending && L_[size_t(l)].ple) {
            const auto tp = stats_on_ ? clk::now() : clk::time_point{};
            dequant_ple_rows(ple_rows, static_cast<float *>(ple_in_.mapped));
            if (stats_on_) t_ple_ms_ += std::chrono::duration<double, std::milli>(clk::now() - tp).count();
            ple_pending = false;
        }
        const auto tg = stats_on_ ? clk::now() : clk::time_point{};
        gl[size_t(l)]->run();
        if (stats_on_) {
            const double ms = std::chrono::duration<double, std::milli>(clk::now() - tg).count();
            t_gpu_ms_ += ms;
            pf_layer_ms_ += ms;
        }
        if (l + 1 < layers_) route_and_run_experts_p(L_[size_t(l)], B, *ge[size_t(l)]);
    }
    step_calls_ += B;
    pf_tokens_ += B;
}

std::vector<std::unique_ptr<Graph>> & VulkanQwen4::bank_layers(uint32_t j, uint32_t rows) {
    auto & gl = bank_layer_[j][rows];
    if (gl.empty()) with_bank(int(j), [&] { for (int l = 0; l < layers_; ++l) gl.push_back(record_p_layer(l, rows)); });
    return gl;
}

std::vector<std::unique_ptr<Graph>> & VulkanQwen4::bank_experts(uint32_t banks) {
    auto & ge = bank_exp_[banks];
    if (ge.empty()) with_bank(-1, [&] { for (int l = 0; l + 1 < layers_; ++l) ge.push_back(record_p_exp(l, banks * kPrefill)); });
    return ge;
}

void VulkanQwen4::record_bank_graphs() {
    for (uint32_t b : {kPrefill, kPrefill128, kPrefill64}) {
        auto & gl = (b == kPrefill) ? graphs_p256_layer_ : (b == kPrefill128) ? graphs_p128_layer_ : graphs_p64_layer_;
        auto & ge = (b == kPrefill) ? graphs_p256_exp_ : (b == kPrefill128) ? graphs_p128_exp_ : graphs_p64_exp_;
        if (!gl.empty()) continue;
        for (int l = 0; l < layers_; ++l) gl.push_back(record_p_layer(l, b));
        for (int l = 0; l + 1 < layers_; ++l) ge.push_back(record_p_exp(l, b));
    }
    if (!banked_prefill_) return;
    for (uint32_t j = 0; j < kBanks; ++j) bank_layers(j, kPrefill);
    for (uint32_t n = 2; n <= kBanks; ++n) bank_experts(n);
}

void VulkanQwen4::step_prefill_banks(const uint32_t * tokens, const uint32_t * rows, uint32_t banks, uint32_t pos0) {
    using clk = std::chrono::steady_clock;
    const uint32_t S = banks * kPrefill;
    const char * emb_base = map_.tensor("token_embd.weight").data;
    const size_t erb = row_bytes(embed_type_, uint32_t(hidden_));
    uint32_t at[kBanks] = {};
    for (uint32_t j = 1; j < banks; ++j) at[j] = at[j - 1] + rows[j - 1];
    std::vector<std::vector<int32_t>> ple_rows(banks);
    if (ple_hist_) {
        for (uint32_t j = 0; j < banks; ++j) {
            for (uint32_t t = 0; t < rows[j]; ++t) {
                const auto r = ple_hist_->append(int32_t(tokens[at[j] + t]));
                ple_rows[j].insert(ple_rows[j].end(), r.begin(), r.end());
            }
            advise_ple_rows(ple_rows[j]);
        }
    }
    std::vector<std::unique_ptr<Graph>> * gl[kBanks] = {};
    for (uint32_t j = 0; j < banks; ++j) gl[j] = &bank_layers(j, rows[j]);
    auto & ge = bank_experts(banks);
    for (int l = 0; l < layers_; ++l) {
        for (uint32_t j = 0; j < banks; ++j) {
            const uint32_t in[4] = {tokens[at[j]], pos0 + at[j], rows[j], 0u};
            std::memcpy(step_in_.mapped, in, sizeof(in));
            if (l == 0) {
                float * eout = static_cast<float *>(emb_in_.mapped);
                for (uint32_t t = 0; t < rows[j]; ++t)
                    dequantize_host(embed_type_, emb_base + erb * tokens[at[j] + t], eout + size_t(t) * hidden_, hidden_);
            }
            if (L_[size_t(l)].ple) {
                const auto tp = stats_on_ ? clk::now() : clk::time_point{};
                dequant_ple_rows(ple_rows[j], static_cast<float *>(ple_in_.mapped));
                if (stats_on_) t_ple_ms_ += std::chrono::duration<double, std::milli>(clk::now() - tp).count();
            }
            const auto tg = stats_on_ ? clk::now() : clk::time_point{};
            (*gl[j])[size_t(l)]->run();
            if (stats_on_) {
                const double ms = std::chrono::duration<double, std::milli>(clk::now() - tg).count();
                t_gpu_ms_ += ms;
                pf_layer_ms_ += ms;
            }
        }
        if (l + 1 < layers_) with_bank(-1, [&] { route_and_run_experts_p(L_[size_t(l)], S, *ge[size_t(l)], {}, rows); });
    }
    if (drafter_) {
        const size_t slice_bytes = size_t(kBatch) * drafter_->features() * 4;
        for (uint32_t j = 0; j < banks; ++j)
            for (uint32_t off = 0; off < rows[j]; off += kBatch)
                drafter_->inject(feat_all_, kBatch, pos0 + at[j] + off, size_t(j * kPrefill + off) / kBatch * slice_bytes);
    }
    const uint32_t n = at[banks - 1] + rows[banks - 1];
    step_calls_ += n;
    pf_tokens_ += n;
}

size_t VulkanQwen4::prefill_chunks(const uint32_t * t, size_t n, uint32_t pos) {
    std::vector<uint32_t> rows;
    size_t left = n;
    for (; left >= kPrefill; left -= kPrefill) rows.push_back(kPrefill);
    for (uint32_t c : {kPrefill128, kPrefill64})
        if (left >= c) { rows.push_back(c); left -= c; }
    // the last tokens in 16-token banks of the same layer-major pass: on their own they would be one decode-style pass
    // each, which copies its missed experts layer by layer again
    if (banked_prefill_ && !rows.empty())
        for (; left >= kPrefill16; left -= kPrefill16) rows.push_back(kPrefill16);
    size_t done = 0;
    for (size_t b = 0; b < rows.size();) {
        const uint32_t nb = banked_prefill_ ? uint32_t(std::min<size_t>(kBanks, rows.size() - b)) : 1u;
        if (nb == 1 && rows[b] < kPrefill64) break;  // a 16-token chunk alone: the caller's 16-token steps
        if (nb > 1) step_prefill_banks(t + done, &rows[b], nb, pos + uint32_t(done));
        else {
            step_prefill_gemm(t + done, rows[b], pos + uint32_t(done));
            inject_prefill_feats(rows[b], pos + uint32_t(done));
        }
        for (uint32_t k = 0; k < nb; ++k) done += rows[b + k];
        b += nb;
    }
    return done;
}
}  // namespace qwen4vk
}  // namespace tqllm

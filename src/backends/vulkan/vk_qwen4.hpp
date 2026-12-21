#pragma once

// The Vulkan Qwen4 engine's class (see engine_qwen4_vulkan.cpp for the design). Its member functions live in
// engine_qwen4_vulkan.cpp (loading, prompt cache, routing, decode) and vk_qwen4_record.cpp (graph recording, prefill).

#include "engine_vulkan.hpp"
#include "debug.hpp"
#include "dequant.hpp"
#include "gguf.hpp"
#include "gguf_mapped.hpp"
#include "os_file.hpp"
#include "vk_device.hpp"
#include "cpu_moe.hpp"
#include "vk_dflash2.hpp"
#include "vk_iq.hpp"
#include "vk_layout.hpp"
#include "vk_prompt_prefix.hpp"
#include "token_sampling.hpp"
#include "../../models/qwen/qwen4exp/qwen4exp.hpp"
#include <algorithm>
#include <array>
#include <thread>
#include <tuple>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace tqllm {
namespace qwen4vk {
using vk::Arg;
using vk::Buffer;
using vk::Graph;

inline const char * mat_suffix(uint32_t t) {
    switch (t) {
        case GGML_F32: return "f32";
        case GGML_BF16: return "bf16";
        case GGML_Q8_0: return "q8_0";
        case GGML_Q4_K: return "q4_k";
        case GGML_Q5_K: return "q5_k";
        case GGML_Q6_K: return "q6_k";
        default: return nullptr;
    }
}
// bytes of one row in the file; words of one row as the shaders index it (32-bit for Q4_K / Q5_K / F32, else 16-bit)
inline size_t row_bytes(uint32_t t, uint32_t cols) {
    switch (t) {
        case GGML_F32: return size_t(cols) * 4;
        case GGML_BF16: return size_t(cols) * 2;
        case GGML_Q8_0: return size_t(cols) / 32 * 34;
        case GGML_Q4_K: return size_t(cols) / 256 * 144;
        case GGML_Q5_K: return size_t(cols) / 256 * 176;
        case GGML_Q6_K: return size_t(cols) / 256 * 210;
        default: return size_t(cols) / 256 * vk::iq_block_bytes(t);
    }
}
inline uint32_t row_words(uint32_t t, uint32_t cols) {
    const size_t b = row_bytes(t, cols);
    return uint32_t(t == GGML_F32 || t == GGML_Q4_K || t == GGML_Q5_K ? b / 4 : b / 2);
}
inline const GgufTensor & tensor_at(const GgufFile & f, const std::string & name) {
    const auto it = f.tensors.find(name);
    if (it == f.tensors.end()) throw std::invalid_argument("qwen4exp: missing tensor " + name);
    return it->second;
}
inline std::string expert_suffix(uint32_t t) { return vk::iq_type(t) ? vk::iq_suffix(t) : std::string(mat_suffix(t) ? mat_suffix(t) : "?"); }

struct Mat {
    Buffer buf;
    uint32_t type = 0, cols = 0, rows = 0, words = 0;
    uint32_t scales_word = 0, d_word = 0;  // Q6_K / Q8_0 split layouts (vk_layout.hpp)
};
// layer-major prefill: up to this many 256-token chunks per layer pass (VulkanQwen4::kBanks)
inline constexpr uint32_t kPrefillBanks = 8;
struct ExpertPart { uint32_t type = 0, cols = 0, rows = 0; size_t bytes = 0, at = 0; };
struct Layer {
    bool attention = false;
    Buffer hc_attn_norm, hc_ffn_norm;
    Mat attn_di, attn_up, ffn_di, ffn_up;
    // attention
    Mat q, k, v, o;
    Buffer q_norm, k_norm, kc, vc;
    // QSA indexer (qsa_ layers): raw keys of the newest kQsaRing positions, one normed + rotated key per block
    bool qsa = false;
    Mat iq, ik;
    Buffer iq_norm, ik_norm, ik_ring, ik_blk;
    // Gated DeltaNet: qkv rows then z rows; beta rows then alpha rows
    Mat qkvz, ba, out;
    Buffer conv_w, a, dt_bias, ssm_norm, hist, state;
    Buffer hist_snap, state_snap, qkv_snap, beta_snap, alpha_snap;  // speculative verify rollback
    // MoE: router rows then the shared-expert gate row (F32); shared expert; routed experts in the slot pool
    Mat router, sh_gate, sh_up, sh_down;
    ExpertPart part[3];  // gate, up, down
    size_t slot_bytes = 0;
    int slots = 0;
    Buffer pool, table, grp_table, weights;  // table: 24 slot bases; grp_table: 3 x 64 x 20 batch groups; weights: 8 x 16
    Buffer weights_all;                      // kBanks x kPrefill rows: weights is bank 0 (layer-major prefill)
    std::array<Buffer, kPrefillBanks> weights_b;
    std::vector<int> slot_of, expert_in;
    std::vector<uint64_t> stamp;
    std::vector<uint32_t> freq;
    // PLE (one layer)
    bool ple = false;
    Mat ple_key, ple_value;
    Buffer ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv, ple_ring, ple_ring_snap, pgn_snap;
};

class VulkanQwen4 final : public Engine {
public:
    VulkanQwen4(const std::string & path, uint32_t context, const std::string & draft_path = {}, bool prompt_cache = true)
        : map_(path) {
        keep_prompt_ = prompt_cache;
        const GgufFile & f = map_.file();
        cfg_ = qwen4exp_config(f);
        auto meta = [&](const std::string & key) {
            const double v = f.num("qwen4exp." + key);
            if (!std::isfinite(v) || v <= 0 || v != std::floor(v)) throw std::invalid_argument("invalid qwen4exp metadata: " + key);
            return int(v);
        };
        const int blocks = meta("block_count");
        const int nextn = int(f.num("qwen4exp.nextn_predict_layers", 0));
        layers_ = blocks - nextn;
        hidden_ = meta("embedding_length"); hc_ = cfg_.hc; low_ = cfg_.hc_low_rank;
        experts_ = cfg_.experts; topk_ = cfg_.topk; eff_ = cfg_.expert_ff; sff_ = cfg_.shared_ff;
        heads_ = meta("attention.head_count"); kv_heads_ = meta("attention.head_count_kv");
        hd_ = meta("attention.key_length"); rot_ = meta("rope.dimension_count");
        kh_ = meta("ssm.group_count"); vh_ = meta("ssm.time_step_rank"); dk_ = meta("ssm.state_size");
        dv_ = meta("ssm.inner_size") / vh_; conv_ = meta("ssm.conv_kernel");
        eps_ = float(f.num("qwen4exp.attention.layer_norm_rms_epsilon"));
        theta_ = float(f.num("qwen4exp.rope.freq_base"));
        budget_ = cfg_.index_topk > 0 ? uint32_t(cfg_.index_topk) : 2048;
        if (hd_ > 256 || heads_ % kv_heads_ || rot_ > hd_ || rot_ % 2 || dk_ != 128 || dv_ != 128 || vh_ % kh_ || conv_ < 2 ||
            hidden_ % 256 || sff_ % 256 || eff_ % 256 || topk_ > 8 || hc_ < 1)
            throw std::invalid_argument("not built for Vulkan: qwen4exp dimensions outside the shaders' limits");
        const auto rec = f.kv.find("qwen4exp.attention.recurrent_layers");
        const auto & emb = tensor_at(f, "token_embd.weight");
        vocab_ = uint32_t(emb.ne.at(1));
        embed_type_ = emb.type;
        eos_ = uint32_t(f.num("tokenizer.ggml.eos_token_id"));
        for (const char * k : {"tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"})
            if (f.has(k)) stop_ids_.push_back(uint32_t(f.num(k)));
        context_ = context ? context : 2048;
        // QSA (qwen4exp_qsa.cu): a query at position p attends to min(p + 1, width) positions; the indexer state is kept
        // only when some position of the context passes the width (at or below it the engine is the dense one)
        qratio_ = 4;
        qwidth_ = budget_ + qratio_ - 1;
        qneed_ = (qwidth_ - 1) / qratio_ + 1;
        qsa_ = context_ > qwidth_;
        if (qsa_) {
            const bool shapes = cfg_.index_heads == int(kQsaHeads) && cfg_.index_dim == int(kQsaDim) && rot_ <= int(kQsaDim) &&
                                std::all_of(cfg_.compress_ratios.begin(), cfg_.compress_ratios.end(), [&](int r) { return r == 0 || r == int(qratio_); });
            if (!shapes || qneed_ > 4096)
                throw std::invalid_argument("not built for Vulkan: context " + std::to_string(context_) + " needs the QSA indexer, and this "
                                            "model's indexer (heads / dim / ratio) is not the 4 x 128, ratio 4 one the shaders take");
            qblocks_ = (context_ + kBatch) / qratio_ + 1;
        }
        width_ = uint32_t(2 * kh_ * dk_ + vh_ * dv_);
        const uint32_t H = uint32_t(hidden_), HC = H * uint32_t(hc_);
        for (auto & s : qwen4exp_merged_splits(blocks, hc_, uint64_t(vh_) * dv_, uint64_t(vh_))) stacked_.emplace(s.merged, std::move(s));
        tables_ = dev_.device_buffer(vk::iq_tables().size() * 4);
        { const auto t = vk::iq_tables(); dev_.upload(tables_, 0, t.data(), t.size() * 4); }

        head_ = matrix("output.weight", H, vocab_);
        out_hc_norm_ = vector("output_hc_norm.weight", HC);
        out_di_ = matrix("output_hc_down.weight", HC, uint32_t(low_));
        out_up_ = matrix("output_hc_up.weight", uint32_t(low_), HC);
        L_.resize(size_t(layers_));
        const int ple_layer = cfg_.ple_layers.empty() ? -1 : cfg_.ple_layers[0];
        for (int l = 0; l < layers_; ++l) {
            auto & L = L_[size_t(l)];
            const std::string p = "blk." + std::to_string(l) + ".";
            L.attention = rec != f.kv.end() && size_t(l) < rec->second.arr.size() ? rec->second.arr[size_t(l)] == 0
                                                                                  : f.tensors.count(p + "attn_q.weight") > 0;
            L.hc_attn_norm = vector(p + "hc_attn_norm.weight", HC);
            L.hc_ffn_norm = vector(p + "hc_ffn_norm.weight", HC);
            L.attn_di = matrix(p + "hc_attn_down_inject.weight", HC, uint32_t(low_ + hc_));
            L.attn_up = matrix(p + "hc_attn_up.weight", uint32_t(low_), HC);
            L.ffn_di = matrix(p + "hc_ffn_down_inject.weight", HC, uint32_t(low_ + hc_));
            L.ffn_up = matrix(p + "hc_ffn_up.weight", uint32_t(low_), HC);
            if (L.attention) {
                L.q = matrix(p + "attn_q.weight", H, uint32_t(2 * heads_ * hd_));
                L.k = matrix(p + "attn_k.weight", H, uint32_t(kv_heads_ * hd_));
                L.v = matrix(p + "attn_v.weight", H, uint32_t(kv_heads_ * hd_));
                L.o = matrix(p + "attn_output.weight", uint32_t(heads_ * hd_), H);
                L.q_norm = vector(p + "attn_q_norm.weight", size_t(hd_));
                L.k_norm = vector(p + "attn_k_norm.weight", size_t(hd_));
                // + kBatch rows: a verify block of n < 8 tokens runs (and stores) 8 rows
                const size_t kv = size_t(context_ + kBatch) * kv_heads_ * hd_ * 2;
                L.kc = dev_.device_buffer(kv); L.vc = dev_.device_buffer(kv);
                dev_.fill_zero(L.kc); dev_.fill_zero(L.vc);
                L.qsa = qsa_ && size_t(l) < cfg_.compress_ratios.size() && cfg_.compress_ratios[size_t(l)] > 0 &&
                        f.tensors.count(p + "indexer.k_proj.weight");
                if (qsa_ && !L.qsa)
                    throw std::invalid_argument("not built for Vulkan: attention layer " + std::to_string(l) + " has no QSA indexer and the "
                                                "context " + std::to_string(context_) + " passes the indexer width " + std::to_string(qwidth_));
                if (L.qsa) {
                    L.iq = matrix(p + "indexer.q_proj.weight", H, kQsaHeads * kQsaDim);
                    L.ik = matrix(p + "indexer.k_proj.weight", H, kQsaDim);
                    L.iq_norm = vector(p + "indexer.q_norm.weight", kQsaDim);
                    L.ik_norm = vector(p + "indexer.k_norm.weight", kQsaDim);
                    L.ik_ring = dev_.device_buffer(size_t(kQsaRing) * kQsaDim * 4);
                    L.ik_blk = dev_.device_buffer(size_t(qblocks_) * kQsaDim * 4);
                    dev_.fill_zero(L.ik_ring); dev_.fill_zero(L.ik_blk);
                }
            } else {
                L.qkvz = matrix(p + "attn_qkv_gate.weight", H, width_ + uint32_t(vh_ * dv_));
                L.ba = matrix(p + "ssm_beta_alpha.weight", H, uint32_t(2 * vh_));
                L.out = matrix(p + "ssm_out.weight", uint32_t(vh_ * dv_), H);
                L.conv_w = vector(p + "ssm_conv1d.weight", size_t(conv_) * width_);
                L.a = vector(p + "ssm_a", size_t(vh_));
                L.dt_bias = vector(p + "ssm_dt.bias", size_t(vh_));
                L.ssm_norm = vector(p + "ssm_norm.weight", size_t(dv_));
                L.hist = dev_.device_buffer(size_t(conv_ - 1) * width_ * 4);
                L.state = dev_.device_buffer(size_t(vh_) * dv_ * dk_ * 4);
                L.hist_snap = dev_.device_buffer(size_t(conv_ - 1) * width_ * 4);
                L.state_snap = dev_.device_buffer(size_t(vh_) * dv_ * dk_ * 4);
                L.qkv_snap = dev_.device_buffer(size_t(kBatch) * width_ * 4);
                L.beta_snap = dev_.device_buffer(size_t(kBatch) * vh_ * 4);
                L.alpha_snap = dev_.device_buffer(size_t(kBatch) * vh_ * 4);
            }
            L.router = router(p, H);
            L.sh_gate = matrix(p + "ffn_gate_shexp.weight", H, uint32_t(sff_));
            L.sh_up = matrix(p + "ffn_up_shexp.weight", H, uint32_t(sff_));
            L.sh_down = matrix(p + "ffn_down_shexp.weight", uint32_t(sff_), H);
            const char * parts[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
            for (int k = 0; k < 3; ++k) {
                const auto & t = tensor_at(f, p + parts[k]);
                auto & e = L.part[k];
                e.type = t.type; e.cols = uint32_t(t.ne.at(0)); e.rows = uint32_t(t.ne.at(1));
                if (t.ne.at(2) != uint64_t(experts_) || e.cols != uint32_t(k < 2 ? H : eff_) || e.rows != uint32_t(k < 2 ? eff_ : H))
                    throw std::invalid_argument("qwen4exp expert shape: " + p + parts[k] + " " + gguf_shape_string(t));
                if (!vk::iq_type(t.type) && !mat_suffix(t.type))
                    throw std::invalid_argument("not built for Vulkan: " + p + parts[k] + " has weight type " + std::to_string(t.type));
                e.bytes = row_bytes(e.type, e.cols) * e.rows;
                e.at = L.slot_bytes;
                L.slot_bytes += (e.bytes + 255) / 256 * 256;
            }
            L.table = dev_.host_buffer(24 * 4);
            L.grp_table = dev_.host_buffer(3 * kMaxGroups * 36 * 4);
            L.weights_all = dev_.host_buffer(size_t(kBanks) * kPrefill * 16 * 4);
            for (size_t j = 0; j < kBanks; ++j)
                L.weights_b[j] = vk::Device::view(L.weights_all, j * kPrefill * 16 * 4, size_t(kPrefill) * 16 * 4);
            L.weights = L.weights_b[0];
            if (l == ple_layer) ple_layer_init(L, p);
        }
        // activations (sized for up to kPrefill = 64 tokens in prefill, kBatch = 8 for logits / verify)
        auto act = [&](size_t n) { return dev_.device_buffer(n * 4); };
        const size_t B = kPrefill, BV = kBatch;
        // what a layer hands to its experts and to the next layer holds kBanks chunks of kPrefill tokens: the layer-major
        // prefill (step_prefill_banks) runs a layer over all of them before its experts; every other path uses bank 0
        auto banked = [&](Buffer & all, std::array<Buffer, kBanks> & bank, size_t floats, bool host) {
            all = host ? dev_.host_buffer(kBanks * floats * 4) : act(kBanks * floats);
            for (size_t j = 0; j < kBanks; ++j) bank[j] = vk::Device::view(all, j * floats * 4, floats * 4);
            return bank[0];
        };
        std::array<Buffer, kBanks> eg_b, eu_b;
        res_ = banked(res_all_, res_b_, B * HC, false); mix_ = banked(mix_all_, mix_b_, B * H, false);
        sd_ = banked(sd_all_, sd_b_, B * H, false); ey_ = banked(ey_all_, ey_b_, B * size_t(8) * H, false);
        eg_ = banked(eg_all_, eg_b, B * size_t(8) * eff_, false); eu_ = banked(eu_all_, eu_b, B * size_t(8) * eff_, false);
        rlog_ = banked(rlog_all_, rlog_b_, B * size_t(experts_ + 1), true);
        // hy_ carries the ffn hc inject from a layer's graph into the next layer's hc_combine, so it is banked too
        nrm_ = act(B * HC); hy_ = banked(hy_all_, hy_b_, B * size_t(low_ + hc_), false); hl_in_ = act(B * size_t(low_));
        hl_ = act(B * HC); blk_ = act(B * H);
        qg_ = act(B * size_t(2 * heads_ * hd_)); kb_ = act(B * size_t(kv_heads_ * hd_));
        vb_ = act(B * size_t(kv_heads_ * hd_)); ao_ = act(B * size_t(heads_ * hd_));
        qkvz_ = act(B * (width_ + size_t(vh_ * dv_))); qkv_b_ = act(B * width_); z_b_ = act(B * size_t(vh_ * dv_));
        filt_ = act(B * width_); ba_ = act(B * size_t(2 * vh_));
        beta_b_ = act(B * size_t(vh_)); alpha_b_ = act(B * size_t(vh_)); go_ = act(B * size_t(vh_ * dv_));
        sg_ = act(B * size_t(sff_)); su_ = act(B * size_t(sff_));
        logits_ = act(BV * vocab_);
        parts_ = (vocab_ + kSpan - 1) / kSpan;
        pv_ = act(BV * parts_); pi_ = act(BV * parts_);
        // decode attention chunks of 128 entries: a query reads at most min(context, width) of them under QSA
        chunks_ = ((qsa_ ? qwidth_ : context_) + 127) / 128;
        rope_table();
        if (qsa_) {
            ikb_ = act(B * kQsaDim); iqb_ = act(B * kQsaHeads * kQsaDim);
            isc_ = dev_.device_buffer(B * qblocks_ * 4);
            isel_ = dev_.device_buffer(B * qneed_ * 4);
        }
        part_ = act(size_t(heads_) * chunks_ * (2 + hd_));
        result_ = dev_.host_buffer(BV * 4);
        step_in_ = dev_.host_buffer(16);
        emb_in_ = dev_.host_buffer(B * size_t(H) * 4);
        if (ple_layer >= 0) {
            ple_in_ = dev_.host_buffer(B * size_t(cfg_.ple_dim) * cfg_.ple.offsets.size() * 4);
            pk_ = act(B * HC); pkn_ = act(B * HC); pqn_ = act(B * HC); pval_ = act(B * H); pgate_ = act(B * HC); pgn_ = act(B * HC);
            ple_hist_ = std::make_unique<PleTokenHistory>(cfg_.ple, size_t(context_) + kPrefill);
            // the n-gram table is the second shard (MappedGguf maps one file)
            const MappedGguf * owner = &map_;
            if (!f.tensors.count("per_layer_token_embd.weight"))
                for (const auto & sp : gguf_split_paths(path)) {
                    if (sp == path) continue;
                    auto m = std::make_unique<MappedGguf>(sp);
                    if (m->file().tensors.count("per_layer_token_embd.weight")) { ngram_map_ = std::move(m); owner = ngram_map_.get(); break; }
                }
            ngram_ = &tensor_at(owner->file(), "per_layer_token_embd.weight");
            owner->advise_random("per_layer_token_embd.weight");
            ngram_bytes_ = owner->tensor("per_layer_token_embd.weight").data;
            ngram_dim_ = uint32_t(ngram_->ne.at(0));
            ngram_row_bytes_ = qwen4exp_table_row_bytes(ngram_->type, ngram_dim_);
            if (!ngram_row_bytes_)
                throw std::invalid_argument("not built for Vulkan: n-gram table type " + std::to_string(ngram_->type));
            if (ngram_dim_ != uint32_t(cfg_.ple_dim))
                throw std::invalid_argument("qwen4exp: n-gram row width != PLE dim per head");
        }
        if (!draft_path.empty()) {
            drafter_ = std::make_unique<vk::VkDflash2>(dev_, draft_path, H, vocab_, eps_);
            drafter_->set_tau(0.35f);
            feat_ = banked(feat_all_, feat_b_, B * size_t(drafter_->features()), false);
        }
        // decode misses on the CPU: each layer's routed experts as the GGUF stores them, the experts' input rows and their
        // CPU outputs in host memory
        if (cpu_miss_) {
            static const char * names[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
            for (int l = 0; l < layers_ && cpu_miss_; ++l) {
                const Layer & L = L_[size_t(l)];
                const std::string pre = "blk." + std::to_string(l) + ".";
                cpu::ExpertBank b;
                b.hidden = hidden_; b.ff = eff_;
                b.gate_type = L.part[0].type; b.up_type = L.part[1].type; b.down_type = L.part[2].type;
                b.gate = reinterpret_cast<const uint8_t *>(map_.expert(pre + names[0], 0).data);
                b.up = reinterpret_cast<const uint8_t *>(map_.expert(pre + names[1], 0).data);
                b.down = reinterpret_cast<const uint8_t *>(map_.expert(pre + names[2], 0).data);
                b.gate_bytes = int64_t(L.part[0].bytes); b.up_bytes = int64_t(L.part[1].bytes); b.down_bytes = int64_t(L.part[2].bytes);
                if (!cpu::expert_bank_supported(b) || topk_ > 8) cpu_miss_ = false;
                banks_cpu_.push_back(b);
            }
        }
        if (cpu_miss_) {
            mix_host_ = dev_.host_buffer(size_t(kBatch) * H * 4);
            cpu_blk_ = dev_.host_buffer(size_t(kBatch) * H * 4);
            std::memset(cpu_blk_.mapped, 0, cpu_blk_.bytes);
            cpu_xq_.resize(kBatch);
            cpu_hq_.resize(size_t(kBatch) * 8);
            cpu_gu_.resize(size_t(kBatch) * 8 * 2 * size_t(eff_));
            cpu_y_.resize(size_t(kBatch) * 8 * H);
        }
        plan_slots();
        warm_host_tables();
        if (keep_prompt_) make_prompt_checkpoint(scratch_);
        reset_state();
        stats_on_ = debug_on("profile");
        if (stats_on_ && cpu_miss_) check_cpu_experts();
        {
            const auto tr = std::chrono::steady_clock::now();
            record_bank_graphs();
            if (stats_on_)
                std::cerr << "q4vk: recorded the prefill graphs in "
                          << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr).count() << " ms\n";
        }
        note = "Vulkan " + dev_.name() + ", experts on the card (" + std::to_string(L_[0].slots) + " slots / layer)";
        if (qsa_) note += ", QSA top-" + std::to_string(budget_) + " beyond " + std::to_string(qwidth_) + " positions";
        if (drafter_) note += ", DFlash2 (" + std::to_string(drafter_->vram_bytes() >> 20) + " MiB)";
        if (keep_prompt_) note += ", prompt cache (" + std::to_string(prefix_budget_ >> 20) + " MiB host)";
        if (stats_on_)
            std::cerr << "q4vk: " << note << ", vram " << (dev_.device_bytes() >> 20) << "/" << (dev_.device_heap() >> 20)
                      << " MiB, slot_bytes[0]=" << (L_[0].slot_bytes >> 10) << " KiB\nq4vk memory: " << memory_plan() << "\n";
    }
    ~VulkanQwen4() override {
        if (stats_on_ && step_calls_) {
            std::cerr << "q4vk stats (" << step_calls_ << " steps): ple_emb=" << (t_ple_ms_ / step_calls_)
                      << " ms, gpu=" << (t_gpu_ms_ / step_calls_) << " ms, route+miss=" << (t_route_ms_ / step_calls_)
                      << " ms, hit=" << (100.0 * hit_rate()) << "% (" << hits_ << "/" << picks_ << ")";
            if (draft_rounds_)
                std::cerr << ", dflash=" << (t_draft_ms_ / draft_rounds_) << " ms/rd, inj=" << (t_inj_ms_ / draft_rounds_)
                          << " ms/rd, commit=" << (t_commit_ms_ / draft_rounds_) << " ms/rd";
            std::cerr << "\n";
        }
    }

    // the Engine calls from outside a request leave the cache holding other tokens: the kept prompt is dropped
    uint32_t step(uint32_t token, uint32_t pos, bool sample, float * capture) override {
        forget_prompt();
        return step_impl(token, pos, sample, capture);
    }
    bool prefill_state(const std::vector<uint32_t> & tokens, uint32_t pos) override {
        forget_prompt();
        return prefill_impl(tokens, pos);
    }
    void verify(const uint32_t * tokens, int n, uint32_t pos, uint32_t * next) override {
        forget_prompt();
        verify_impl(tokens, n, pos, next);
    }
    void commit(int keep) override {
        forget_prompt();
        commit_impl(keep);
    }
    uint32_t prefix_reuse(int slot, const std::vector<uint32_t> & prompt) const override {
        if (slot != 0 || !keep_prompt_) return 0;
        uint32_t reused = vk::reusable_prompt_prefix(live_tokens_, prompt);
        for (const auto & e : prefixes_) reused = std::max(reused, vk::reusable_prompt_prefix(e.tokens, prompt));
        return reused;
    }
    uint32_t step_impl(uint32_t token, uint32_t pos, bool sample, float *);
    void inject_prefill_feats(uint32_t B, uint32_t pos0);
    bool prefill_impl(const std::vector<uint32_t> & tokens, uint32_t pos);
    void verify_impl(const uint32_t * tokens, int n, uint32_t pos, uint32_t * next);
    void commit_impl(int keep);
    bool incremental() const override { return true; }
    bool has_drafter() const override { return drafter_ != nullptr; }
    std::vector<uint32_t> generate_spec(const std::vector<uint32_t> & prompt, uint32_t count, int drafts, uint64_t * stats) override {
        spec_begin(prompt, count, drafts);
        while (spec_advance()) {}
        return spec_finish(stats);
    }
    void set_sampling(float temperature, float top_p, int top_k, uint64_t seed, float presence) override {
        sp_.temperature = temperature; sp_.top_p = top_p; sp_.top_k = top_k; sp_.seed = seed; sp_.presence = presence;
        rng_.seed(seed);
    }
    void set_penalties(float repeat, float frequency) override { sp_.repeat = repeat; sp_.frequency = frequency; }
    void set_ignore_eos(bool on) override { ignore_eos_ = on; }
    void set_first_token_hook(std::function<void()> hook) override { first_hook_ = std::move(hook); }
    void spec_begin(const std::vector<uint32_t> & prompt, uint32_t count, int drafts) override {
        if (prompt.empty()) throw std::invalid_argument("empty prompt");
        if (prompt.size() + count > context_) throw std::runtime_error("request exceeds context capacity");
        const auto t0 = std::chrono::steady_clock::now();
        out_.clear();
        count_ = count;
        draft_depth_ = drafts > 0 ? drafts : (drafter_ ? int(drafter_->block()) - 1 : 0);
        drafted_ = 0;
        accepted_drafts_ = 0;
        try {
            begin_prompt(prompt);
        } catch (...) {
            forget_prompt();
            throw;
        }
        if (first_hook_) first_hook_();
        const auto t1 = std::chrono::steady_clock::now();
        prefill_us_ = uint64_t(std::chrono::duration<double, std::micro>(t1 - t0).count());
        decode_start_ = t1;
        dec0_ = {t_gpu_ms_, t_route_ms_, t_draft_ms_, t_commit_ms_, t_inj_ms_, double(hits_), double(picks_), double(dec_bytes_)};
        dec_cpu0_ = {t_cpu_ms_, double(cpu_pairs_)};
        steps_ = 1;
    }
    // the prompt into the state from the longest kept prefix on, kept prefixes at its turn ends (turn_ends), then the first
    // token
    void begin_prompt(const std::vector<uint32_t> & prompt);
    bool spec_advance() override {
        if (out_.empty() || out_.size() >= count_ || (!ignore_eos_ && (out_.back() == eos_ || is_stop(out_.back())))) return false;
        try {
            const bool more = advance();
            // the state holds every emitted token but the newest
            if (keep_prompt_ && !live_tokens_.empty()) {
                live_tokens_.insert(live_tokens_.end(), out_.begin() + fed_, out_.end() - 1);
                fed_ = out_.size() - 1;
            }
            return more;
        } catch (...) {
            forget_prompt();
            throw;
        }
    }
    bool advance();
    const std::vector<uint32_t> & spec_tokens(int) const override { return out_; }
    std::vector<uint32_t> spec_finish(uint64_t * stats) override {
        if (stats_on_)
            std::cerr << "q4vk: decode " << out_.size() << " tokens in "
                      << std::chrono::duration<double>(std::chrono::steady_clock::now() - decode_start_).count() << " s, "
                      << (steps_ > 0 ? steps_ - 1 : 0) << " rounds";
        if (stats_on_ && steps_ > 1) {
            const double rd = double(steps_ - 1), picks = double(picks_) - dec0_[6];
            std::cerr << " (per round: layers " << (t_gpu_ms_ - dec0_[0]) / rd << " ms, route+upload " << (t_route_ms_ - dec0_[1]) / rd
                      << " ms, draft " << (t_draft_ms_ - dec0_[2]) / rd << " ms, commit " << (t_commit_ms_ - dec0_[3]) / rd
                      << " ms, inject " << (t_inj_ms_ - dec0_[4]) / rd << " ms; expert hits "
                      << (picks > 0 ? 100.0 * (double(hits_) - dec0_[5]) / picks : 0.0) << "%, "
                      << (double(dec_bytes_) - dec0_[7]) / rd / 1048576.0 << " MiB uploaded, " << (double(cpu_pairs_) - dec_cpu0_[1]) / rd
                      << " expert rows on the CPU in " << (t_cpu_ms_ - dec_cpu0_[0]) / rd << " ms)";
        }
        if (stats_on_) std::cerr << "\n";
        if (stats) {
            stats[0] = steps_; stats[1] = drafted_; stats[2] = accepted_drafts_;
            stats[3] = uint64_t(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - decode_start_).count());
            stats[4] = prefill_us_;
        }
        return std::move(out_);
    }
    void synchronize() override {}
    uint32_t layers() const override { return uint32_t(layers_); }
    uint32_t hidden() const override { return uint32_t(hidden_); }
    uint32_t vocab() const override { return vocab_; }
    uint32_t eos() const override { return eos_; }
    uint32_t context() const override { return context_; }
    std::string kernels() const override { return "vulkan(" + dev_.name() + ", subgroup " + std::to_string(dev_.subgroup()) + ")"; }
    size_t kv_token_bytes() const override {
        size_t n = 0;
        for (const auto & L : L_) n += L.attention ? size_t(kv_heads_) * hd_ * 2 * 2 : 0;
        for (const auto & L : L_) n += L.qsa ? size_t(kQsaDim) * 4 / qratio_ : 0;  // indexer block keys
        return n;
    }
    size_t kv_device_bytes() const override { return kv_token_bytes() * context_; }
    // the memory plan: KV + indexer keys per token, the per-context scratch (RoPE table, QSA scores), one expert slot level
    std::string memory_plan() const;
    std::vector<float> last_logits();
    double hit_rate() const { return picks_ ? double(hits_) / double(picks_) : 0.0; }
    std::string profile(uint32_t token, uint32_t pos);
    // GPU time per kernel and host wall time of one speculative verify pass (8 rows, rollback snapshots on), after the prompt
    std::string profile_v8(const std::vector<uint32_t> & tokens, uint32_t pos0);
    std::string profile_b8(const std::vector<uint32_t> & tokens, uint32_t pos0);

private:
    static constexpr uint32_t kSpan = 8192;
    static constexpr uint32_t kBatch = 8;
    static constexpr uint32_t kPrefill16 = 16;
    static constexpr uint32_t kPrefill64 = 64;
    static constexpr uint32_t kPrefill128 = 128;
    static constexpr uint32_t kPrefill = 256;
    static constexpr uint32_t kBanks = kPrefillBanks;  // layer-major prefill: up to kBanks x kPrefill tokens per layer pass
    // expert groups (<= 16 assignments) of one pass of B tokens: B x 8 / 16 full ones plus one partial per expert
    static constexpr uint32_t group_cap(uint32_t B) { return B / 2 + 256; }
    static constexpr uint32_t kMaxGroups = kBanks * kPrefill / 2 + 256;  // the group table's capacity: group_cap(kBanks * kPrefill)
    // the groups one expert pass of B tokens can need: B * 8 / 16 full groups plus one partial group per expert of the pass
    static constexpr uint32_t kQsaHeads = 4, kQsaDim = 128, kQsaRing = 512;  // ring > kPrefill + ratio: a batch's blocks
    SamplingParams sp_;
    std::mt19937_64 rng_{0};
    bool ignore_eos_ = false;
    std::function<void()> first_hook_;
    std::vector<uint32_t> out_;
    uint32_t pos_ = 0, count_ = 0, verify_pos_ = 0, verify_n_ = 0;
    int draft_depth_ = 0;
    size_t verify_ple_size_ = 0;
    uint64_t steps_ = 0, drafted_ = 0, accepted_drafts_ = 0, draft_rounds_ = 0;
    uint64_t prefill_us_ = 0, hits_ = 0, picks_ = 0, clock_ = 0, step_calls_ = 0, dec_bytes_ = 0;
    std::array<double, 8> dec0_{};  // the profile counters at decode start
    std::array<double, 2> dec_cpu0_{};
    bool stats_on_ = false;
    double pf_layer_ms_ = 0, pf_upload_ms_ = 0, pf_exp_ms_ = 0;  // batched prefill: layer graphs, expert uploads, expert passes
    size_t pf_bytes_ = 0, pf_passes_ = 0, pf_tokens_ = 0;
    double t_ple_ms_ = 0, t_gpu_ms_ = 0, t_route_ms_ = 0, t_draft_ms_ = 0, t_inj_ms_ = 0, t_commit_ms_ = 0;
    std::chrono::steady_clock::time_point decode_start_;
    std::vector<uint32_t> stop_ids_;
    bool is_stop(uint32_t t) const { return std::find(stop_ids_.begin(), stop_ids_.end(), t) != stop_ids_.end(); }
    // ---- prompt cache: the state of the last request's tokens (live) and two checkpoints of the recurrent state ----
    // A kept prompt prefix: the recurrent state at its end (the GDN conv history and state, the PLE ring, the QSA key rings
    // and the drafter's K / V rings, through the scratch_ checkpoint's graphs) and the attention rows and indexer blocks of
    // its positions, in host memory. Restoring one puts back what the card held for that prefix whatever ran since, so
    // conversations sharing a system prompt, or returning after another one, start from it. Each prompt keeps its first
    // turn (system prompt and tools) and its last complete turn (what the next request of an agent loop repeats);
    // least recently used entries go first past prefix_budget_ bytes.
    struct PromptCheckpoint {
        Buffer state;
        std::unique_ptr<Graph> save, restore;
    };
    struct PrefixEntry {
        std::vector<uint32_t> tokens;
        std::vector<char> state, rows;
        uint64_t used = 0;
        size_t bytes() const { return state.size() + rows.size(); }
    };
    void forget_prompt() { live_tokens_.clear(); }
    void make_prompt_checkpoint(PromptCheckpoint & c);
    // the position-indexed rows of positions [0, n): K and V per attention layer, then the indexer blocks they reach
    template <class F> void prefix_rows(size_t n, F && f) {
        const size_t kv_row = size_t(kv_heads_) * hd_ * 2, blk_row = size_t(kQsaDim) * 4;
        const size_t blocks = std::min<size_t>(qblocks_, n / qratio_ + 1);
        for (auto & L : L_) {
            if (!L.attention) continue;
            f(L.kc, n * kv_row);
            f(L.vc, n * kv_row);
            if (L.qsa) f(L.ik_blk, blocks * blk_row);
        }
    }
    void save_prefix(const std::vector<uint32_t> & prompt, size_t n);
    void restore_prefix(PrefixEntry & e);
    // where the prompt keeps prefixes, in order: after its first end-of-turn token, after the first one at least kPrefill
    // tokens in (the system prompt when a short turn comes before it) and after its last
    std::vector<size_t> turn_ends(const std::vector<uint32_t> & prompt) const;
    // the state for prompt[0, reused): the live tokens when the prompt extends them, else the longest kept prefix
    size_t resume_prompt(const std::vector<uint32_t> & prompt);
    uint32_t next_token(uint32_t token);

    vk::Device dev_;
    MappedGguf map_;
    Qwen4ExpConfig cfg_;
    int layers_, hidden_, hc_, low_, experts_, topk_, eff_, sff_, heads_, kv_heads_, hd_, rot_, kh_, vh_, dk_, dv_, conv_;
    uint32_t vocab_, eos_, context_, width_, budget_, parts_ = 0, chunks_ = 0, embed_type_ = 0;
    bool qsa_ = false;
    uint32_t qratio_ = 4, qwidth_ = 0, qneed_ = 0, qblocks_ = 0;
    Buffer rtab_, ikb_, iqb_, isc_, isel_;
    float eps_, theta_;
    Buffer tables_;
    Mat head_, out_di_, out_up_;
    Buffer out_hc_norm_;
    std::vector<Layer> L_;
    Buffer res_, nrm_, hy_, hl_in_, hl_, mix_, blk_, qg_, kb_, vb_, ao_, qkvz_, qkv_b_, z_b_, filt_, ba_, beta_b_, alpha_b_, go_, sg_, su_, sd_, eg_, eu_, ey_;
    Buffer logits_, pv_, pi_, part_, result_, step_in_, rlog_, emb_in_;
    // PLE
    std::unique_ptr<PleTokenHistory> ple_hist_;
    const GgufTensor * ngram_ = nullptr;
    std::unique_ptr<MappedGguf> ngram_map_;
    const char * ngram_bytes_ = nullptr;
    uint32_t ngram_dim_ = 0;
    size_t ngram_row_bytes_ = 0;  // one n-gram row in the file (qwen4exp_table_row_bytes: Q8_0, IQ4_NL, ...)
    // merged matrices the shaders read as one (hc down + inject, qkv + gate, beta + alpha), by merged name: a file that
    // stores the split pair has its rows stacked at load (qwen4exp_stacked_source), as the CUDA and Metal paths read either
    std::map<std::string, MergedSplit> stacked_;
    Buffer ple_in_, pk_, pkn_, pqn_, pval_, pgate_, pgn_;
    // layer-major prefill: the banked buffers (all kBanks chunks) and their per-chunk views; graphs per bank and per size
    Buffer hy_all_, res_all_, mix_all_, sd_all_, ey_all_, eg_all_, eu_all_, rlog_all_, feat_all_;
    std::array<Buffer, kBanks> hy_b_, res_b_, mix_b_, sd_b_, ey_b_, rlog_b_, feat_b_;
    std::array<std::map<uint32_t, std::vector<std::unique_ptr<Graph>>>, kBanks> bank_layer_;  // [bank][rows][layer]
    std::map<uint32_t, std::vector<std::unique_ptr<Graph>>> bank_exp_;
    bool banked_prefill_ = !debug_on("prefill_256");
    // decode / verify (8-token graphs): a layer's missed experts beyond the first miss_uploads_ run on the CPU from the
    // mapped GGUF instead of crossing PCIe, while the card runs the resident ones (the first half of the next layer's
    // graph, graphs_*8x_); their weighted sum (cpu_blk_) is added to the card's before the rest of that graph.
    // TQLLM_VK_MISS_UPLOADS=-1: every miss uploaded (the card computes every expert)
    int miss_uploads_ = [] {
        const char * e = std::getenv("TQLLM_VK_MISS_UPLOADS");
        return e && *e ? std::max(-1, std::atoi(e)) : 2;
    }();
    bool cpu_miss_ = miss_uploads_ >= 0;
    std::vector<cpu::ExpertBank> banks_cpu_;
    Buffer mix_host_, cpu_blk_;
    static constexpr uint32_t kAttnSplits = 8;
    Buffer attn_part_;  // attention_gqa SPLIT partial results for a verify step
    std::unique_ptr<cpu::SpinPool> pool_;
    std::vector<cpu::Xq> cpu_xq_, cpu_hq_;
    std::vector<float> cpu_gu_, cpu_y_;
    // the CPU's share of the last routed layer, run during the card's half of the next graph
    Layer * cpu_layer_ = nullptr;
    uint32_t cpu_tokens_ = 0;
    int cpu_n_ = 0;
    int cpu_ids_[kBatch * 8];
    float cpu_w_[kBatch * 8];
    std::vector<std::unique_ptr<Graph>> graphs_b8x_, graphs_v8x_;
    uint64_t cpu_pairs_ = 0;
    double t_cpu_ms_ = 0;
    std::unique_ptr<vk::VkDflash2> drafter_;
    Buffer feat_;
    bool keep_prompt_ = true;
    PromptCheckpoint scratch_;  // after dev_: its graphs and buffers go first
    std::vector<PrefixEntry> prefixes_;
    uint64_t prefix_clock_ = 0;
    size_t prefix_budget_ = [] {
        const char * e = std::getenv("TQLLM_VK_PROMPT_CACHE_MB");
        const long long mb = e && *e ? std::atoll(e) : 4096;
        return size_t(std::max(0LL, mb)) << 20;
    }();
    std::vector<uint32_t> live_tokens_;
    size_t fed_ = 0;  // out_ tokens already in live_tokens_
    const char * resume_from_ = "none";
    std::chrono::steady_clock::time_point begin_t0_;
    std::vector<std::unique_ptr<Graph>> graphs_, graphs_b8_, graphs_v8_, graphs_p16_;
    std::vector<std::unique_ptr<Graph>> graphs_p64_layer_, graphs_p64_exp_, graphs_p128_layer_, graphs_p128_exp_;
    std::vector<std::unique_ptr<Graph>> graphs_p256_layer_, graphs_p256_exp_;

    // ---- loading ----
    Mat matrix(const std::string & name, uint32_t cols, uint32_t rows);
    // router rows (F32) then the shared-expert gate row, one F32 matrix
    Mat router(const std::string & p, uint32_t H);
    Buffer vector(const std::string & name, size_t n);
    void ple_layer_init(Layer & L, const std::string & p);
    // the slot pools take what the card has left after the resident weights and a reserve
    void plan_slots();
    void reset_state();

    // The n-gram table and the routed experts stay in the mapped files and are read on the decode path (n-gram rows every
    // token, a missed expert's three slices at the routing readback). Read them once at load when the RAM holds them, so
    // those reads hit the page cache instead of the disk: without madvise (Windows) a cold table on a hard disk costs
    // 131 ms a token in row faults (RX 6600, Qwen4-35B-A3B UD-IQ4_XS on an HDD; 0.04 ms once cached).
    void warm_host_tables();
    // copy_experts_private: the routed experts' private copies (src: the file's bytes), which host_ptr / host_expert read
    struct HostCopy { const char * src; size_t bytes; const char * copy; };
    std::vector<HostCopy> host_copies_;
    void copy_experts_private();
    const char * host_ptr(const void * p) const;
    GgufBytes host_expert(const std::string & name, uint64_t e) const {
        const auto b = map_.expert(name, e);
        return {host_ptr(b.data), b.size};
    }

    // ---- PLE sorted-LBA parallel NCQ prefetch + host dequant ----
    void advise_ple_rows(const std::vector<int32_t> & rows) const;
    void dequant_ple_rows(const std::vector<int32_t> & rows, float * out) const;
    void gather_ple_rows(const std::vector<int32_t> & rows, float * out) const;

    // ---- LFU+LRU victim slot picker (never evicts a slot stamped == clock_, nor one stamped == busy: a running pass's) ----
    int pick_victim(const Layer & L, uint64_t busy = 0) const;

    // ---- routing (host, between graphs): softmax top-k over the router logits, renormalised; misses uploaded ----
    void route(Layer & L);

    // ---- batch routing (up to K = 16 tokens): deduplicates experts across active tokens into groups ----
    // profile: the CPU expert rows (int8 activations) against the dequantised rows in FP32, one expert of layer 0
    void check_cpu_experts();
    // cpu_blk_ row t = sum over the pairs routed to the CPU (cpu_ids_[t * 8 + k] >= 0) of their weight times that expert of
    // cpu_layer_ on token t's expert input (mix_host_); zero rows when there are none
    void cpu_experts();
    void route_batch(Layer & L, uint32_t n, uint32_t max_groups, bool cpu_ok = false);

    // ---- 2-pass resident-first routed experts for B = 32 / 64 prefill ----
    // rows 0 .. B - 1, or with `bank_rows` the first bank_rows[j] rows of each kPrefill-row bank j < B / kPrefill
    void route_and_run_experts_p(Layer & L, uint32_t B, Graph & exp_graph,
                                 const std::function<void(Graph &)> & on_run = {}, const uint32_t * bank_rows = nullptr);

    // ---- recording ----
    void matvec(Graph & g, const Mat & m, const Arg & in, const Arg & out, bool accumulate);
    // Activations quantized to int8 for matmul8x.comp: kXqSlots rotating slots of kBatch rows x kXqCols columns (int8,
    // then a float scale and sum per 32). A slot is reused without a new q8act while nothing else was dispatched since
    // its last reader (q / k / v, shared-expert gate / up read one input back to back).
    static constexpr uint32_t kXqSlots = 4, kXqCols = 8192, kXqTok = 256;
    static constexpr size_t kXqSlot = size_t(kXqTok) * kXqCols + size_t(2) * kXqTok * (kXqCols / 32) * 4;
    static Arg xq_codes(const Buffer & b, uint32_t slot, uint32_t rows, uint32_t cols) { return Arg(b, size_t(slot) * kXqSlot, size_t(rows) * cols); }
    static Arg xq_scales(const Buffer & b, uint32_t slot, uint32_t rows, uint32_t cols) {
        return Arg(b, size_t(slot) * kXqSlot + size_t(kXqTok) * kXqCols, size_t(2) * rows * (cols / 32) * 4);
    }
    struct XqSlot { uint64_t graph = 0; size_t disp = 0, barriers = 0, off = 0; VkBuffer src = VK_NULL_HANDLE; uint32_t cols = 0, rows = 0; };
    std::array<XqSlot, kXqSlots> xq_slots_{};
    uint32_t xq_next_ = 0;
    Buffer xq_;
    Buffer ksplit_;  // split-K gemmq partial sums: kKSplit slices of up to kXqTok x kKSplitRows
    static constexpr uint32_t kKSplit = 8, kKSplitRows = 1024;
    uint32_t quant_act(Graph & g, const Arg & in, uint32_t cols, uint32_t rows = kBatch);
    void matvec_b8(Graph & g, const Mat & m, const Arg & in, const Arg & out, bool accumulate);
    void matvec_batch(Graph & g, const Mat & m, const Buffer & in, const Buffer & out, bool accumulate, uint32_t B);
    // the 8 picks of one expert matrix (i: gate, up, down) from the slot pool
    void experts(Graph & g, Layer & L, int i, const Buffer & in, const Buffer & out, uint32_t x_stride);
    void experts_batch(Graph & g, Layer & L, int i, const Buffer & in, const Buffer & out, uint32_t x_stride, uint32_t B, uint32_t ng_override = 0) {
        const auto & pt = L.part[i];
        const uint32_t push[5] = {pt.cols, pt.rows, row_words(pt.type, pt.cols), 0u, x_stride};
        const size_t part_stride = size_t(kMaxGroups) * 36 * 4;
        const uint32_t ng_max = ng_override ? ng_override : (B * 8u);
        const bool use_p = B >= kPrefill64;
        const bool is_compact_iq = pt.type == GGML_IQ2_XXS || pt.type == GGML_IQ2_XS || pt.type == GGML_IQ1_S || pt.type == GGML_IQ1_M;
        const uint32_t bm = !use_p ? 64u : (is_compact_iq ? 256u : 128u);
        g.dispatch(dev_.pipeline((use_p ? "mvxgp_" : "mvxg_") + expert_suffix(pt.type)),
                   {L.pool, in, out, tables_, Arg(L.grp_table, size_t(i) * part_stride, size_t(ng_max) * 36 * 4)}, push, sizeof(push),
                   (pt.rows + bm - 1u) / bm, 1, ng_max);
    }
    // prefill experts on packed int8 dot products (mvxgq.comp): the gate / up input (B tokens x hidden) and the down input
    // (B x 8 assignments x expert width) quantized by q8act, buffers sized for kBanks x kPrefill tokens
    Buffer xqm_, xqg_;
    bool experts_int8(const Layer & L, uint32_t B) const {
        if (!dev_.int_dot() || B < kPrefill64 || B > kBanks * kPrefill) return false;
        for (int i = 0; i < 3; ++i) {
            const auto & pt = L.part[i];
            if ((pt.type != GGML_IQ4_XS && pt.type != GGML_Q4_K) || pt.cols % 256u != 0u) return false;
        }
        return true;
    }
    // q8act over rows x cols of `in` into `q` (room for max_rows): codes first, then max_rows x cols / 32 scales and the
    // rows' sums after their scales
    static size_t xq_codes_bytes(uint32_t max_rows, uint32_t cols) { return size_t(max_rows) * cols; }
    void quant_rows(Graph & g, const Buffer & in, uint32_t rows, uint32_t cols, Buffer & q, uint32_t max_rows) {
        const size_t codes = xq_codes_bytes(max_rows, cols);
        if (!q.buffer) q = dev_.device_buffer(codes + size_t(2) * max_rows * (cols / 32) * 4);
        const uint32_t push[2] = {cols, rows};
        g.dispatch(dev_.pipeline("q8act"), {Arg(q, 0, size_t(rows) * cols), in, Arg(q, codes, size_t(2) * rows * (cols / 32) * 4)},
                   push, sizeof(push), (rows * (cols / 32) + 63) / 64);
    }
    // mix_'s B rows quantized into xqm_ for the int8 expert passes: once a layer, submitted ahead of its first pass
    std::map<std::tuple<VkBuffer, size_t, uint32_t>, std::unique_ptr<Graph>> xqm_graphs_;
    Graph & quant_mix_graph(uint32_t B) {
        auto & g = xqm_graphs_[{mix_.buffer, mix_.base, B}];
        if (!g) {
            g = std::make_unique<Graph>(dev_);
            quant_rows(*g, mix_, B, uint32_t(hidden_), xqm_, kBanks * kPrefill);
            g->finish();
        }
        return *g;
    }
    void experts_batch_q(Graph & g, Layer & L, int i, const Buffer & q, uint32_t xrows, uint32_t max_rows, const Buffer & out, uint32_t B) {
        const auto & pt = L.part[i];
        const size_t codes = xq_codes_bytes(max_rows, pt.cols);
        const uint32_t push[6] = {pt.cols, pt.rows, row_words(pt.type, pt.cols), 0u, pt.cols, xrows};
        const size_t part_stride = size_t(kMaxGroups) * 36 * 4;
        g.dispatch(dev_.pipeline("mvxgq_" + expert_suffix(pt.type)),
                   {L.pool, Arg(q, 0, size_t(xrows) * pt.cols), out, tables_, Arg(L.grp_table, size_t(i) * part_stride, size_t(group_cap(B)) * 36 * 4),
                    Arg(q, codes, size_t(2) * xrows * (pt.cols / 32) * 4)},
                   push, sizeof(push), (pt.rows + 127u) / 128u, 1, group_cap(B));
    }
    void q4op(Graph & g, const char * name, std::vector<Arg> args, uint32_t h, uint32_t c, uint32_t n, uint32_t groups, uint32_t gy = 1);
    void norm(Graph & g, const Buffer & in, const Buffer & out, const Buffer & w, uint32_t n, uint32_t segments, uint32_t in_stride,
              uint32_t out_stride, uint32_t mode, float eps, float scale, size_t in_off = 0, uint32_t gy = 1, uint32_t tok_in = 0, uint32_t tok_out = 0);
    // cos / sin of position p, pair i at [p][i]: the FP64 angle p / theta^(2i / rot) rounded to FP32 (CUDA fn_rope_table_k)
    void rope_table();
    void rope(Graph & g, const Buffer & x, uint32_t heads, uint32_t stride);
    void rope_batch(Graph & g, const Buffer & x, uint32_t heads, uint32_t stride, uint32_t token_stride, uint32_t B);
    // hc norm of the residual with `gamma`, then down + inject, silu(low / C), up, sigmoid mix into mix_ (inject left in hy_)
    void hc_in(Graph & g, const Buffer & gamma, const Mat & di, const Mat & up, bool inject);
    void hc_in_batch(Graph & g, const Buffer & gamma, const Mat & di, const Mat & up, bool inject, uint32_t B);
    void hc_out(Graph & g, uint32_t gy = 1);
    // QSA selection of n queries at step positions pos .. pos + n - 1 (ikb_ / iqb_ projected): the indexer keys stored
    // and the blocks they complete pooled, the queries normed + rotated, block scores, top-k blocks into isel_
    void qsa_select(Graph & g, Layer & L, uint32_t n);
    void attention(Graph & g, Layer & L);
    void gdn(Graph & g, Layer & L);
    void attention_batch(Graph & g, Layer & L, uint32_t B);
    void gdn_batch(Graph & g, Layer & L, uint32_t B, bool save_snap);
    void ple_batch(Graph & g, Layer & L, uint32_t B, bool save_snap);
    void ple(Graph & g, Layer & L);
    // graph l: the routed experts of layer l - 1 (l > 0), then layer l up to its router; graph `layers_`: the head
    std::unique_ptr<Graph> record(int l, bool profile_gpu = false);
    // part 0: the whole layer graph; 1: only the previous layer's routed experts and their sum (into blk_); 2: the rest,
    // after adding the CPU's experts (cpu_blk_)
    std::unique_ptr<Graph> record_batch(int l, uint32_t B, bool save_snap, bool stamp = false, int part = 0);
    void step_batch(const uint32_t * tokens, uint32_t n, uint32_t pos0, uint32_t B, bool sample, bool save_snap, uint32_t * out_ids);
    std::unique_ptr<Graph> record_p_layer(int l, uint32_t B, bool stamp = false);
    std::unique_ptr<Graph> record_p_exp(int l, uint32_t B, bool stamp = false);
    void step_prefill_gemm(const uint32_t * tokens, uint32_t B, uint32_t pos0);
    // f() with bank j's buffers in the members (j < 0: all banks, as the expert passes and the drafter's features take them)
    template <class F> void with_bank(int j, F && f) {
        const Buffer hy = hy_, res = res_, mix = mix_, sd = sd_, ey = ey_, eg = eg_, eu = eu_, rlog = rlog_, feat = feat_;
        std::vector<Buffer> w(L_.size());
        for (size_t l = 0; l < L_.size(); ++l) {
            w[l] = L_[l].weights;
            L_[l].weights = j < 0 ? L_[l].weights_all : L_[l].weights_b[size_t(j)];
        }
        if (j < 0) { mix_ = mix_all_; ey_ = ey_all_; eg_ = eg_all_; eu_ = eu_all_; rlog_ = rlog_all_; if (drafter_) feat_ = feat_all_; }
        else {
            hy_ = hy_b_[size_t(j)]; res_ = res_b_[size_t(j)]; mix_ = mix_b_[size_t(j)]; sd_ = sd_b_[size_t(j)]; ey_ = ey_b_[size_t(j)]; rlog_ = rlog_b_[size_t(j)];
            if (drafter_) feat_ = feat_b_[size_t(j)];
        }
        auto restore = [&] {
            hy_ = hy; res_ = res; mix_ = mix; sd_ = sd; ey_ = ey; eg_ = eg; eu_ = eu; rlog_ = rlog; feat_ = feat;
            for (size_t l = 0; l < L_.size(); ++l) L_[l].weights = w[l];
        };
        try { f(); } catch (...) { restore(); throw; }
        restore();
    }
    // the graphs of bank j for `rows` tokens, recorded the first time
    std::vector<std::unique_ptr<Graph>> & bank_layers(uint32_t j, uint32_t rows);
    std::vector<std::unique_ptr<Graph>> & bank_experts(uint32_t banks);
    // the layer-major prefill's graphs for whole chunks, at load: recording them is seconds the first prompt would wait
    void record_bank_graphs();
    // banks chunks of rows[j] (kPrefill, kPrefill128 or kPrefill64) prompt tokens at pos0, layer by layer: each layer runs
    // over every chunk, then its experts once over all of them, so a missed expert is uploaded once per layer for the lot
    // instead of once per chunk. Chunk j sits at row j * kPrefill of the banked buffers. The same kernels on the same rows
    // as step_prefill_gemm, only the expert passes group the rows of several chunks.
    void step_prefill_banks(const uint32_t * tokens, const uint32_t * rows, uint32_t banks, uint32_t pos0);
    // the first chunks of kPrefill, then at most one of kPrefill128 and one of kPrefill64 tokens of t[0 .. n - 1] at pos,
    // up to kBanks of them at a time layer-major (one: step_prefill_gemm); returns the tokens done
    size_t prefill_chunks(const uint32_t * t, size_t n, uint32_t pos);
};
}  // namespace qwen4vk
}  // namespace tqllm

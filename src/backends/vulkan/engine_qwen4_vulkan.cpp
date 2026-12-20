// The Vulkan Qwen4 engine (qwen4exp GGUF: Flash-Next / Qwen4-35B-A3B): one token a step, greedy head on the card.
// Residual = 4 hyper-connection streams x hidden (stream-major, FP32). Every layer: hc norm -> down+inject -> silu(low / C)
// -> up -> sigmoid mix -> GDN or gated attention -> combine; the same around the MoE. Layer 1 adds the hashed n-gram
// (PLE) branch first. Routed experts run on the card from a per-layer slot pool (least recently used slots replaced,
// misses copied from the mapped file at the routing readback); everything else is resident. Attention: dense while a
// query sees at most the indexer's width (top_k + ratio - 1 = 2051 positions); beyond it QSA, the model's own sparse
// attention (shaders/qsa.comp: indexer keys per block of 4 positions, top-k blocks per query, attention over the selected
// positions), so the context is bounded by memory only. RoPE cosine / sine from a host FP64 table (as CUDA). No MTP
// layer; greedy or host top-16 sampling.
// Each step is layers + 1 recorded graphs: graph l = the experts of layer l - 1 + layer l up to its router (the router
// logits land in host memory); the host routes, uploads misses and writes the slot table and weights between graphs.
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
namespace {
using vk::Arg;
using vk::Buffer;
using vk::Graph;

const char * mat_suffix(uint32_t t) {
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
size_t row_bytes(uint32_t t, uint32_t cols) {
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
uint32_t row_words(uint32_t t, uint32_t cols) {
    const size_t b = row_bytes(t, cols);
    return uint32_t(t == GGML_F32 || t == GGML_Q4_K || t == GGML_Q5_K ? b / 4 : b / 2);
}
const GgufTensor & tensor_at(const GgufFile & f, const std::string & name) {
    const auto it = f.tensors.find(name);
    if (it == f.tensors.end()) throw std::invalid_argument("qwen4exp: missing tensor " + name);
    return it->second;
}
std::string expert_suffix(uint32_t t) { return vk::iq_type(t) ? vk::iq_suffix(t) : std::string(mat_suffix(t) ? mat_suffix(t) : "?"); }

struct Mat {
    Buffer buf;
    uint32_t type = 0, cols = 0, rows = 0, words = 0;
    uint32_t scales_word = 0, d_word = 0;  // Q6_K / Q8_0 split layouts (vk_layout.hpp)
};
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
    std::array<Buffer, 4> weights_b;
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
    uint32_t step_impl(uint32_t token, uint32_t pos, bool sample, float *) {
        if (pos >= context_) throw std::out_of_range("position beyond the context");
        if (token >= vocab_) throw std::out_of_range("token id beyond the vocabulary");
        if (pos == 0) reset_state();
        using clk = std::chrono::steady_clock;
        const auto t0 = stats_on_ ? clk::now() : clk::time_point{};
        const uint32_t in[4] = {token, pos, 1u, 0u};
        std::memcpy(step_in_.mapped, in, sizeof(in));
        // embedding row (host) and, for the PLE layer, the hashed n-gram rows of this token
        dequantize_host(embed_type_, map_.tensor("token_embd.weight").data + row_bytes(embed_type_, uint32_t(hidden_)) * token,
                        static_cast<float *>(emb_in_.mapped), hidden_);
        if (ple_hist_) {
            const auto rows = ple_hist_->append(int32_t(token));
            gather_ple_rows(rows, static_cast<float *>(ple_in_.mapped));
        }
        if (stats_on_) t_ple_ms_ += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        if (graphs_.empty())
            for (int l = 0; l <= layers_; ++l) graphs_.push_back(record(l));
        for (int l = 0; l <= layers_; ++l) {
            const auto tg = stats_on_ ? clk::now() : clk::time_point{};
            graphs_[size_t(l)]->run();
            if (stats_on_) t_gpu_ms_ += std::chrono::duration<double, std::milli>(clk::now() - tg).count();
            if (l < layers_) {
                const auto tr = stats_on_ ? clk::now() : clk::time_point{};
                route(L_[size_t(l)]);
                if (stats_on_) t_route_ms_ += std::chrono::duration<double, std::milli>(clk::now() - tr).count();
            }
        }
        ++step_calls_;
        if (!sample) return 0;
        uint32_t next;
        std::memcpy(&next, result_.mapped, 4);
        return next;
    }
    void inject_prefill_feats(uint32_t B, uint32_t pos0) {
        if (!drafter_) return;
        const size_t slice_bytes = size_t(kBatch) * drafter_->features() * 4;
        for (uint32_t off = 0; off < B; off += kBatch)
            drafter_->inject(feat_, kBatch, pos0 + off, size_t(off / kBatch) * slice_bytes);
    }
    bool prefill_impl(const std::vector<uint32_t> & tokens, uint32_t pos) {
        if (pos + tokens.size() > context_) throw std::out_of_range("prefill beyond the context");
        size_t i = 0;
        if (pos == 0 && !tokens.empty()) { reset_state(); }
        const bool use_p16 = !L_.empty() && L_[0].slots >= int(kPrefill16) * topk_;
        if (!tokens.empty()) i = prefill_chunks(tokens.data(), tokens.size(), pos);
        while (use_p16 && i + kPrefill16 <= tokens.size()) {
            step_batch(&tokens[i], kPrefill16, pos + uint32_t(i), kPrefill16, false, false, nullptr);
            inject_prefill_feats(kPrefill16, pos + uint32_t(i));
            i += kPrefill16;
        }
        while (i + kBatch <= tokens.size()) {
            step_batch(&tokens[i], kBatch, pos + uint32_t(i), kBatch, false, false, nullptr);
            if (drafter_) drafter_->inject(feat_, kBatch, pos + uint32_t(i), 0);
            i += kBatch;
        }
        if (i < tokens.size()) {
            const size_t rem = tokens.size() - i;
            if (rem >= 2) {
                verify_impl(&tokens[i], int(rem), pos + uint32_t(i), nullptr);
                commit_impl(int(rem));
                if (drafter_) drafter_->inject(feat_, uint32_t(rem), pos + uint32_t(i), 0);
            } else {
                step_impl(tokens[i], pos + uint32_t(i), false, nullptr);
                if (drafter_) drafter_->inject(feat_, 1, pos + uint32_t(i), 0);
            }
        }
        return true;
    }
    void verify_impl(const uint32_t * tokens, int n, uint32_t pos, uint32_t * next) {
        if (n < 1 || n > int(kBatch)) throw std::invalid_argument("qwen4exp verify: n must be 1..8");
        if (pos + uint32_t(n) > context_) throw std::out_of_range("verify beyond the context");
        if (pos == 0) reset_state();
        verify_pos_ = pos;
        verify_n_ = uint32_t(n);
        verify_ple_size_ = ple_hist_ ? ple_hist_->size() : 0;
        step_batch(tokens, uint32_t(n), pos, kBatch, next != nullptr, true, next);
    }
    void commit_impl(int keep) {
        if (keep < 1 || keep > int(verify_n_)) throw std::invalid_argument("qwen4exp commit: keep out of range");
        if (ple_hist_) ple_hist_->rollback(verify_ple_size_ + size_t(keep));
        if (keep == int(verify_n_) && verify_n_ == kBatch) return;
        const uint32_t K = uint32_t(keep);
        const uint32_t in[4] = {0u, verify_pos_, K, 0u};
        std::memcpy(step_in_.mapped, in, sizeof(in));
        auto g = std::make_unique<Graph>(dev_);
        const uint32_t H = uint32_t(hidden_), C = uint32_t(hc_), HC = H * C;
        for (auto & L : L_) {
            if (L.ple) {
                g->copy(L.ple_ring_snap, 0, L.ple_ring, 0, L.ple_ring.bytes);
                g->barrier();
                // replay K rows into L.ple_ring (writes ignored output into nrm_)
                q4op(*g, "ple_conv", {nrm_, pgate_, L.pgn_snap, L.ple_ring, L.ple_conv, step_in_},
                     HC, uint32_t(cfg_.ple_kernel), uint32_t(cfg_.ple.ngram), (HC + 255) / 256);
                g->barrier();
            }
            if (!L.attention) {
                g->copy(L.hist_snap, 0, L.hist, 0, L.hist.bytes); g->parallel();
                g->copy(L.state_snap, 0, L.state, 0, L.state.bytes);
                g->barrier();
                const uint32_t cp[3] = {width_, uint32_t(conv_), K};
                g->dispatch(dev_.pipeline("gdn_conv_batch"), {L.qkv_snap, L.hist, L.conv_w, filt_}, cp, sizeof(cp), (width_ + 63) / 64);
                g->barrier();
                norm(*g, filt_, filt_, filt_, uint32_t(dk_), uint32_t(kh_), uint32_t(dk_), uint32_t(dk_), 2, eps_ * eps_, 1.f / std::sqrt(float(dk_)), 0, K, width_, width_); g->parallel();
                norm(*g, filt_, filt_, filt_, uint32_t(dk_), uint32_t(kh_), uint32_t(dk_), uint32_t(dk_), 2, eps_ * eps_, 1.f, size_t(kh_) * dk_, K, width_, width_);
                g->barrier();
                constexpr uint32_t rows = 8;
                const uint32_t dp[7] = {uint32_t(kh_), uint32_t(vh_), uint32_t(dk_), uint32_t(dv_), rows, K, width_};
                g->dispatch(dev_.pipeline("gdn_delta_batch"), {filt_, L.alpha_snap, L.beta_snap, L.a, L.dt_bias, L.state, go_}, dp, sizeof(dp), uint32_t(vh_), uint32_t(dv_) / rows);
                g->barrier();
            }
        }
        g->run();
    }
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
    void begin_prompt(const std::vector<uint32_t> & prompt) {
        begin_t0_ = std::chrono::steady_clock::now();
        const size_t P = prompt.size();
        size_t i = resume_prompt(prompt);
        const size_t reused = i;
        if (keep_prompt_) {
            const auto at = turn_ends(prompt);
            for (const size_t end : at) {
                if (end <= i || end >= P) continue;
                prefill_impl(std::vector<uint32_t>(prompt.begin() + i, prompt.begin() + ptrdiff_t(end)), uint32_t(i));
                i = end;
                save_prefix(prompt, i);
            }
        }
        if (sp_.temperature <= 0.f) {
            const bool use_p16 = !L_.empty() && L_[0].slots >= int(kPrefill16) * topk_;
            // at least one token left for the first token's logits
            i += prefill_chunks(&prompt[i], P - i - 1, uint32_t(i));
            while (use_p16 && P - i > kPrefill16) {
                step_batch(&prompt[i], kPrefill16, uint32_t(i), kPrefill16, false, false, nullptr);
                inject_prefill_feats(kPrefill16, uint32_t(i));
                i += kPrefill16;
            }
            while (P - i > kBatch) {
                step_batch(&prompt[i], kBatch, uint32_t(i), kBatch, false, false, nullptr);
                if (drafter_) drafter_->inject(feat_, kBatch, uint32_t(i), 0);
                i += kBatch;
            }
            const size_t rem = P - i;
            if (rem == 1) {
                pos_ = uint32_t(i);
                out_.push_back(next_token(prompt[i]));
                if (drafter_) drafter_->inject(feat_, 1, uint32_t(i), 0);
            } else {
                uint32_t next[kBatch] = {};
                verify_impl(&prompt[i], int(rem), uint32_t(i), next);
                commit_impl(int(rem));
                if (drafter_) drafter_->inject(feat_, uint32_t(rem), uint32_t(i), 0);
                pos_ = uint32_t(P);
                out_.push_back(next[rem - 1]);
            }
        } else {
            if (P - 1 > i) prefill_impl(std::vector<uint32_t>(prompt.begin() + i, prompt.end() - 1), uint32_t(i));
            pos_ = uint32_t(P) - 1;
            out_.push_back(next_token(prompt.back()));
            if (drafter_) drafter_->inject(feat_, 1, pos_ - 1, 0);
        }
        if (keep_prompt_) live_tokens_ = prompt;
        fed_ = 0;
        if (stats_on_)
            std::cerr << "q4vk: prompt " << P << " tokens, " << reused << " reused (" << resume_from_ << "), prefill "
                      << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin_t0_).count() << " ms";
        if (stats_on_ && pf_tokens_) {
            std::cerr << " (batched " << pf_tokens_ << " tok: layers " << pf_layer_ms_ << " ms, expert upload " << pf_upload_ms_
                      << " ms for " << (pf_bytes_ >> 20) << " MiB, expert passes " << pf_exp_ms_ << " ms in " << pf_passes_ << ")";
            pf_layer_ms_ = pf_upload_ms_ = pf_exp_ms_ = 0;
            pf_bytes_ = pf_passes_ = pf_tokens_ = 0;
        }
        if (stats_on_) std::cerr << "\n";
    }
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
    bool advance() {
        if (drafter_ && sp_.temperature <= 0.f && draft_depth_ > 0) {
            const int rem_tok = int(count_ - out_.size());
            const int rem_ctx = int(context_) - int(pos_) - 1;
            const int want = std::min({draft_depth_, int(drafter_->block()) - 1, rem_tok - 1, rem_ctx});
            if (want > 0) {
                using clk = std::chrono::steady_clock;
                const uint32_t anchor = out_.back();
                const uint32_t pos0 = pos_;
                const auto td0 = stats_on_ ? clk::now() : clk::time_point{};
                auto embed_fn = [&](const std::vector<uint32_t> & toks, float * dst) {
                    const char * base = map_.tensor("token_embd.weight").data;
                    const size_t erb = row_bytes(embed_type_, uint32_t(hidden_));
                    for (size_t i = 0; i < toks.size(); ++i)
                        dequantize_host(embed_type_, base + erb * toks[i], dst + i * size_t(hidden_), hidden_);
                };
                auto head_fn = [&](Graph & g, const Buffer & x_in, const Buffer & lout) {
                    matvec_b8(g, head_, x_in, lout, false);
                };
                const auto drafts = drafter_->draft(anchor, pos0, want, embed_fn, head_fn, logits_);
                if (stats_on_) t_draft_ms_ += std::chrono::duration<double, std::milli>(clk::now() - td0).count();
                std::vector<uint32_t> blk;
                blk.reserve(1 + drafts.size());
                blk.push_back(anchor);
                blk.insert(blk.end(), drafts.begin(), drafts.end());
                uint32_t next[kBatch] = {};
                verify_impl(blk.data(), int(blk.size()), pos0, next);
                drafted_ += drafts.size();
                int accept = 1;
                uint32_t emit_tok = next[0];
                bool stopped = (!ignore_eos_ && (emit_tok == eos_ || is_stop(emit_tok)));
                out_.push_back(emit_tok);
                for (size_t i = 0; i < drafts.size() && !stopped && out_.size() < count_; ++i) {
                    if (emit_tok != drafts[i]) break;
                    ++accept;
                    ++accepted_drafts_;
                    emit_tok = next[i + 1];
                    out_.push_back(emit_tok);
                    if (!ignore_eos_ && (emit_tok == eos_ || is_stop(emit_tok))) stopped = true;
                }
                const auto tc0 = stats_on_ ? clk::now() : clk::time_point{};
                commit_impl(accept);
                const auto ti0 = stats_on_ ? clk::now() : clk::time_point{};
                if (stats_on_) t_commit_ms_ += std::chrono::duration<double, std::milli>(ti0 - tc0).count();
                drafter_->inject(feat_, uint32_t(accept), pos0);
                if (stats_on_) {
                    t_inj_ms_ += std::chrono::duration<double, std::milli>(clk::now() - ti0).count();
                    ++draft_rounds_;
                }
                pos_ = pos0 + uint32_t(accept);
                ++steps_;
                return !stopped && out_.size() < count_;
            }
        }
        out_.push_back(next_token(out_.back()));
        if (drafter_) drafter_->inject(feat_, 1, pos_ - 1);
        ++steps_;
        return out_.size() < count_;
    }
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
    std::string memory_plan() const {
        const size_t per_expert = [&] { size_t n = 0; for (const auto & L : L_) n += L.slot_bytes; return n; }();
        const size_t scratch = rtab_.bytes + (qsa_ ? isc_.bytes + isel_.bytes : 0);
        size_t ring = 0;
        for (const auto & L : L_) ring += L.qsa ? L.ik_ring.bytes : 0;
        return "kv+indexer " + std::to_string(kv_token_bytes()) + " B/token x " + std::to_string(context_) + " = " +
               std::to_string((kv_device_bytes()) >> 20) + " MiB, scratch " + std::to_string(scratch >> 20) + " MiB, rings " +
               std::to_string(ring >> 10) + " KiB, expert slot level " + std::to_string(per_expert >> 10) + " KiB x " +
               std::to_string(L_.empty() ? 0 : L_[0].slots) + " slots, vram " + std::to_string(dev_.device_bytes() >> 20) + "/" +
               std::to_string(dev_.device_heap() >> 20) + " MiB";
    }
    std::vector<float> last_logits() {
        std::vector<float> v(vocab_);
        dev_.download(logits_, 0, v.data(), v.size() * 4);
        return v;
    }
    double hit_rate() const { return picks_ ? double(hits_) / double(picks_) : 0.0; }
    std::string profile(uint32_t token, uint32_t pos) {
        forget_prompt();
        const uint32_t in[4] = {token, pos, 1u, 0u};
        std::memcpy(step_in_.mapped, in, sizeof(in));
        dequantize_host(embed_type_, map_.tensor("token_embd.weight").data + row_bytes(embed_type_, uint32_t(hidden_)) * token,
                        static_cast<float *>(emb_in_.mapped), hidden_);
        if (ple_hist_) {
            const auto rows = ple_hist_->append(int32_t(token));
            gather_ple_rows(rows, static_cast<float *>(ple_in_.mapped));
        }
        std::vector<std::pair<std::string, double>> sum;
        std::vector<std::pair<std::string, uint32_t>> cnt;
        double total = 0;
        for (int l = 0; l <= layers_; ++l) {
            auto g = record(l, true);
            g->run();
            const auto & names = g->stamps();
            const auto t = dev_.timestamps(uint32_t(names.size() + 1));
            for (size_t i = 0; i < names.size(); ++i) {
                const double us = double(t[i + 1] - t[i]) * dev_.timestamp_ns() / 1e3;
                total += us;
                auto it = std::find_if(sum.begin(), sum.end(), [&](const auto & e) { return e.first == names[i]; });
                if (it == sum.end()) { sum.push_back({names[i], us}); cnt.push_back({names[i], 1}); }
                else { it->second += us; cnt[size_t(it - sum.begin())].second += 1; }
            }
            if (l < layers_) route(L_[size_t(l)]);
        }
        std::vector<size_t> ord(sum.size());
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return sum[a].second > sum[b].second; });
        std::string out = "qwen4 decode step GPU timestamps: " + std::to_string(total / 1e3) + " ms (" +
                          std::to_string(1e6 / std::max(total, 1.0)) + " tok/s)\n";
        char buf[160];
        for (size_t idx : ord) {
            std::snprintf(buf, sizeof(buf), "  %-22s %4u calls  %8.2f ms (%5.1f%%)\n",
                          sum[idx].first.c_str(), cnt[idx].second, sum[idx].second / 1e3, 100.0 * sum[idx].second / std::max(total, 1.0));
            out += buf;
        }
        return out;
    }
    // GPU time per kernel and host wall time of one speculative verify pass (8 rows, rollback snapshots on), after the prompt
    std::string profile_v8(const std::vector<uint32_t> & tokens, uint32_t pos0) {
        forget_prompt();
        using clk = std::chrono::steady_clock;
        const uint32_t B = kBatch, n = uint32_t(std::min<size_t>(B, tokens.size()));
        const uint32_t in[4] = {tokens[0], pos0, B, 0u};
        std::memcpy(step_in_.mapped, in, sizeof(in));
        const char * emb_base = map_.tensor("token_embd.weight").data;
        const size_t erb = row_bytes(embed_type_, uint32_t(hidden_));
        float * eout = static_cast<float *>(emb_in_.mapped);
        for (uint32_t t = 0; t < B; ++t)
            dequantize_host(embed_type_, emb_base + erb * tokens[t < n ? t : n - 1], eout + size_t(t) * hidden_, hidden_);
        if (ple_hist_) {
            std::vector<int32_t> rows, last;
            for (uint32_t t = 0; t < B; ++t) {
                if (t < n) last = ple_hist_->append(int32_t(tokens[t]));
                rows.insert(rows.end(), last.begin(), last.end());
            }
            dequant_ple_rows(rows, static_cast<float *>(ple_in_.mapped));
        }
        std::vector<std::pair<std::string, double>> sum;
        std::vector<std::pair<std::string, uint32_t>> cnt;
        double total = 0, wall = 0, route_ms = 0;
        const uint64_t hits0 = hits_, picks0 = picks_;
        for (int l = 0; l <= layers_; ++l) {
            auto g = record_batch(l, B, true, true);
            const auto t0 = clk::now();
            g->run();
            wall += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
            const auto & names = g->stamps();
            const auto t = dev_.timestamps(uint32_t(names.size() + 1));
            for (size_t i = 0; i < names.size(); ++i) {
                const double us = double(t[i + 1] - t[i]) * dev_.timestamp_ns() / 1e3;
                total += us;
                auto it = std::find_if(sum.begin(), sum.end(), [&](const auto & e) { return e.first == names[i]; });
                if (it == sum.end()) { sum.push_back({names[i], us}); cnt.push_back({names[i], 1}); }
                else { it->second += us; cnt[size_t(it - sum.begin())].second += 1; }
            }
            if (l < layers_) {
                const auto r0 = clk::now();
                route_batch(L_[size_t(l)], n, B * 8u);
                route_ms += std::chrono::duration<double, std::milli>(clk::now() - r0).count();
            }
        }
        std::vector<size_t> ord(sum.size());
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return sum[a].second > sum[b].second; });
        char buf[200];
        std::snprintf(buf, sizeof(buf), "qwen4 verify-8 GPU timestamps: %.2f ms, graph wall %.2f ms, route+upload %.2f ms, hit %.1f%%\n",
                      total / 1e3, wall, route_ms, picks_ > picks0 ? 100.0 * double(hits_ - hits0) / double(picks_ - picks0) : 0.0);
        std::string out = buf;
        for (size_t idx : ord) {
            std::snprintf(buf, sizeof(buf), "  %-22s %4u calls  %8.2f ms (%5.1f%%)\n",
                          sum[idx].first.c_str(), cnt[idx].second, sum[idx].second / 1e3, 100.0 * sum[idx].second / std::max(total, 1.0));
            out += buf;
        }
        if (drafter_) {
            auto embed_fn = [&](const std::vector<uint32_t> & toks, float * dst) {
                for (size_t i = 0; i < toks.size(); ++i)
                    dequantize_host(embed_type_, emb_base + erb * toks[i], dst + i * size_t(hidden_), hidden_);
            };
            auto head_fn = [&](Graph & g, const Buffer & x_in, const Buffer & lout) { matvec_b8(g, head_, x_in, lout, false); };
            const auto t0 = clk::now();
            auto d = drafter_->profile_draft(tokens[n - 1], pos0 + n - 1, embed_fn, head_fn, logits_);
            const double dwall = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
            std::sort(d.begin(), d.end(), [](const auto & a, const auto & b) { return a.second > b.second; });
            double dt = 0;
            for (const auto & e : d) dt += e.second;
            std::snprintf(buf, sizeof(buf), "dflash2 draft GPU timestamps: %.2f ms (wall %.2f ms incl. recording)\n", dt, dwall);
            out += buf;
            for (const auto & e : d) {
                std::snprintf(buf, sizeof(buf), "  %-22s %8.2f ms\n", e.first.c_str(), e.second);
                out += buf;
            }
        }
        return out;
    }
    std::string profile_b8(const std::vector<uint32_t> & tokens, uint32_t pos0) {
        forget_prompt();
        const uint32_t B = kPrefill;
        const uint32_t in[4] = {tokens[0], pos0, B, 0u};
        std::memcpy(step_in_.mapped, in, sizeof(in));
        const char * emb_base = map_.tensor("token_embd.weight").data;
        const size_t erb = row_bytes(embed_type_, uint32_t(hidden_));
        float * eout = static_cast<float *>(emb_in_.mapped);
        for (uint32_t t = 0; t < B; ++t) {
            const uint32_t tok = tokens[t < tokens.size() ? t : tokens.size() - 1];
            dequantize_host(embed_type_, emb_base + erb * tok, eout + size_t(t) * hidden_, hidden_);
        }
        if (ple_hist_) {
            std::vector<int32_t> all_rows;
            for (uint32_t t = 0; t < B; ++t) {
                const uint32_t tok = tokens[t < tokens.size() ? t : tokens.size() - 1];
                const auto rows = ple_hist_->append(int32_t(tok));
                all_rows.insert(all_rows.end(), rows.begin(), rows.end());
            }
            gather_ple_rows(all_rows, static_cast<float *>(ple_in_.mapped));
        }
        std::vector<std::pair<std::string, double>> sum;
        std::vector<std::pair<std::string, uint32_t>> cnt;
        double total = 0;
        auto accum = [&](Graph & g) {
            const auto & names = g.stamps();
            const auto t = dev_.timestamps(uint32_t(names.size() + 1));
            for (size_t i = 0; i < names.size(); ++i) {
                const double us = double(t[i + 1] - t[i]) * dev_.timestamp_ns() / 1e3;
                total += us;
                auto it = std::find_if(sum.begin(), sum.end(), [&](const auto & e) { return e.first == names[i]; });
                if (it == sum.end()) { sum.push_back({names[i], us}); cnt.push_back({names[i], 1}); }
                else { it->second += us; cnt[size_t(it - sum.begin())].second += 1; }
            }
        };
        for (int l = 0; l < layers_; ++l) {
            auto gl = record_p_layer(l, B, true);
            gl->run();
            accum(*gl);
            if (l + 1 < layers_) {
                auto ge = record_p_exp(l, B, true);
                route_and_run_experts_p(L_[size_t(l)], B, *ge, [&](Graph & g) { accum(g); });
            }
        }
        std::vector<size_t> ord(sum.size());
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return sum[a].second > sum[b].second; });
        std::string out = "qwen4 prefill batch-" + std::to_string(B) + " GPU timestamps: " + std::to_string(total / 1e3) + " ms (" +
                          std::to_string(double(B) * 1e6 / std::max(total, 1.0)) + " tok/s for " + std::to_string(B) + " tok)\n";
        char buf[160];
        for (size_t idx : ord) {
            std::snprintf(buf, sizeof(buf), "  %-22s %4u calls  %8.2f ms (%5.1f%%)\n",
                          sum[idx].first.c_str(), cnt[idx].second, sum[idx].second / 1e3, 100.0 * sum[idx].second / std::max(total, 1.0));
            out += buf;
        }
        return out;
    }

private:
    static constexpr uint32_t kSpan = 8192;
    static constexpr uint32_t kBatch = 8;
    static constexpr uint32_t kPrefill16 = 16;
    static constexpr uint32_t kPrefill64 = 64;
    static constexpr uint32_t kPrefill128 = 128;
    static constexpr uint32_t kPrefill = 256;
    static constexpr uint32_t kMaxGroups = 1024;  // expert groups (<= 16 assignments) of one pass: the table's capacity
    static constexpr uint32_t kBanks = 4;          // layer-major prefill: up to kBanks x kPrefill tokens per layer pass
    // the groups one expert pass of B tokens can need: B * 8 / 16 full groups plus one partial group per expert of the pass
    static uint32_t group_cap(uint32_t B) { return B > kPrefill ? kMaxGroups : 384u; }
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
    void make_prompt_checkpoint(PromptCheckpoint & c) {
        std::vector<const Buffer *> state;
        for (const auto & L : L_) {
            if (!L.attention) { state.push_back(&L.hist); state.push_back(&L.state); }
            if (L.qsa) state.push_back(&L.ik_ring);
            if (L.ple) state.push_back(&L.ple_ring);
        }
        if (drafter_) for (const Buffer * b : drafter_->kv_buffers()) state.push_back(b);
        size_t bytes = 0;
        for (const Buffer * b : state) bytes += b->bytes;
        c.state = dev_.host_buffer(bytes);
        c.save = std::make_unique<Graph>(dev_);
        c.restore = std::make_unique<Graph>(dev_);
        size_t at = 0;
        for (const Buffer * b : state) {
            c.save->copy(*b, 0, c.state, at, b->bytes); c.save->parallel();
            c.restore->copy(c.state, at, *b, 0, b->bytes); c.restore->parallel();
            at += b->bytes;
        }
        c.save->finish();
        c.restore->finish();
    }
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
    void save_prefix(const std::vector<uint32_t> & prompt, size_t n) {
        ++prefix_clock_;
        for (auto & e : prefixes_)
            if (e.tokens.size() == n && std::equal(e.tokens.begin(), e.tokens.end(), prompt.begin())) { e.used = prefix_clock_; return; }
        PrefixEntry e;
        e.tokens.assign(prompt.begin(), prompt.begin() + ptrdiff_t(n));
        e.used = prefix_clock_;
        scratch_.save->run();
        const char * st = static_cast<const char *>(scratch_.state.mapped);
        e.state.assign(st, st + scratch_.state.bytes);
        size_t rows = 0;
        prefix_rows(n, [&](const Buffer &, size_t b) { rows += b; });
        e.rows.resize(rows);
        size_t at = 0;
        prefix_rows(n, [&](const Buffer & b, size_t bytes) { dev_.download(b, 0, e.rows.data() + at, bytes); at += bytes; });
        size_t total = e.bytes();
        for (const auto & x : prefixes_) total += x.bytes();
        while (total > prefix_budget_ && !prefixes_.empty()) {
            auto lru = std::min_element(prefixes_.begin(), prefixes_.end(), [](const auto & x, const auto & y) { return x.used < y.used; });
            total -= lru->bytes();
            prefixes_.erase(lru);
        }
        if (total <= prefix_budget_) prefixes_.push_back(std::move(e));
    }
    void restore_prefix(PrefixEntry & e) {
        std::memcpy(scratch_.state.mapped, e.state.data(), e.state.size());
        scratch_.restore->run();
        size_t at = 0;
        prefix_rows(e.tokens.size(), [&](const Buffer & b, size_t bytes) { dev_.upload(b, 0, e.rows.data() + at, bytes); at += bytes; });
        e.used = ++prefix_clock_;
    }
    // where the prompt keeps prefixes, in order: after its first end-of-turn token, after the first one at least kPrefill
    // tokens in (the system prompt when a short turn comes before it) and after its last
    std::vector<size_t> turn_ends(const std::vector<uint32_t> & prompt) const {
        size_t first = 0, sys = 0, last = 0;
        for (size_t i = 0; i + 1 < prompt.size(); ++i)
            if (prompt[i] == eos_ || is_stop(prompt[i])) {
                if (!first) first = i + 1;
                if (!sys && i + 1 >= kPrefill) sys = i + 1;
                last = i + 1;
            }
        std::vector<size_t> at;
        for (size_t e : {first, sys, last})
            if (e && (at.empty() || e > at.back())) at.push_back(e);
        return at;
    }
    // the state for prompt[0, reused): the live tokens when the prompt extends them, else the longest kept prefix
    size_t resume_prompt(const std::vector<uint32_t> & prompt) {
        uint32_t reused = keep_prompt_ ? vk::reusable_prompt_prefix(live_tokens_, prompt) : 0;
        PrefixEntry * from = nullptr;
        if (keep_prompt_)
            for (auto & e : prefixes_) {
                const uint32_t r = vk::reusable_prompt_prefix(e.tokens, prompt);
                if (r > reused) { reused = r; from = &e; }
            }
        resume_from_ = !reused ? "none" : !from ? "live" : "kept prefix";
        live_tokens_.clear();
        if (!reused) { reset_state(); return 0; }
        if (from) restore_prefix(*from);
        if (ple_hist_) ple_hist_->assign(std::vector<int32_t>(prompt.begin(), prompt.begin() + reused));
        return reused;
    }
    uint32_t next_token(uint32_t token) {
        const uint32_t greedy = step_impl(token, pos_++, true, nullptr);
        if (sp_.temperature <= 0.f) return greedy;
        const auto l = last_logits();
        std::vector<uint32_t> ids(l.size());
        std::iota(ids.begin(), ids.end(), 0u);
        std::partial_sort(ids.begin(), ids.begin() + 16, ids.end(), [&](uint32_t a, uint32_t b) { return l[a] > l[b]; });
        float top[16];
        for (int i = 0; i < 16; ++i) top[i] = l[ids[size_t(i)]];
        return draw(top_dist(top, ids.data(), sp_, out_), rng_);
    }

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
    std::array<Buffer, 4> hy_b_, res_b_, mix_b_, sd_b_, ey_b_, rlog_b_, feat_b_;
    std::array<std::map<uint32_t, std::vector<std::unique_ptr<Graph>>>, 4> bank_layer_;  // [bank][rows][layer]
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
    Mat matrix(const std::string & name, uint32_t cols, uint32_t rows) {
        // the file's tensor, or for a merged name in a file with the split pair, the pair's rows stacked (one host copy,
        // freed after the upload; Q8_0 / Q6_K are re-laid out below over the stacked blocks, as for a merged tensor)
        StackedSource src;
        if (const auto st = stacked_.find(name); st != stacked_.end()) src = qwen4exp_stacked_source(map_.file(), st->second);
        else {
            const auto & t = tensor_at(map_.file(), name);
            if (t.ne.size() != 2) throw std::invalid_argument("qwen4exp tensor shape: " + name + " " + gguf_shape_string(t));
            src = {{name}, t.type, t.ne[0], t.ne[1]};
        }
        if (src.cols != cols || src.rows != rows)
            throw std::invalid_argument("qwen4exp tensor shape: " + name + " [" + std::to_string(src.cols) + ", " + std::to_string(src.rows) + "]");
        if (!vk::iq_type(src.type) && !mat_suffix(src.type))
            throw std::invalid_argument("not built for Vulkan: " + name + " has weight type " + std::to_string(src.type));
        if (vk::iq_type(src.type) && cols % 256) throw std::invalid_argument("not built for Vulkan: " + name + " columns");
        std::vector<char> joined;
        GgufBytes bytes = map_.tensor(src.parts[0]);
        if (src.parts.size() > 1) {
            for (const auto & part : src.parts) { const auto b = map_.tensor(part); joined.insert(joined.end(), b.data, b.data + b.size); }
            bytes = {joined.data(), joined.size()};
        }
        if (bytes.size != row_bytes(src.type, cols) * rows) throw std::invalid_argument("qwen4exp tensor bytes: " + name);
        const auto release = [&] { for (const auto & part : src.parts) map_.release_tensor(part); };
        Mat m;
        m.type = src.type; m.cols = cols; m.rows = rows; m.words = row_words(src.type, cols);
        if (src.type == GGML_Q8_0) {
            const size_t blocks = size_t(rows) * cols / 32;
            const auto q8 = vk::q8_split(reinterpret_cast<const unsigned char *>(bytes.data), blocks);
            m.d_word = vk::q8_d_word(blocks);
            m.buf = dev_.device_buffer(q8.size());
            dev_.upload(m.buf, 0, q8.data(), q8.size());
            release();
            return m;
        }
        if (src.type == GGML_Q6_K) {
            const size_t blocks = size_t(rows) * cols / 256;
            const auto split = vk::q6k_split(reinterpret_cast<const unsigned char *>(bytes.data), blocks);
            vk::q6k_regions(blocks, m.scales_word, m.d_word);
            m.buf = dev_.device_buffer(split.size());
            dev_.upload(m.buf, 0, split.data(), split.size());
            release();
            return m;
        }
        m.buf = dev_.device_buffer((bytes.size + 3) / 4 * 4);
        dev_.upload(m.buf, 0, bytes.data, bytes.size);
        release();
        return m;
    }
    // router rows (F32) then the shared-expert gate row, one F32 matrix
    Mat router(const std::string & p, uint32_t H) {
        const auto & r = tensor_at(map_.file(), p + "ffn_gate_inp.weight");
        const auto & s = tensor_at(map_.file(), p + "ffn_gate_inp_shexp.weight");
        if (r.type != GGML_F32 || s.type != GGML_F32 || r.ne.at(0) != H || r.ne.at(1) != uint64_t(experts_))
            throw std::invalid_argument("qwen4exp router shape / type: " + p);
        Mat m;
        m.type = GGML_F32; m.cols = H; m.rows = uint32_t(experts_ + 1); m.words = H;
        m.buf = dev_.device_buffer(size_t(m.rows) * H * 4);
        dev_.upload(m.buf, 0, map_.tensor(p + "ffn_gate_inp.weight").data, size_t(experts_) * H * 4);
        dev_.upload(m.buf, size_t(experts_) * H * 4, map_.tensor(p + "ffn_gate_inp_shexp.weight").data, size_t(H) * 4);
        map_.release_tensor(p + "ffn_gate_inp.weight");
        map_.release_tensor(p + "ffn_gate_inp_shexp.weight");
        return m;
    }
    Buffer vector(const std::string & name, size_t n) {
        const auto & t = tensor_at(map_.file(), name);
        size_t count = 1;
        for (auto d : t.ne) count *= size_t(d);
        if (count != n || (t.type != GGML_F32 && t.type != GGML_F16 && t.type != GGML_BF16))
            throw std::invalid_argument("qwen4exp vector shape / type: " + name);
        std::vector<float> v(n);
        dequantize_host(t.type, map_.tensor(name).data, v.data(), int64_t(n));
        Buffer b = dev_.device_buffer(n * 4);
        dev_.upload(b, 0, v.data(), n * 4);
        map_.release_tensor(name);
        return b;
    }
    void ple_layer_init(Layer & L, const std::string & p) {
        const uint32_t H = uint32_t(hidden_), HC = H * uint32_t(hc_), D = uint32_t(cfg_.ple_dim * cfg_.ple.offsets.size());
        L.ple = true;
        L.ple_key = matrix(p + "ple_key.weight", D, HC);
        L.ple_value = matrix(p + "ple_value.weight", D, H);
        L.ple_norm_key = vector(p + "ple_norm_key.weight", HC);
        L.ple_norm_query = vector(p + "ple_norm_query.weight", HC);
        L.ple_norm_conv = vector(p + "ple_norm_conv.weight", HC);
        L.ple_conv = vector(p + "ple_conv1d.weight", size_t(cfg_.ple_kernel) * HC);
        L.ple_ring = dev_.device_buffer(size_t(cfg_.ple_kernel - 1) * cfg_.ple.ngram * HC * 4);
        L.ple_ring_snap = dev_.device_buffer(size_t(cfg_.ple_kernel - 1) * cfg_.ple.ngram * HC * 4);
        L.pgn_snap = dev_.device_buffer(size_t(kBatch) * HC * 4);
    }
    // the slot pools take what the card has left after the resident weights and a reserve
    void plan_slots() {
        const size_t heap = dev_.device_heap(), used = dev_.device_bytes(), reserve = size_t(384) << 20;
        size_t per_expert = 0;
        for (const auto & L : L_) per_expert += L.slot_bytes;
        const size_t left = heap > used + reserve ? heap - used - reserve : 0;
        int slots = int(std::min<size_t>(size_t(experts_), left / std::max<size_t>(per_expert, 1)));
        if (const char * e = std::getenv("TQLLM_VK_EXPERT_SLOTS")) slots = std::min(slots, std::max(topk_, std::atoi(e)));
        if (slots < topk_)
            throw std::runtime_error("not built for this card: " + std::to_string(left >> 20) + " MiB left for experts, a layer needs " +
                                     std::to_string(topk_) + " slots of " + std::to_string(per_expert >> 10) + " KiB (all layers)");
        for (auto & L : L_) {
            L.slots = slots;
            L.pool = dev_.device_buffer(L.slot_bytes * size_t(slots));
            L.slot_of.assign(size_t(experts_), -1);
            L.expert_in.assign(size_t(slots), -1);
            L.stamp.assign(size_t(slots), 0);
            L.freq.assign(size_t(experts_), 0);
        }
    }
    void reset_state() {
        for (auto & L : L_)
            if (!L.attention) { dev_.fill_zero(L.hist); dev_.fill_zero(L.state); }
        if (ple_hist_) ple_hist_->reset();
    }

    // The n-gram table and the routed experts stay in the mapped files and are read on the decode path (n-gram rows every
    // token, a missed expert's three slices at the routing readback). Read them once at load when the RAM holds them, so
    // those reads hit the page cache instead of the disk: without madvise (Windows) a cold table on a hard disk costs
    // 131 ms a token in row faults (RX 6600, Qwen4-35B-A3B UD-IQ4_XS on an HDD; 0.04 ms once cached).
    void warm_host_tables() {
        std::vector<std::pair<const MappedGguf *, std::string>> list;
        if (ngram_) list.push_back({ngram_map_ ? ngram_map_.get() : &map_, "per_layer_token_embd.weight"});
        const char * names[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
        for (int l = 0; l < layers_; ++l)
            for (const char * n : names) {
                const std::string t = "blk." + std::to_string(l) + "." + n;
                if (map_.file().tensors.count(t)) list.push_back({&map_, t});
            }
        size_t want = 0;
        for (const auto & [m, t] : list) want += m->tensor(t).size;
        const size_t avail = os::available_ram_bytes(), keep = size_t(4) << 30;
        if (avail < want + keep) {
            std::cerr << "q4vk: " << (want >> 20) << " MiB of n-gram table and experts left on disk (" << (avail >> 20)
                      << " MiB RAM available); the first tokens read them from the disk\n";
            return;
        }
        const auto t0 = std::chrono::steady_clock::now();
        size_t done = 0;
        for (const auto & [m, t] : list) done += m->warm_tensor(t, 2);
        // then fault every page into this process's mapping once: a cached page still costs a soft fault on first touch
        // through the view (~400 for one expert's 1.6 MB), which put ~1.6 ms a layer on the verify pass's miss copies
        const size_t page = os::page_size();
        std::atomic<size_t> next{0};
        std::vector<std::thread> pool;
        for (int w = 0; w < 4; ++w)
            pool.emplace_back([&] {
                for (size_t i; (i = next.fetch_add(1)) < list.size();) {
                    const auto v = list[i].first->tensor(list[i].second);
                    volatile unsigned char sink = 0;
                    for (size_t at = 0; at < v.size; at += page) sink = sink + static_cast<unsigned char>(v.data[at]);
                }
            });
        for (auto & t : pool) t.join();
        std::cerr << "q4vk: read " << (done >> 20) << " MiB of n-gram table and experts into memory in "
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << " s\n";
    }

    // ---- PLE sorted-LBA parallel NCQ prefetch + host dequant ----
    void advise_ple_rows(const std::vector<int32_t> & rows) const {
#ifdef __linux__
        static const size_t page = size_t(sysconf(_SC_PAGESIZE));
        if (rows.empty() || page == 0) return;
        const size_t rb = ngram_row_bytes_;
        std::vector<int32_t> sorted(rows.begin(), rows.end());
        std::sort(sorted.begin(), sorted.end());
        sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
        for (int32_t r : sorted) {
            const uintptr_t p = reinterpret_cast<uintptr_t>(ngram_bytes_ + rb * size_t(r));
            const uintptr_t base = p & ~(page - 1);
            const size_t len = ((p + rb) - base + page - 1) & ~(page - 1);
            ::madvise(reinterpret_cast<void *>(base), len, MADV_WILLNEED);
        }
#else
        (void) rows;
#endif
    }
    void dequant_ple_rows(const std::vector<int32_t> & rows, float * out) const {
        const size_t rb = ngram_row_bytes_;
        for (size_t h = 0; h < rows.size(); ++h)
            dequantize_host(ngram_->type, ngram_bytes_ + rb * size_t(rows[h]), out + h * ngram_dim_, ngram_dim_);
    }
    void gather_ple_rows(const std::vector<int32_t> & rows, float * out) const {
        if (rows.size() > 1) advise_ple_rows(rows);
        dequant_ple_rows(rows, out);
    }

    // ---- LFU+LRU victim slot picker (never evicts a slot stamped == clock_) ----
    int pick_victim(const Layer & L) const {
        int best = -1;
        uint32_t best_f = UINT32_MAX;
        uint64_t best_t = UINT64_MAX;
        for (int i = 0; i < L.slots; ++i) {
            if (L.stamp[size_t(i)] == clock_) continue;
            const int oe = L.expert_in[size_t(i)];
            if (oe < 0) return i;
            const uint32_t f = L.freq[size_t(oe)];
            const uint64_t t = L.stamp[size_t(i)];
            if (f < best_f || (f == best_f && t < best_t)) { best = i; best_f = f; best_t = t; }
        }
        return best >= 0 ? best : 0;
    }

    // ---- routing (host, between graphs): softmax top-k over the router logits, renormalised; misses uploaded ----
    void route(Layer & L) {
        const float * lg = static_cast<const float *>(rlog_.mapped);
        float mx = lg[0];
        for (int e = 1; e < experts_; ++e) mx = std::max(mx, lg[e]);
        std::vector<int> ids(static_cast<size_t>(experts_));
        std::iota(ids.begin(), ids.end(), 0);
        std::partial_sort(ids.begin(), ids.begin() + topk_, ids.end(), [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
        double sum = 0;
        float w[8];
        for (int k = 0; k < topk_; ++k) sum += (w[k] = std::exp(lg[ids[size_t(k)]] - mx));
        float * wout = static_cast<float *>(L.weights.mapped);
        for (int k = 0; k < 8; ++k) wout[k] = k < topk_ ? float(w[k] / sum) : 0.f;
        wout[8] = lg[experts_];
        uint32_t * table = static_cast<uint32_t *>(L.table.mapped);
        std::vector<vk::Device::CopyOp> copies;
        copies.reserve(24);
        ++clock_;
        // stamp already-resident picks first so no miss can evict another pick of this token
        for (int k = 0; k < topk_; ++k) {
            const int e = ids[size_t(k)];
            if (++L.freq[size_t(e)] > 2048u) for (auto & f : L.freq) f >>= 1;
            const int s = L.slot_of[size_t(e)];
            if (s >= 0) L.stamp[size_t(s)] = clock_;
        }
        const std::string p = "blk." + std::to_string(&L - L_.data()) + ".";
        const char * names[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
        for (int k = 0; k < 8; ++k) {
            const int e = ids[size_t(k < topk_ ? k : 0)];
            int s = L.slot_of[size_t(e)];
            ++picks_;
            if (s >= 0) ++hits_;
            else {
                s = pick_victim(L);
                if (L.expert_in[size_t(s)] >= 0) L.slot_of[size_t(L.expert_in[size_t(s)])] = -1;
                L.expert_in[size_t(s)] = e;
                L.slot_of[size_t(e)] = s;
                for (int i = 0; i < 3; ++i) {
                    const auto b = map_.expert(p + names[i], uint64_t(e));
                    copies.push_back({size_t(s) * L.slot_bytes + L.part[i].at, b.data, L.part[i].bytes});
                }
            }
            L.stamp[size_t(s)] = clock_;
            for (int i = 0; i < 3; ++i) {
                const auto & pt = L.part[i];
                const bool w32 = pt.type == GGML_Q4_K || pt.type == GGML_Q5_K;
                const size_t at = size_t(s) * L.slot_bytes + pt.at;
                table[i * 8 + k] = uint32_t(w32 ? at / 4 : at / 2);
            }
        }
        if (!copies.empty()) dev_.upload_batch(L.pool, copies, false);
    }

    // ---- batch routing (up to K = 16 tokens): deduplicates experts across active tokens into groups ----
    // profile: the CPU expert rows (int8 activations) against the dequantised rows in FP32, one expert of layer 0
    void check_cpu_experts() {
        const cpu::ExpertBank & b = banks_cpu_[0];
        std::mt19937 rng(7);
        std::normal_distribution<float> nd(0.f, 1.f);
        const uint32_t types[3] = {b.gate_type, b.up_type, b.down_type};
        const uint8_t * w[3] = {b.gate, b.up, b.down};
        const int cols[3] = {b.hidden, b.hidden, b.ff};
        for (int m = 0; m < 3; ++m) {
            const size_t nc = size_t(cols[m]);
            std::vector<float> x(nc), row(nc), y(64);
            for (auto & v : x) v = nd(rng);
            cpu::Xq xq;
            cpu::quantize_x(x.data(), cols[m], xq);
            cpu::kq_matvec(types[m], w[m], nullptr, cols[m], xq, 0, 64, y.data());
            const size_t rb = size_t(cpu::kq_row_bytes(types[m], cols[m]));
            double err = 0, mag = 0;
            for (int r = 0; r < 64; ++r) {
                dequantize_host(types[m], w[m] + size_t(r) * rb, row.data(), cols[m]);
                double ref = 0;
                for (int c = 0; c < cols[m]; ++c) ref += double(row[size_t(c)]) * x[size_t(c)];
                err = std::max(err, std::abs(ref - double(y[size_t(r)])));
                mag = std::max(mag, std::abs(ref));
            }
            std::cerr << "q4vk: CPU expert rows (type " << types[m] << ") max error " << err << " of max " << mag << "\n";
        }
    }
    // cpu_blk_ row t = sum over the pairs routed to the CPU (cpu_ids_[t * 8 + k] >= 0) of their weight times that expert of
    // cpu_layer_ on token t's expert input (mix_host_); zero rows when there are none
    void cpu_experts() {
        using clk = std::chrono::steady_clock;
        const auto t0 = clk::now();
        const int H = hidden_, F = eff_;
        float * out = static_cast<float *>(cpu_blk_.mapped);
        std::memset(out, 0, cpu_blk_.bytes);
        if (!cpu_n_) return;
        if (!pool_) {
            // a third of the logical CPUs (4 of a 6-core / 12-thread part): the desktop keeps cores of its own, and workers
            // sleep 300 us after a job instead of spinning through the card's half of every layer
            int threads = std::max(1, std::min(6, int(std::thread::hardware_concurrency()) / 3));
            if (const char * env = std::getenv("TQLLM_VK_THREADS")) {
                const int v = std::atoi(env);
                if (v >= 1 && v <= 64) threads = v;
            }
            pool_ = std::make_unique<cpu::SpinPool>(threads, std::vector<int>{}, 300);
        }
        const cpu::ExpertBank & bank = banks_cpu_[size_t(cpu_layer_ - L_.data())];
        const uint32_t n = cpu_tokens_;
        const int * ids = cpu_ids_;
        const float * xm = static_cast<const float *>(mix_host_.mapped);
        for (uint32_t t = 0; t < n; ++t)
            for (int k = 0; k < 8; ++k)
                if (ids[t * 8 + uint32_t(k)] >= 0) { cpu::quantize_x(xm + size_t(t) * H, H, cpu_xq_[t], 256, false); break; }
        cpu::expert_gate_up_batch(bank, cpu_xq_.data(), ids, int(n), 8, cpu_gu_.data(), *pool_);
        for (int p = 0; p < int(n) * 8; ++p)
            if (ids[p] >= 0) cpu::expert_activation(cpu_gu_.data() + size_t(p) * 2 * F, F, cpu_hq_[size_t(p)]);
        cpu::expert_down_batch(bank, cpu_hq_.data(), ids, int(n), 8, cpu_y_.data(), *pool_);
        for (uint32_t t = 0; t < n; ++t)
            for (int k = 0; k < 8; ++k) {
                const uint32_t p = t * 8 + uint32_t(k);
                if (ids[p] < 0) continue;
                const float w = cpu_w_[p], * y = cpu_y_.data() + size_t(p) * H;
                float * o = out + size_t(t) * H;
                for (int j = 0; j < H; ++j) o[j] += w * y[j];
            }
        cpu_pairs_ += uint64_t(cpu_n_);
        cpu_n_ = 0;
        if (stats_on_) t_cpu_ms_ += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    }
    void route_batch(Layer & L, uint32_t n, uint32_t max_groups, bool cpu_ok = false) {
        const float * rbase = static_cast<const float *>(rlog_.mapped);
        float * wout = static_cast<float *>(L.weights.mapped);
        int picked[kPrefill16][8];
        std::vector<int> ids(static_cast<size_t>(experts_));
        ++clock_;
        for (uint32_t t = 0; t < n; ++t) {
            const float * lg = rbase + size_t(t) * size_t(experts_ + 1);
            float mx = lg[0];
            for (int e = 1; e < experts_; ++e) mx = std::max(mx, lg[e]);
            std::iota(ids.begin(), ids.end(), 0);
            std::partial_sort(ids.begin(), ids.begin() + topk_, ids.end(), [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
            double sum = 0;
            float w[8];
            for (int k = 0; k < topk_; ++k) sum += (w[k] = std::exp(lg[ids[size_t(k)]] - mx));
            float * wt = wout + size_t(t) * 16;
            for (int k = 0; k < 8; ++k) wt[k] = k < topk_ ? float(w[k] / sum) : 0.f;
            wt[8] = lg[experts_];
            for (int k = 0; k < topk_; ++k) {
                const int e = ids[size_t(k)];
                picked[t][k] = e;
                if (++L.freq[size_t(e)] > 2048u) for (auto & f : L.freq) f >>= 1;
                const int s = L.slot_of[size_t(e)];
                if (s >= 0) L.stamp[size_t(s)] = clock_;
            }
        }
        for (uint32_t t = n; t < kPrefill16; ++t) std::memset(wout + size_t(t) * 16, 0, 16 * sizeof(float));
        // misses past the first miss_uploads_ (the most picked this step first) run on the CPU: on_cpu[e]
        std::vector<char> on_cpu;
        int cpu_n = 0;
        if (cpu_ok) {
            std::vector<int> cnt(size_t(experts_), 0), miss;
            for (uint32_t t = 0; t < n; ++t)
                for (int k = 0; k < topk_; ++k) {
                    const int e = picked[t][k];
                    if (L.slot_of[size_t(e)] < 0 && cnt[size_t(e)]++ == 0) miss.push_back(e);
                }
            if (int(miss.size()) > miss_uploads_) {
                std::stable_sort(miss.begin(), miss.end(), [&](int a, int b) {
                    return cnt[size_t(a)] > cnt[size_t(b)] || (cnt[size_t(a)] == cnt[size_t(b)] && L.freq[size_t(a)] > L.freq[size_t(b)]);
                });
                on_cpu.assign(size_t(experts_), 0);
                for (size_t i = size_t(miss_uploads_); i < miss.size(); ++i) on_cpu[size_t(miss[i])] = 1;
            }
        }
        if (cpu_ok) std::fill(std::begin(cpu_ids_), std::end(cpu_ids_), -1);
        // ensure every unique expert in the active tokens is resident in L.pool (or on the CPU)
        std::vector<vk::Device::CopyOp> copies;
        copies.reserve(384);
        const std::string p = "blk." + std::to_string(&L - L_.data()) + ".";
        const char * names[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
        std::vector<int> slot_to_grp(size_t(L.slots), -1);
        int ng = 0;
        struct Grp { int slot; uint32_t cnt; uint32_t tok[kPrefill16]; uint32_t asg[kPrefill16]; };
        Grp gs[128];
        for (uint32_t t = 0; t < n; ++t) {
            for (int k = 0; k < topk_; ++k) {
                const int e = picked[t][k];
                int s = L.slot_of[size_t(e)];
                ++picks_;
                if (s >= 0) ++hits_;
                else if (!on_cpu.empty() && on_cpu[size_t(e)]) {
                    const uint32_t p = t * 8 + uint32_t(k);
                    cpu_ids_[p] = e;
                    cpu_w_[p] = wout[t * 16 + uint32_t(k)];
                    wout[t * 16 + uint32_t(k)] = 0.f;  // the card's moe_sum skips it
                    ++cpu_n;
                    continue;
                } else {
                    s = pick_victim(L);
                    if (L.expert_in[size_t(s)] >= 0) L.slot_of[size_t(L.expert_in[size_t(s)])] = -1;
                    L.expert_in[size_t(s)] = e;
                    L.slot_of[size_t(e)] = s;
                    for (int i = 0; i < 3; ++i) {
                        const auto b = map_.expert(p + names[i], uint64_t(e));
                        copies.push_back({size_t(s) * L.slot_bytes + L.part[i].at, b.data, L.part[i].bytes});
                    }
                }
                L.stamp[size_t(s)] = clock_;
                int gi = slot_to_grp[size_t(s)];
                if (gi < 0) { gi = ng++; slot_to_grp[size_t(s)] = gi; gs[gi] = {s, 0u, {}, {}}; }
                const uint32_t c = gs[gi].cnt++;
                gs[gi].tok[c] = t;
                gs[gi].asg[c] = t * 8u + uint32_t(k);
            }
        }
        if (!copies.empty()) {
            dev_.upload_batch(L.pool, copies, false);
            for (const auto & c : copies) dec_bytes_ += c.bytes;
        }
        if (cpu_ok) { cpu_layer_ = &L; cpu_tokens_ = n; cpu_n_ = cpu_n; }
        uint32_t * gt = static_cast<uint32_t *>(L.grp_table.mapped);
        for (int i = 0; i < 3; ++i) {
            const auto & pt = L.part[i];
            const bool w32 = pt.type == GGML_Q4_K || pt.type == GGML_Q5_K;
            uint32_t * base_g = gt + size_t(i) * kMaxGroups * 36;
            for (int g = 0; g < ng; ++g) {
                uint32_t * row = base_g + size_t(g) * 36;
                const size_t at = size_t(gs[g].slot) * L.slot_bytes + pt.at;
                row[0] = uint32_t(w32 ? at / 4 : at / 2);
                row[1] = gs[g].cnt;
                for (uint32_t j = 0; j < gs[g].cnt; ++j) {
                    row[2 + j] = (i < 2) ? gs[g].tok[j] : gs[g].asg[j];
                    row[18 + j] = gs[g].asg[j];
                }
            }
            for (uint32_t g = uint32_t(ng); g < max_groups; ++g) base_g[size_t(g) * 36 + 1] = 0u;
        }
    }

    // ---- 2-pass resident-first routed experts for B = 32 / 64 prefill ----
    // rows 0 .. B - 1, or with `bank_rows` the first bank_rows[j] rows of each kPrefill-row bank j < B / kPrefill
    void route_and_run_experts_p(Layer & L, uint32_t B, Graph & exp_graph,
                                 const std::function<void(Graph &)> & on_run = {}, const uint32_t * bank_rows = nullptr) {
        using clk = std::chrono::steady_clock;
        const auto tr0 = stats_on_ ? clk::now() : clk::time_point{};
        const float * rbase = static_cast<const float *>(rlog_.mapped);
        float * wout = static_cast<float *>(L.weights.mapped);
        std::vector<int> ids(static_cast<size_t>(experts_));
        std::vector<std::vector<std::pair<uint32_t, uint32_t>>> by_exp(static_cast<size_t>(experts_));
        for (uint32_t t = 0; t < B; ++t) {
            if (bank_rows && t % kPrefill >= bank_rows[t / kPrefill]) { t = (t / kPrefill + 1) * kPrefill - 1; continue; }
            const float * lg = rbase + size_t(t) * size_t(experts_ + 1);
            float mx = lg[0];
            for (int e = 1; e < experts_; ++e) mx = std::max(mx, lg[e]);
            std::iota(ids.begin(), ids.end(), 0);
            std::partial_sort(ids.begin(), ids.begin() + topk_, ids.end(),
                              [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
            double sum = 0;
            float w[8];
            for (int k = 0; k < topk_; ++k) sum += (w[k] = std::exp(lg[ids[size_t(k)]] - mx));
            float * wt = wout + size_t(t) * 16;
            for (int k = 0; k < 8; ++k) wt[k] = k < topk_ ? float(w[k] / sum) : 0.f;
            wt[8] = lg[experts_];
            for (int k = 0; k < topk_; ++k) {
                const int e = ids[size_t(k)];
                by_exp[size_t(e)].push_back({t, t * 8u + uint32_t(k)});
                if (++L.freq[size_t(e)] > 2048u) for (auto & f : L.freq) f >>= 1;
            }
        }
        std::vector<int> res_exps, miss_exps;
        res_exps.reserve(size_t(experts_));
        miss_exps.reserve(size_t(experts_));
        for (int e = 0; e < experts_; ++e) {
            if (by_exp[size_t(e)].empty()) continue;
            if (L.slot_of[size_t(e)] >= 0) res_exps.push_back(e);
            else miss_exps.push_back(e);
        }
        std::sort(miss_exps.begin(), miss_exps.end(), [&](int a, int b) {
            const size_t na = by_exp[size_t(a)].size(), nb = by_exp[size_t(b)].size();
            return na > nb || (na == nb && L.freq[size_t(a)] > L.freq[size_t(b)]);
        });
        const std::string p = "blk." + std::to_string(&L - L_.data()) + ".";
        const char * names[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
        uint64_t pass1_clock = 0;
        auto run_pass = [&](const std::vector<int> & exps, bool is_tail) {
            if (exps.empty()) return;
            const auto tp0 = stats_on_ ? clk::now() : clk::time_point{};
            ++clock_;
            if (!is_tail) pass1_clock = clock_;
            for (int e : exps) {
                const int s = L.slot_of[size_t(e)];
                if (s >= 0) L.stamp[size_t(s)] = clock_;
            }
            std::vector<vk::Device::CopyOp> copies;
            copies.reserve(exps.size() * 3);
            std::vector<int> tail_slots;
            if (is_tail) tail_slots.reserve(exps.size());
            for (int e : exps) {
                int s = L.slot_of[size_t(e)];
                const size_t n_asg = by_exp[size_t(e)].size();
                picks_ += n_asg;
                if (s >= 0) hits_ += n_asg;
                else {
                    s = pick_victim(L);
                    if (L.expert_in[size_t(s)] >= 0) L.slot_of[size_t(L.expert_in[size_t(s)])] = -1;
                    L.expert_in[size_t(s)] = e;
                    L.slot_of[size_t(e)] = s;
                    for (int i = 0; i < 3; ++i) {
                        const auto b = map_.expert(p + names[i], uint64_t(e));
                        copies.push_back({size_t(s) * L.slot_bytes + L.part[i].at, b.data, L.part[i].bytes});
                    }
                }
                L.stamp[size_t(s)] = clock_;
                if (is_tail) tail_slots.push_back(s);
            }
            if (!copies.empty()) {
                // profile: wait for the copy, so the upload and the expert compute time apart
                const auto tu0 = stats_on_ ? clk::now() : clk::time_point{};
                dev_.upload_batch(L.pool, copies, stats_on_);
                if (stats_on_) {
                    pf_upload_ms_ += std::chrono::duration<double, std::milli>(clk::now() - tu0).count();
                    for (const auto & c : copies) pf_bytes_ += c.bytes;
                }
            }
            struct Grp { int slot; uint32_t cnt; uint32_t tok[16]; uint32_t asg[16]; };
            std::vector<Grp> gs;
            gs.reserve(exps.size() + 32);
            for (int e : exps) {
                const int s = L.slot_of[size_t(e)];
                const auto & asgs = by_exp[size_t(e)];
                for (size_t off = 0; off < asgs.size(); off += 16) {
                    const uint32_t cnt = uint32_t(std::min<size_t>(16, asgs.size() - off));
                    Grp g{s, cnt, {}, {}};
                    for (uint32_t j = 0; j < cnt; ++j) {
                        g.tok[j] = asgs[off + j].first;
                        g.asg[j] = asgs[off + j].second;
                    }
                    gs.push_back(g);
                }
            }
            uint32_t * gt = static_cast<uint32_t *>(L.grp_table.mapped);
            const uint32_t ng = uint32_t(gs.size());
            if (ng > group_cap(B)) throw std::runtime_error("qwen4exp prefill: expert groups exceeded the pass's capacity");
            for (int i = 0; i < 3; ++i) {
                const auto & pt = L.part[i];
                const bool w32 = pt.type == GGML_Q4_K || pt.type == GGML_Q5_K;
                uint32_t * base_g = gt + size_t(i) * kMaxGroups * 36;
                for (uint32_t g = 0; g < ng; ++g) {
                    uint32_t * row = base_g + size_t(g) * 36;
                    const size_t at = size_t(gs[g].slot) * L.slot_bytes + pt.at;
                    row[0] = uint32_t(w32 ? at / 4 : at / 2);
                    row[1] = gs[g].cnt;
                    for (uint32_t j = 0; j < gs[g].cnt; ++j) {
                        row[2 + j] = (i < 2) ? gs[g].tok[j] : gs[g].asg[j];
                        row[18 + j] = gs[g].asg[j];
                    }
                }
                for (uint32_t g = ng; g < kMaxGroups; ++g) base_g[size_t(g) * 36 + 1] = 0u;
            }
            const auto tg0 = stats_on_ ? clk::now() : clk::time_point{};
            if (stats_on_) t_route_ms_ += std::chrono::duration<double, std::milli>(tg0 - tp0).count();
            exp_graph.run();
            if (on_run) on_run(exp_graph);
            if (stats_on_) {
                const double ms = std::chrono::duration<double, std::milli>(clk::now() - tg0).count();
                t_gpu_ms_ += ms;
                pf_exp_ms_ += ms;
                ++pf_passes_;
            }
            if (is_tail && pass1_clock > 0) {
                for (int s : tail_slots) L.stamp[size_t(s)] = pass1_clock - 1;
            }
        };
        if (stats_on_) t_route_ms_ += std::chrono::duration<double, std::milli>(clk::now() - tr0).count();
        const size_t cap = size_t(L.slots);
        std::vector<int> pass1 = res_exps;
        size_t take_miss = 0;
        if (pass1.size() < cap) {
            take_miss = std::min(miss_exps.size(), cap - pass1.size());
            pass1.insert(pass1.end(), miss_exps.begin(), miss_exps.begin() + ptrdiff_t(take_miss));
        }
        run_pass(pass1, false);
        const size_t tail_cap = std::max<size_t>(16, cap / 4);
        for (size_t off = take_miss; off < miss_exps.size(); off += tail_cap) {
            const size_t end = std::min(miss_exps.size(), off + tail_cap);
            run_pass(std::vector<int>(miss_exps.begin() + ptrdiff_t(off), miss_exps.begin() + ptrdiff_t(end)), true);
        }
    }

    // ---- recording ----
    void matvec(Graph & g, const Mat & m, const Arg & in, const Arg & out, bool accumulate) {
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
    uint32_t quant_act(Graph & g, const Arg & in, uint32_t cols, uint32_t rows = kBatch) {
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
    void matvec_b8(Graph & g, const Mat & m, const Arg & in, const Arg & out, bool accumulate) {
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
    void matvec_batch(Graph & g, const Mat & m, const Buffer & in, const Buffer & out, bool accumulate, uint32_t B) {
        if (B == kBatch) { matvec_b8(g, m, in, out, accumulate); return; }
        const uint32_t acc = accumulate ? 1u : 0u;
        auto groups2 = [](uint32_t groups, uint32_t & gx, uint32_t & gy) { gx = groups <= 65535 ? groups : 32768; gy = (groups + gx - 1) / gx; };
        uint32_t gx, gy;
        if (B >= kPrefill64) {
            // Small-row matrices (< 128: ba 64, hc 4..36) and F32/BF16 <= 256 (router 256): use b16 (grid.z = B/16)
            // or mms (32x4) for full 36-CU saturation. Medium rows (128..2048: sh_gate, sh_up, k, v, out, o, sh_down)
            // use gemm64 (128x64, 4x fewer weight reads than b16 and 32-64 WGs across parallel ops); large rows (> 2048)
            // use gemm (128x128, peak 3.7 TFLOP/s).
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
            if (dev_.int_dot() && (m.type == GGML_Q8_0 || m.type == GGML_Q4_K || m.type == GGML_Q5_K) && m.rows >= 128 &&
                m.cols % 32 == 0 && m.cols <= kXqCols && B <= kXqTok) {
                // gemmq.comp: packed int8 dot products on activations quantized once (q8act.comp)
                const uint32_t slot = quant_act(g, in, m.cols, B);
                const uint32_t push[7] = {m.cols, m.rows, m.words, B, acc, m.scales_word, m.d_word};
                const std::string sfx = m.type == GGML_Q8_0 ? "q8s" : mat_suffix(m.type);
                const bool use_g128 = (B >= kPrefill128) && (m.rows > 2048 || (B >= kPrefill && m.rows >= 2048));
                g.label(" " + std::to_string(m.cols) + "x" + std::to_string(m.rows));
                g.dispatch(dev_.pipeline((use_g128 ? "gemmq_" : "gemmq64_") + sfx), {m.buf, xq_codes(xq_, slot, B, m.cols), out, xq_scales(xq_, slot, B, m.cols)},
                           push, sizeof(push), (m.rows + 127) / 128, (B + (use_g128 ? 127 : 63)) / (use_g128 ? 128 : 64));
                auto & s = xq_slots_[slot];
                s.disp = g.dispatches(); s.barriers = g.barriers();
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
    // the 8 picks of one expert matrix (i: gate, up, down) from the slot pool
    void experts(Graph & g, Layer & L, int i, const Buffer & in, const Buffer & out, uint32_t x_stride) {
        const auto & pt = L.part[i];
        const uint32_t push[5] = {pt.cols, pt.rows, row_words(pt.type, pt.cols), 0u, x_stride};
        g.dispatch(dev_.pipeline("mvx_" + expert_suffix(pt.type)), {L.pool, in, out, tables_, Arg(L.table, size_t(i) * 32, 32)}, push,
                   sizeof(push), pt.rows, 1, uint32_t(topk_));
    }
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
    void q4op(Graph & g, const char * name, std::vector<Arg> args, uint32_t h, uint32_t c, uint32_t n, uint32_t groups, uint32_t gy = 1) {
        struct { uint32_t h, c, n; float eps; } push{h, c, n, eps_};
        g.dispatch(dev_.pipeline(std::string("q4_") + name), args, &push, sizeof(push), groups, gy);
    }
    void norm(Graph & g, const Buffer & in, const Buffer & out, const Buffer & w, uint32_t n, uint32_t segments, uint32_t in_stride,
              uint32_t out_stride, uint32_t mode, float eps, float scale, size_t in_off = 0, uint32_t gy = 1, uint32_t tok_in = 0, uint32_t tok_out = 0) {
        struct { uint32_t n, in_stride, out_stride, mode; float eps, scale; uint32_t tok_in, tok_out; } push{
            n, in_stride, out_stride, mode, eps, scale, tok_in, tok_out};
        g.dispatch(dev_.pipeline("norm"), {Arg(in, in_off * 4, 0), Arg(out, in_off * 4, 0), w}, &push, sizeof(push), segments, gy);
    }
    // cos / sin of position p, pair i at [p][i]: the FP64 angle p / theta^(2i / rot) rounded to FP32 (CUDA fn_rope_table_k)
    void rope_table() {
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
    void rope(Graph & g, const Buffer & x, uint32_t heads, uint32_t stride) {
        struct { uint32_t heads, stride, rot; float log2_theta; } push{heads, stride, uint32_t(rot_), std::log2(theta_)};
        g.dispatch(dev_.pipeline("rope_tab"), {x, step_in_, rtab_}, &push, sizeof(push), (heads * rot_ / 2 + 63) / 64);
    }
    void rope_batch(Graph & g, const Buffer & x, uint32_t heads, uint32_t stride, uint32_t token_stride, uint32_t B) {
        struct { uint32_t heads, stride, rot; float log2_theta; uint32_t n, token_stride; } push{
            heads, stride, uint32_t(rot_), std::log2(theta_), B, token_stride};
        g.dispatch(dev_.pipeline("rope_batch_tab"), {x, step_in_, rtab_}, &push, sizeof(push), (heads * rot_ / 2 + 63) / 64, B);
    }
    // hc norm of the residual with `gamma`, then down + inject, silu(low / C), up, sigmoid mix into mix_ (inject left in hy_)
    void hc_in(Graph & g, const Buffer & gamma, const Mat & di, const Mat & up, bool inject) {
        const uint32_t H = uint32_t(hidden_), C = uint32_t(hc_), low = uint32_t(low_);
        q4op(g, "hc_norm", {res_, gamma, nrm_}, H, C, 0, C); g.barrier();
        matvec(g, di, nrm_, hy_, false); g.barrier();
        q4op(g, "hc_low", {hy_, hl_in_}, inject ? (low + C) : low, C, low, (low + 255) / 256); g.barrier();
        matvec(g, up, hl_in_, hl_, false); g.barrier();
        q4op(g, "hc_mix", {nrm_, hl_, mix_}, H, C, 0, (H + 255) / 256); g.barrier();
    }
    void hc_in_batch(Graph & g, const Buffer & gamma, const Mat & di, const Mat & up, bool inject, uint32_t B) {
        const uint32_t H = uint32_t(hidden_), C = uint32_t(hc_), low = uint32_t(low_);
        q4op(g, "hc_norm", {res_, gamma, nrm_}, H, C, 0, C, B); g.barrier();
        matvec_batch(g, di, nrm_, hy_, false, B); g.barrier();
        q4op(g, "hc_low", {hy_, hl_in_}, inject ? (low + C) : low, C, low, (low + 255) / 256, B); g.barrier();
        matvec_batch(g, up, hl_in_, hl_, false, B); g.barrier();
        q4op(g, "hc_mix", {nrm_, hl_, mix_}, H, C, 0, (H + 255) / 256, B); g.barrier();
    }
    void hc_out(Graph & g, uint32_t gy = 1) {
        const uint32_t H = uint32_t(hidden_), C = uint32_t(hc_), low = uint32_t(low_);
        q4op(g, "hc_combine", {res_, blk_, Arg(hy_, size_t(low) * 4, 0)}, H, C, low + C, (H * C + 255) / 256, gy); g.barrier();
    }
    // QSA selection of n queries at step positions pos .. pos + n - 1 (ikb_ / iqb_ projected): the indexer keys stored
    // and the blocks they complete pooled, the queries normed + rotated, block scores, top-k blocks into isel_
    void qsa_select(Graph & g, Layer & L, uint32_t n) {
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
    void attention(Graph & g, Layer & L) {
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
    void gdn(Graph & g, Layer & L) {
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
    void attention_batch(Graph & g, Layer & L, uint32_t B) {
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
    void gdn_batch(Graph & g, Layer & L, uint32_t B, bool save_snap) {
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
    void ple_batch(Graph & g, Layer & L, uint32_t B, bool save_snap) {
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
    void ple(Graph & g, Layer & L) {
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
    // graph l: the routed experts of layer l - 1 (l > 0), then layer l up to its router; graph `layers_`: the head
    std::unique_ptr<Graph> record(int l, bool profile_gpu = false) {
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
    // part 0: the whole layer graph; 1: only the previous layer's routed experts and their sum (into blk_); 2: the rest,
    // after adding the CPU's experts (cpu_blk_)
    std::unique_ptr<Graph> record_batch(int l, uint32_t B, bool save_snap, bool stamp = false, int part = 0) {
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
    void step_batch(const uint32_t * tokens, uint32_t n, uint32_t pos0, uint32_t B, bool sample, bool save_snap, uint32_t * out_ids) {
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
    std::unique_ptr<Graph> record_p_layer(int l, uint32_t B, bool stamp = false) {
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
    std::unique_ptr<Graph> record_p_exp(int l, uint32_t B, bool stamp = false) {
        auto g = std::make_unique<Graph>(dev_);
        if (stamp) g->profile();
        const uint32_t H = uint32_t(hidden_);
        Layer & L = L_[size_t(l)];
        experts_batch(*g, L, 0, mix_, eg_, H, B, group_cap(B)); g->parallel();
        experts_batch(*g, L, 1, mix_, eu_, H, B, group_cap(B));
        g->barrier();
        // a 2D grid past 65535 workgroups (a dispatch's limit): 1024 tokens x 8 x 512 is 65536
        const uint32_t n = uint32_t(B * 8 * eff_), groups = (n + 63) / 64;
        const uint32_t gx = groups <= 65535 ? groups : 32768, gy = (groups + gx - 1) / gx;
        g->dispatch(dev_.pipeline("silu_mul"), {eg_, eu_}, &n, 4, gx, gy);
        g->barrier();
        experts_batch(*g, L, 2, eg_, ey_, uint32_t(eff_), B, group_cap(B));
        g->finish();
        return g;
    }
    void step_prefill_gemm(const uint32_t * tokens, uint32_t B, uint32_t pos0) {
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
    std::vector<std::unique_ptr<Graph>> & bank_layers(uint32_t j, uint32_t rows) {
        auto & gl = bank_layer_[j][rows];
        if (gl.empty()) with_bank(int(j), [&] { for (int l = 0; l < layers_; ++l) gl.push_back(record_p_layer(l, rows)); });
        return gl;
    }
    std::vector<std::unique_ptr<Graph>> & bank_experts(uint32_t banks) {
        auto & ge = bank_exp_[banks];
        if (ge.empty()) with_bank(-1, [&] { for (int l = 0; l + 1 < layers_; ++l) ge.push_back(record_p_exp(l, banks * kPrefill)); });
        return ge;
    }
    // the layer-major prefill's graphs for whole chunks, at load: recording them is seconds the first prompt would wait
    void record_bank_graphs() {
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
    // banks chunks of rows[j] (kPrefill, kPrefill128 or kPrefill64) prompt tokens at pos0, layer by layer: each layer runs
    // over every chunk, then its experts once over all of them, so a missed expert is uploaded once per layer for the lot
    // instead of once per chunk. Chunk j sits at row j * kPrefill of the banked buffers. The same kernels on the same rows
    // as step_prefill_gemm, only the expert passes group the rows of several chunks.
    void step_prefill_banks(const uint32_t * tokens, const uint32_t * rows, uint32_t banks, uint32_t pos0) {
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
                if (L_[size_t(l)].ple) dequant_ple_rows(ple_rows[j], static_cast<float *>(ple_in_.mapped));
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
    // the first chunks of kPrefill, then at most one of kPrefill128 and one of kPrefill64 tokens of t[0 .. n - 1] at pos,
    // up to kBanks of them at a time layer-major (one: step_prefill_gemm); returns the tokens done
    size_t prefill_chunks(const uint32_t * t, size_t n, uint32_t pos) {
        std::vector<uint32_t> rows;
        size_t left = n;
        for (; left >= kPrefill; left -= kPrefill) rows.push_back(kPrefill);
        for (uint32_t c : {kPrefill128, kPrefill64})
            if (left >= c) { rows.push_back(c); left -= c; }
        size_t done = 0;
        for (size_t b = 0; b < rows.size();) {
            const uint32_t nb = banked_prefill_ ? uint32_t(std::min<size_t>(kBanks, rows.size() - b)) : 1u;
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
};
}  // namespace

bool vulkan_qwen4_supported(const std::filesystem::path & model) {
    try {
        if (model.extension() != ".gguf") return false;
        return gguf_open(model.string(), GgufDialect::Metadata).str("general.architecture") == "qwen4exp";
    } catch (const std::exception &) {
        return false;
    }
}
std::unique_ptr<Engine> make_vulkan_qwen4_engine(const std::string & weights, const std::string &, uint32_t context, int slots,
                                                 const EngineOptions & options) {
    if (slots > 1) throw std::invalid_argument("not built for Vulkan: qwen4exp serves one slot");
    return std::make_unique<VulkanQwen4>(weights, context, options.draft_model, !options.prompt_cache_set || options.prompt_cache);
}
std::vector<float> vulkan_qwen4_last_logits(Engine & engine) { return dynamic_cast<VulkanQwen4 &>(engine).last_logits(); }
double vulkan_qwen4_hit_rate(Engine & engine) { return dynamic_cast<VulkanQwen4 &>(engine).hit_rate(); }
std::string vulkan_qwen4_profile(Engine & engine, uint32_t token, uint32_t pos) { return dynamic_cast<VulkanQwen4 &>(engine).profile(token, pos); }
std::string vulkan_qwen4_profile_b8(Engine & engine, const std::vector<uint32_t> & tokens, uint32_t pos) { return dynamic_cast<VulkanQwen4 &>(engine).profile_b8(tokens, pos); }
std::string vulkan_qwen4_profile_v8(Engine & engine, const std::vector<uint32_t> & tokens, uint32_t pos) { return dynamic_cast<VulkanQwen4 &>(engine).profile_v8(tokens, pos); }
}  // namespace tqllm

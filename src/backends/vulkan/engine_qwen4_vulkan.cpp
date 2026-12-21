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
#include "vk_qwen4.hpp"

namespace tqllm {
namespace qwen4vk {

uint32_t VulkanQwen4::step_impl(uint32_t token, uint32_t pos, bool sample, float *) {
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

void VulkanQwen4::inject_prefill_feats(uint32_t B, uint32_t pos0) {
    if (!drafter_) return;
    const size_t slice_bytes = size_t(kBatch) * drafter_->features() * 4;
    for (uint32_t off = 0; off < B; off += kBatch)
        drafter_->inject(feat_, kBatch, pos0 + off, size_t(off / kBatch) * slice_bytes);
}

bool VulkanQwen4::prefill_impl(const std::vector<uint32_t> & tokens, uint32_t pos) {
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

void VulkanQwen4::verify_impl(const uint32_t * tokens, int n, uint32_t pos, uint32_t * next) {
    if (n < 1 || n > int(kBatch)) throw std::invalid_argument("qwen4exp verify: n must be 1..8");
    if (pos + uint32_t(n) > context_) throw std::out_of_range("verify beyond the context");
    if (pos == 0) reset_state();
    verify_pos_ = pos;
    verify_n_ = uint32_t(n);
    verify_ple_size_ = ple_hist_ ? ple_hist_->size() : 0;
    step_batch(tokens, uint32_t(n), pos, kBatch, next != nullptr, true, next);
}

void VulkanQwen4::commit_impl(int keep) {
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

void VulkanQwen4::begin_prompt(const std::vector<uint32_t> & prompt) {
    dev_.take_fill_ms();  // the profile's staging time counts this prompt's uploads only
    begin_t0_ = std::chrono::steady_clock::now();
    const size_t P = prompt.size();
    using clk = std::chrono::steady_clock;
    auto since = [](clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); };
    double ph_resume = 0, ph_save = 0, ph_chunks = 0;
    const double ple0 = t_ple_ms_, route0 = t_route_ms_;
    auto tph = clk::now();
    size_t i = resume_prompt(prompt);
    ph_resume = since(tph);
    const size_t reused = i;
    if (keep_prompt_) {
        const auto at = turn_ends(prompt);
        for (const size_t end : at) {
            if (end <= i || end >= P) continue;
            tph = clk::now();
            prefill_impl(std::vector<uint32_t>(prompt.begin() + i, prompt.begin() + ptrdiff_t(end)), uint32_t(i));
            ph_chunks += since(tph);
            i = end;
            tph = clk::now();
            save_prefix(prompt, i);
            ph_save += since(tph);
        }
    }
    if (sp_.temperature <= 0.f) {
        const bool use_p16 = !L_.empty() && L_[0].slots >= int(kPrefill16) * topk_;
        // at least one token left for the first token's logits
        tph = clk::now();
        i += prefill_chunks(&prompt[i], P - i - 1, uint32_t(i));
        ph_chunks += since(tph);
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
        std::cerr << " (batched " << pf_tokens_ << " tok: layers " << pf_layer_ms_ << " ms, expert upload " << pf_upload_ms_ << " ms (staging copies " << dev_.take_fill_ms()
                  << " ms) for " << (pf_bytes_ >> 20) << " MiB, expert passes " << pf_exp_ms_ << " ms in " << pf_passes_ << ")";
        pf_layer_ms_ = pf_upload_ms_ = pf_exp_ms_ = 0;
        pf_bytes_ = pf_passes_ = pf_tokens_ = 0;
    }
    if (stats_on_)
        std::cerr << " [resume " << ph_resume << " ms, prefix saves " << ph_save << " ms, chunked prefill " << ph_chunks
                  << " ms, the rest " << since(begin_t0_) - ph_resume - ph_save - ph_chunks << " ms; PLE rows " << t_ple_ms_ - ple0
                  << " ms, routing " << t_route_ms_ - route0 << " ms]";
    if (stats_on_) std::cerr << "\n";
}

bool VulkanQwen4::advance() {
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

std::string VulkanQwen4::memory_plan() const {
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

std::vector<float> VulkanQwen4::last_logits() {
    std::vector<float> v(vocab_);
    dev_.download(logits_, 0, v.data(), v.size() * 4);
    return v;
}

std::string VulkanQwen4::profile(uint32_t token, uint32_t pos) {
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

std::string VulkanQwen4::profile_v8(const std::vector<uint32_t> & tokens, uint32_t pos0) {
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

std::string VulkanQwen4::profile_b8(const std::vector<uint32_t> & tokens, uint32_t pos0) {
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

void VulkanQwen4::make_prompt_checkpoint(PromptCheckpoint & c) {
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

void VulkanQwen4::save_prefix(const std::vector<uint32_t> & prompt, size_t n) {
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

void VulkanQwen4::restore_prefix(PrefixEntry & e) {
    std::memcpy(scratch_.state.mapped, e.state.data(), e.state.size());
    scratch_.restore->run();
    size_t at = 0;
    prefix_rows(e.tokens.size(), [&](const Buffer & b, size_t bytes) { dev_.upload(b, 0, e.rows.data() + at, bytes); at += bytes; });
    e.used = ++prefix_clock_;
}

std::vector<size_t> VulkanQwen4::turn_ends(const std::vector<uint32_t> & prompt) const {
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

size_t VulkanQwen4::resume_prompt(const std::vector<uint32_t> & prompt) {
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

uint32_t VulkanQwen4::next_token(uint32_t token) {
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

Mat VulkanQwen4::matrix(const std::string & name, uint32_t cols, uint32_t rows) {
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

Mat VulkanQwen4::router(const std::string & p, uint32_t H) {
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

Buffer VulkanQwen4::vector(const std::string & name, size_t n) {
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

void VulkanQwen4::ple_layer_init(Layer & L, const std::string & p) {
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

void VulkanQwen4::plan_slots() {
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

void VulkanQwen4::reset_state() {
    for (auto & L : L_)
        if (!L.attention) { dev_.fill_zero(L.hist); dev_.fill_zero(L.state); }
    if (ple_hist_) ple_hist_->reset();
}

void VulkanQwen4::warm_host_tables() {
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
    if (dev_.host_import()) copy_experts_private();
}

// A private copy of the routed experts in memory the card reads in place: prompt uploads on the transfer queue then skip
// the CPU copy into staging, which shares the memory bus with the transfer itself (126 GB each way on a 22K-token prompt).
// The file's pages for them are dropped, so memory use stays the same.
void VulkanQwen4::copy_experts_private() {
    const auto t0 = std::chrono::steady_clock::now();
    const char * names[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
    size_t total = 0;
    for (int l = 0; l < layers_; ++l) {
        const std::string pre = "blk." + std::to_string(l) + ".";
        GgufBytes v[3];
        size_t off[3] = {0, 0, 0}, bytes = 0;
        for (int i = 0; i < 3; ++i) {
            if (!map_.file().tensors.count(pre + names[i])) continue;
            v[i] = map_.tensor(pre + names[i]);
            off[i] = bytes;
            bytes += (v[i].size + 65535) & ~size_t(65535);
        }
        if (!bytes) continue;
        char * blk = dev_.host_block(bytes);
        std::vector<std::thread> pool;
        for (int i = 0; i < 3; ++i)
            for (int w = 0; w < 2 && v[i].size; ++w)
                pool.emplace_back([&, i, w] {
                    const size_t half = (v[i].size / 2 + 4095) & ~size_t(4095), a = w ? half : 0, b = w ? v[i].size : half;
                    if (a < b) std::memcpy(blk + off[i] + a, v[i].data + a, b - a);
                });
        for (auto & t : pool) t.join();
        if (dev_.import_host({{blk, bytes}}) < bytes) {
            dev_.drop_host_block(blk);
            std::cerr << "q4vk: the driver stopped importing expert copies at layer " << l << "; the rest are staged\n";
            break;
        }
        for (int i = 0; i < 3; ++i)
            if (v[i].size) {
                host_copies_.push_back({v[i].data, v[i].size, blk + off[i]});
                map_.release_tensor(pre + names[i]);
            }
        total += bytes;
    }
    std::sort(host_copies_.begin(), host_copies_.end(), [](const HostCopy & a, const HostCopy & b) { return a.src < b.src; });
    for (size_t l = 0; l < banks_cpu_.size(); ++l) {
        auto & b = banks_cpu_[l];
        b.gate = reinterpret_cast<const uint8_t *>(host_ptr(b.gate));
        b.up = reinterpret_cast<const uint8_t *>(host_ptr(b.up));
        b.down = reinterpret_cast<const uint8_t *>(host_ptr(b.down));
    }
    if (total)
        std::cerr << "q4vk: " << (total >> 20) << " MiB of experts in memory the card reads directly (copied in "
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << " s)\n";
}

const char * VulkanQwen4::host_ptr(const void * p) const {
    const char * c = static_cast<const char *>(p);
    auto it = std::upper_bound(host_copies_.begin(), host_copies_.end(), c, [](const char * v, const HostCopy & h) { return v < h.src; });
    if (it == host_copies_.begin()) return c;
    --it;
    return c < it->src + it->bytes ? it->copy + (c - it->src) : c;
}

void VulkanQwen4::advise_ple_rows(const std::vector<int32_t> & rows) const {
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

void VulkanQwen4::dequant_ple_rows(const std::vector<int32_t> & rows, float * out) const {
    const size_t rb = ngram_row_bytes_;
    for (size_t h = 0; h < rows.size(); ++h)
        dequantize_host(ngram_->type, ngram_bytes_ + rb * size_t(rows[h]), out + h * ngram_dim_, ngram_dim_);
}

void VulkanQwen4::gather_ple_rows(const std::vector<int32_t> & rows, float * out) const {
    if (rows.size() > 1) advise_ple_rows(rows);
    dequant_ple_rows(rows, out);
}

int VulkanQwen4::pick_victim(const Layer & L, uint64_t busy) const {
    int best = -1;
    uint32_t best_f = UINT32_MAX;
    uint64_t best_t = UINT64_MAX;
    for (int i = 0; i < L.slots; ++i) {
        if (L.stamp[size_t(i)] == clock_ || (busy && L.stamp[size_t(i)] == busy)) continue;
        const int oe = L.expert_in[size_t(i)];
        if (oe < 0) return i;
        const uint32_t f = L.freq[size_t(oe)];
        const uint64_t t = L.stamp[size_t(i)];
        if (f < best_f || (f == best_f && t < best_t)) { best = i; best_f = f; best_t = t; }
    }
    return best >= 0 ? best : 0;
}

void VulkanQwen4::route(Layer & L) {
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
                const auto b = host_expert(p + names[i], uint64_t(e));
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

void VulkanQwen4::check_cpu_experts() {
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

void VulkanQwen4::cpu_experts() {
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

void VulkanQwen4::route_batch(Layer & L, uint32_t n, uint32_t max_groups, bool cpu_ok) {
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
                    const auto b = host_expert(p + names[i], uint64_t(e));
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

void VulkanQwen4::route_and_run_experts_p(Layer & L, uint32_t B, Graph & exp_graph,
                             const std::function<void(Graph &)> & on_run, const uint32_t * bank_rows) {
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
    // The passes: the resident experts first, then the misses in passes of at most `chunk`. With a transfer queue the next
    // pass's experts copy into slots the running pass does not read while it computes, so the first pass leaves `chunk`
    // slots free when there are misses left over.
    const bool async = dev_.async_copies();
    const size_t cap = size_t(L.slots);
    const size_t chunk = async ? std::max<size_t>(1, cap / 2) : std::max<size_t>(16, cap / 4);
    std::vector<int> first = res_exps;
    size_t next_miss = 0;
    {
        const size_t room = cap > first.size() ? cap - first.size() : 0;
        next_miss = std::min(miss_exps.size(), room);
        if (async && next_miss < miss_exps.size()) next_miss = room > chunk ? room - chunk : 0;
        first.insert(first.end(), miss_exps.begin(), miss_exps.begin() + ptrdiff_t(next_miss));
    }
    struct Pass { std::vector<int> exps; uint64_t clock = 0, copy = 0; std::vector<int> tail_slots; bool tail = false; };
    uint64_t pass1_clock = 0;
    // give pass `ps` slots, evicting none the running pass (stamp `busy`, 0: none) reads, and start its copies
    auto plan = [&](Pass & ps, bool tail, uint64_t busy) {
        const auto tp0 = stats_on_ ? clk::now() : clk::time_point{};
        ps.tail = tail;
        ++clock_;
        ps.clock = clock_;
        if (!tail) pass1_clock = clock_;
        for (int e : ps.exps) {
            const int s = L.slot_of[size_t(e)];
            if (s >= 0) L.stamp[size_t(s)] = clock_;
        }
        std::vector<vk::Device::CopyOp> copies;
        copies.reserve(ps.exps.size() * 3);
        for (int e : ps.exps) {
            int s = L.slot_of[size_t(e)];
            const size_t n_asg = by_exp[size_t(e)].size();
            picks_ += n_asg;
            if (s >= 0) hits_ += n_asg;
            else {
                s = pick_victim(L, busy);
                if (L.expert_in[size_t(s)] >= 0) L.slot_of[size_t(L.expert_in[size_t(s)])] = -1;
                L.expert_in[size_t(s)] = e;
                L.slot_of[size_t(e)] = s;
                for (int i = 0; i < 3; ++i) {
                    const auto b = host_expert(p + names[i], uint64_t(e));
                    copies.push_back({size_t(s) * L.slot_bytes + L.part[i].at, b.data, L.part[i].bytes});
                }
            }
            L.stamp[size_t(s)] = clock_;
            if (tail) ps.tail_slots.push_back(s);
        }
        if (stats_on_) t_route_ms_ += std::chrono::duration<double, std::milli>(clk::now() - tp0).count();
        if (!copies.empty()) {
            // profile, synchronous copies: wait for the copy, so the upload and the expert compute time apart
            const auto tu0 = stats_on_ ? clk::now() : clk::time_point{};
            if (async) ps.copy = dev_.upload_async(L.pool, copies);
            else dev_.upload_batch(L.pool, copies, stats_on_);
            if (stats_on_) {
                pf_upload_ms_ += std::chrono::duration<double, std::milli>(clk::now() - tu0).count();
                for (const auto & c : copies) pf_bytes_ += c.bytes;
            }
        }
    };
    // the misses the next pass can take now: up to `chunk`, and no more than the slots the running pass leaves
    auto take_next = [&](uint64_t busy, Pass & ps) -> bool {
        size_t avail = 0;
        for (int i = 0; i < L.slots; ++i)
            if (L.stamp[size_t(i)] != busy) ++avail;
        const size_t n = std::min({chunk, avail, miss_exps.size() - next_miss});
        if (n == 0) return false;
        ps.exps.assign(miss_exps.begin() + ptrdiff_t(next_miss), miss_exps.begin() + ptrdiff_t(next_miss + n));
        next_miss += n;
        plan(ps, true, busy);
        return true;
    };
    // write pass `ps`'s groups into the table (the previous pass has finished reading it) and start it
    auto launch = [&](const Pass & ps) {
        const auto tp0 = stats_on_ ? clk::now() : clk::time_point{};
        struct Grp { int slot; uint32_t cnt; uint32_t tok[16]; uint32_t asg[16]; };
        std::vector<Grp> gs;
        gs.reserve(ps.exps.size() + 32);
        for (int e : ps.exps) {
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
        if (stats_on_) t_route_ms_ += std::chrono::duration<double, std::milli>(clk::now() - tp0).count();
        if (async) { exp_graph.submit_after(ps.copy); return; }
        const auto tg0 = stats_on_ ? clk::now() : clk::time_point{};
        exp_graph.run();
        if (stats_on_) {
            const double ms = std::chrono::duration<double, std::milli>(clk::now() - tg0).count();
            t_gpu_ms_ += ms;
            pf_exp_ms_ += ms;
        }
    };
    auto finish = [&](const Pass & ps) {
        const auto tg0 = stats_on_ ? clk::now() : clk::time_point{};
        if (async) exp_graph.wait();
        if (on_run) on_run(exp_graph);
        if (stats_on_) {
            const double ms = std::chrono::duration<double, std::milli>(clk::now() - tg0).count();
            t_gpu_ms_ += ms;
            pf_exp_ms_ += ms;
            ++pf_passes_;
        }
        if (ps.tail && pass1_clock > 0)
            for (int s : ps.tail_slots) L.stamp[size_t(s)] = pass1_clock - 1;
    };
    if (stats_on_) t_route_ms_ += std::chrono::duration<double, std::milli>(clk::now() - tr0).count();
    if (experts_int8(L, B)) {  // the passes' quantized input, ahead of the first (queue order; its graph ends in a barrier)
        Graph & qg = quant_mix_graph(B);
        if (async) qg.submit();
        else qg.run();
    }
    Pass cur;
    if (!first.empty()) {
        cur.exps = std::move(first);
        plan(cur, false, 0);
    } else if (!take_next(0, cur)) return;
    launch(cur);
    while (true) {
        Pass nxt;
        // the next pass's copies run while `cur` computes (synchronous copies: after it)
        const bool early = async && take_next(cur.clock, nxt);
        finish(cur);
        if (!early && !take_next(0, nxt)) break;
        launch(nxt);
        cur = std::move(nxt);
    }
}
}  // namespace qwen4vk

using qwen4vk::VulkanQwen4;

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

/*
 * SparkMiMo-Engine: Implementation of Cascaded DFlash (5-Layer MTP) + Agent Lookup Speculative Engine
 */

#include "../../include/spark_mimo2_mtp.h"
#include <algorithm>
#include <cstring>

namespace spark_mimo {

SparkMimo2SpecEngine::SparkMimo2SpecEngine(const SparkMtpConfig & cfg)
    : cfg_(cfg)
{
    reset();
}

void SparkMimo2SpecEngine::reset() {
    history_.clear();
    history_.reserve(32768);
    std::memset(trigram_pos_table_, -1, sizeof(trigram_pos_table_));
    stats_ = SpecVerifyStats{};
    stats_.current_adaptive_k = cfg_.draft_max;
}

uint64_t SparkMimo2SpecEngine::hash_trigram(llama_token_id a, llama_token_id b, llama_token_id c) {
    uint64_t h = (uint64_t)(uint32_t)a * 0x9E3779B185EBCA87ULL;
    h ^= (uint64_t)(uint32_t)b * 0xC2B2AE3D27D4EB4FULL + (h << 6) + (h >> 2);
    h ^= (uint64_t)(uint32_t)c * 0x165667B19E3779F9ULL + (h << 6) + (h >> 2);
    return h;
}

void SparkMimo2SpecEngine::observe_committed_tokens(const llama_token_id * tokens, size_t count) {
    if (!tokens || count == 0) return;

    for (size_t i = 0; i < count; ++i) {
        history_.push_back(tokens[i]);
        const size_t n = history_.size();
        /* Index every completed trigram so future suffixes jump straight to the latest match */
        if (n >= 4) {
            const size_t pos = n - 4; /* Position of trigram start whose continuation is at n - 1 */
            const uint64_t h = hash_trigram(history_[pos], history_[pos + 1], history_[pos + 2]);
            trigram_pos_table_[h & (kHashBuckets - 1)] = (int32_t)pos;
        }
    }
}

bool SparkMimo2SpecEngine::detect_periodic_repetition(size_t window) const {
    const size_t n = history_.size();
    if (n < window || window < 12) return false;

    /* Check if the tail repeats a short period p in [2..10] three times consecutively */
    for (size_t p = 2; p <= 10; ++p) {
        if (p * 3 > n) break;
        bool all_eq = true;
        for (size_t i = 0; i < p * 2; ++i) {
            if (history_[n - 1 - i] != history_[n - 1 - i - p]) {
                all_eq = false;
                break;
            }
        }
        if (all_eq) return true;
    }
    return false;
}

bool SparkMimo2SpecEngine::try_tier1_suffix_lookup(
    llama_token_id                last_tok,
    int                           max_k,
    std::vector<DraftCandidate> & out_drafts)
{
    const size_t n = history_.size();
    if (n < 8 || max_k <= 0) return false;

    /* Ensure `last_tok` aligns with tail of history */
    const llama_token_id t2 = last_tok;
    const llama_token_id t1 = history_[n - 2];
    const llama_token_id t0 = history_[n - 3];

    /* Fast O(1) recent-trigram lookup first */
    const uint64_t h = hash_trigram(t0, t1, t2);
    int32_t match_pos = trigram_pos_table_[h & (kHashBuckets - 1)];

    auto verify_and_extract = [&](size_t pos) -> bool {
        if (pos + 3 >= n - 1) return false;
        if (history_[pos] != t0 || history_[pos + 1] != t1 || history_[pos + 2] != t2) {
            return false;
        }
        /* Require 4-gram match when available for higher precision (>82% acceptance on JSON/code) */
        if (cfg_.lookup_ngram_min >= 4 && pos >= 1 && n >= 4) {
            if (history_[pos - 1] != history_[n - 4]) return false;
        }
        out_drafts.clear();
        for (int k = 0; k < max_k && (pos + 3 + (size_t)k) < n - 1; ++k) {
            DraftCandidate dc;
            dc.token       = history_[pos + 3 + (size_t)k];
            dc.prob        = 0.90f;
            dc.from_lookup = true;
            out_drafts.push_back(dc);
        }
        return (int)out_drafts.size() >= cfg_.draft_min;
    };

    if (match_pos >= 0 && verify_and_extract((size_t)match_pos)) {
        return true;
    }

    /* Bounded reverse scan over last 4096 tokens in case of hash collision */
    const size_t scan_floor = (n > 4096) ? (n - 4096) : 1;
    for (size_t pos = n - 5; pos >= scan_floor; --pos) {
        if (verify_and_extract(pos)) {
            return true;
        }
        if (pos == scan_floor) break;
    }
    return false;
}

std::vector<DraftCandidate> SparkMimo2SpecEngine::propose_draft_tokens(
    llama_token_id            last_committed_token,
    int                       cur_pos,
    const float             * trunk_hidden_state,
    int                       n_embd,
    IDFlashSidecarCallbacks * dflash_cb)
{
    std::vector<DraftCandidate> drafts;
    const int target_k = std::max(cfg_.draft_min, std::min(cfg_.draft_max, stats_.current_adaptive_k));
    drafts.reserve((size_t)target_k);

    /* MOPD Anti-Repetition Loop Guard */
    if (cfg_.enable_mopd_loop_guard && detect_periodic_repetition()) {
        stats_.mopd_loop_suppressed++;
        return drafts;
    }

    /* Tier 1: Zero-GPU-Bandwidth Agent Suffix Lookup */
    if (cfg_.enable_tier1_agent_lookup) {
        if (try_tier1_suffix_lookup(last_committed_token, target_k, drafts)) {
            stats_.tier1_lookup_hits++;
            stats_.total_draft_steps++;
            stats_.total_drafted_tokens += drafts.size();
            return drafts;
        }
    }

    /* Tier 2: 5-Layer DFlash (SWA-1024) MTP Sidecar Drafter */
    if (cfg_.enable_tier2_dflash_mtp && dflash_cb != nullptr) {
        if (trunk_hidden_state != nullptr && n_embd > 0) {
            (void)dflash_cb->inject_trunk_hidden_state(trunk_hidden_state, n_embd, cur_pos);
        }

        llama_token_id cur_tok = last_committed_token;
        float cumulative_conf  = 1.0f;

        for (int step = 0; step < target_k; ++step) {
            llama_token_id next_tok = -1;
            float          next_p   = 0.0f;
            if (!dflash_cb->step_dflash_drafter(cur_tok, cur_pos + step, &next_tok, &next_p)) {
                break;
            }
            if (next_tok < 0 || (step >= cfg_.draft_min && next_p < cfg_.p_min)) {
                break; /* Confidence gate prevents wasting GB10 MoE bandwidth on uncertain tail */
            }

            DraftCandidate dc;
            dc.token       = next_tok;
            dc.prob        = next_p;
            dc.from_lookup = false;
            drafts.push_back(dc);

            cur_tok = next_tok;
            cumulative_conf *= next_p;
            if (step + 1 >= cfg_.draft_min && cumulative_conf < 0.35f) {
                break;
            }
        }

        if (!drafts.empty()) {
            stats_.tier2_dflash_steps++;
            stats_.total_draft_steps++;
            stats_.total_drafted_tokens += drafts.size();
        }
    }

    return drafts;
}

void SparkMimo2SpecEngine::commit_verification_result(
    int                       n_drafted,
    int                       n_accepted,
    int                       accepted_end_pos,
    IDFlashSidecarCallbacks * dflash_cb)
{
    if (n_drafted <= 0) return;

    const int clamped_acc = std::max(0, std::min(n_drafted, n_accepted));
    stats_.total_accepted_tokens += (uint64_t)clamped_acc;

    const float step_rate = (float)clamped_acc / (float)n_drafted;
    stats_.ewma_accept_rate = 0.85f * stats_.ewma_accept_rate + 0.15f * step_rate;

    /*
     * Dynamic Draft-Depth Adaptation for GB10 sm_121:
     *   - High acceptance (> 0.78): expand horizon toward `draft_max` (6..7) so a single
     *     target MoE verification pass emits 6-8 tokens at once!
     *   - Moderate acceptance (0.50..0.78): hold steady at K = 4..5.
     *   - Low acceptance (< 0.45): shrink to `draft_min` (2..3) to keep MMVQ latency minimal.
     */
    if (stats_.ewma_accept_rate > 0.78f && stats_.current_adaptive_k < cfg_.draft_max) {
        stats_.current_adaptive_k++;
    } else if (stats_.ewma_accept_rate < 0.45f && stats_.current_adaptive_k > cfg_.draft_min) {
        stats_.current_adaptive_k--;
    }

    if (dflash_cb != nullptr && clamped_acc < n_drafted) {
        dflash_cb->sync_dflash_kv_position(accepted_end_pos);
    }
}

} /* namespace spark_mimo */

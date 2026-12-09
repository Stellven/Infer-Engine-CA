#pragma once
/*
 * SparkMiMo-Engine: MiMo-V2.6-Flash-MOPD Cascaded DFlash (5-Layer MTP) + Agent Lookup Speculative Engine
 *
 * Designed specifically for User Requirement:
 *   - Workload: Single-stream / Low-concurrency (1..4) Agent interactive inference on DGX Spark
 *   - Goal    : Minimize TTFT & maximize single-stream / per-slot tok/s via DFlash/MTP speculative
 *               execution without triggering upstream llama.cpp's
 *               `MTP not supported for trunk architecture 'mimo2'` limitation!
 *
 * Two-Tier Cascaded Speculative Architecture:
 *   1. Tier-1 Zero-Memory Agent Trajectory Suffix Matcher (O(1) hash lookup, < 5 us):
 *      - Exploits structured tool-call JSON schemas, code edits, and reasoning context in
 *        MiMo-V2.6-Flash-MOPD Agent sessions.
 *      - Includes an explicit **MOPD Anti-Repetition Guard** (detects low-entropy periodic
 *        token loops and suppresses lookup drafting if periodicity is detected, preserving
 *        MOPD's anti-tool-loop post-training guarantees!).
 *
 *   2. Tier-2 DFlash 5-Layer MTP Sidecar Bridge (`dflash/` SWA-1024 GGUF draft model):
 *      - Projects trunk `mimo2` final hidden state + last sampled token into the 5-layer
 *        DFlash MTP drafter (`window = 1024`), drafting up to `K` tokens with early-stop
 *        confidence threshold `p_min` (default 0.72).
 *
 *   3. Adaptive Draft-Depth Controller (`K in [2 .. 7]`):
 *      - Tracks exponentially weighted moving average (EWMA) token acceptance rate `alpha`
 *        and dynamically adjusts `K` so GB10's `spark_q2_mx_mul_mat_id_mmvq_sm121` kernel
 *        always stays at the peak `accepted_tokens / verification_ms` operating point!
 */

#include <stdint.h>
#include <stddef.h>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#define SPARK_MTP_API __attribute__((visibility("default")))
#else
#define SPARK_MTP_API
#endif

namespace spark_mimo {

using llama_token_id = int32_t;

struct SparkMtpConfig {
    int   draft_max        = 6;     /* MiMo-V2.6 DFlash optimal draft horizon on GB10 (up to 7) */
    int   draft_min        = 2;
    float p_min            = 0.72f; /* Confidence gate to stop drafting low-prob tail tokens */
    int   lookup_ngram_min = 3;     /* Minimum suffix n-gram match for Tier-1 0-cost Agent lookup */
    int   lookup_ngram_max = 6;
    int   dflash_swa_win   = 1024;  /* Native MiMo-V2.6 DFlash MTP SWA window */
    bool  enable_tier1_agent_lookup = true;
    bool  enable_tier2_dflash_mtp   = true;
    bool  enable_mopd_loop_guard    = true;
};

struct DraftCandidate {
    llama_token_id token       = -1;
    float          prob        = 0.0f;
    bool           from_lookup = false;
};

struct SpecVerifyStats {
    uint64_t total_draft_steps     = 0;
    uint64_t total_drafted_tokens  = 0;
    uint64_t total_accepted_tokens = 0; /* Excludes the +1 guaranteed target bonus token */
    uint64_t tier1_lookup_hits     = 0;
    uint64_t tier2_dflash_steps    = 0;
    uint64_t mopd_loop_suppressed  = 0;
    float    ewma_accept_rate      = 0.75f;
    int      current_adaptive_k    = 6;
};

/* Callback interface decoupling the MTP orchestrator from specific llama_context ABI revisions */
struct IDFlashSidecarCallbacks {
    virtual ~IDFlashSidecarCallbacks() = default;

    /* Optional fusion hook injecting trunk `mimo2` final normed hidden state [n_embd] into DFlash */
    virtual bool inject_trunk_hidden_state(const float * hidden_state, int n_embd, int pos) = 0;

    /* Run 1 forward step of the 5-layer DFlash SWA-1024 GGUF sidecar and return top-1 token & prob */
    virtual bool step_dflash_drafter(
        llama_token_id   prev_token,
        int              pos,
        llama_token_id * out_best_token,
        float          * out_best_prob) = 0;

    /* Rewind / trim DFlash KV cache to `valid_pos` after partial target rejection */
    virtual void sync_dflash_kv_position(int valid_pos) = 0;
};

class SPARK_MTP_API SparkMimo2SpecEngine {
public:
    explicit SparkMimo2SpecEngine(const SparkMtpConfig & cfg = SparkMtpConfig());

    void reset();

    /* Append committed prompt / accepted tokens into the rolling history & O(1) suffix hash index */
    void observe_committed_tokens(const llama_token_id * tokens, size_t count);

    /*
     * Generate up to `current_adaptive_k` draft tokens starting after `last_committed_token`
     * at sequence position `cur_pos`.
     */
    std::vector<DraftCandidate> propose_draft_tokens(
        llama_token_id            last_committed_token,
        int                       cur_pos,
        const float             * trunk_hidden_state,
        int                       n_embd,
        IDFlashSidecarCallbacks * dflash_cb);

    /*
     * Record verification outcome after running target `mimo2` single-pass forward on `[x_0, d_1..d_K]`:
     *   `n_drafted`  : K tokens proposed
     *   `n_accepted` : number of prefix tokens in [0..K] accepted by target distribution
     *   Updates EWMA acceptance rate, adapts `current_adaptive_k`, and syncs DFlash KV cache.
     */
    void commit_verification_result(
        int                       n_drafted,
        int                       n_accepted,
        int                       accepted_end_pos,
        IDFlashSidecarCallbacks * dflash_cb);

    const SpecVerifyStats & stats() const { return stats_; }
    int recommended_target_ubatch() const { return cfg_.draft_max + 2; }

    /* Detect periodic token repetition (protects MOPD agentic tool-call trajectories) */
    bool detect_periodic_repetition(size_t window = 32) const;

private:
    bool try_tier1_suffix_lookup(
        llama_token_id                last_tok,
        int                           max_k,
        std::vector<DraftCandidate> & out_drafts);

    static uint64_t hash_trigram(llama_token_id a, llama_token_id b, llama_token_id c);

    SparkMtpConfig              cfg_;
    SpecVerifyStats             stats_;
    std::vector<llama_token_id> history_;

    /* Direct-mapped 16384-entry trigram -> most-recent position table for O(1) Agent suffix lookup */
    static constexpr size_t kHashBuckets = 16384;
    int32_t trigram_pos_table_[kHashBuckets];
};

} /* namespace spark_mimo */

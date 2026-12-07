/*
 * SparkMiMo-Engine: Streaming Zero-Intermediate-Disk GGUF MXFP4 -> Q2_MX Fast Transcoder
 *
 * Purpose:
 *   Converts an MXFP4 GGUF checkpoint (e.g., 309B `MiMo-V2.6-Flash-MOPD-MXFP4.gguf`, ~165 GB)
 *   directly into `MiMo-V2.6-Flash-MOPD-Q2_MX-Spark.gguf` (~94.3 GiB) on a 128 GB DGX Spark:
 *     - ZERO 618 GB intermediate BF16/FP16 file!
 *     - Peak RAM usage < 512 MiB (streams tensor chunks + calls POSIX_FADV_DONTNEED on DGX OS)!
 *     - Multi-threaded across all 20 Grace ARMv9 cores via OpenMP (`#pragma omp parallel for`).
 *     - Selective MoE Expert Policy:
 *         * Routed MoE expert tensors (`*.ffn_{gate,up,down}_exps.weight` stored as `GGML_TYPE_MXFP4 = 39`)
 *           are transcoded directly to `GGML_TYPE_Q2_MX` (`41`, 40 bytes / 128 weights = 2.50 bpw).
 *         * Dense Layer-0 FFN, Hybrid ISWA/GA Attention, Router Gates (`ffn_gate_inp`,
 *           `e_score_correction`), Learnable SWA Sinks, Norms, Embeddings, and LM Head are copied
 *           losslessly in their original precision (`F32` / `BF16` / `Q6_K` / `Q5_K` / `Q8_0`)!
 *     - Also exports a C shared-library ABI (`spark_transcode_mxfp4_buffer_omp`) so the Python
 *       HuggingFace `.safetensors` direct converter runs at native 20-core C++ speed!
 */

#include "../../include/spark_q2_mx.h"
#include "../../include/spark_dgx_runtime.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <iostream>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

/* GGUF v2/v3 constants */
static constexpr uint32_t GGUF_MAGIC_LE       = 0x46554747u; /* "GGUF" */
static constexpr uint32_t GGML_TYPE_MXFP4_ID  = 39u;
static constexpr size_t   DEFAULT_GGUF_ALIGN  = 32u;

enum gguf_meta_type : uint32_t {
    GGUF_META_UINT8   = 0,
    GGUF_META_INT8    = 1,
    GGUF_META_UINT16  = 2,
    GGUF_META_INT16   = 3,
    GGUF_META_UINT32  = 4,
    GGUF_META_INT32   = 5,
    GGUF_META_FLOAT32 = 6,
    GGUF_META_BOOL    = 7,
    GGUF_META_STRING  = 8,
    GGUF_META_ARRAY   = 9,
    GGUF_META_UINT64  = 10,
    GGUF_META_INT64   = 11,
    GGUF_META_FLOAT64 = 12,
};

struct GgufTensorDesc {
    std::string           name;
    uint32_t              n_dims = 0;
    uint64_t              ne[4]  = {1, 1, 1, 1};
    uint32_t              type   = 0;
    uint64_t              offset = 0; /* Relative to data section start in input */
    uint64_t              new_offset = 0;
    uint32_t              new_type   = 0;
    uint64_t              src_bytes  = 0;
    uint64_t              dst_bytes  = 0;
    bool                  transcode_to_q2_mx = false;
};

static inline size_t align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

static void read_exact(FILE * f, void * dst, size_t n) {
    if (n == 0) return;
    if (std::fread(dst, 1, n, f) != n) {
        std::fprintf(stderr, "[spark-q2mx-transcode] Fatal: unexpected EOF while reading GGUF.\n");
        std::exit(1);
    }
}

static void write_exact(FILE * f, const void * src, size_t n) {
    if (n == 0) return;
    if (std::fwrite(src, 1, n, f) != n) {
        std::fprintf(stderr, "[spark-q2mx-transcode] Fatal: disk write failure while writing GGUF.\n");
        std::exit(1);
    }
}

static std::string read_gguf_string(FILE * f, std::vector<uint8_t> * raw_mirror) {
    uint64_t len = 0;
    read_exact(f, &len, sizeof(len));
    if (raw_mirror) {
        const uint8_t * p = reinterpret_cast<const uint8_t *>(&len);
        raw_mirror->insert(raw_mirror->end(), p, p + sizeof(len));
    }
    std::string s(len, '\0');
    if (len > 0) {
        read_exact(f, &s[0], (size_t)len);
        if (raw_mirror) {
            raw_mirror->insert(raw_mirror->end(), s.begin(), s.end());
        }
    }
    return s;
}

static size_t scalar_meta_size(uint32_t t) {
    switch (t) {
        case GGUF_META_UINT8:
        case GGUF_META_INT8:
        case GGUF_META_BOOL:    return 1;
        case GGUF_META_UINT16:
        case GGUF_META_INT16:   return 2;
        case GGUF_META_UINT32:
        case GGUF_META_INT32:
        case GGUF_META_FLOAT32: return 4;
        case GGUF_META_UINT64:
        case GGUF_META_INT64:
        case GGUF_META_FLOAT64: return 8;
        default: return 0;
    }
}

static void copy_gguf_meta_value(
    FILE                 * f,
    uint32_t               vtype,
    std::vector<uint8_t> & raw_mirror,
    uint32_t             * out_u32_if_any = nullptr)
{
    if (vtype == GGUF_META_STRING) {
        (void)read_gguf_string(f, &raw_mirror);
        return;
    }
    if (vtype == GGUF_META_ARRAY) {
        uint32_t elem_type = 0;
        uint64_t count     = 0;
        read_exact(f, &elem_type, sizeof(elem_type));
        read_exact(f, &count, sizeof(count));
        const uint8_t * p1 = reinterpret_cast<const uint8_t *>(&elem_type);
        const uint8_t * p2 = reinterpret_cast<const uint8_t *>(&count);
        raw_mirror.insert(raw_mirror.end(), p1, p1 + sizeof(elem_type));
        raw_mirror.insert(raw_mirror.end(), p2, p2 + sizeof(count));
        for (uint64_t i = 0; i < count; ++i) {
            copy_gguf_meta_value(f, elem_type, raw_mirror, nullptr);
        }
        return;
    }
    const size_t sz = scalar_meta_size(vtype);
    if (sz == 0) {
        std::fprintf(stderr, "[spark-q2mx-transcode] Unsupported GGUF metadata type %u\n", vtype);
        std::exit(1);
    }
    uint8_t buf[8] = {0};
    read_exact(f, buf, sz);
    raw_mirror.insert(raw_mirror.end(), buf, buf + sz);
    if (out_u32_if_any && vtype == GGUF_META_UINT32) {
        std::memcpy(out_u32_if_any, buf, sizeof(uint32_t));
    }
}

static bool is_routed_moe_expert_tensor(const std::string & name) {
    /*
     * Target ONLY the massive routed MoE expert tensors (96%+ of MiMo-V2.6-Flash's 309B params):
     *   - `blk.{1..47}.ffn_gate_exps.weight`
     *   - `blk.{1..47}.ffn_up_exps.weight`
     *   - `blk.{1..47}.ffn_down_exps.weight`
     * Keep router gates (`ffn_gate_inp`), dense Layer 0 (`blk.0.ffn_*`), shared experts,
     * SWA/GA attention projections, sinks, embeddings, and output head untouched!
     */
    if (name.find("_exps.weight") != std::string::npos) {
        return true;
    }
    if (name.find(".experts.") != std::string::npos && name.find("weight") != std::string::npos) {
        return true;
    }
    return false;
}

/* Optional llama.cpp imatrix.dat loader (maps tensor_name -> vector<float> column importances) */
static bool load_imatrix_dat(
    const std::string & path,
    std::unordered_map<std::string, std::vector<float>> & out_map)
{
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) return false;

    int32_t n_entries = 0;
    if (std::fread(&n_entries, sizeof(int32_t), 1, f) != 1 || n_entries <= 0 || n_entries > 100000) {
        std::fclose(f);
        return false;
    }

    for (int32_t i = 0; i < n_entries; ++i) {
        int32_t len = 0;
        if (std::fread(&len, sizeof(int32_t), 1, f) != 1 || len <= 0 || len > 512) break;
        std::string name((size_t)len, '\0');
        if (std::fread(&name[0], 1, (size_t)len, f) != (size_t)len) break;

        int32_t ncall = 0;
        int32_t nval  = 0;
        if (std::fread(&ncall, sizeof(int32_t), 1, f) != 1) break;
        if (std::fread(&nval,  sizeof(int32_t), 1, f) != 1 || nval <= 0) break;

        std::vector<float> vals((size_t)nval);
        if (std::fread(vals.data(), sizeof(float), (size_t)nval, f) != (size_t)nval) break;
        if (ncall > 0) {
            const float inv = 1.0f / (float)ncall;
            for (float & v : vals) v *= inv;
        }
        out_map[name] = std::move(vals);
    }
    std::fclose(f);
    return !out_map.empty();
}

#if defined(_WIN32) && defined(SPARK_SHARED_LIB_BUILD)
#define SPARK_API_EXPORT extern "C" __declspec(dllexport)
#else
#define SPARK_API_EXPORT extern "C"
#endif

/* Shared-library C ABI for Python HuggingFace `.safetensors` direct converter */
SPARK_API_EXPORT void spark_transcode_mxfp4_buffer_omp(
    const void  * src_mxfp4_bytes,
    const float * imatrix_row_OrNull,
    void        * dst_q2_mx_bytes,
    int64_t       n_rows,
    int64_t       n_cols)
{
    const auto * src_base = static_cast<const spark_block_mxfp4 *>(src_mxfp4_bytes);
    auto       * dst_base = static_cast<block_q2_mx *>(dst_q2_mx_bytes);

    const int64_t src_blocks_per_row = n_cols / QK_MXFP4_MICRO;
    const int64_t dst_blocks_per_row = n_cols / QK_Q2_MX;

    #pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < n_rows; ++r) {
        transcode_mxfp4_to_q2_mx_row(
            src_base + r * src_blocks_per_row,
            imatrix_row_OrNull,
            dst_base + r * dst_blocks_per_row,
            n_cols
        );
    }
}

static int transcode_gguf_streaming(
    const std::string & in_path,
    const std::string & out_path,
    const std::string & imatrix_path,
    bool                transcode_all_mxfp4)
{
    std::unordered_map<std::string, std::vector<float>> imatrix_map;
    if (!imatrix_path.empty()) {
        if (load_imatrix_dat(imatrix_path, imatrix_map)) {
            std::fprintf(stderr, "[spark-q2mx-transcode] Loaded imatrix calibration for %zu tensors.\n",
                         imatrix_map.size());
        } else {
            std::fprintf(stderr, "[spark-q2mx-transcode] Warning: could not parse imatrix '%s', using kurtosis MSE.\n",
                         imatrix_path.c_str());
        }
    }

    FILE * fin = std::fopen(in_path.c_str(), "rb");
    if (!fin) {
        std::fprintf(stderr, "[spark-q2mx-transcode] Error: cannot open input GGUF '%s'\n", in_path.c_str());
        return 1;
    }

    uint32_t magic      = 0;
    uint32_t version    = 0;
    uint64_t n_tensors  = 0;
    uint64_t n_kv       = 0;
    read_exact(fin, &magic,     sizeof(magic));
    read_exact(fin, &version,   sizeof(version));
    read_exact(fin, &n_tensors, sizeof(n_tensors));
    read_exact(fin, &n_kv,      sizeof(n_kv));

    if (magic != GGUF_MAGIC_LE || (version != 2 && version != 3)) {
        std::fprintf(stderr, "[spark-q2mx-transcode] Error: invalid GGUF header (magic=0x%08x, version=%u)\n",
                     magic, version);
        std::fclose(fin);
        return 1;
    }

    size_t alignment = DEFAULT_GGUF_ALIGN;
    std::vector<uint8_t> raw_kv_blob;
    raw_kv_blob.reserve(1024 * 1024);

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = read_gguf_string(fin, &raw_kv_blob);
        uint32_t vtype = 0;
        read_exact(fin, &vtype, sizeof(vtype));
        const uint8_t * pv = reinterpret_cast<const uint8_t *>(&vtype);
        raw_kv_blob.insert(raw_kv_blob.end(), pv, pv + sizeof(vtype));

        uint32_t maybe_align = 0;
        copy_gguf_meta_value(fin, vtype, raw_kv_blob, &maybe_align);
        if (key == "general.alignment" && maybe_align > 0) {
            alignment = (size_t)maybe_align;
        }
    }

    std::vector<GgufTensorDesc> tensors((size_t)n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensorDesc & td = tensors[(size_t)i];
        td.name = read_gguf_string(fin, nullptr);
        read_exact(fin, &td.n_dims, sizeof(td.n_dims));
        for (uint32_t d = 0; d < td.n_dims; ++d) {
            read_exact(fin, &td.ne[d], sizeof(uint64_t));
        }
        read_exact(fin, &td.type,   sizeof(td.type));
        read_exact(fin, &td.offset, sizeof(td.offset));
    }

#if defined(_WIN32)
    const uint64_t pos_after_infos = (uint64_t)_ftelli64(fin);
#else
    const uint64_t pos_after_infos = (uint64_t)ftello(fin);
#endif
    const uint64_t src_data_start = align_up((size_t)pos_after_infos, alignment);

    /* Sort index order by physical offset to compute exact source byte lengths and stream sequentially */
    std::vector<size_t> order((size_t)n_tensors);
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return tensors[a].offset < tensors[b].offset;
    });

#if defined(_WIN32)
    _fseeki64(fin, 0, SEEK_END);
    const uint64_t file_total_size = (uint64_t)_ftelli64(fin);
#else
    fseeko(fin, 0, SEEK_END);
    const uint64_t file_total_size = (uint64_t)ftello(fin);
#endif

    uint64_t dst_running_offset = 0;
    size_t   num_transcoded     = 0;
    uint64_t saved_bytes_total  = 0;

    for (size_t idx = 0; idx < order.size(); ++idx) {
        GgufTensorDesc & td = tensors[order[idx]];
        const uint64_t next_off = (idx + 1 < order.size())
                                ? tensors[order[idx + 1]].offset
                                : (file_total_size - src_data_start);

        uint64_t total_elems = 1;
        for (uint32_t d = 0; d < td.n_dims; ++d) total_elems *= td.ne[d];

        const bool eligible_name = transcode_all_mxfp4 || is_routed_moe_expert_tensor(td.name);
        if (td.type == GGML_TYPE_MXFP4_ID && eligible_name && (td.ne[0] % QK_Q2_MX == 0)) {
            td.transcode_to_q2_mx = true;
            td.new_type           = GGML_TYPE_Q2_MX_ID;
            td.src_bytes          = (total_elems / QK_MXFP4_MICRO) * sizeof(spark_block_mxfp4);
            td.dst_bytes          = (total_elems / QK_Q2_MX)       * sizeof(block_q2_mx);
            num_transcoded++;
            saved_bytes_total += (td.src_bytes - td.dst_bytes);
        } else {
            td.transcode_to_q2_mx = false;
            td.new_type           = td.type;
            /* Preserve exact unpadded payload up to next aligned boundary */
            td.src_bytes          = (next_off >= td.offset) ? (next_off - td.offset) : 0;
            td.dst_bytes          = td.src_bytes;
        }

        td.new_offset = dst_running_offset;
        dst_running_offset = align_up((size_t)(dst_running_offset + td.dst_bytes), alignment);
    }

    std::fprintf(stderr,
                 "[spark-q2mx-transcode] Plan: %zu / %llu tensors selected for MXFP4 -> Q2_MX (2.50 bpw), "
                 "saving %.2f GiB without intermediate BF16 storage!\n",
                 num_transcoded, (unsigned long long)n_tensors,
                 (double)saved_bytes_total / (1024.0 * 1024.0 * 1024.0));

    FILE * fout = std::fopen(out_path.c_str(), "wb");
    if (!fout) {
        std::fprintf(stderr, "[spark-q2mx-transcode] Error: cannot open output GGUF '%s'\n", out_path.c_str());
        std::fclose(fin);
        return 1;
    }

    /* Inject `spark.quantization.format = "Q2_MX_SM121"` metadata entry (+1 KV count) */
    const std::string extra_key = "spark.quantization.format";
    const std::string extra_val = "Q2_MX_BLOCK128_E8M0_KURTOSIS4_SM121";
    const uint64_t out_n_kv = n_kv + 1;

    write_exact(fout, &magic,     sizeof(magic));
    write_exact(fout, &version,   sizeof(version));
    write_exact(fout, &n_tensors, sizeof(n_tensors));
    write_exact(fout, &out_n_kv,  sizeof(out_n_kv));
    write_exact(fout, raw_kv_blob.data(), raw_kv_blob.size());

    /* Append custom SparkMiMo metadata KV */
    const uint64_t klen = extra_key.size();
    const uint32_t stype = GGUF_META_STRING;
    const uint64_t vlen = extra_val.size();
    write_exact(fout, &klen, sizeof(klen));
    write_exact(fout, extra_key.data(), extra_key.size());
    write_exact(fout, &stype, sizeof(stype));
    write_exact(fout, &vlen, sizeof(vlen));
    write_exact(fout, extra_val.data(), extra_val.size());

    /* Write updated tensor headers preserving original tensor index ordering */
    for (size_t i = 0; i < tensors.size(); ++i) {
        const GgufTensorDesc & td = tensors[i];
        const uint64_t nlen = td.name.size();
        write_exact(fout, &nlen, sizeof(nlen));
        write_exact(fout, td.name.data(), td.name.size());
        write_exact(fout, &td.n_dims, sizeof(td.n_dims));
        for (uint32_t d = 0; d < td.n_dims; ++d) {
            write_exact(fout, &td.ne[d], sizeof(uint64_t));
        }
        write_exact(fout, &td.new_type,   sizeof(td.new_type));
        write_exact(fout, &td.new_offset, sizeof(td.new_offset));
    }

#if defined(_WIN32)
    const uint64_t out_hdr_end = (uint64_t)_ftelli64(fout);
#else
    const uint64_t out_hdr_end = (uint64_t)ftello(fout);
#endif
    const uint64_t dst_data_start = align_up((size_t)out_hdr_end, alignment);
    if (dst_data_start > out_hdr_end) {
        std::vector<uint8_t> pad((size_t)(dst_data_start - out_hdr_end), 0);
        write_exact(fout, pad.data(), pad.size());
    }

    /* Stream tensor payloads in physical offset order with bounded 64 MiB working buffers */
    static constexpr int64_t CHUNK_ROWS = 512;
    std::vector<uint8_t> copy_buf(16 * 1024 * 1024);

#if defined(__linux__)
    const int fd_in  = fileno(fin);
    const int fd_out = fileno(fout);
#endif

    for (size_t idx = 0; idx < order.size(); ++idx) {
        const GgufTensorDesc & td = tensors[order[idx]];
        const uint64_t src_abs = src_data_start + td.offset;
        const uint64_t dst_abs = dst_data_start + td.new_offset;

#if defined(_WIN32)
        _fseeki64(fin,  (long long)src_abs, SEEK_SET);
        _fseeki64(fout, (long long)dst_abs, SEEK_SET);
#else
        fseeko(fin,  (off_t)src_abs, SEEK_SET);
        fseeko(fout, (off_t)dst_abs, SEEK_SET);
#endif

        if (td.transcode_to_q2_mx) {
            const int64_t n_cols = (int64_t)td.ne[0];
            int64_t n_rows = 1;
            for (uint32_t d = 1; d < td.n_dims; ++d) n_rows *= (int64_t)td.ne[d];

            const size_t src_row_b = (size_t)(n_cols / QK_MXFP4_MICRO) * sizeof(spark_block_mxfp4);
            const size_t dst_row_b = (size_t)(n_cols / QK_Q2_MX)       * sizeof(block_q2_mx);

            std::vector<uint8_t> src_chunk((size_t)CHUNK_ROWS * src_row_b);
            std::vector<uint8_t> dst_chunk((size_t)CHUNK_ROWS * dst_row_b);

            const float * imp_ptr = nullptr;
            auto it = imatrix_map.find(td.name);
            if (it != imatrix_map.end() && (int64_t)it->second.size() >= n_cols) {
                imp_ptr = it->second.data();
            }

            int64_t done_rows = 0;
            while (done_rows < n_rows) {
                const int64_t batch_r = std::min(CHUNK_ROWS, n_rows - done_rows);
                read_exact(fin, src_chunk.data(), (size_t)batch_r * src_row_b);

                spark_transcode_mxfp4_buffer_omp(
                    src_chunk.data(),
                    imp_ptr,
                    dst_chunk.data(),
                    batch_r,
                    n_cols
                );

                write_exact(fout, dst_chunk.data(), (size_t)batch_r * dst_row_b);
                done_rows += batch_r;
            }

            std::fprintf(stderr, "  [Q2_MX] %-42s | %6.1f MiB -> %6.1f MiB\n",
                         td.name.c_str(),
                         (double)td.src_bytes / (1024.0 * 1024.0),
                         (double)td.dst_bytes / (1024.0 * 1024.0));
        } else {
            uint64_t rem = td.src_bytes;
            while (rem > 0) {
                const size_t c = (rem > copy_buf.size()) ? copy_buf.size() : (size_t)rem;
                read_exact(fin, copy_buf.data(), c);
                write_exact(fout, copy_buf.data(), c);
                rem -= c;
            }
        }

        /* Pad to GGUF alignment boundary */
        const uint64_t aligned_end = align_up((size_t)(td.new_offset + td.dst_bytes), alignment);
        const size_t pad_bytes = (size_t)(aligned_end - (td.new_offset + td.dst_bytes));
        if (pad_bytes > 0) {
            uint8_t zeros[64] = {0};
            write_exact(fout, zeros, pad_bytes);
        }

#if defined(__linux__)
        /* Evict processed input & output pages on DGX Spark 128 GB UMA! */
        (void)spark_uma_evict_file_range(fd_in, src_abs, (size_t)td.src_bytes);
        std::fflush(fout);
        (void)spark_uma_evict_file_range(fd_out, dst_abs, (size_t)td.dst_bytes);
#endif
    }

    std::fclose(fin);
    std::fclose(fout);
    std::fprintf(stderr, "[spark-q2mx-transcode] Done! Output written to '%s'\n", out_path.c_str());
    return 0;
}

#ifndef SPARK_SHARED_LIB_BUILD
int main(int argc, char ** argv) {
    std::string gguf_in;
    std::string gguf_out;
    std::string imatrix_path;
    std::string raw_in;
    std::string raw_out;
    int64_t     raw_rows = 0;
    int64_t     raw_cols = 0;
    bool        all_mxfp4 = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--gguf-in" && i + 1 < argc) {
            gguf_in = argv[++i];
        } else if (arg == "--gguf-out" && i + 1 < argc) {
            gguf_out = argv[++i];
        } else if (arg == "--imatrix" && i + 1 < argc) {
            imatrix_path = argv[++i];
        } else if (arg == "--all-mxfp4") {
            all_mxfp4 = true;
        } else if (arg == "--raw-mxfp4-in" && i + 1 < argc) {
            raw_in = argv[++i];
        } else if (arg == "--raw-q2mx-out" && i + 1 < argc) {
            raw_out = argv[++i];
        } else if (arg == "--rows" && i + 1 < argc) {
            raw_rows = std::atoll(argv[++i]);
        } else if (arg == "--cols" && i + 1 < argc) {
            raw_cols = std::atoll(argv[++i]);
        } else if (arg == "-h" || arg == "--help") {
            std::printf(
                "Usage:\n"
                "  1) Streaming GGUF MXFP4 -> Q2_MX Transcoder (Zero Intermediate Disk):\n"
                "     spark-q2mx-transcode --gguf-in MiMo-V2.6-Flash-MOPD-MXFP4.gguf \\\n"
                "                          --gguf-out MiMo-V2.6-Flash-MOPD-Q2_MX-Spark.gguf \\\n"
                "                          [--imatrix imatrix.dat] [--all-mxfp4]\n\n"
                "  2) Raw Buffer Block Transcoder:\n"
                "     spark-q2mx-transcode --raw-mxfp4-in in.bin --raw-q2mx-out out.bin --rows R --cols K\n"
            );
            return 0;
        }
    }

    if (!gguf_in.empty() && !gguf_out.empty()) {
        return transcode_gguf_streaming(gguf_in, gguf_out, imatrix_path, all_mxfp4);
    }

    if (!raw_in.empty() && !raw_out.empty() && raw_rows > 0 && raw_cols > 0 && (raw_cols % QK_Q2_MX == 0)) {
        const size_t src_b = (size_t)raw_rows * (size_t)(raw_cols / QK_MXFP4_MICRO) * sizeof(spark_block_mxfp4);
        const size_t dst_b = (size_t)raw_rows * (size_t)(raw_cols / QK_Q2_MX)       * sizeof(block_q2_mx);
        std::vector<uint8_t> sbuf(src_b);
        std::vector<uint8_t> dbuf(dst_b);

        FILE * fi = std::fopen(raw_in.c_str(), "rb");
        if (!fi) return 1;
        read_exact(fi, sbuf.data(), src_b);
        std::fclose(fi);

        spark_transcode_mxfp4_buffer_omp(sbuf.data(), nullptr, dbuf.data(), raw_rows, raw_cols);

        FILE * fo = std::fopen(raw_out.c_str(), "wb");
        if (!fo) return 1;
        write_exact(fo, dbuf.data(), dst_b);
        std::fclose(fo);
        return 0;
    }

    std::fprintf(stderr, "Error: invalid arguments. Run with --help for usage.\n");
    return 1;
}
#endif /* SPARK_SHARED_LIB_BUILD */

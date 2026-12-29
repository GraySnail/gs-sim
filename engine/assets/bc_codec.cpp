#include "engine/assets/bc_codec.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <thread>

#include "engine/assets/mesh_asset.hpp"

namespace gs {

namespace fs = std::filesystem;

namespace {

// ---------------------------------------------------------------------------
// Little-endian binary serialization helpers (alignment & padding safe)
// ---------------------------------------------------------------------------

constexpr size_t kGsTexHeaderPrefixBytes = 32u;  // magic..payload_bytes
constexpr size_t kGsTexHeaderTotalBytes = 96u;   // prefix (32) + sha256_hex (64)
constexpr size_t kGsTexMipEntryBytes = 24u;      // offset(8) + size(8) + w(4) + h(4)

void AppendU32Le(std::vector<uint8_t>& buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
}

void AppendU64Le(std::vector<uint8_t>& buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
    }
}

uint32_t ReadU32Le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

uint64_t ReadU64Le(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (i * 8);
    }
    return v;
}

// Compute canonical tamper-evident SHA-256 over [header_prefix | mip_table | payload].
std::string ComputeGsTexDigestHex(const GsTexHeader& hdr,
                                  const std::vector<GsTexMipEntry>& mips,
                                  const std::vector<uint8_t>& payload) {
    std::vector<uint8_t> canonical;
    canonical.reserve(kGsTexHeaderPrefixBytes + mips.size() * kGsTexMipEntryBytes + payload.size());

    canonical.insert(canonical.end(), hdr.magic, hdr.magic + 4);
    AppendU32Le(canonical, hdr.version);
    AppendU32Le(canonical, static_cast<uint32_t>(hdr.format));
    AppendU32Le(canonical, hdr.width);
    AppendU32Le(canonical, hdr.height);
    AppendU32Le(canonical, hdr.mip_levels);
    AppendU64Le(canonical, hdr.payload_bytes);

    for (const auto& m : mips) {
        AppendU64Le(canonical, m.offset);
        AppendU64Le(canonical, m.size);
        AppendU32Le(canonical, m.mip_w);
        AppendU32Le(canonical, m.mip_h);
    }
    canonical.insert(canonical.end(), payload.begin(), payload.end());

    return ComputeBytesSha256Hex(canonical.data(), canonical.size());
}

// ---------------------------------------------------------------------------
// sRGB <-> Linear helpers for mipmap filtering
// ---------------------------------------------------------------------------

const std::array<float, 256>& SrgbToLinearTable() {
    static const std::array<float, 256> kLut = []() {
        std::array<float, 256> lut{};
        for (int i = 0; i < 256; ++i) {
            float s = static_cast<float>(i) / 255.0f;
            lut[static_cast<size_t>(i)] =
                (s <= 0.04045f) ? (s / 12.92f) : std::pow((s + 0.055f) / 1.055f, 2.4f);
        }
        return lut;
    }();
    return kLut;
}

uint8_t LinearToSrgbU8(float lin) {
    float c = std::clamp(lin, 0.0f, 1.0f);
    float s = (c <= 0.0031308f) ? (12.92f * c)
                                : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
    int v = static_cast<int>(std::lround(std::clamp(s, 0.0f, 1.0f) * 255.0f));
    return static_cast<uint8_t>(std::clamp(v, 0, 255));
}

uint8_t FloatToU8(float v) {
    int iv = static_cast<int>(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f));
    return static_cast<uint8_t>(std::clamp(iv, 0, 255));
}

// ---------------------------------------------------------------------------
// BC4_UNORM (single-channel 8-byte 4x4 block) — building block for BC5_UNORM
// ---------------------------------------------------------------------------

void BuildBc4Palette(uint8_t e0, uint8_t e1, uint8_t palette[8]) {
    palette[0] = e0;
    palette[1] = e1;
    if (e0 > e1) {
        // 8-value interpolation mode (Khronos DFS 1.3 Section 15.2)
        for (int k = 2; k <= 7; ++k) {
            palette[k] = static_cast<uint8_t>(((8 - k) * static_cast<int>(e0) +
                                               (k - 1) * static_cast<int>(e1) + 3) /
                                              7);
        }
    } else {
        // 6-value interpolation mode + exact 0 and 255 endpoints
        for (int k = 2; k <= 5; ++k) {
            palette[k] = static_cast<uint8_t>(((6 - k) * static_cast<int>(e0) +
                                               (k - 1) * static_cast<int>(e1) + 2) /
                                              5);
        }
        palette[6] = 0u;
        palette[7] = 255u;
    }
}

uint32_t EvalBc4Endpoints(const uint8_t vals[16],
                          uint8_t e0,
                          uint8_t e1,
                          uint8_t out_indices[16]) {
    uint8_t pal[8];
    BuildBc4Palette(e0, e1, pal);

    uint32_t total_err = 0;
    for (int i = 0; i < 16; ++i) {
        const int v = static_cast<int>(vals[i]);
        uint32_t best_d = std::numeric_limits<uint32_t>::max();
        uint8_t best_k = 0;
        for (uint8_t k = 0; k < 8; ++k) {
            int diff = v - static_cast<int>(pal[k]);
            uint32_t d = static_cast<uint32_t>(diff * diff);
            if (d < best_d) {
                best_d = d;
                best_k = k;
                if (d == 0u) break;
            }
        }
        out_indices[i] = best_k;
        total_err += best_d;
    }
    return total_err;
}

void EncodeBlockBC4(const uint8_t vals[16], uint8_t out_block[8]) {
    uint8_t min_v = 255u;
    uint8_t max_v = 0u;
    for (int i = 0; i < 16; ++i) {
        min_v = std::min(min_v, vals[i]);
        max_v = std::max(max_v, vals[i]);
    }

    uint8_t best_e0 = max_v;
    uint8_t best_e1 = min_v;
    uint8_t best_idx[16]{};
    uint32_t best_err = 0;

    if (min_v == max_v) {
        // Constant block: exact 0 error with e0 == e1 and all indices 0.
        best_e0 = max_v;
        best_e1 = max_v;
        std::memset(best_idx, 0, sizeof(best_idx));
    } else {
        // Candidate A: 8-value interpolation mode (e0 > e1).
        best_err = EvalBc4Endpoints(vals, best_e0, best_e1, best_idx);

        // Two iterations of least-squares endpoint refinement for 8-value mode.
        static constexpr float kBc4Weight8[8] = {
            0.0f, 1.0f, 1.0f / 7.0f, 2.0f / 7.0f, 3.0f / 7.0f, 4.0f / 7.0f, 5.0f / 7.0f, 6.0f / 7.0f
        };
        uint8_t cur_idx[16];
        std::memcpy(cur_idx, best_idx, 16);
        for (int iter = 0; iter < 2 && best_err > 0u; ++iter) {
            float a00 = 0.0f, a01 = 0.0f, a11 = 0.0f;
            float b0 = 0.0f, b1 = 0.0f;
            for (int i = 0; i < 16; ++i) {
                float w1 = kBc4Weight8[cur_idx[i]];
                float w0 = 1.0f - w1;
                float v = static_cast<float>(vals[i]);
                a00 += w0 * w0;
                a01 += w0 * w1;
                a11 += w1 * w1;
                b0 += w0 * v;
                b1 += w1 * v;
            }
            float det = a00 * a11 - a01 * a01;
            if (det <= 1e-6f) break;
            float inv_det = 1.0f / det;
            int cand_e0 = std::clamp(static_cast<int>(std::lround((a11 * b0 - a01 * b1) * inv_det)), 0, 255);
            int cand_e1 = std::clamp(static_cast<int>(std::lround((a00 * b1 - a01 * b0) * inv_det)), 0, 255);
            if (cand_e0 < cand_e1) std::swap(cand_e0, cand_e1);
            if (cand_e0 == cand_e1) {
                if (cand_e0 < 255) {
                    ++cand_e0;
                } else {
                    --cand_e1;
                }
            }
            uint8_t trial_idx[16];
            uint32_t err = EvalBc4Endpoints(vals, static_cast<uint8_t>(cand_e0),
                                            static_cast<uint8_t>(cand_e1), trial_idx);
            if (err < best_err) {
                best_err = err;
                best_e0 = static_cast<uint8_t>(cand_e0);
                best_e1 = static_cast<uint8_t>(cand_e1);
                std::memcpy(best_idx, trial_idx, 16);
                std::memcpy(cur_idx, trial_idx, 16);
            } else {
                break;
            }
        }

        // Local 3x3 integer neighborhood polish around best 8-value endpoints.
        const int base_e0 = static_cast<int>(best_e0);
        const int base_e1 = static_cast<int>(best_e1);
        for (int d0 = -1; d0 <= 1 && best_err > 0u; ++d0) {
            for (int d1 = -1; d1 <= 1 && best_err > 0u; ++d1) {
                if (d0 == 0 && d1 == 0) continue;
                int c0 = std::clamp(base_e0 + d0, 0, 255);
                int c1 = std::clamp(base_e1 + d1, 0, 255);
                if (c0 <= c1) continue;
                uint8_t trial_idx[16];
                uint32_t err = EvalBc4Endpoints(vals, static_cast<uint8_t>(c0),
                                                static_cast<uint8_t>(c1), trial_idx);
                if (err < best_err) {
                    best_err = err;
                    best_e0 = static_cast<uint8_t>(c0);
                    best_e1 = static_cast<uint8_t>(c1);
                    std::memcpy(best_idx, trial_idx, 16);
                }
            }
        }

        // Candidate B: 6-value mode (e0 <= e1, with exact 0 and 255 entries)
        // Helpful whenever the block contains exact 0 or 255 outliers alongside an interior range.
        if (best_err > 0u && (min_v == 0u || max_v == 255u)) {
            uint8_t inner_min = 255u;
            uint8_t inner_max = 0u;
            bool has_inner = false;
            for (int i = 0; i < 16; ++i) {
                if (vals[i] > 0u && vals[i] < 255u) {
                    inner_min = std::min(inner_min, vals[i]);
                    inner_max = std::max(inner_max, vals[i]);
                    has_inner = true;
                }
            }
            if (has_inner) {
                uint8_t trial_idx[16];
                uint32_t err = EvalBc4Endpoints(vals, inner_min, inner_max, trial_idx);
                if (err < best_err) {
                    best_err = err;
                    best_e0 = inner_min;
                    best_e1 = inner_max;
                    std::memcpy(best_idx, trial_idx, 16);
                }
            }
        }
    }

    out_block[0] = best_e0;
    out_block[1] = best_e1;
    uint64_t idx_bits = 0;
    for (int i = 0; i < 16; ++i) {
        idx_bits |= static_cast<uint64_t>(best_idx[i] & 0x7u) << (3 * i);
    }
    for (int b = 0; b < 6; ++b) {
        out_block[2 + b] = static_cast<uint8_t>((idx_bits >> (8 * b)) & 0xFFu);
    }
}

void DecodeBlockBC4(const uint8_t in_block[8], uint8_t out_vals[16]) {
    uint8_t pal[8];
    BuildBc4Palette(in_block[0], in_block[1], pal);

    uint64_t idx_bits = 0;
    for (int b = 0; b < 6; ++b) {
        idx_bits |= static_cast<uint64_t>(in_block[2 + b]) << (8 * b);
    }
    for (int i = 0; i < 16; ++i) {
        out_vals[i] = pal[(idx_bits >> (3 * i)) & 0x7u];
    }
}

// ---------------------------------------------------------------------------
// BC7 Mode 6 Bitstream & Endpoint Fitting (Khronos DFS 1.3 Section 15.5)
// ---------------------------------------------------------------------------

// Exact 4-bit BC7 interpolation weight table.
constexpr std::array<uint32_t, 16> kBc7Weights4 = {
    0u, 4u, 9u, 13u, 17u, 21u, 26u, 30u, 34u, 38u, 43u, 47u, 51u, 55u, 60u, 64u
};

inline uint8_t Bc7Interpolate(uint8_t e0, uint8_t e1, uint32_t weight) {
    return static_cast<uint8_t>(
        ((64u - weight) * static_cast<uint32_t>(e0) + weight * static_cast<uint32_t>(e1) + 32u) >> 6u);
}

struct BitWriter {
    uint8_t* data = nullptr;
    uint32_t bit_pos = 0;

    void Write(uint32_t value, uint32_t num_bits) {
        for (uint32_t b = 0; b < num_bits; ++b) {
            if ((value >> b) & 1u) {
                data[bit_pos >> 3u] |= static_cast<uint8_t>(1u << (bit_pos & 7u));
            }
            ++bit_pos;
        }
    }
};

struct BitReader {
    const uint8_t* data = nullptr;
    uint32_t bit_pos = 0;

    uint32_t Read(uint32_t num_bits) {
        uint32_t value = 0;
        for (uint32_t b = 0; b < num_bits; ++b) {
            if ((data[bit_pos >> 3u] >> (bit_pos & 7u)) & 1u) {
                value |= (1u << b);
            }
            ++bit_pos;
        }
        return value;
    }
};

struct Bc7Mode6Solution {
    std::array<uint8_t, 4> ep0_7{};
    std::array<uint8_t, 4> ep1_7{};
    uint8_t p0 = 0;
    uint8_t p1 = 0;
    std::array<uint8_t, 16> indices{};
    uint64_t error = std::numeric_limits<uint64_t>::max();
};

void EvaluateQuantizedMode6(const uint8_t rgba_block[16 * 4],
                            const std::array<float, 4>& f0,
                            const std::array<float, 4>& f1,
                            Bc7Mode6Solution& best) {
    for (uint8_t p0 = 0; p0 <= 1u; ++p0) {
        std::array<uint8_t, 4> q0_7{};
        std::array<uint8_t, 4> q0_8{};
        for (int c = 0; c < 4; ++c) {
            int v7 = static_cast<int>(std::lround((f0[static_cast<size_t>(c)] - static_cast<float>(p0)) * 0.5f));
            v7 = std::clamp(v7, 0, 127);
            q0_7[static_cast<size_t>(c)] = static_cast<uint8_t>(v7);
            q0_8[static_cast<size_t>(c)] = static_cast<uint8_t>((v7 << 1) | static_cast<int>(p0));
        }

        for (uint8_t p1 = 0; p1 <= 1u; ++p1) {
            std::array<uint8_t, 4> q1_7{};
            std::array<uint8_t, 4> q1_8{};
            for (int c = 0; c < 4; ++c) {
                int v7 = static_cast<int>(std::lround((f1[static_cast<size_t>(c)] - static_cast<float>(p1)) * 0.5f));
                v7 = std::clamp(v7, 0, 127);
                q1_7[static_cast<size_t>(c)] = static_cast<uint8_t>(v7);
                q1_8[static_cast<size_t>(c)] = static_cast<uint8_t>((v7 << 1) | static_cast<int>(p1));
            }

            // Precompute exact 16-entry RGBA palette for this endpoint pair.
            uint8_t pal[16][4];
            for (int k = 0; k < 16; ++k) {
                uint32_t w = kBc7Weights4[static_cast<size_t>(k)];
                for (int c = 0; c < 4; ++c) {
                    pal[k][c] = Bc7Interpolate(q0_8[static_cast<size_t>(c)],
                                               q1_8[static_cast<size_t>(c)], w);
                }
            }

            std::array<uint8_t, 16> cur_idx{};
            uint64_t total_err = 0;
            for (int i = 0; i < 16; ++i) {
                const uint8_t* px = rgba_block + i * 4;
                uint32_t best_px_err = std::numeric_limits<uint32_t>::max();
                uint8_t best_k = 0;
                for (int k = 0; k < 16; ++k) {
                    int dr = static_cast<int>(px[0]) - static_cast<int>(pal[k][0]);
                    int dg = static_cast<int>(px[1]) - static_cast<int>(pal[k][1]);
                    int db = static_cast<int>(px[2]) - static_cast<int>(pal[k][2]);
                    int da = static_cast<int>(px[3]) - static_cast<int>(pal[k][3]);
                    uint32_t e = static_cast<uint32_t>(dr * dr + dg * dg + db * db + da * da);
                    if (e < best_px_err) {
                        best_px_err = e;
                        best_k = static_cast<uint8_t>(k);
                        if (e == 0u) break;
                    }
                }
                cur_idx[static_cast<size_t>(i)] = best_k;
                total_err += best_px_err;
                if (total_err >= best.error) break;
            }

            if (total_err < best.error) {
                best.error = total_err;
                best.ep0_7 = q0_7;
                best.ep1_7 = q1_7;
                best.p0 = p0;
                best.p1 = p1;
                best.indices = cur_idx;
            }
        }
    }
}

void RefineMode6LeastSquares(const uint8_t rgba_block[16 * 4],
                             std::array<float, 4>& f0,
                             std::array<float, 4>& f1) {
    for (int iter = 0; iter < 2; ++iter) {
        float dir[4];
        float len_sq = 0.0f;
        for (int c = 0; c < 4; ++c) {
            dir[c] = f1[static_cast<size_t>(c)] - f0[static_cast<size_t>(c)];
            len_sq += dir[c] * dir[c];
        }
        if (len_sq < 1e-4f) break;
        const float inv_len_sq = 1.0f / len_sq;

        float a00 = 0.0f, a01 = 0.0f, a11 = 0.0f;
        float b0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float b1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int i = 0; i < 16; ++i) {
            const uint8_t* px = rgba_block + i * 4;
            float dot = 0.0f;
            for (int c = 0; c < 4; ++c) {
                dot += (static_cast<float>(px[c]) - f0[static_cast<size_t>(c)]) * dir[c];
            }
            float t = std::clamp(dot * inv_len_sq, 0.0f, 1.0f);
            int k = std::clamp(static_cast<int>(std::lround(t * 15.0f)), 0, 15);
            float w1 = static_cast<float>(kBc7Weights4[static_cast<size_t>(k)]) * (1.0f / 64.0f);
            float w0 = 1.0f - w1;
            a00 += w0 * w0;
            a01 += w0 * w1;
            a11 += w1 * w1;
            for (int c = 0; c < 4; ++c) {
                float v = static_cast<float>(px[c]);
                b0[c] += w0 * v;
                b1[c] += w1 * v;
            }
        }

        const float det = a00 * a11 - a01 * a01;
        if (det <= 1e-6f) break;
        const float inv_det = 1.0f / det;
        for (int c = 0; c < 4; ++c) {
            f0[static_cast<size_t>(c)] = std::clamp((a11 * b0[c] - a01 * b1[c]) * inv_det, 0.0f, 255.0f);
            f1[static_cast<size_t>(c)] = std::clamp((a00 * b1[c] - a01 * b0[c]) * inv_det, 0.0f, 255.0f);
        }
    }
}

void PackBc7Mode6(const Bc7Mode6Solution& sol, uint8_t out_block[16]) {
    std::array<uint8_t, 4> e0 = sol.ep0_7;
    std::array<uint8_t, 4> e1 = sol.ep1_7;
    uint8_t p0 = sol.p0;
    uint8_t p1 = sol.p1;
    std::array<uint8_t, 16> idx = sol.indices;

    // Enforce BC7 Mode 6 anchor index 0 MSB == 0 invariant.
    // Because kBc7Weights4[k] + kBc7Weights4[15 - k] == 64 for all k, swapping (e0, p0) <-> (e1, p1)
    // and replacing every index k with (15 - k) produces bit-identical decoded pixels.
    if (idx[0] >= 8u) {
        std::swap(e0, e1);
        std::swap(p0, p1);
        for (int i = 0; i < 16; ++i) {
            idx[static_cast<size_t>(i)] = static_cast<uint8_t>(15u - idx[static_cast<size_t>(i)]);
        }
    }

    std::memset(out_block, 0, 16);
    BitWriter bw{out_block, 0};
    bw.Write(0x40u, 7);          // Bits 0..6: Mode 6 (0b1000000)
    bw.Write(e0[0], 7);          // Bits 7..13: R0
    bw.Write(e1[0], 7);          // Bits 14..20: R1
    bw.Write(e0[1], 7);          // Bits 21..27: G0
    bw.Write(e1[1], 7);          // Bits 28..34: G1
    bw.Write(e0[2], 7);          // Bits 35..41: B0
    bw.Write(e1[2], 7);          // Bits 42..48: B1
    bw.Write(e0[3], 7);          // Bits 49..55: A0
    bw.Write(e1[3], 7);          // Bits 56..62: A1
    bw.Write(p0 & 1u, 1);        // Bit 63: P0
    bw.Write(p1 & 1u, 1);        // Bit 64: P1
    bw.Write(idx[0] & 0x7u, 3);  // Bits 65..67: Anchor index 0 (3 bits, MSB implicitly 0)
    for (int i = 1; i < 16; ++i) {
        bw.Write(idx[static_cast<size_t>(i)] & 0xFu, 4);  // Bits 68..127: 15 * 4-bit indices
    }
}

// ---------------------------------------------------------------------------
// 2x2 Mipmap Downsampling
// ---------------------------------------------------------------------------

std::vector<uint8_t> Downsample2x2Rgba(const uint8_t* src,
                                       uint32_t src_w,
                                       uint32_t src_h,
                                       uint32_t dst_w,
                                       uint32_t dst_h,
                                       BcFormat fmt) {
    std::vector<uint8_t> dst(static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h) * 4u, 0u);
    const auto& srgb_lut = SrgbToLinearTable();
    const bool is_srgb = (fmt == BcFormat::kBC7_SRGB);
    const bool is_normal = (fmt == BcFormat::kBC5_UNORM);

    for (uint32_t dy = 0; dy < dst_h; ++dy) {
        const uint32_t sy0 = std::min(src_h - 1u, dy * 2u);
        const uint32_t sy1 = std::min(src_h - 1u, dy * 2u + 1u);
        for (uint32_t dx = 0; dx < dst_w; ++dx) {
            const uint32_t sx0 = std::min(src_w - 1u, dx * 2u);
            const uint32_t sx1 = std::min(src_w - 1u, dx * 2u + 1u);

            const uint8_t* p00 = src + (static_cast<size_t>(sy0) * src_w + sx0) * 4u;
            const uint8_t* p10 = src + (static_cast<size_t>(sy0) * src_w + sx1) * 4u;
            const uint8_t* p01 = src + (static_cast<size_t>(sy1) * src_w + sx0) * 4u;
            const uint8_t* p11 = src + (static_cast<size_t>(sy1) * src_w + sx1) * 4u;
            const uint8_t* taps[4] = {p00, p10, p01, p11};

            uint8_t* out_px = dst.data() + (static_cast<size_t>(dy) * dst_w + dx) * 4u;
            if (is_normal) {
                float nx = 0.0f, ny = 0.0f, nz = 0.0f;
                for (int t = 0; t < 4; ++t) {
                    float tx = (static_cast<float>(taps[t][0]) / 255.0f) * 2.0f - 1.0f;
                    float ty = (static_cast<float>(taps[t][1]) / 255.0f) * 2.0f - 1.0f;
                    float tz = std::sqrt(std::max(0.0f, 1.0f - tx * tx - ty * ty));
                    nx += tx;
                    ny += ty;
                    nz += tz;
                }
                float len = std::sqrt(nx * nx + ny * ny + nz * nz);
                if (len > 1e-6f) {
                    nx /= len;
                    ny /= len;
                    nz /= len;
                } else {
                    nx = 0.0f;
                    ny = 0.0f;
                    nz = 1.0f;
                }
                out_px[0] = FloatToU8(nx * 0.5f + 0.5f);
                out_px[1] = FloatToU8(ny * 0.5f + 0.5f);
                out_px[2] = FloatToU8(nz * 0.5f + 0.5f);
                out_px[3] = 255u;
            } else if (is_srgb) {
                float r = 0.0f, g = 0.0f, b = 0.0f, a = 0.0f;
                for (int t = 0; t < 4; ++t) {
                    r += srgb_lut[taps[t][0]];
                    g += srgb_lut[taps[t][1]];
                    b += srgb_lut[taps[t][2]];
                    a += static_cast<float>(taps[t][3]) / 255.0f;
                }
                out_px[0] = LinearToSrgbU8(r * 0.25f);
                out_px[1] = LinearToSrgbU8(g * 0.25f);
                out_px[2] = LinearToSrgbU8(b * 0.25f);
                out_px[3] = FloatToU8(a * 0.25f);
            } else {
                uint32_t r = 0, g = 0, b = 0, a = 0;
                for (int t = 0; t < 4; ++t) {
                    r += taps[t][0];
                    g += taps[t][1];
                    b += taps[t][2];
                    a += taps[t][3];
                }
                out_px[0] = static_cast<uint8_t>((r + 2u) >> 2u);
                out_px[1] = static_cast<uint8_t>((g + 2u) >> 2u);
                out_px[2] = static_cast<uint8_t>((b + 2u) >> 2u);
                out_px[3] = static_cast<uint8_t>((a + 2u) >> 2u);
            }
        }
    }
    return dst;
}

}  // namespace

// ---------------------------------------------------------------------------
// Public Helpers & GsTexImage Methods
// ---------------------------------------------------------------------------

const char* BcFormatToString(BcFormat fmt) {
    switch (fmt) {
        case BcFormat::kBC7_SRGB: return "BC7_SRGB";
        case BcFormat::kBC7_UNORM: return "BC7_UNORM";
        case BcFormat::kBC5_UNORM: return "BC5_UNORM";
    }
    return "BC7_SRGB";
}

bool ParseBcFormat(const std::string& name, BcFormat& out_fmt) {
    if (name == "BC7_SRGB" || name == "bc7_srgb") {
        out_fmt = BcFormat::kBC7_SRGB;
        return true;
    }
    if (name == "BC7_UNORM" || name == "bc7_unorm") {
        out_fmt = BcFormat::kBC7_UNORM;
        return true;
    }
    if (name == "BC5_UNORM" || name == "bc5_unorm") {
        out_fmt = BcFormat::kBC5_UNORM;
        return true;
    }
    return false;
}

uint32_t ComputeBcMipLevels(uint32_t width, uint32_t height) {
    if (width == 0u || height == 0u) return 0u;
    uint32_t dim = std::max(width, height);
    uint32_t levels = 1u;
    while (dim > 1u) {
        dim >>= 1u;
        ++levels;
    }
    return levels;
}

uint64_t ComputeBcMipSizeBytes(uint32_t mip_width, uint32_t mip_height) {
    if (mip_width == 0u || mip_height == 0u) return 0u;
    const uint64_t bx = (static_cast<uint64_t>(mip_width) + 3ull) / 4ull;
    const uint64_t by = (static_cast<uint64_t>(mip_height) + 3ull) / 4ull;
    return bx * by * 16ull;
}

bool GsTexImage::IsValid() const {
    if (std::memcmp(header.magic, GsTexHeader::kMagic, 4) != 0) return false;
    if (header.version != GsTexHeader::kVersion) return false;
    if (header.width == 0u || header.height == 0u || header.mip_levels == 0u) return false;
    if (mips.size() != header.mip_levels) return false;
    if (payload.size() != header.payload_bytes || header.payload_bytes == 0u) return false;

    uint64_t expected_offset = 0;
    uint32_t w = header.width;
    uint32_t h = header.height;
    for (uint32_t m = 0; m < header.mip_levels; ++m) {
        const auto& e = mips[m];
        if (e.mip_w != w || e.mip_h != h) return false;
        const uint64_t expected_sz = ComputeBcMipSizeBytes(w, h);
        if (e.offset != expected_offset || e.size != expected_sz) return false;
        expected_offset += expected_sz;
        w = std::max(1u, w >> 1u);
        h = std::max(1u, h >> 1u);
    }
    return expected_offset == header.payload_bytes;
}

uint64_t GsTexImage::UncompressedRgba8Bytes() const {
    uint64_t total = 0;
    for (const auto& m : mips) {
        total += static_cast<uint64_t>(m.mip_w) * static_cast<uint64_t>(m.mip_h) * 4ull;
    }
    return total;
}

double GsTexImage::CompressionRatio() const {
    if (payload.empty()) return 1.0;
    return static_cast<double>(UncompressedRgba8Bytes()) / static_cast<double>(payload.size());
}

std::string GsTexImage::Sha256Hex() const {
    return std::string(header.sha256_hex.data(), header.sha256_hex.size());
}

// ---------------------------------------------------------------------------
// BC5_UNORM Block Encode & Decode
// ---------------------------------------------------------------------------

void EncodeBlockBC5(const uint8_t rg_block[16 * 2], uint8_t out_block[16]) {
    uint8_t r_vals[16];
    uint8_t g_vals[16];
    for (int i = 0; i < 16; ++i) {
        r_vals[i] = rg_block[i * 2 + 0];
        g_vals[i] = rg_block[i * 2 + 1];
    }
    EncodeBlockBC4(r_vals, out_block + 0);
    EncodeBlockBC4(g_vals, out_block + 8);
}

void DecodeBlockBC5(const uint8_t in_block[16], uint8_t out_rg_block[16 * 2]) {
    uint8_t r_vals[16];
    uint8_t g_vals[16];
    DecodeBlockBC4(in_block + 0, r_vals);
    DecodeBlockBC4(in_block + 8, g_vals);
    for (int i = 0; i < 16; ++i) {
        out_rg_block[i * 2 + 0] = r_vals[i];
        out_rg_block[i * 2 + 1] = g_vals[i];
    }
}

void DecodeBlockBC5ToRgba(const uint8_t in_block[16], uint8_t out_rgba_block[16 * 4]) {
    uint8_t rg[16 * 2];
    DecodeBlockBC5(in_block, rg);
    for (int i = 0; i < 16; ++i) {
        const uint8_t r = rg[i * 2 + 0];
        const uint8_t g = rg[i * 2 + 1];
        const float nx = (static_cast<float>(r) / 255.0f) * 2.0f - 1.0f;
        const float ny = (static_cast<float>(g) / 255.0f) * 2.0f - 1.0f;
        const float nz = std::sqrt(std::max(0.0f, 1.0f - nx * nx - ny * ny));
        out_rgba_block[i * 4 + 0] = r;
        out_rgba_block[i * 4 + 1] = g;
        out_rgba_block[i * 4 + 2] = FloatToU8(nz * 0.5f + 0.5f);
        out_rgba_block[i * 4 + 3] = 255u;
    }
}

// ---------------------------------------------------------------------------
// BC7 Mode 6 Block Encode & Decode
// ---------------------------------------------------------------------------

void EncodeBlockBC7(const uint8_t rgba_block[16 * 4], uint8_t out_block[16]) {
    // 1. Check for constant block and compute bounding box + mean.
    std::array<float, 4> min_c{255.0f, 255.0f, 255.0f, 255.0f};
    std::array<float, 4> max_c{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> mean{0.0f, 0.0f, 0.0f, 0.0f};

    for (int i = 0; i < 16; ++i) {
        const uint8_t* px = rgba_block + i * 4;
        for (int c = 0; c < 4; ++c) {
            float v = static_cast<float>(px[c]);
            min_c[static_cast<size_t>(c)] = std::min(min_c[static_cast<size_t>(c)], v);
            max_c[static_cast<size_t>(c)] = std::max(max_c[static_cast<size_t>(c)], v);
            mean[static_cast<size_t>(c)] += v;
        }
    }
    for (int c = 0; c < 4; ++c) {
        mean[static_cast<size_t>(c)] *= (1.0f / 16.0f);
    }

    Bc7Mode6Solution best;

    const bool is_constant = (min_c[0] == max_c[0] && min_c[1] == max_c[1] &&
                              min_c[2] == max_c[2] && min_c[3] == max_c[3]);
    if (is_constant) {
        // Test exact mixed-parity representation using weight 30/64 (index 7, anchor MSB == 0).
        std::array<float, 4> c0{}, c1{};
        for (int c = 0; c < 4; ++c) {
            uint8_t v = rgba_block[c];
            if ((v & 1u) == 0u) {
                c0[static_cast<size_t>(c)] = static_cast<float>(v);
                c1[static_cast<size_t>(c)] = static_cast<float>(std::min<int>(255, static_cast<int>(v) + 1));
            } else {
                c0[static_cast<size_t>(c)] = static_cast<float>(std::max<int>(0, static_cast<int>(v) - 1));
                c1[static_cast<size_t>(c)] = static_cast<float>(std::min<int>(255, static_cast<int>(v) + 2));
            }
        }
        EvaluateQuantizedMode6(rgba_block, mean, mean, best);
        if (best.error > 0u) {
            EvaluateQuantizedMode6(rgba_block, c0, c1, best);
        }
        PackBc7Mode6(best, out_block);
        return;
    }

    // 2. Principal Component Analysis (4x4 covariance matrix + power iteration).
    float cov[4][4]{};
    for (int i = 0; i < 16; ++i) {
        const uint8_t* px = rgba_block + i * 4;
        float d[4];
        for (int c = 0; c < 4; ++c) {
            d[c] = static_cast<float>(px[c]) - mean[static_cast<size_t>(c)];
        }
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                cov[r][c] += d[r] * d[c];
            }
        }
    }

    std::array<float, 4> axis{};
    float axis_len_sq = 0.0f;
    for (int c = 0; c < 4; ++c) {
        axis[static_cast<size_t>(c)] = max_c[static_cast<size_t>(c)] - min_c[static_cast<size_t>(c)];
        axis_len_sq += axis[static_cast<size_t>(c)] * axis[static_cast<size_t>(c)];
    }
    if (axis_len_sq < 1e-6f) {
        axis = {1.0f, 1.0f, 1.0f, 0.0f};
        axis_len_sq = 3.0f;
    }
    {
        float inv_len = 1.0f / std::sqrt(axis_len_sq);
        for (int c = 0; c < 4; ++c) axis[static_cast<size_t>(c)] *= inv_len;
    }

    for (int iter = 0; iter < 6; ++iter) {
        std::array<float, 4> next{};
        float nsq = 0.0f;
        for (int r = 0; r < 4; ++r) {
            float sum = 0.0f;
            for (int c = 0; c < 4; ++c) {
                sum += cov[r][c] * axis[static_cast<size_t>(c)];
            }
            next[static_cast<size_t>(r)] = sum;
            nsq += sum * sum;
        }
        if (nsq < 1e-10f) break;
        float inv_n = 1.0f / std::sqrt(nsq);
        for (int c = 0; c < 4; ++c) axis[static_cast<size_t>(c)] = next[static_cast<size_t>(c)] * inv_n;
    }

    // Project all 16 pixels onto principal axis to obtain initial endpoints.
    float t_min = std::numeric_limits<float>::max();
    float t_max = std::numeric_limits<float>::lowest();
    int i_min = 0;
    int i_max = 0;
    for (int i = 0; i < 16; ++i) {
        const uint8_t* px = rgba_block + i * 4;
        float t = 0.0f;
        for (int c = 0; c < 4; ++c) {
            t += (static_cast<float>(px[c]) - mean[static_cast<size_t>(c)]) * axis[static_cast<size_t>(c)];
        }
        if (t < t_min) {
            t_min = t;
            i_min = i;
        }
        if (t > t_max) {
            t_max = t;
            i_max = i;
        }
    }

    // Candidate 1: Principal axis projection + least-squares refinement.
    std::array<float, 4> pca0{}, pca1{};
    for (int c = 0; c < 4; ++c) {
        pca0[static_cast<size_t>(c)] = std::clamp(mean[static_cast<size_t>(c)] + t_min * axis[static_cast<size_t>(c)], 0.0f, 255.0f);
        pca1[static_cast<size_t>(c)] = std::clamp(mean[static_cast<size_t>(c)] + t_max * axis[static_cast<size_t>(c)], 0.0f, 255.0f);
    }
    RefineMode6LeastSquares(rgba_block, pca0, pca1);
    EvaluateQuantizedMode6(rgba_block, pca0, pca1, best);

    // Candidate 2: Extreme pixels along principal axis + least-squares refinement
    // (excellent for sharp bi-color edges such as road lane markings on asphalt).
    if (best.error > 0u) {
        std::array<float, 4> ext0{}, ext1{};
        for (int c = 0; c < 4; ++c) {
            ext0[static_cast<size_t>(c)] = static_cast<float>(rgba_block[i_min * 4 + c]);
            ext1[static_cast<size_t>(c)] = static_cast<float>(rgba_block[i_max * 4 + c]);
        }
        EvaluateQuantizedMode6(rgba_block, ext0, ext1, best);
        if (best.error > 0u) {
            RefineMode6LeastSquares(rgba_block, ext0, ext1);
            EvaluateQuantizedMode6(rgba_block, ext0, ext1, best);
        }
    }

    // Candidate 3: Bounding box diagonal + least-squares refinement.
    if (best.error > 0u) {
        std::array<float, 4> bb0 = min_c;
        std::array<float, 4> bb1 = max_c;
        RefineMode6LeastSquares(rgba_block, bb0, bb1);
        EvaluateQuantizedMode6(rgba_block, bb0, bb1, best);
    }

    PackBc7Mode6(best, out_block);
}

void DecodeBlockBC7(const uint8_t in_block[16], uint8_t out_rgba_block[16 * 4]) {
    BitReader br{in_block, 0};
    const uint32_t mode_bits = br.Read(7);

    // Mode 6 has bit 6 == 1 and bits 0..5 == 0 (0b1000000 == 0x40).
    if (mode_bits != 0x40u) {
        // Unsupported BC7 mode (all blocks produced by gs-sim use Mode 6).
        std::memset(out_rgba_block, 0, 16 * 4);
        return;
    }

    const uint32_t r0 = br.Read(7);
    const uint32_t r1 = br.Read(7);
    const uint32_t g0 = br.Read(7);
    const uint32_t g1 = br.Read(7);
    const uint32_t b0 = br.Read(7);
    const uint32_t b1 = br.Read(7);
    const uint32_t a0 = br.Read(7);
    const uint32_t a1 = br.Read(7);
    const uint32_t p0 = br.Read(1);
    const uint32_t p1 = br.Read(1);

    const uint8_t e0[4] = {
        static_cast<uint8_t>((r0 << 1u) | p0),
        static_cast<uint8_t>((g0 << 1u) | p0),
        static_cast<uint8_t>((b0 << 1u) | p0),
        static_cast<uint8_t>((a0 << 1u) | p0),
    };
    const uint8_t e1[4] = {
        static_cast<uint8_t>((r1 << 1u) | p1),
        static_cast<uint8_t>((g1 << 1u) | p1),
        static_cast<uint8_t>((b1 << 1u) | p1),
        static_cast<uint8_t>((a1 << 1u) | p1),
    };

    for (int i = 0; i < 16; ++i) {
        const uint32_t idx = (i == 0) ? br.Read(3) : br.Read(4);
        const uint32_t w = kBc7Weights4[idx];
        uint8_t* px = out_rgba_block + i * 4;
        for (int c = 0; c < 4; ++c) {
            px[c] = Bc7Interpolate(e0[c], e1[c], w);
        }
    }
}

// ---------------------------------------------------------------------------
// Full Image Mipmap Chain Encoding & Decoding
// ---------------------------------------------------------------------------

bool EncodeRgbaToGsTex(const uint8_t* rgba,
                       uint32_t w,
                       uint32_t h,
                       BcFormat fmt,
                       GsTexImage& out,
                       bool generate_mips) {
    out = GsTexImage{};
    if (!rgba || w == 0u || h == 0u) return false;

    const uint32_t mip_levels = generate_mips ? ComputeBcMipLevels(w, h) : 1u;
    out.header.magic[0] = 'G';
    out.header.magic[1] = 'S';
    out.header.magic[2] = 'T';
    out.header.magic[3] = 'X';
    out.header.version = GsTexHeader::kVersion;
    out.header.format = fmt;
    out.header.width = w;
    out.header.height = h;
    out.header.mip_levels = mip_levels;

    uint64_t total_payload_bytes = 0;
    {
        uint32_t mw = w;
        uint32_t mh = h;
        for (uint32_t m = 0; m < mip_levels; ++m) {
            total_payload_bytes += ComputeBcMipSizeBytes(mw, mh);
            mw = std::max(1u, mw >> 1u);
            mh = std::max(1u, mh >> 1u);
        }
    }
    out.mips.reserve(mip_levels);
    out.payload.resize(static_cast<size_t>(total_payload_bytes), 0u);

    std::vector<uint8_t> cur_rgba(rgba, rgba + static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
    uint32_t mw = w;
    uint32_t mh = h;
    uint64_t payload_offset = 0;

    for (uint32_t m = 0; m < mip_levels; ++m) {
        const uint32_t blocks_x = (mw + 3u) / 4u;
        const uint32_t blocks_y = (mh + 3u) / 4u;
        const uint64_t mip_bytes = static_cast<uint64_t>(blocks_x) * static_cast<uint64_t>(blocks_y) * 16ull;

        GsTexMipEntry entry;
        entry.offset = payload_offset;
        entry.size = mip_bytes;
        entry.mip_w = mw;
        entry.mip_h = mh;
        out.mips.push_back(entry);

        uint8_t* dst = out.payload.data() + payload_offset;

        auto encode_rows = [&](uint32_t by_begin, uint32_t by_end) {
            for (uint32_t by = by_begin; by < by_end; ++by) {
                for (uint32_t bx = 0; bx < blocks_x; ++bx) {
                    uint8_t* block_out = dst + (static_cast<size_t>(by) * blocks_x + bx) * 16u;
                    if (fmt == BcFormat::kBC5_UNORM) {
                        uint8_t rg_block[16 * 2];
                        for (uint32_t ly = 0; ly < 4u; ++ly) {
                            const uint32_t py = std::min(mh - 1u, by * 4u + ly);
                            for (uint32_t lx = 0; lx < 4u; ++lx) {
                                const uint32_t px = std::min(mw - 1u, bx * 4u + lx);
                                const uint8_t* src_px = cur_rgba.data() + (static_cast<size_t>(py) * mw + px) * 4u;
                                const uint32_t bi = ly * 4u + lx;
                                rg_block[bi * 2 + 0] = src_px[0];
                                rg_block[bi * 2 + 1] = src_px[1];
                            }
                        }
                        EncodeBlockBC5(rg_block, block_out);
                    } else {
                        uint8_t rgba_block[16 * 4];
                        for (uint32_t ly = 0; ly < 4u; ++ly) {
                            const uint32_t py = std::min(mh - 1u, by * 4u + ly);
                            for (uint32_t lx = 0; lx < 4u; ++lx) {
                                const uint32_t px = std::min(mw - 1u, bx * 4u + lx);
                                const uint8_t* src_px = cur_rgba.data() + (static_cast<size_t>(py) * mw + px) * 4u;
                                const uint32_t bi = ly * 4u + lx;
                                rgba_block[bi * 4 + 0] = src_px[0];
                                rgba_block[bi * 4 + 1] = src_px[1];
                                rgba_block[bi * 4 + 2] = src_px[2];
                                rgba_block[bi * 4 + 3] = src_px[3];
                            }
                        }
                        EncodeBlockBC7(rgba_block, block_out);
                    }
                }
            }
        };

        const uint32_t hw_threads = std::max(1u, std::thread::hardware_concurrency());
        const uint32_t num_threads = (blocks_y >= 32u && hw_threads > 1u)
                                         ? std::min(hw_threads, blocks_y / 16u)
                                         : 1u;
        if (num_threads <= 1u) {
            encode_rows(0u, blocks_y);
        } else {
            std::vector<std::thread> workers;
            workers.reserve(num_threads);
            for (uint32_t t = 0; t < num_threads; ++t) {
                const uint32_t r0 = (blocks_y * t) / num_threads;
                const uint32_t r1 = (blocks_y * (t + 1u)) / num_threads;
                workers.emplace_back(encode_rows, r0, r1);
            }
            for (auto& w_thr : workers) {
                w_thr.join();
            }
        }

        payload_offset += mip_bytes;

        if (m + 1u < mip_levels) {
            const uint32_t next_w = std::max(1u, mw >> 1u);
            const uint32_t next_h = std::max(1u, mh >> 1u);
            cur_rgba = Downsample2x2Rgba(cur_rgba.data(), mw, mh, next_w, next_h, fmt);
            mw = next_w;
            mh = next_h;
        }
    }

    out.header.payload_bytes = payload_offset;
    const std::string digest = ComputeGsTexDigestHex(out.header, out.mips, out.payload);
    if (digest.size() == 64u) {
        std::memcpy(out.header.sha256_hex.data(), digest.data(), 64u);
    }
    return out.IsValid();
}

bool DecodeGsTexMipToRgba(const GsTexImage& img,
                          uint32_t mip_level,
                          std::vector<uint8_t>& out_rgba) {
    out_rgba.clear();
    if (!img.IsValid() || mip_level >= img.mips.size()) return false;

    const auto& entry = img.mips[mip_level];
    const uint32_t mw = entry.mip_w;
    const uint32_t mh = entry.mip_h;
    const uint32_t blocks_x = (mw + 3u) / 4u;
    const uint32_t blocks_y = (mh + 3u) / 4u;

    out_rgba.resize(static_cast<size_t>(mw) * static_cast<size_t>(mh) * 4u, 0u);
    const uint8_t* src = img.payload.data() + entry.offset;

    for (uint32_t by = 0; by < blocks_y; ++by) {
        for (uint32_t bx = 0; bx < blocks_x; ++bx) {
            const uint8_t* block_in = src + (static_cast<size_t>(by) * blocks_x + bx) * 16u;
            uint8_t block_rgba[16 * 4];
            if (img.header.format == BcFormat::kBC5_UNORM) {
                DecodeBlockBC5ToRgba(block_in, block_rgba);
            } else {
                DecodeBlockBC7(block_in, block_rgba);
            }
            for (uint32_t ly = 0; ly < 4u; ++ly) {
                const uint32_t py = by * 4u + ly;
                if (py >= mh) continue;
                for (uint32_t lx = 0; lx < 4u; ++lx) {
                    const uint32_t px = bx * 4u + lx;
                    if (px >= mw) continue;
                    const uint32_t bi = ly * 4u + lx;
                    uint8_t* dst_px = out_rgba.data() + (static_cast<size_t>(py) * mw + px) * 4u;
                    dst_px[0] = block_rgba[bi * 4 + 0];
                    dst_px[1] = block_rgba[bi * 4 + 1];
                    dst_px[2] = block_rgba[bi * 4 + 2];
                    dst_px[3] = block_rgba[bi * 4 + 3];
                }
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// .gstex Container Save & Load (Tamper-Evident)
// ---------------------------------------------------------------------------

bool SaveGsTex(const std::string& path,
               const GsTexImage& img,
               std::string* err) {
    if (!img.IsValid()) {
        if (err) *err = "Cannot save invalid GsTexImage";
        return false;
    }

    std::error_code ec;
    fs::path p(path);
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path(), ec);
    }

    // Recompute canonical SHA-256 digest to guarantee consistency on disk.
    const std::string digest = ComputeGsTexDigestHex(img.header, img.mips, img.payload);
    if (digest.size() != 64u) {
        if (err) *err = "Failed computing SHA-256 digest for .gstex container";
        return false;
    }

    std::vector<uint8_t> file_bytes;
    file_bytes.reserve(kGsTexHeaderTotalBytes + img.mips.size() * kGsTexMipEntryBytes + img.payload.size());

    file_bytes.insert(file_bytes.end(), GsTexHeader::kMagic, GsTexHeader::kMagic + 4);
    AppendU32Le(file_bytes, img.header.version);
    AppendU32Le(file_bytes, static_cast<uint32_t>(img.header.format));
    AppendU32Le(file_bytes, img.header.width);
    AppendU32Le(file_bytes, img.header.height);
    AppendU32Le(file_bytes, img.header.mip_levels);
    AppendU64Le(file_bytes, img.header.payload_bytes);
    file_bytes.insert(file_bytes.end(), digest.begin(), digest.end());

    for (const auto& m : img.mips) {
        AppendU64Le(file_bytes, m.offset);
        AppendU64Le(file_bytes, m.size);
        AppendU32Le(file_bytes, m.mip_w);
        AppendU32Le(file_bytes, m.mip_h);
    }
    file_bytes.insert(file_bytes.end(), img.payload.begin(), img.payload.end());

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        if (err) *err = "Failed to open .gstex file for writing: " + path;
        return false;
    }
    ofs.write(reinterpret_cast<const char*>(file_bytes.data()),
              static_cast<std::streamsize>(file_bytes.size()));
    if (!ofs.good()) {
        if (err) *err = "Failed writing .gstex file: " + path;
        return false;
    }
    return true;
}

bool LoadGsTex(const std::string& path,
               GsTexImage& out,
               std::string* err) {
    out = GsTexImage{};

    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        if (err) *err = "Failed to open .gstex file: " + path;
        return false;
    }
    const std::streamoff file_size_off = ifs.tellg();
    if (file_size_off < static_cast<std::streamoff>(kGsTexHeaderTotalBytes)) {
        if (err) *err = ".gstex file truncated (smaller than 96-byte header): " + path;
        return false;
    }
    const size_t file_size = static_cast<size_t>(file_size_off);
    ifs.seekg(0, std::ios::beg);

    std::vector<uint8_t> raw(file_size);
    if (!ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(file_size))) {
        if (err) *err = "Failed reading .gstex file bytes: " + path;
        return false;
    }

    if (std::memcmp(raw.data(), GsTexHeader::kMagic, 4) != 0) {
        if (err) *err = "Invalid .gstex magic header (expected 'GSTX'): " + path;
        return false;
    }

    GsTexHeader hdr;
    std::memcpy(hdr.magic, raw.data(), 4);
    hdr.version = ReadU32Le(raw.data() + 4);
    const uint32_t raw_fmt = ReadU32Le(raw.data() + 8);
    hdr.width = ReadU32Le(raw.data() + 12);
    hdr.height = ReadU32Le(raw.data() + 16);
    hdr.mip_levels = ReadU32Le(raw.data() + 20);
    hdr.payload_bytes = ReadU64Le(raw.data() + 24);
    std::memcpy(hdr.sha256_hex.data(), raw.data() + 32, 64u);

    if (hdr.version != GsTexHeader::kVersion) {
        if (err) *err = "Unsupported .gstex version: " + std::to_string(hdr.version);
        return false;
    }
    if (raw_fmt > static_cast<uint32_t>(BcFormat::kBC5_UNORM)) {
        if (err) *err = "Invalid .gstex BcFormat value: " + std::to_string(raw_fmt);
        return false;
    }
    hdr.format = static_cast<BcFormat>(raw_fmt);

    if (hdr.width == 0u || hdr.height == 0u || hdr.mip_levels == 0u || hdr.mip_levels > 32u) {
        if (err) *err = "Invalid .gstex dimensions or mip_levels";
        return false;
    }
    const uint32_t max_mips = ComputeBcMipLevels(hdr.width, hdr.height);
    if (hdr.mip_levels > max_mips) {
        if (err) *err = ".gstex mip_levels exceeds maximum mip chain for dimensions";
        return false;
    }

    const uint64_t mip_table_bytes = static_cast<uint64_t>(hdr.mip_levels) * kGsTexMipEntryBytes;
    if (hdr.payload_bytes == 0u ||
        hdr.payload_bytes > file_size ||
        kGsTexHeaderTotalBytes + mip_table_bytes + hdr.payload_bytes != file_size) {
        if (err) *err = ".gstex file size mismatch against header mip_levels and payload_bytes";
        return false;
    }

    std::vector<GsTexMipEntry> mips;
    mips.reserve(hdr.mip_levels);
    size_t cursor = kGsTexHeaderTotalBytes;
    uint32_t expected_w = hdr.width;
    uint32_t expected_h = hdr.height;
    uint64_t expected_off = 0;

    for (uint32_t m = 0; m < hdr.mip_levels; ++m) {
        GsTexMipEntry entry;
        entry.offset = ReadU64Le(raw.data() + cursor + 0);
        entry.size = ReadU64Le(raw.data() + cursor + 8);
        entry.mip_w = ReadU32Le(raw.data() + cursor + 16);
        entry.mip_h = ReadU32Le(raw.data() + cursor + 20);
        cursor += kGsTexMipEntryBytes;

        const uint64_t expected_sz = ComputeBcMipSizeBytes(expected_w, expected_h);
        if (entry.mip_w != expected_w || entry.mip_h != expected_h ||
            entry.offset != expected_off || entry.size != expected_sz) {
            if (err) *err = ".gstex mip table entry " + std::to_string(m) + " corrupted or inconsistent";
            return false;
        }
        expected_off += expected_sz;
        expected_w = std::max(1u, expected_w >> 1u);
        expected_h = std::max(1u, expected_h >> 1u);
        mips.push_back(entry);
    }

    if (expected_off != hdr.payload_bytes) {
        if (err) *err = ".gstex payload_bytes does not match sum of mip table sizes";
        return false;
    }

    std::vector<uint8_t> payload(raw.begin() + static_cast<std::ptrdiff_t>(cursor), raw.end());

    // Tamper-evidence check: recompute SHA-256 over canonical header prefix + mip table + payload.
    const std::string expected_sha(hdr.sha256_hex.data(), hdr.sha256_hex.size());
    const std::string actual_sha = ComputeGsTexDigestHex(hdr, mips, payload);
    if (actual_sha != expected_sha) {
        if (err) {
            *err = ".gstex SHA-256 tamper check failed for '" + path +
                   "' (expected " + expected_sha + ", computed " + actual_sha + ")";
        }
        return false;
    }

    out.header = hdr;
    out.mips = std::move(mips);
    out.payload = std::move(payload);
    return true;
}

// ---------------------------------------------------------------------------
// Quality Metric: PSNR (dB)
// ---------------------------------------------------------------------------

double ComputePsnrDb(const uint8_t* orig_rgba,
                     const uint8_t* decoded_rgba,
                     uint32_t w,
                     uint32_t h,
                     bool rg_only) {
    if (!orig_rgba || !decoded_rgba || w == 0u || h == 0u) return 0.0;
    const size_t pixel_count = static_cast<size_t>(w) * static_cast<size_t>(h);
    const size_t channels = rg_only ? 2u : 4u;

    double sq_err_sum = 0.0;
    for (size_t i = 0; i < pixel_count; ++i) {
        const uint8_t* a = orig_rgba + i * 4u;
        const uint8_t* b = decoded_rgba + i * 4u;
        for (size_t c = 0; c < channels; ++c) {
            const double d = static_cast<double>(a[c]) - static_cast<double>(b[c]);
            sq_err_sum += d * d;
        }
    }

    const double mse = sq_err_sum / static_cast<double>(pixel_count * channels);
    if (mse <= 1e-12) return 100.0;
    return 10.0 * std::log10((255.0 * 255.0) / mse);
}

}  // namespace gs

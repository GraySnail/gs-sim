#include "interfaces/viz/mcap_writer.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>

// Isolated single-TU inclusion of stb_image_write with internal linkage only
// (mirrors STB_IMAGE_STATIC invariant in AGENTS.md §2.4).
#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#pragma GCC diagnostic ignored "-Wsign-compare"
#endif
#include <stb/stb_image_write.h>
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace gs {
namespace viz {

namespace {

constexpr uint8_t kMcapMagic[8] = {0x89, 'M', 'C', 'A', 'P', '0', '\r', '\n'};

constexpr uint8_t kOpHeader = 0x01;
constexpr uint8_t kOpFooter = 0x02;
constexpr uint8_t kOpSchema = 0x03;
constexpr uint8_t kOpChannel = 0x04;
constexpr uint8_t kOpMessage = 0x05;
constexpr uint8_t kOpChunk = 0x06;
constexpr uint8_t kOpMessageIndex = 0x07;
constexpr uint8_t kOpChunkIndex = 0x08;
constexpr uint8_t kOpStatistics = 0x0B;
constexpr uint8_t kOpSummaryOffset = 0x0E;
constexpr uint8_t kOpDataEnd = 0x0F;

const std::array<uint32_t, 256>& Crc32Table() {
    static const std::array<uint32_t, 256> kTable = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    return kTable;
}

inline void AppendU8(std::vector<uint8_t>& buf, uint8_t v) {
    buf.push_back(v);
}

inline void AppendU16(std::vector<uint8_t>& buf, uint16_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

inline void AppendU32(std::vector<uint8_t>& buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

inline void AppendU64(std::vector<uint8_t>& buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
    }
}

inline bool AppendString(std::vector<uint8_t>& buf, const std::string& s) {
    if (s.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }
    AppendU32(buf, static_cast<uint32_t>(s.size()));
    buf.insert(buf.end(), s.begin(), s.end());
    return true;
}

inline bool AppendBytes(std::vector<uint8_t>& buf, const void* data, size_t len) {
    if (len > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }
    if (len > 0 && data == nullptr) {
        return false;
    }
    AppendU32(buf, static_cast<uint32_t>(len));
    if (len > 0) {
        const auto* p = static_cast<const uint8_t*>(data);
        buf.insert(buf.end(), p, p + len);
    }
    return true;
}

struct SliceReader {
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t pos = 0;

    SliceReader(const uint8_t* d, size_t s) : data(d), size(s), pos(0) {}

    size_t Remaining() const { return pos <= size ? (size - pos) : 0; }

    bool ReadU8(uint8_t* out) {
        if (Remaining() < 1) return false;
        *out = data[pos++];
        return true;
    }

    bool ReadU16(uint16_t* out) {
        if (Remaining() < 2) return false;
        *out = static_cast<uint16_t>(data[pos]) |
               (static_cast<uint16_t>(data[pos + 1]) << 8);
        pos += 2;
        return true;
    }

    bool ReadU32(uint32_t* out) {
        if (Remaining() < 4) return false;
        *out = static_cast<uint32_t>(data[pos]) |
               (static_cast<uint32_t>(data[pos + 1]) << 8) |
               (static_cast<uint32_t>(data[pos + 2]) << 16) |
               (static_cast<uint32_t>(data[pos + 3]) << 24);
        pos += 4;
        return true;
    }

    bool ReadU64(uint64_t* out) {
        if (Remaining() < 8) return false;
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) {
            v |= (static_cast<uint64_t>(data[pos + i]) << (i * 8));
        }
        pos += 8;
        *out = v;
        return true;
    }

    bool ReadString(std::string* out) {
        uint32_t len = 0;
        if (!ReadU32(&len) || Remaining() < len) return false;
        out->assign(reinterpret_cast<const char*>(data + pos), len);
        pos += len;
        return true;
    }

    bool Skip(size_t n) {
        if (Remaining() < n) return false;
        pos += n;
        return true;
    }
};

inline nlohmann::json MakeTimestampJson(uint64_t timestamp_ns) {
    const uint64_t sec = timestamp_ns / 1000000000ULL;
    const uint32_t nsec = static_cast<uint32_t>(timestamp_ns % 1000000000ULL);
    return nlohmann::json{
        {"sec", sec},
        {"nsec", nsec},
    };
}

inline uint32_t BytesPerPixelForEncoding(const std::string& enc) {
    if (enc == "rgba8" || enc == "bgra8" || enc == "32FC1") return 4u;
    if (enc == "rgb8" || enc == "bgr8") return 3u;
    if (enc == "16UC1" || enc == "mono16") return 2u;
    return 1u;
}

}  // namespace

// ============================================================================
// Crc32 & Base64
// ============================================================================

void Crc32::Update(const void* data, size_t len) {
    if (len == 0 || data == nullptr) return;
    const auto& table = Crc32Table();
    const auto* bytes = static_cast<const uint8_t*>(data);
    uint32_t c = crc_;
    for (size_t i = 0; i < len; ++i) {
        c = table[(c ^ bytes[i]) & 0xFFu] ^ (c >> 8);
    }
    crc_ = c;
}

uint32_t Crc32::Compute(const void* data, size_t len) {
    Crc32 crc;
    crc.Update(data, len);
    return crc.Finalize();
}

std::string Base64Encode(const uint8_t* data, size_t len) {
    static constexpr char kAlphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    if (len == 0 || data == nullptr) return {};

    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    size_t i = 0;
    while (i + 3 <= len) {
        uint32_t triple = (static_cast<uint32_t>(data[i]) << 16) |
                          (static_cast<uint32_t>(data[i + 1]) << 8) |
                          static_cast<uint32_t>(data[i + 2]);
        out.push_back(kAlphabet[(triple >> 18) & 0x3Fu]);
        out.push_back(kAlphabet[(triple >> 12) & 0x3Fu]);
        out.push_back(kAlphabet[(triple >> 6) & 0x3Fu]);
        out.push_back(kAlphabet[triple & 0x3Fu]);
        i += 3;
    }
    const size_t rem = len - i;
    if (rem == 1) {
        uint32_t triple = static_cast<uint32_t>(data[i]) << 16;
        out.push_back(kAlphabet[(triple >> 18) & 0x3Fu]);
        out.push_back(kAlphabet[(triple >> 12) & 0x3Fu]);
        out.push_back('=');
        out.push_back('=');
    } else if (rem == 2) {
        uint32_t triple = (static_cast<uint32_t>(data[i]) << 16) |
                          (static_cast<uint32_t>(data[i + 1]) << 8);
        out.push_back(kAlphabet[(triple >> 18) & 0x3Fu]);
        out.push_back(kAlphabet[(triple >> 12) & 0x3Fu]);
        out.push_back(kAlphabet[(triple >> 6) & 0x3Fu]);
        out.push_back('=');
    }
    return out;
}

// ============================================================================
// Pure C++17 XXH32 & LZ4 Frame Format v1.6.1 Codec (ZERO external deps)
// ============================================================================

namespace {

inline uint32_t Rotl32Local(uint32_t v, unsigned int r) {
    return (v << r) | (v >> (32u - r));
}

inline uint32_t ReadU32LE(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline uint64_t ReadU64LE(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= (static_cast<uint64_t>(p[i]) << (i * 8));
    }
    return v;
}

inline void AppendLz4ExtLen(std::vector<uint8_t>& out, size_t len) {
    while (len >= 255u) {
        out.push_back(255u);
        len -= 255u;
    }
    out.push_back(static_cast<uint8_t>(len));
}

bool Lz4BlockCompress(const uint8_t* src, size_t src_size, std::vector<uint8_t>* out) {
    if (!out) return false;
    out->clear();
    if (src_size == 0) return true;
    if (!src) return false;

    constexpr size_t kMinMatch = 4u;
    constexpr size_t kLastLiterals = 5u;
    constexpr size_t kMfLimit = 12u;
    constexpr size_t kMaxDistance = 65535u;
    constexpr unsigned int kHashLog = 14u;
    constexpr uint32_t kHashMult = 2654435761u;

    auto hash4 = [](uint32_t seq) -> uint32_t {
        return (seq * kHashMult) >> (32u - kHashLog);
    };

    out->reserve(src_size);

    if (src_size < kMfLimit + 1u) {
        // Emit single literal-only sequence.
        const size_t lit = src_size;
        out->push_back(static_cast<uint8_t>((std::min<size_t>(lit, 15u)) << 4));
        if (lit >= 15u) {
            AppendLz4ExtLen(*out, lit - 15u);
        }
        out->insert(out->end(), src, src + lit);
        return true;
    }

    std::vector<uint32_t> table(1u << kHashLog, 0u);
    const size_t match_limit = src_size - kLastLiterals;
    const size_t mf_limit = src_size - kMfLimit;

    table[hash4(ReadU32LE(src))] = 0u;
    size_t anchor = 0u;
    size_t ip = 1u;

    while (ip <= mf_limit) {
        size_t ref = 0u;
        size_t step = 1u;
        size_t search_miss = 64u;
        bool found = false;

        while (ip <= mf_limit) {
            const uint32_t seq = ReadU32LE(src + ip);
            const uint32_t h = hash4(seq);
            ref = table[h];
            table[h] = static_cast<uint32_t>(ip);

            if (ip > ref && (ip - ref) <= kMaxDistance && ReadU32LE(src + ref) == seq) {
                found = true;
                break;
            }
            const size_t next_ip = ip + step;
            ++search_miss;
            step = search_miss >> 6;
            if (step == 0u) step = 1u;
            ip = next_ip;
        }

        if (!found) {
            break;
        }

        // Extend match backwards while possible within anchor.
        while (ip > anchor && ref > 0u && src[ip - 1u] == src[ref - 1u]) {
            --ip;
            --ref;
        }

        // Extend match forwards up to match_limit.
        size_t match_len = kMinMatch;
        while (ip + match_len < match_limit && src[ref + match_len] == src[ip + match_len]) {
            ++match_len;
        }

        const size_t lit_len = ip - anchor;
        const size_t offset = ip - ref;
        const size_t ml_code = match_len - kMinMatch;

        const uint8_t token = static_cast<uint8_t>(
            (std::min<size_t>(lit_len, 15u) << 4) | std::min<size_t>(ml_code, 15u));
        out->push_back(token);
        if (lit_len >= 15u) {
            AppendLz4ExtLen(*out, lit_len - 15u);
        }
        if (lit_len > 0u) {
            out->insert(out->end(), src + anchor, src + anchor + lit_len);
        }
        out->push_back(static_cast<uint8_t>(offset & 0xFFu));
        out->push_back(static_cast<uint8_t>((offset >> 8) & 0xFFu));
        if (ml_code >= 15u) {
            AppendLz4ExtLen(*out, ml_code - 15u);
        }

        ip += match_len;
        anchor = ip;
        if (ip <= mf_limit) {
            table[hash4(ReadU32LE(src + ip - 2u))] = static_cast<uint32_t>(ip - 2u);
        }
    }

    // Final literals (no offset/match after last sequence per LZ4 block spec).
    const size_t last_lit = src_size - anchor;
    out->push_back(static_cast<uint8_t>(std::min<size_t>(last_lit, 15u) << 4));
    if (last_lit >= 15u) {
        AppendLz4ExtLen(*out, last_lit - 15u);
    }
    if (last_lit > 0u) {
        out->insert(out->end(), src + anchor, src + src_size);
    }
    return true;
}

bool Lz4BlockDecompressAppend(const uint8_t* src,
                              size_t src_size,
                              std::vector<uint8_t>* out,
                              size_t max_total_bytes) {
    if (!out) return false;
    if (src_size == 0) return true;
    if (!src) return false;

    size_t ip = 0u;
    while (ip < src_size) {
        const uint8_t token = src[ip++];
        size_t lit_len = static_cast<size_t>(token >> 4);
        if (lit_len == 15u) {
            uint8_t s = 255u;
            while (s == 255u) {
                if (ip >= src_size) return false;
                s = src[ip++];
                if (lit_len > max_total_bytes - s) return false;
                lit_len += s;
            }
        }
        if (lit_len > src_size - ip || lit_len > max_total_bytes - out->size()) {
            return false;
        }
        if (lit_len > 0u) {
            out->insert(out->end(), src + ip, src + ip + lit_len);
            ip += lit_len;
        }
        if (ip == src_size) {
            // Valid end of LZ4 block.
            break;
        }
        if (src_size - ip < 2u) {
            return false;
        }
        const uint16_t offset = static_cast<uint16_t>(src[ip]) |
                                (static_cast<uint16_t>(src[ip + 1u]) << 8);
        ip += 2u;
        if (offset == 0u || offset > out->size()) {
            return false;
        }

        size_t match_len = static_cast<size_t>(token & 0x0Fu) + 4u;
        if ((token & 0x0Fu) == 15u) {
            uint8_t s = 255u;
            while (s == 255u) {
                if (ip >= src_size) return false;
                s = src[ip++];
                if (match_len > max_total_bytes - s) return false;
                match_len += s;
            }
        }
        if (match_len > max_total_bytes - out->size()) {
            return false;
        }

        const size_t dst_start = out->size();
        out->resize(dst_start + match_len);
        const size_t match_src = dst_start - offset;
        for (size_t i = 0; i < match_len; ++i) {
            (*out)[dst_start + i] = (*out)[match_src + i];
        }
    }
    return true;
}

inline uint8_t ClampU8Double(double v) {
    if (v <= 0.0) return 0u;
    if (v >= 255.0) return 255u;
    return static_cast<uint8_t>(std::lround(v));
}

inline void YuvBt709ToRgb(uint8_t y8,
                          uint8_t u8,
                          uint8_t v8,
                          bool full_range,
                          uint8_t* r_out,
                          uint8_t* g_out,
                          uint8_t* b_out) {
    constexpr double kKr = 0.2126;
    constexpr double kKb = 0.0722;
    constexpr double kKg = 1.0 - kKr - kKb;  // 0.7152

    double y = 0.0;
    double cb = 0.0;
    double cr = 0.0;
    if (full_range) {
        y = static_cast<double>(y8) / 255.0;
        cb = (static_cast<double>(u8) - 128.0) / 255.0;
        cr = (static_cast<double>(v8) - 128.0) / 255.0;
    } else {
        y = (static_cast<double>(y8) - 16.0) / 219.0;
        cb = (static_cast<double>(u8) - 128.0) / 224.0;
        cr = (static_cast<double>(v8) - 128.0) / 224.0;
    }

    const double r = y + 2.0 * (1.0 - kKr) * cr;
    const double b = y + 2.0 * (1.0 - kKb) * cb;
    const double g = (y - kKr * r - kKb * b) / kKg;

    *r_out = ClampU8Double(r * 255.0);
    *g_out = ClampU8Double(g * 255.0);
    *b_out = ClampU8Double(b * 255.0);
}

std::string ToLowerEncoding(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

void StbiWriteToVectorCallback(void* context, void* data, int size) {
    if (!context || !data || size <= 0) return;
    auto* vec = static_cast<std::vector<uint8_t>*>(context);
    const auto* bytes = static_cast<const uint8_t*>(data);
    vec->insert(vec->end(), bytes, bytes + static_cast<size_t>(size));
}

}  // namespace

uint32_t XxHash32(const uint8_t* data, size_t len, uint32_t seed) {
    constexpr uint32_t kP1 = 2654435761u;
    constexpr uint32_t kP2 = 2246822519u;
    constexpr uint32_t kP3 = 3266489917u;
    constexpr uint32_t kP4 = 668265263u;
    constexpr uint32_t kP5 = 374761393u;

    const uint8_t* p = data;
    const uint8_t* const end = (data != nullptr) ? (data + len) : nullptr;
    uint32_t h32 = 0u;

    if (len >= 16u && data != nullptr) {
        const uint8_t* const limit = end - 16u;
        uint32_t v1 = seed + kP1 + kP2;
        uint32_t v2 = seed + kP2;
        uint32_t v3 = seed;
        uint32_t v4 = seed - kP1;
        do {
            v1 = Rotl32Local(v1 + ReadU32LE(p) * kP2, 13u) * kP1;
            p += 4;
            v2 = Rotl32Local(v2 + ReadU32LE(p) * kP2, 13u) * kP1;
            p += 4;
            v3 = Rotl32Local(v3 + ReadU32LE(p) * kP2, 13u) * kP1;
            p += 4;
            v4 = Rotl32Local(v4 + ReadU32LE(p) * kP2, 13u) * kP1;
            p += 4;
        } while (p <= limit);
        h32 = Rotl32Local(v1, 1u) + Rotl32Local(v2, 7u) +
              Rotl32Local(v3, 12u) + Rotl32Local(v4, 18u);
    } else {
        h32 = seed + kP5;
    }

    h32 += static_cast<uint32_t>(len);

    if (data != nullptr) {
        while (p + 4u <= end) {
            h32 = Rotl32Local(h32 + ReadU32LE(p) * kP3, 17u) * kP4;
            p += 4;
        }
        while (p < end) {
            h32 = Rotl32Local(h32 + static_cast<uint32_t>(*p) * kP5, 11u) * kP1;
            ++p;
        }
    }

    h32 ^= h32 >> 15;
    h32 *= kP2;
    h32 ^= h32 >> 13;
    h32 *= kP3;
    h32 ^= h32 >> 16;
    return h32;
}

bool Lz4FrameCompress(const uint8_t* src, size_t src_size, std::vector<uint8_t>* dst) {
    if (!dst) return false;
    if (src_size > 0 && !src) return false;

    // LZ4 Frame Format v1.6.1:
    //   Magic (4B LE: 0x184D2204)
    //   Descriptor: FLG=0x6C (ver=01, B.Indep=1, B.Checksum=0, C.Size=1, C.Checksum=1, DictID=0)
    //               BD =0x70 (Block MaxSize = 4 MiB)
    //               ContentSize (8B LE)
    //               HC = (XXH32(descriptor, 0) >> 8) & 0xFF
    //   Blocks: [uint32 block_size (MSB=1 if uncompressed), block_data...]
    //   EndMark: uint32(0)
    //   ContentChecksum: uint32 XXH32(src, src_size, 0)
    constexpr uint32_t kLz4FrameMagic = 0x184D2204u;
    constexpr uint8_t kFlg = 0x6Cu;
    constexpr uint8_t kBd = 0x70u;
    constexpr size_t kMaxBlockBytes = 4u * 1024u * 1024u;

    dst->clear();
    dst->reserve(src_size + 32u);

    AppendU32(*dst, kLz4FrameMagic);

    std::vector<uint8_t> desc;
    desc.reserve(10u);
    desc.push_back(kFlg);
    desc.push_back(kBd);
    AppendU64(desc, static_cast<uint64_t>(src_size));
    const uint8_t hc = static_cast<uint8_t>((XxHash32(desc.data(), desc.size(), 0u) >> 8) & 0xFFu);

    dst->insert(dst->end(), desc.begin(), desc.end());
    dst->push_back(hc);

    std::vector<uint8_t> comp_block;
    size_t offset = 0u;
    while (offset < src_size) {
        const size_t block_len = std::min(kMaxBlockBytes, src_size - offset);
        if (!Lz4BlockCompress(src + offset, block_len, &comp_block)) {
            return false;
        }
        if (comp_block.size() < block_len) {
            AppendU32(*dst, static_cast<uint32_t>(comp_block.size()));
            dst->insert(dst->end(), comp_block.begin(), comp_block.end());
        } else {
            // Store uncompressed block (highest bit set = 1).
            AppendU32(*dst, 0x80000000u | static_cast<uint32_t>(block_len));
            dst->insert(dst->end(), src + offset, src + offset + block_len);
        }
        offset += block_len;
    }

    // EndMark
    AppendU32(*dst, 0u);
    // Content Checksum
    const uint32_t content_hash = XxHash32(src, src_size, 0u);
    AppendU32(*dst, content_hash);
    return true;
}

bool Lz4FrameDecompress(const uint8_t* src,
                        size_t src_size,
                        std::vector<uint8_t>* dst,
                        size_t max_output_bytes) {
    if (!dst || !src || src_size < 7u) return false;
    dst->clear();

    constexpr uint32_t kLz4FrameMagic = 0x184D2204u;
    constexpr uint32_t kSkippableMagicMin = 0x184D2A50u;
    constexpr uint32_t kSkippableMagicMax = 0x184D2A5Fu;

    size_t pos = 0u;
    bool decoded_any_frame = false;

    while (pos < src_size) {
        if (src_size - pos < 4u) return false;
        const uint32_t magic = ReadU32LE(src + pos);
        pos += 4u;

        // Handle optional skippable frames per LZ4 Frame spec.
        if (magic >= kSkippableMagicMin && magic <= kSkippableMagicMax) {
            if (src_size - pos < 4u) return false;
            const uint32_t skip_len = ReadU32LE(src + pos);
            pos += 4u;
            if (skip_len > src_size - pos) return false;
            pos += skip_len;
            continue;
        }

        if (magic != kLz4FrameMagic) {
            return false;
        }

        if (src_size - pos < 3u) return false;
        const size_t desc_start = pos;
        const uint8_t flg = src[pos++];
        const uint8_t bd = src[pos++];

        const uint8_t version = (flg >> 6) & 0x03u;
        const bool block_indep = ((flg & 0x20u) != 0u);
        const bool block_checksum = ((flg & 0x10u) != 0u);
        const bool has_content_size = ((flg & 0x08u) != 0u);
        const bool has_content_checksum = ((flg & 0x04u) != 0u);
        const bool reserved = ((flg & 0x02u) != 0u);
        const bool has_dict_id = ((flg & 0x01u) != 0u);

        if (version != 1u || reserved) return false;
        if (!block_indep) return false;  // Dependent blocks unsupported in MCAP independent mode.
        const uint8_t bd_id = (bd >> 4) & 0x07u;
        if ((bd & 0x8Fu) != 0u || bd_id < 4u || bd_id > 7u) return false;

        uint64_t expected_content_size = 0u;
        if (has_content_size) {
            if (src_size - pos < 8u) return false;
            expected_content_size = ReadU64LE(src + pos);
            pos += 8u;
            if (expected_content_size > max_output_bytes) return false;
        }
        if (has_dict_id) {
            if (src_size - pos < 4u) return false;
            pos += 4u;
        }

        const size_t desc_len = pos - desc_start;
        if (src_size - pos < 1u) return false;
        const uint8_t expected_hc = src[pos++];
        const uint8_t actual_hc =
            static_cast<uint8_t>((XxHash32(src + desc_start, desc_len, 0u) >> 8) & 0xFFu);
        if (actual_hc != expected_hc) {
            return false;
        }

        const size_t frame_out_start = dst->size();
        if (has_content_size && expected_content_size <= max_output_bytes - frame_out_start) {
            dst->reserve(frame_out_start + static_cast<size_t>(expected_content_size));
        }

        bool saw_end_mark = false;
        while (pos < src_size) {
            if (src_size - pos < 4u) return false;
            const uint32_t block_hdr = ReadU32LE(src + pos);
            pos += 4u;
            if (block_hdr == 0u) {
                saw_end_mark = true;
                break;
            }
            const bool is_uncompressed = ((block_hdr & 0x80000000u) != 0u);
            const uint32_t block_size = block_hdr & 0x7FFFFFFFu;
            if (block_size > src_size - pos) return false;

            const uint8_t* block_data = src + pos;
            pos += block_size;

            if (block_checksum) {
                if (src_size - pos < 4u) return false;
                const uint32_t exp_bchk = ReadU32LE(src + pos);
                pos += 4u;
                if (XxHash32(block_data, block_size, 0u) != exp_bchk) {
                    return false;
                }
            }

            if (is_uncompressed) {
                if (block_size > max_output_bytes - dst->size()) return false;
                dst->insert(dst->end(), block_data, block_data + block_size);
            } else {
                if (!Lz4BlockDecompressAppend(block_data, block_size, dst, max_output_bytes)) {
                    return false;
                }
            }
        }

        if (!saw_end_mark) return false;

        const size_t frame_out_len = dst->size() - frame_out_start;
        if (has_content_size && static_cast<uint64_t>(frame_out_len) != expected_content_size) {
            return false;
        }
        if (has_content_checksum) {
            if (src_size - pos < 4u) return false;
            const uint32_t exp_cchk = ReadU32LE(src + pos);
            pos += 4u;
            const uint32_t actual_cchk =
                XxHash32(dst->data() + frame_out_start, frame_out_len, 0u);
            if (actual_cchk != exp_cchk) {
                return false;
            }
        }
        decoded_any_frame = true;
    }

    return decoded_any_frame;
}

// ============================================================================
// Pure-CPU Planar YUV (NV12 / YUV420) BT.709 -> RGB24 & JPEG Compression
// ============================================================================

bool ConvertNv12ToRgb24Bt709(const uint8_t* nv12,
                             size_t nv12_size,
                             uint32_t width,
                             uint32_t height,
                             std::vector<uint8_t>* rgb24_out,
                             bool full_range) {
    if (!nv12 || !rgb24_out || width == 0u || height == 0u) return false;
    if ((width % 2u) != 0u || (height % 2u) != 0u) return false;
    const size_t w = static_cast<size_t>(width);
    const size_t h = static_cast<size_t>(height);
    if (w > (std::numeric_limits<size_t>::max() / 3u) / h) return false;
    const size_t y_plane_size = w * h;
    const size_t uv_plane_size = y_plane_size / 2u;
    if (nv12_size < y_plane_size + uv_plane_size) return false;

    const uint8_t* y_plane = nv12;
    const uint8_t* uv_plane = nv12 + y_plane_size;
    rgb24_out->resize(y_plane_size * 3u);

    for (size_t y = 0; y < h; ++y) {
        const size_t uv_row = (y / 2u) * w;
        const size_t y_row = y * w;
        for (size_t x = 0; x < w; ++x) {
            const uint8_t yv = y_plane[y_row + x];
            const size_t uv_idx = uv_row + (x & ~size_t(1u));
            const uint8_t u = uv_plane[uv_idx];
            const uint8_t v = uv_plane[uv_idx + 1u];
            const size_t dst_idx = (y_row + x) * 3u;
            YuvBt709ToRgb(yv, u, v, full_range,
                          &(*rgb24_out)[dst_idx],
                          &(*rgb24_out)[dst_idx + 1u],
                          &(*rgb24_out)[dst_idx + 2u]);
        }
    }
    return true;
}

bool ConvertYuv420ToRgb24Bt709(const uint8_t* yuv420,
                               size_t yuv420_size,
                               uint32_t width,
                               uint32_t height,
                               std::vector<uint8_t>* rgb24_out,
                               bool full_range) {
    if (!yuv420 || !rgb24_out || width == 0u || height == 0u) return false;
    if ((width % 2u) != 0u || (height % 2u) != 0u) return false;
    const size_t w = static_cast<size_t>(width);
    const size_t h = static_cast<size_t>(height);
    if (w > (std::numeric_limits<size_t>::max() / 3u) / h) return false;
    const size_t y_plane_size = w * h;
    const size_t chroma_w = w / 2u;
    const size_t chroma_plane_size = chroma_w * (h / 2u);
    if (yuv420_size < y_plane_size + 2u * chroma_plane_size) return false;

    const uint8_t* y_plane = yuv420;
    const uint8_t* u_plane = yuv420 + y_plane_size;
    const uint8_t* v_plane = u_plane + chroma_plane_size;
    rgb24_out->resize(y_plane_size * 3u);

    for (size_t y = 0; y < h; ++y) {
        const size_t c_row = (y / 2u) * chroma_w;
        const size_t y_row = y * w;
        for (size_t x = 0; x < w; ++x) {
            const uint8_t yv = y_plane[y_row + x];
            const size_t c_idx = c_row + (x / 2u);
            const uint8_t u = u_plane[c_idx];
            const uint8_t v = v_plane[c_idx];
            const size_t dst_idx = (y_row + x) * 3u;
            YuvBt709ToRgb(yv, u, v, full_range,
                          &(*rgb24_out)[dst_idx],
                          &(*rgb24_out)[dst_idx + 1u],
                          &(*rgb24_out)[dst_idx + 2u]);
        }
    }
    return true;
}

bool ConvertImageToRgb24(const RawImageFrame& src,
                         RawImageFrame* rgb_out,
                         bool yuv_full_range) {
    if (!rgb_out || src.width == 0u || src.height == 0u || src.data.empty()) {
        return false;
    }
    const std::string enc = ToLowerEncoding(src.encoding);
    const size_t w = static_cast<size_t>(src.width);
    const size_t h = static_cast<size_t>(src.height);
    if (w > (std::numeric_limits<size_t>::max() / 4u) / h) return false;

    RawImageFrame dst{};
    dst.timestamp_ns = src.timestamp_ns;
    dst.frame_id = src.frame_id;
    dst.width = src.width;
    dst.height = src.height;
    dst.encoding = "rgb8";
    dst.step = src.width * 3u;

    if (enc == "nv12") {
        if (!ConvertNv12ToRgb24Bt709(src.data.data(), src.data.size(),
                                     src.width, src.height, &dst.data, yuv_full_range)) {
            return false;
        }
    } else if (enc == "yuv420" || enc == "i420" || enc == "yuv420p") {
        if (!ConvertYuv420ToRgb24Bt709(src.data.data(), src.data.size(),
                                       src.width, src.height, &dst.data, yuv_full_range)) {
            return false;
        }
    } else if (enc == "rgb8") {
        const size_t row_bytes = w * 3u;
        const size_t src_step = src.step > 0 ? static_cast<size_t>(src.step) : row_bytes;
        if (src_step < row_bytes || src.data.size() < src_step * (h - 1u) + row_bytes) {
            return false;
        }
        if (src_step == row_bytes && src.data.size() == row_bytes * h) {
            dst.data = src.data;
        } else {
            dst.data.resize(row_bytes * h);
            for (size_t y = 0; y < h; ++y) {
                std::memcpy(dst.data.data() + y * row_bytes,
                            src.data.data() + y * src_step,
                            row_bytes);
            }
        }
    } else if (enc == "rgba8" || enc == "bgra8") {
        const bool is_bgra = (enc == "bgra8");
        const size_t src_step = src.step > 0 ? static_cast<size_t>(src.step) : w * 4u;
        if (src_step < w * 4u || src.data.size() < src_step * (h - 1u) + w * 4u) {
            return false;
        }
        dst.data.resize(w * h * 3u);
        for (size_t y = 0; y < h; ++y) {
            const uint8_t* srow = src.data.data() + y * src_step;
            uint8_t* drow = dst.data.data() + y * w * 3u;
            for (size_t x = 0; x < w; ++x) {
                drow[x * 3u + 0u] = srow[x * 4u + (is_bgra ? 2u : 0u)];
                drow[x * 3u + 1u] = srow[x * 4u + 1u];
                drow[x * 3u + 2u] = srow[x * 4u + (is_bgra ? 0u : 2u)];
            }
        }
    } else if (enc == "bgr8") {
        const size_t src_step = src.step > 0 ? static_cast<size_t>(src.step) : w * 3u;
        if (src_step < w * 3u || src.data.size() < src_step * (h - 1u) + w * 3u) {
            return false;
        }
        dst.data.resize(w * h * 3u);
        for (size_t y = 0; y < h; ++y) {
            const uint8_t* srow = src.data.data() + y * src_step;
            uint8_t* drow = dst.data.data() + y * w * 3u;
            for (size_t x = 0; x < w; ++x) {
                drow[x * 3u + 0u] = srow[x * 3u + 2u];
                drow[x * 3u + 1u] = srow[x * 3u + 1u];
                drow[x * 3u + 2u] = srow[x * 3u + 0u];
            }
        }
    } else if (enc == "mono8") {
        const size_t src_step = src.step > 0 ? static_cast<size_t>(src.step) : w;
        if (src_step < w || src.data.size() < src_step * (h - 1u) + w) {
            return false;
        }
        dst.data.resize(w * h * 3u);
        for (size_t y = 0; y < h; ++y) {
            const uint8_t* srow = src.data.data() + y * src_step;
            uint8_t* drow = dst.data.data() + y * w * 3u;
            for (size_t x = 0; x < w; ++x) {
                drow[x * 3u + 0u] = srow[x];
                drow[x * 3u + 1u] = srow[x];
                drow[x * 3u + 2u] = srow[x];
            }
        }
    } else {
        return false;
    }

    *rgb_out = std::move(dst);
    return true;
}

bool EncodeRgbToJpeg(const uint8_t* pixels,
                     uint32_t width,
                     uint32_t height,
                     int channels,
                     int quality,
                     std::vector<uint8_t>* jpeg_out) {
    if (!pixels || !jpeg_out || width == 0u || height == 0u) return false;
    if (channels != 1 && channels != 3 && channels != 4) return false;
    if (width > static_cast<uint32_t>(std::numeric_limits<int>::max()) ||
        height > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
        return false;
    }
    const int clamped_q = std::clamp(quality, 1, 100);
    jpeg_out->clear();
    jpeg_out->reserve(static_cast<size_t>(width) * static_cast<size_t>(height) / 4u + 1024u);

    const int rc = stbi_write_jpg_to_func(
        &StbiWriteToVectorCallback,
        jpeg_out,
        static_cast<int>(width),
        static_cast<int>(height),
        channels,
        pixels,
        clamped_q);
    return rc != 0 && jpeg_out->size() >= 4u &&
           (*jpeg_out)[0] == 0xFFu && (*jpeg_out)[1] == 0xD8u &&
           (*jpeg_out)[jpeg_out->size() - 2u] == 0xFFu &&
           (*jpeg_out)[jpeg_out->size() - 1u] == 0xD9u;
}

bool CompressRawImageToJpeg(const RawImageFrame& raw,
                            int quality,
                            CompressedImageFrame* out,
                            bool yuv_full_range) {
    if (!out || raw.width == 0u || raw.height == 0u || raw.data.empty()) return false;
    const std::string enc = ToLowerEncoding(raw.encoding);
    const size_t w = static_cast<size_t>(raw.width);
    const size_t h = static_cast<size_t>(raw.height);

    out->timestamp_ns = raw.timestamp_ns;
    out->frame_id = raw.frame_id;
    out->format = "jpeg";

    // Fast path: tightly packed RGB24 or RGBA32 directly to JPEG without extra copy.
    if (enc == "rgb8" && (raw.step == 0u || raw.step == raw.width * 3u) &&
        raw.data.size() >= w * h * 3u) {
        return EncodeRgbToJpeg(raw.data.data(), raw.width, raw.height, 3, quality, &out->data);
    }
    if (enc == "rgba8" && (raw.step == 0u || raw.step == raw.width * 4u) &&
        raw.data.size() >= w * h * 4u) {
        return EncodeRgbToJpeg(raw.data.data(), raw.width, raw.height, 4, quality, &out->data);
    }

    RawImageFrame rgb{};
    if (!ConvertImageToRgb24(raw, &rgb, yuv_full_range)) {
        return false;
    }
    return EncodeRgbToJpeg(rgb.data.data(), rgb.width, rgb.height, 3, quality, &out->data);
}

// ============================================================================
// Standard Foxglove & GS-Sim JSON Schemas
// ============================================================================

const std::string& FoxgloveRawImageSchemaJson() {
    static const std::string kSchema = R"json({
  "title": "foxglove.RawImage",
  "description": "A raw image",
  "$comment": "Generated by gs-sim-mcap-1.0",
  "type": "object",
  "properties": {
    "timestamp": {
      "type": "object",
      "title": "time",
      "properties": {
        "sec": {"type": "integer", "minimum": 0},
        "nsec": {"type": "integer", "minimum": 0, "maximum": 999999999}
      }
    },
    "frame_id": {"type": "string"},
    "width": {"type": "integer", "minimum": 0},
    "height": {"type": "integer", "minimum": 0},
    "encoding": {"type": "string"},
    "step": {"type": "integer", "minimum": 0},
    "data": {"type": "string", "contentEncoding": "base64"}
  }
})json";
    return kSchema;
}

const std::string& FoxgloveCompressedImageSchemaJson() {
    static const std::string kSchema = R"json({
  "title": "foxglove.CompressedImage",
  "description": "A compressed image",
  "$comment": "Generated by gs-sim-mcap-1.0",
  "type": "object",
  "properties": {
    "timestamp": {
      "type": "object",
      "title": "time",
      "properties": {
        "sec": {"type": "integer", "minimum": 0},
        "nsec": {"type": "integer", "minimum": 0, "maximum": 999999999}
      }
    },
    "frame_id": {"type": "string"},
    "data": {"type": "string", "contentEncoding": "base64"},
    "format": {"type": "string"}
  }
})json";
    return kSchema;
}

const std::string& FoxgloveCameraCalibrationSchemaJson() {
    static const std::string kSchema = R"json({
  "title": "foxglove.CameraCalibration",
  "description": "Camera calibration parameters",
  "$comment": "Generated by gs-sim-mcap-1.0",
  "type": "object",
  "properties": {
    "timestamp": {
      "type": "object",
      "title": "time",
      "properties": {
        "sec": {"type": "integer", "minimum": 0},
        "nsec": {"type": "integer", "minimum": 0, "maximum": 999999999}
      }
    },
    "frame_id": {"type": "string"},
    "width": {"type": "integer", "minimum": 0},
    "height": {"type": "integer", "minimum": 0},
    "distortion_model": {"type": "string"},
    "D": {"type": "array", "items": {"type": "number"}},
    "K": {"type": "array", "items": {"type": "number"}, "minItems": 9, "maxItems": 9},
    "R": {"type": "array", "items": {"type": "number"}, "minItems": 9, "maxItems": 9},
    "P": {"type": "array", "items": {"type": "number"}, "minItems": 12, "maxItems": 12}
  }
})json";
    return kSchema;
}

const std::string& FoxglovePointCloudSchemaJson() {
    static const std::string kSchema = R"json({
  "title": "foxglove.PointCloud",
  "description": "A collection of N-dimensional points, which may contain additional fields with information like normals, intensity, etc.",
  "$comment": "Generated by gs-sim-mcap-1.0",
  "type": "object",
  "properties": {
    "timestamp": {
      "type": "object",
      "title": "time",
      "properties": {
        "sec": {"type": "integer", "minimum": 0},
        "nsec": {"type": "integer", "minimum": 0, "maximum": 999999999}
      }
    },
    "frame_id": {"type": "string"},
    "pose": {
      "title": "foxglove.Pose",
      "type": "object",
      "properties": {
        "position": {
          "type": "object",
          "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}}
        },
        "orientation": {
          "type": "object",
          "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}, "w": {"type": "number"}}
        }
      }
    },
    "point_stride": {"type": "integer", "minimum": 0},
    "fields": {
      "type": "array",
      "items": {
        "title": "foxglove.PackedElementField",
        "type": "object",
        "properties": {
          "name": {"type": "string"},
          "offset": {"type": "integer", "minimum": 0},
          "type": {"type": "integer"}
        }
      }
    },
    "data": {"type": "string", "contentEncoding": "base64"}
  }
})json";
    return kSchema;
}

const std::string& FoxgloveSceneUpdateSchemaJson() {
    static const std::string kSchema = R"json({
  "title": "foxglove.SceneUpdate",
  "description": "An update to the entities displayed in a 3D scene",
  "$comment": "Generated by gs-sim-mcap-1.0",
  "type": "object",
  "properties": {
    "deletions": {
      "type": "array",
      "items": {
        "type": "object",
        "properties": {
          "timestamp": {
            "type": "object",
            "properties": {"sec": {"type": "integer"}, "nsec": {"type": "integer"}}
          },
          "type": {"type": "integer"},
          "id": {"type": "string"}
        }
      }
    },
    "entities": {
      "type": "array",
      "items": {
        "title": "foxglove.SceneEntity",
        "type": "object",
        "properties": {
          "timestamp": {
            "type": "object",
            "properties": {"sec": {"type": "integer"}, "nsec": {"type": "integer"}}
          },
          "frame_id": {"type": "string"},
          "id": {"type": "string"},
          "lifetime": {
            "type": "object",
            "properties": {"sec": {"type": "integer"}, "nsec": {"type": "integer"}}
          },
          "frame_locked": {"type": "boolean"},
          "metadata": {
            "type": "array",
            "items": {
              "type": "object",
              "properties": {"key": {"type": "string"}, "value": {"type": "string"}}
            }
          },
          "arrows": {
            "type": "array",
            "items": {
              "title": "foxglove.ArrowPrimitive",
              "type": "object",
              "properties": {
                "pose": {
                  "title": "foxglove.Pose",
                  "type": "object",
                  "properties": {
                    "position": {
                      "type": "object",
                      "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}}
                    },
                    "orientation": {
                      "type": "object",
                      "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}, "w": {"type": "number"}}
                    }
                  }
                },
                "shaft_length": {"type": "number"},
                "shaft_diameter": {"type": "number"},
                "head_length": {"type": "number"},
                "head_diameter": {"type": "number"},
                "color": {
                  "title": "foxglove.Color",
                  "type": "object",
                  "properties": {"r": {"type": "number"}, "g": {"type": "number"}, "b": {"type": "number"}, "a": {"type": "number"}}
                }
              }
            }
          },
          "cubes": {
            "type": "array",
            "items": {
              "title": "foxglove.CubePrimitive",
              "type": "object",
              "properties": {
                "pose": {
                  "title": "foxglove.Pose",
                  "type": "object",
                  "properties": {
                    "position": {
                      "type": "object",
                      "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}}
                    },
                    "orientation": {
                      "type": "object",
                      "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}, "w": {"type": "number"}}
                    }
                  }
                },
                "size": {
                  "title": "foxglove.Vector3",
                  "type": "object",
                  "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}}
                },
                "color": {
                  "title": "foxglove.Color",
                  "type": "object",
                  "properties": {"r": {"type": "number"}, "g": {"type": "number"}, "b": {"type": "number"}, "a": {"type": "number"}}
                }
              }
            }
          },
          "spheres": {
            "type": "array",
            "items": {
              "title": "foxglove.SpherePrimitive",
              "type": "object",
              "properties": {
                "pose": {
                  "title": "foxglove.Pose",
                  "type": "object",
                  "properties": {
                    "position": {
                      "type": "object",
                      "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}}
                    },
                    "orientation": {
                      "type": "object",
                      "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}, "w": {"type": "number"}}
                    }
                  }
                },
                "size": {
                  "title": "foxglove.Vector3",
                  "type": "object",
                  "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}}
                },
                "color": {
                  "title": "foxglove.Color",
                  "type": "object",
                  "properties": {"r": {"type": "number"}, "g": {"type": "number"}, "b": {"type": "number"}, "a": {"type": "number"}}
                }
              }
            }
          },
          "lines": {
            "type": "array",
            "items": {
              "title": "foxglove.LinePrimitive",
              "type": "object",
              "properties": {
                "type": {"type": "integer"},
                "pose": {
                  "title": "foxglove.Pose",
                  "type": "object",
                  "properties": {
                    "position": {
                      "type": "object",
                      "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}}
                    },
                    "orientation": {
                      "type": "object",
                      "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}, "w": {"type": "number"}}
                    }
                  }
                },
                "thickness": {"type": "number"},
                "scale_invariant": {"type": "boolean"},
                "points": {
                  "type": "array",
                  "items": {
                    "title": "foxglove.Point3",
                    "type": "object",
                    "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}}
                  }
                },
                "color": {
                  "title": "foxglove.Color",
                  "type": "object",
                  "properties": {"r": {"type": "number"}, "g": {"type": "number"}, "b": {"type": "number"}, "a": {"type": "number"}}
                },
                "colors": {
                  "type": "array",
                  "items": {
                    "title": "foxglove.Color",
                    "type": "object",
                    "properties": {"r": {"type": "number"}, "g": {"type": "number"}, "b": {"type": "number"}, "a": {"type": "number"}}
                  }
                },
                "indices": {
                  "type": "array",
                  "items": {"type": "integer", "minimum": 0}
                }
              }
            }
          },
          "texts": {
            "type": "array",
            "items": {
              "title": "foxglove.TextPrimitive",
              "type": "object",
              "properties": {
                "pose": {
                  "title": "foxglove.Pose",
                  "type": "object",
                  "properties": {
                    "position": {
                      "type": "object",
                      "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}}
                    },
                    "orientation": {
                      "type": "object",
                      "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}, "w": {"type": "number"}}
                    }
                  }
                },
                "billboard": {"type": "boolean"},
                "font_size": {"type": "number"},
                "scale_invariant": {"type": "boolean"},
                "color": {
                  "title": "foxglove.Color",
                  "type": "object",
                  "properties": {"r": {"type": "number"}, "g": {"type": "number"}, "b": {"type": "number"}, "a": {"type": "number"}}
                },
                "text": {"type": "string"}
              }
            }
          }
        }
      }
    }
  }
})json";
    return kSchema;
}

const std::string& FoxgloveFrameTransformsSchemaJson() {
    static const std::string kSchema = R"json({
  "title": "foxglove.FrameTransforms",
  "description": "An array of FrameTransform messages",
  "$comment": "Generated by gs-sim-mcap-1.0",
  "type": "object",
  "properties": {
    "transforms": {
      "type": "array",
      "items": {
        "title": "foxglove.FrameTransform",
        "type": "object",
        "properties": {
          "timestamp": {
            "type": "object",
            "properties": {"sec": {"type": "integer"}, "nsec": {"type": "integer"}}
          },
          "parent_frame_id": {"type": "string"},
          "child_frame_id": {"type": "string"},
          "translation": {
            "type": "object",
            "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}}
          },
          "rotation": {
            "type": "object",
            "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}, "w": {"type": "number"}}
          }
        }
      }
    }
  }
})json";
    return kSchema;
}

const std::string& FoxgloveLocationFixSchemaJson() {
    static const std::string kSchema = R"json({
  "title": "foxglove.LocationFix",
  "description": "A navigation satellite fix for any Global Navigation Satellite System",
  "$comment": "Generated by gs-sim-mcap-1.0",
  "type": "object",
  "properties": {
    "timestamp": {
      "type": "object",
      "title": "time",
      "properties": {
        "sec": {"type": "integer", "minimum": 0},
        "nsec": {"type": "integer", "minimum": 0, "maximum": 999999999}
      }
    },
    "frame_id": {"type": "string"},
    "latitude": {"type": "number"},
    "longitude": {"type": "number"},
    "altitude": {"type": "number"},
    "position_covariance": {
      "type": "array",
      "items": {"type": "number"},
      "minItems": 9,
      "maxItems": 9
    },
    "position_covariance_type": {"type": "integer", "minimum": 0, "maximum": 3}
  }
})json";
    return kSchema;
}

const std::string& GsSimImuSchemaJson() {
    static const std::string kSchema = R"json({
  "title": "gs_sim.Imu",
  "description": "GS-Sim 6-DOF IMU linear acceleration and angular velocity",
  "type": "object",
  "properties": {
    "timestamp": {
      "type": "object",
      "properties": {"sec": {"type": "integer"}, "nsec": {"type": "integer"}}
    },
    "frame_id": {"type": "string"},
    "linear_acceleration": {
      "type": "object",
      "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}}
    },
    "angular_velocity": {
      "type": "object",
      "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}}
    },
    "has_gyro": {"type": "boolean"}
  }
})json";
    return kSchema;
}

const std::string& GsSimGnssTelemetrySchemaJson() {
    static const std::string kSchema = R"json({
  "title": "gs_sim.GnssTelemetry",
  "description": "GS-Sim GNSS position, ENU velocity, and fix status telemetry",
  "type": "object",
  "properties": {
    "timestamp": {
      "type": "object",
      "properties": {"sec": {"type": "integer"}, "nsec": {"type": "integer"}}
    },
    "frame_id": {"type": "string"},
    "latitude": {"type": "number"},
    "longitude": {"type": "number"},
    "altitude": {"type": "number"},
    "velocity_enu": {
      "type": "object",
      "properties": {"east": {"type": "number"}, "north": {"type": "number"}, "up": {"type": "number"}}
    },
    "has_velocity_and_fix": {"type": "boolean"},
    "fix_status": {"type": "integer", "minimum": 0},
    "valid": {"type": "boolean"}
  }
})json";
    return kSchema;
}

const std::string& GsSimTelemetrySchemaJson() {
    static const std::string kSchema = R"json({
  "title": "gs_sim.Telemetry",
  "description": "GS-Sim ego vehicle 4-wheel chassis, stability, and frame timing telemetry",
  "type": "object",
  "properties": {
    "timestamp": {
      "type": "object",
      "properties": {"sec": {"type": "integer"}, "nsec": {"type": "integer"}}
    },
    "step_index": {"type": "integer", "minimum": 0},
    "sim_time_s": {"type": "number"},
    "weather_preset": {"type": "string"},
    "ego": {
      "type": "object",
      "properties": {
        "x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"},
        "vx": {"type": "number"}, "vy": {"type": "number"}, "vz": {"type": "number"},
        "speed_mps": {"type": "number"}, "yaw_rad": {"type": "number"},
        "steering_rad": {"type": "number"}, "throttle": {"type": "number"},
        "brake": {"type": "number"}, "odometer_m": {"type": "number"},
        "gear": {"type": "string"}
      }
    },
    "wheels": {
      "type": "object",
      "properties": {
        "fl_radps": {"type": "number"}, "fr_radps": {"type": "number"},
        "rl_radps": {"type": "number"}, "rr_radps": {"type": "number"},
        "fl_slip": {"type": "number"}, "fr_slip": {"type": "number"},
        "rl_slip": {"type": "number"}, "rr_slip": {"type": "number"}
      }
    },
    "stability": {
      "type": "object",
      "properties": {
        "abs_active": {"type": "boolean"},
        "esc_active": {"type": "boolean"},
        "tcs_active": {"type": "boolean"}
      }
    },
    "timing_ms": {
      "type": "object",
      "properties": {
        "step_total_ms": {"type": "number"},
        "physics_ms": {"type": "number"},
        "render_gpu_ms": {"type": "number"},
        "sensor_cpu_ms": {"type": "number"},
        "fps": {"type": "number"}
      }
    }
  }
})json";
    return kSchema;
}

// ============================================================================
// JSON Payload Builders
// ============================================================================

nlohmann::json BuildRawImageJson(const RawImageFrame& frame) {
    // Never forward unsupported planar NV12/YUV420 directly into foxglove.RawImage;
    // convert to true BT.709 RGB24 first so Foxglove/Lichtblick renders accurate colors.
    const std::string enc_lower = ToLowerEncoding(frame.encoding);
    if (enc_lower == "nv12" || enc_lower == "yuv420" || enc_lower == "i420" ||
        enc_lower == "yuv420p") {
        RawImageFrame rgb{};
        if (ConvertImageToRgb24(frame, &rgb, /*yuv_full_range=*/true)) {
            return nlohmann::json{
                {"timestamp", MakeTimestampJson(rgb.timestamp_ns)},
                {"frame_id", rgb.frame_id},
                {"width", rgb.width},
                {"height", rgb.height},
                {"encoding", rgb.encoding},
                {"step", rgb.step},
                {"data", Base64Encode(rgb.data)},
            };
        }
    }
    const uint32_t stride =
        frame.step > 0 ? frame.step : frame.width * BytesPerPixelForEncoding(frame.encoding);
    return nlohmann::json{
        {"timestamp", MakeTimestampJson(frame.timestamp_ns)},
        {"frame_id", frame.frame_id},
        {"width", frame.width},
        {"height", frame.height},
        {"encoding", frame.encoding},
        {"step", stride},
        {"data", Base64Encode(frame.data)},
    };
}

nlohmann::json BuildCompressedImageJson(const CompressedImageFrame& frame) {
    return nlohmann::json{
        {"timestamp", MakeTimestampJson(frame.timestamp_ns)},
        {"frame_id", frame.frame_id},
        {"format", frame.format.empty() ? std::string("jpeg") : frame.format},
        {"data", Base64Encode(frame.data)},
    };
}

nlohmann::json BuildCameraCalibrationJson(const CameraCalibrationFrame& cal) {
    return nlohmann::json{
        {"timestamp", MakeTimestampJson(cal.timestamp_ns)},
        {"frame_id", cal.frame_id},
        {"width", cal.width},
        {"height", cal.height},
        {"distortion_model", cal.distortion_model},
        {"D", cal.d},
        {"K", cal.k},
        {"R", cal.r},
        {"P", cal.p},
    };
}

nlohmann::json BuildPointCloudJson(const PointCloudFrame& cloud) {
    // Pack points as little-endian float32 (x, y, z, intensity) -> 16 bytes per point.
    constexpr uint32_t kStride = 16u;
    std::vector<uint8_t> raw;
    raw.reserve(cloud.points.size() * kStride);
    auto append_f32 = [&](float v) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        AppendU32(raw, bits);
    };
    for (const auto& pt : cloud.points) {
        append_f32(pt.x);
        append_f32(pt.y);
        append_f32(pt.z);
        append_f32(pt.intensity);
    }

    // Foxglove PackedElementField::NumericType::FLOAT32 == 7.
    nlohmann::json fields = nlohmann::json::array({
        {{"name", "x"}, {"offset", 0}, {"type", 7}},
        {{"name", "y"}, {"offset", 4}, {"type", 7}},
        {{"name", "z"}, {"offset", 8}, {"type", 7}},
        {{"name", "intensity"}, {"offset", 12}, {"type", 7}},
    });

    return nlohmann::json{
        {"timestamp", MakeTimestampJson(cloud.timestamp_ns)},
        {"frame_id", cloud.frame_id},
        {"pose",
         {
             {"position", {{"x", cloud.pose_x}, {"y", cloud.pose_y}, {"z", cloud.pose_z}}},
             {"orientation",
              {{"x", cloud.pose_qx},
               {"y", cloud.pose_qy},
               {"z", cloud.pose_qz},
               {"w", cloud.pose_qw}}},
         }},
        {"point_stride", kStride},
        {"fields", std::move(fields)},
        {"data", Base64Encode(raw)},
    };
}

nlohmann::json BuildSceneUpdateJson(const SceneUpdateFrame& scene) {
    nlohmann::json deletions = nlohmann::json::array();
    nlohmann::json entities = nlohmann::json::array();
    const nlohmann::json ts = MakeTimestampJson(scene.timestamp_ns);

    if (scene.clear_previous) {
        deletions.push_back({
            {"timestamp", ts},
            {"type", 1},  // foxglove.SceneEntityDeletion.Type.ALL
            {"id", ""},
        });
    }

    for (const auto& box : scene.boxes) {
        nlohmann::json cube = {
            {"pose",
             {
                 {"position", {{"x", box.x}, {"y", box.y}, {"z", box.z}}},
                 {"orientation", {{"x", box.qx}, {"y", box.qy}, {"z", box.qz}, {"w", box.qw}}},
             }},
            {"size", {{"x", box.size_x}, {"y", box.size_y}, {"z", box.size_z}}},
            {"color",
             {{"r", box.color.r}, {"g", box.color.g}, {"b", box.color.b}, {"a", box.color.a}}},
        };
        nlohmann::json texts = nlohmann::json::array();
        if (!box.label.empty()) {
            texts.push_back({
                {"pose",
                 {
                     {"position",
                      {{"x", box.x}, {"y", box.y}, {"z", box.z + box.size_z * 0.65 + 0.4}}},
                     {"orientation", {{"x", 0.0}, {"y", 0.0}, {"z", 0.0}, {"w", 1.0}}},
                 }},
                {"billboard", true},
                {"font_size", 0.45},
                {"scale_invariant", false},
                {"color", {{"r", 1.0}, {"g", 1.0}, {"b", 1.0}, {"a", 0.95}}},
                {"text", box.label},
            });
        }
        entities.push_back({
            {"timestamp", ts},
            {"frame_id", scene.frame_id},
            {"id", box.id},
            {"lifetime", {{"sec", 0}, {"nsec", 0}}},
            {"frame_locked", true},
            {"metadata", nlohmann::json::array()},
            {"arrows", nlohmann::json::array()},
            {"cubes", nlohmann::json::array({std::move(cube)})},
            {"spheres", nlohmann::json::array()},
            {"lines", nlohmann::json::array()},
            {"texts", std::move(texts)},
        });
    }

    for (const auto& sp : scene.spheres) {
        nlohmann::json sphere = {
            {"pose",
             {
                 {"position", {{"x", sp.x}, {"y", sp.y}, {"z", sp.z}}},
                 {"orientation", {{"x", 0.0}, {"y", 0.0}, {"z", 0.0}, {"w", 1.0}}},
             }},
            {"size", {{"x", sp.diameter}, {"y", sp.diameter}, {"z", sp.diameter}}},
            {"color",
             {{"r", sp.color.r}, {"g", sp.color.g}, {"b", sp.color.b}, {"a", sp.color.a}}},
        };
        nlohmann::json texts = nlohmann::json::array();
        if (!sp.label.empty()) {
            texts.push_back({
                {"pose",
                 {
                     {"position", {{"x", sp.x}, {"y", sp.y}, {"z", sp.z + sp.diameter + 0.25}}},
                     {"orientation", {{"x", 0.0}, {"y", 0.0}, {"z", 0.0}, {"w", 1.0}}},
                 }},
                {"billboard", true},
                {"font_size", 0.35},
                {"scale_invariant", false},
                {"color", {{"r", 1.0}, {"g", 1.0}, {"b", 1.0}, {"a", 0.95}}},
                {"text", sp.label},
            });
        }
        entities.push_back({
            {"timestamp", ts},
            {"frame_id", scene.frame_id},
            {"id", sp.id},
            {"lifetime", {{"sec", 0}, {"nsec", 0}}},
            {"frame_locked", true},
            {"metadata", nlohmann::json::array()},
            {"arrows", nlohmann::json::array()},
            {"cubes", nlohmann::json::array()},
            {"spheres", nlohmann::json::array({std::move(sphere)})},
            {"lines", nlohmann::json::array()},
            {"texts", std::move(texts)},
        });
    }

    for (const auto& ar : scene.arrows) {
        nlohmann::json arrow = {
            {"pose",
             {
                 {"position", {{"x", ar.x}, {"y", ar.y}, {"z", ar.z}}},
                 {"orientation", {{"x", ar.qx}, {"y", ar.qy}, {"z", ar.qz}, {"w", ar.qw}}},
             }},
            {"shaft_length", ar.shaft_length},
            {"shaft_diameter", ar.shaft_diameter},
            {"head_length", ar.head_length},
            {"head_diameter", ar.head_diameter},
            {"color",
             {{"r", ar.color.r}, {"g", ar.color.g}, {"b", ar.color.b}, {"a", ar.color.a}}},
        };
        entities.push_back({
            {"timestamp", ts},
            {"frame_id", scene.frame_id},
            {"id", ar.id},
            {"lifetime", {{"sec", 0}, {"nsec", 0}}},
            {"frame_locked", true},
            {"metadata", nlohmann::json::array()},
            {"arrows", nlohmann::json::array({std::move(arrow)})},
            {"cubes", nlohmann::json::array()},
            {"spheres", nlohmann::json::array()},
            {"lines", nlohmann::json::array()},
            {"texts", nlohmann::json::array()},
        });
    }

    for (const auto& traj : scene.trajectories) {
        nlohmann::json pts = nlohmann::json::array();
        for (const auto& p : traj.points) {
            pts.push_back({{"x", p.x}, {"y", p.y}, {"z", p.z}});
        }
        nlohmann::json line = {
            {"type", 0},  // LINE_STRIP
            {"pose",
             {
                 {"position", {{"x", 0.0}, {"y", 0.0}, {"z", 0.0}}},
                 {"orientation", {{"x", 0.0}, {"y", 0.0}, {"z", 0.0}, {"w", 1.0}}},
             }},
            {"thickness", traj.thickness},
            {"scale_invariant", false},
            {"points", std::move(pts)},
            {"color",
             {{"r", traj.color.r},
              {"g", traj.color.g},
              {"b", traj.color.b},
              {"a", traj.color.a}}},
        };
        entities.push_back({
            {"timestamp", ts},
            {"frame_id", scene.frame_id},
            {"id", traj.id},
            {"lifetime", {{"sec", 0}, {"nsec", 0}}},
            {"frame_locked", true},
            {"metadata", nlohmann::json::array()},
            {"arrows", nlohmann::json::array()},
            {"cubes", nlohmann::json::array()},
            {"spheres", nlohmann::json::array()},
            {"lines", nlohmann::json::array({std::move(line)})},
            {"texts", nlohmann::json::array()},
        });
    }

    return nlohmann::json{
        {"deletions", std::move(deletions)},
        {"entities", std::move(entities)},
    };
}

nlohmann::json BuildFrameTransformsJson(const FrameTransformsFrame& tf) {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& item : tf.transforms) {
        const uint64_t ts_ns = item.timestamp_ns != 0 ? item.timestamp_ns : tf.timestamp_ns;
        arr.push_back({
            {"timestamp", MakeTimestampJson(ts_ns)},
            {"parent_frame_id", item.parent_frame_id},
            {"child_frame_id", item.child_frame_id},
            {"translation", {{"x", item.tx}, {"y", item.ty}, {"z", item.tz}}},
            {"rotation", {{"x", item.qx}, {"y", item.qy}, {"z", item.qz}, {"w", item.qw}}},
        });
    }
    return nlohmann::json{
        {"transforms", std::move(arr)},
    };
}

nlohmann::json BuildImuJson(const ImuFrame& imu) {
    return nlohmann::json{
        {"timestamp", MakeTimestampJson(imu.timestamp_ns)},
        {"frame_id", imu.frame_id},
        {"linear_acceleration", {{"x", imu.accel_x}, {"y", imu.accel_y}, {"z", imu.accel_z}}},
        {"angular_velocity", {{"x", imu.gyro_x}, {"y", imu.gyro_y}, {"z", imu.gyro_z}}},
        {"has_gyro", imu.has_gyro},
    };
}

nlohmann::json BuildLocationFixJson(const LocationFixFrame& fix) {
    return nlohmann::json{
        {"timestamp", MakeTimestampJson(fix.timestamp_ns)},
        {"frame_id", fix.frame_id},
        {"latitude", fix.latitude},
        {"longitude", fix.longitude},
        {"altitude", fix.altitude},
        {"position_covariance", fix.position_covariance},
        {"position_covariance_type", fix.position_covariance_type},
    };
}

nlohmann::json BuildGnssTelemetryJson(const LocationFixFrame& fix) {
    return nlohmann::json{
        {"timestamp", MakeTimestampJson(fix.timestamp_ns)},
        {"frame_id", fix.frame_id},
        {"latitude", fix.latitude},
        {"longitude", fix.longitude},
        {"altitude", fix.altitude},
        {"velocity_enu",
         {{"east", fix.vel_east_mps}, {"north", fix.vel_north_mps}, {"up", fix.vel_up_mps}}},
        {"has_velocity_and_fix", fix.has_velocity_and_fix},
        {"fix_status", fix.fix_status},
        {"valid", fix.valid},
    };
}

nlohmann::json BuildTelemetryJson(const TelemetryFrame& t) {
    return nlohmann::json{
        {"timestamp", MakeTimestampJson(t.timestamp_ns)},
        {"step_index", t.step_index},
        {"sim_time_s", t.sim_time_s},
        {"weather_preset", t.weather_preset},
        {"ego",
         {
             {"x", t.ego_x},
             {"y", t.ego_y},
             {"z", t.ego_z},
             {"vx", t.ego_vx},
             {"vy", t.ego_vy},
             {"vz", t.ego_vz},
             {"speed_mps", t.speed_mps},
             {"yaw_rad", t.yaw_rad},
             {"steering_rad", t.steering_rad},
             {"throttle", t.throttle},
             {"brake", t.brake},
             {"odometer_m", t.odometer_m},
             {"gear", t.gear},
         }},
        {"wheels",
         {
             {"fl_radps", t.wheel_fl_radps},
             {"fr_radps", t.wheel_fr_radps},
             {"rl_radps", t.wheel_rl_radps},
             {"rr_radps", t.wheel_rr_radps},
             {"fl_slip", t.wheel_fl_slip},
             {"fr_slip", t.wheel_fr_slip},
             {"rl_slip", t.wheel_rl_slip},
             {"rr_slip", t.wheel_rr_slip},
         }},
        {"stability",
         {
             {"abs_active", t.abs_active},
             {"esc_active", t.esc_active},
             {"tcs_active", t.tcs_active},
         }},
        {"timing_ms",
         {
             {"step_total_ms", t.step_total_ms},
             {"physics_ms", t.physics_ms},
             {"render_gpu_ms", t.render_gpu_ms},
             {"sensor_cpu_ms", t.sensor_cpu_ms},
             {"fps", t.fps},
         }},
    };
}

// ============================================================================
// McapWriter Implementation
// ============================================================================

McapWriter::~McapWriter() {
    Close();
}

bool McapWriter::Open(const std::string& file_path,
                      const std::string& profile,
                      const std::string& library) {
    return Open(file_path, McapWriterOptions{}, profile, library);
}

bool McapWriter::Open(const std::string& file_path,
                      const McapWriterOptions& options,
                      const std::string& profile,
                      const std::string& library) {
    std::lock_guard<std::mutex> lk(mu_);
    if (open_) {
        return false;
    }

    McapWriterOptions normalized_opts = options;
    const std::string comp_lower = ToLowerEncoding(normalized_opts.compression);
    if (comp_lower.empty() || comp_lower == "none") {
        normalized_opts.compression.clear();
    } else if (comp_lower == "lz4") {
        normalized_opts.compression = "lz4";
    } else {
        // Reject unsupported compression codec cleanly (fail closed).
        return false;
    }

    std::vector<uint8_t> hdr_body;
    if (!AppendString(hdr_body, profile) || !AppendString(hdr_body, library)) {
        return false;
    }

    out_.open(file_path, std::ios::binary | std::ios::trunc);
    if (!out_.is_open()) {
        return false;
    }

    file_path_ = file_path;
    options_ = std::move(normalized_opts);
    bytes_written_ = 0;
    data_crc_.Reset();
    next_schema_id_ = 1;
    next_channel_id_ = 1;
    schemas_.clear();
    channels_.clear();
    registered_schema_ids_.clear();
    registered_channel_ids_.clear();
    chunk_buf_.clear();
    chunk_msg_count_ = 0;
    chunk_start_time_ns_ = 0;
    chunk_end_time_ns_ = 0;
    chunk_msg_indices_.clear();
    chunk_indexes_.clear();
    message_count_ = 0;
    message_start_time_ns_ = 0;
    message_end_time_ns_ = 0;
    channel_message_counts_.clear();
    open_ = true;

    // 1. Leading 8-byte Magic (included in data_section_crc per MCAP v1.0 spec)
    if (!WriteRawBytesLocked(kMcapMagic, sizeof(kMcapMagic), /*update_data_crc=*/true)) {
        out_.close();
        open_ = false;
        return false;
    }

    // 2. Header record (op 0x01)
    if (!WriteRecordLocked(kOpHeader, hdr_body, /*update_data_crc=*/true)) {
        out_.close();
        open_ = false;
        return false;
    }

    return true;
}

bool McapWriter::Flush() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!open_) {
        return false;
    }
    if (!FlushChunkLocked()) {
        return false;
    }
    out_.flush();
    return out_.good();
}

bool McapWriter::FlushChunkLocked() {
    if (chunk_buf_.empty()) {
        return true;
    }

    const uint64_t uncomp_size = static_cast<uint64_t>(chunk_buf_.size());
    const uint32_t uncomp_crc = Crc32::Compute(chunk_buf_.data(), chunk_buf_.size());
    const std::string compression = options_.compression;  // "" or "lz4"

    const uint8_t* payload_ptr = chunk_buf_.data();
    size_t payload_size = chunk_buf_.size();
    std::vector<uint8_t> compressed_buf;
    if (compression == "lz4") {
        if (!Lz4FrameCompress(chunk_buf_.data(), chunk_buf_.size(), &compressed_buf)) {
            return false;
        }
        payload_ptr = compressed_buf.data();
        payload_size = compressed_buf.size();
    }
    const uint64_t records_len = static_cast<uint64_t>(payload_size);

    // Chunk record body:
    //   uint64 message_start_time + uint64 message_end_time + uint64 uncompressed_size +
    //   uint32 uncompressed_crc + string compression (uint32 len + bytes) +
    //   uint64 records_len + records bytes
    std::vector<uint8_t> chunk_prefix;
    chunk_prefix.reserve(9u + 8u + 8u + 8u + 4u + 4u + compression.size() + 8u);
    const uint64_t chunk_body_len =
        8ULL + 8ULL + 8ULL + 4ULL + 4ULL + static_cast<uint64_t>(compression.size()) +
        8ULL + records_len;

    const uint64_t chunk_start_offset = bytes_written_;
    AppendU8(chunk_prefix, kOpChunk);
    AppendU64(chunk_prefix, chunk_body_len);
    AppendU64(chunk_prefix, chunk_start_time_ns_);
    AppendU64(chunk_prefix, chunk_end_time_ns_);
    AppendU64(chunk_prefix, uncomp_size);
    AppendU32(chunk_prefix, uncomp_crc);
    if (!AppendString(chunk_prefix, compression)) {
        return false;
    }
    AppendU64(chunk_prefix, records_len);

    if (!WriteRawBytesLocked(chunk_prefix.data(), chunk_prefix.size(), /*update_data_crc=*/true)) {
        return false;
    }
    if (!WriteRawBytesLocked(payload_ptr, payload_size, /*update_data_crc=*/true)) {
        return false;
    }
    const uint64_t chunk_length = bytes_written_ - chunk_start_offset;

    // Emit one MessageIndex (op 0x07) per channel present in this Chunk immediately after it.
    const uint64_t msg_idx_start = bytes_written_;
    std::map<uint16_t, uint64_t> msg_idx_offsets;
    for (const auto& kv : chunk_msg_indices_) {
        const uint16_t ch_id = kv.first;
        const auto& entries = kv.second;
        if (entries.size() >
            static_cast<size_t>(std::numeric_limits<uint32_t>::max()) / 16u) {
            return false;
        }
        msg_idx_offsets[ch_id] = bytes_written_;

        std::vector<uint8_t> mi_body;
        mi_body.reserve(2u + 4u + entries.size() * 16u);
        AppendU16(mi_body, ch_id);
        AppendU32(mi_body, static_cast<uint32_t>(entries.size() * 16u));
        for (const auto& e : entries) {
            AppendU64(mi_body, e.log_time_ns);
            AppendU64(mi_body, e.offset);
        }
        if (!WriteRecordLocked(kOpMessageIndex, mi_body, /*update_data_crc=*/true)) {
            return false;
        }
    }
    const uint64_t msg_idx_length = bytes_written_ - msg_idx_start;

    McapChunkIndexRecord ci{};
    ci.message_start_time_ns = chunk_start_time_ns_;
    ci.message_end_time_ns = chunk_end_time_ns_;
    ci.chunk_start_offset = chunk_start_offset;
    ci.chunk_length = chunk_length;
    ci.message_index_offsets = std::move(msg_idx_offsets);
    ci.message_index_length = msg_idx_length;
    ci.compression = compression;
    ci.compressed_size = records_len;
    ci.uncompressed_size = uncomp_size;
    chunk_indexes_.push_back(std::move(ci));

    chunk_buf_.clear();
    chunk_msg_count_ = 0;
    chunk_start_time_ns_ = 0;
    chunk_end_time_ns_ = 0;
    chunk_msg_indices_.clear();

    out_.flush();
    return out_.good();
}

bool McapWriter::Close() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!open_) {
        return true;
    }

    bool ok = true;

    // 0. Flush any buffered chunk + MessageIndex records into the Data section
    ok = ok && FlushChunkLocked();

    // 1. DataEnd record (op 0x0F): CRC32 of all bytes from byte 0 up to DataEnd opcode
    const uint32_t data_crc = data_crc_.Finalize();
    std::vector<uint8_t> data_end_body;
    AppendU32(data_end_body, data_crc);
    ok = ok && WriteRecordLocked(kOpDataEnd, data_end_body, /*update_data_crc=*/false);

    // 2. Summary Section (grouped by opcode: Schema -> Channel -> ChunkIndex -> Statistics)
    const uint64_t summary_start = bytes_written_;
    Crc32 summary_crc;

    struct OffsetGroup {
        uint8_t opcode = 0;
        uint64_t start = 0;
        uint64_t length = 0;
    };
    std::vector<OffsetGroup> groups;

    if (!schemas_.empty()) {
        const uint64_t g_start = bytes_written_;
        for (const auto& s : schemas_) {
            std::vector<uint8_t> body;
            ok = ok && SerializeSchemaBody(s, &body) &&
                 WriteRecordLocked(kOpSchema, body, false, &summary_crc);
        }
        groups.push_back({kOpSchema, g_start, bytes_written_ - g_start});
    }

    if (!channels_.empty()) {
        const uint64_t g_start = bytes_written_;
        for (const auto& c : channels_) {
            std::vector<uint8_t> body;
            ok = ok && SerializeChannelBody(c, &body) &&
                 WriteRecordLocked(kOpChannel, body, false, &summary_crc);
        }
        groups.push_back({kOpChannel, g_start, bytes_written_ - g_start});
    }

    if (!chunk_indexes_.empty()) {
        const uint64_t g_start = bytes_written_;
        for (const auto& ci : chunk_indexes_) {
            std::vector<uint8_t> body;
            ok = ok && SerializeChunkIndexBody(ci, &body) &&
                 WriteRecordLocked(kOpChunkIndex, body, false, &summary_crc);
        }
        groups.push_back({kOpChunkIndex, g_start, bytes_written_ - g_start});
    }

    {
        const uint64_t g_start = bytes_written_;
        std::vector<uint8_t> stats_body = SerializeStatisticsBody(
            message_count_,
            static_cast<uint16_t>(schemas_.size()),
            static_cast<uint32_t>(channels_.size()),
            static_cast<uint32_t>(chunk_indexes_.size()),
            message_start_time_ns_,
            message_end_time_ns_,
            channel_message_counts_);
        ok = ok && WriteRecordLocked(kOpStatistics, stats_body, false, &summary_crc);
        groups.push_back({kOpStatistics, g_start, bytes_written_ - g_start});
    }

    // 3. Summary Offset Section (op 0x0E)
    const uint64_t summary_offset_start = bytes_written_;
    for (const auto& g : groups) {
        std::vector<uint8_t> off_body;
        AppendU8(off_body, g.opcode);
        AppendU64(off_body, g.start);
        AppendU64(off_body, g.length);
        ok = ok && WriteRecordLocked(kOpSummaryOffset, off_body, false, &summary_crc);
    }

    // 4. Footer record (op 0x02):
    //    summary_crc covers [summary_start .. end of summary_offset_start in Footer].
    std::vector<uint8_t> footer_prefix;
    AppendU8(footer_prefix, kOpFooter);
    AppendU64(footer_prefix, 20ULL);  // 8 (summary_start) + 8 (summary_offset_start) + 4 (summary_crc)
    AppendU64(footer_prefix, summary_start);
    AppendU64(footer_prefix, summary_offset_start);
    ok = ok && WriteRawBytesLocked(footer_prefix.data(), footer_prefix.size(), false, &summary_crc);

    const uint32_t final_summary_crc = summary_crc.Finalize();
    std::vector<uint8_t> crc_bytes;
    AppendU32(crc_bytes, final_summary_crc);
    ok = ok && WriteRawBytesLocked(crc_bytes.data(), crc_bytes.size(), false, nullptr);

    // 5. Trailing 8-byte Magic
    ok = ok && WriteRawBytesLocked(kMcapMagic, sizeof(kMcapMagic), false, nullptr);

    out_.flush();
    ok = ok && out_.good();
    out_.close();
    open_ = false;
    return ok;
}

bool McapWriter::IsOpen() const {
    std::lock_guard<std::mutex> lk(mu_);
    return open_;
}

std::string McapWriter::FilePath() const {
    std::lock_guard<std::mutex> lk(mu_);
    return file_path_;
}

uint64_t McapWriter::MessageCount() const {
    std::lock_guard<std::mutex> lk(mu_);
    return message_count_;
}

uint64_t McapWriter::BytesWritten() const {
    std::lock_guard<std::mutex> lk(mu_);
    return bytes_written_;
}

uint32_t McapWriter::ChunkCount() const {
    std::lock_guard<std::mutex> lk(mu_);
    return static_cast<uint32_t>(chunk_indexes_.size());
}

std::string McapWriter::Compression() const {
    std::lock_guard<std::mutex> lk(mu_);
    return options_.compression;
}

uint16_t McapWriter::RegisterSchema(const std::string& name,
                                    const std::string& encoding,
                                    const std::string& data) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!open_ || next_schema_id_ == std::numeric_limits<uint16_t>::max()) {
        return 0;
    }

    McapSchemaRecord rec{};
    rec.id = next_schema_id_;
    rec.name = name;
    rec.encoding = encoding;
    rec.data = data;

    std::vector<uint8_t> body;
    if (!SerializeSchemaBody(rec, &body)) {
        return 0;
    }
    if (!FlushChunkLocked()) {
        return 0;
    }
    if (!WriteRecordLocked(kOpSchema, body, /*update_data_crc=*/true)) {
        return 0;
    }

    ++next_schema_id_;
    registered_schema_ids_.insert(rec.id);
    schemas_.push_back(std::move(rec));
    return schemas_.back().id;
}

uint16_t McapWriter::EnsureSchema(const std::string& name,
                                  const std::string& encoding,
                                  const std::string& data) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& s : schemas_) {
            if (s.name == name && s.encoding == encoding) {
                return s.id;
            }
        }
    }
    return RegisterSchema(name, encoding, data);
}

uint16_t McapWriter::RegisterChannel(uint16_t schema_id,
                                     const std::string& topic,
                                     const std::string& message_encoding,
                                     const std::map<std::string, std::string>& metadata) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!open_ || next_channel_id_ == std::numeric_limits<uint16_t>::max()) {
        return 0;
    }
    if (schema_id != 0 &&
        registered_schema_ids_.find(schema_id) == registered_schema_ids_.end()) {
        return 0;
    }

    McapChannelRecord rec{};
    rec.id = next_channel_id_;
    rec.schema_id = schema_id;
    rec.topic = topic;
    rec.message_encoding = message_encoding;
    rec.metadata = metadata;

    std::vector<uint8_t> body;
    if (!SerializeChannelBody(rec, &body)) {
        return 0;
    }
    if (!FlushChunkLocked()) {
        return 0;
    }
    if (!WriteRecordLocked(kOpChannel, body, /*update_data_crc=*/true)) {
        return 0;
    }

    ++next_channel_id_;
    registered_channel_ids_.insert(rec.id);
    channels_.push_back(std::move(rec));
    return channels_.back().id;
}

uint16_t McapWriter::FindChannelByTopic(const std::string& topic) const {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& c : channels_) {
        if (c.topic == topic) {
            return c.id;
        }
    }
    return 0;
}

StandardChannelIds McapWriter::RegisterStandardFoxgloveChannels() {
    StandardChannelIds ids{};
    const uint16_t s_img =
        RegisterSchema("foxglove.RawImage", "jsonschema", FoxgloveRawImageSchemaJson());
    const uint16_t s_pc =
        RegisterSchema("foxglove.PointCloud", "jsonschema", FoxglovePointCloudSchemaJson());
    const uint16_t s_scene =
        RegisterSchema("foxglove.SceneUpdate", "jsonschema", FoxgloveSceneUpdateSchemaJson());
    const uint16_t s_tf =
        RegisterSchema("foxglove.FrameTransforms", "jsonschema", FoxgloveFrameTransformsSchemaJson());
    const uint16_t s_telem =
        RegisterSchema("gs_sim.Telemetry", "jsonschema", GsSimTelemetrySchemaJson());

    ids.raw_image = RegisterChannel(s_img, "/camera/front/image_raw", "json", {{"source", "gs-sim"}});
    ids.point_cloud = RegisterChannel(s_pc, "/lidar/points", "json", {{"source", "gs-sim"}});
    ids.scene_update = RegisterChannel(s_scene, "/scene/entities", "json", {{"source", "gs-sim"}});
    ids.frame_transforms = RegisterChannel(s_tf, "/tf", "json", {{"source", "gs-sim"}});
    ids.telemetry = RegisterChannel(s_telem, "/gs_sim/telemetry", "json", {{"source", "gs-sim"}});
    return ids;
}

bool McapWriter::WriteMessage(uint16_t channel_id,
                              uint32_t sequence,
                              uint64_t log_time_ns,
                              uint64_t publish_time_ns,
                              const void* data,
                              size_t size) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!open_ || channel_id == 0) {
        return false;
    }
    if (size > 0 && data == nullptr) {
        return false;
    }
    if (registered_channel_ids_.find(channel_id) == registered_channel_ids_.end()) {
        return false;
    }
    if (size > std::numeric_limits<uint64_t>::max() - 31ULL) {
        return false;
    }

    if (options_.use_chunks) {
        const size_t msg_record_size = 9u + 22u + size;
        if (!chunk_buf_.empty() && options_.chunk_max_bytes > 0 &&
            chunk_buf_.size() > options_.chunk_max_bytes - std::min(options_.chunk_max_bytes, msg_record_size)) {
            if (!FlushChunkLocked()) {
                return false;
            }
        }

        const uint64_t offset_in_chunk = static_cast<uint64_t>(chunk_buf_.size());
        chunk_buf_.reserve(chunk_buf_.size() + msg_record_size);
        AppendU8(chunk_buf_, kOpMessage);
        AppendU64(chunk_buf_, 22ULL + static_cast<uint64_t>(size));
        AppendU16(chunk_buf_, channel_id);
        AppendU32(chunk_buf_, sequence);
        AppendU64(chunk_buf_, log_time_ns);
        AppendU64(chunk_buf_, publish_time_ns);
        if (size > 0) {
            const auto* p = static_cast<const uint8_t*>(data);
            chunk_buf_.insert(chunk_buf_.end(), p, p + size);
        }

        if (chunk_msg_count_ == 0) {
            chunk_start_time_ns_ = log_time_ns;
            chunk_end_time_ns_ = log_time_ns;
        } else {
            chunk_start_time_ns_ = std::min(chunk_start_time_ns_, log_time_ns);
            chunk_end_time_ns_ = std::max(chunk_end_time_ns_, log_time_ns);
        }
        ++chunk_msg_count_;
        chunk_msg_indices_[channel_id].push_back({log_time_ns, offset_in_chunk});

        if (message_count_ == 0) {
            message_start_time_ns_ = log_time_ns;
            message_end_time_ns_ = log_time_ns;
        } else {
            message_start_time_ns_ = std::min(message_start_time_ns_, log_time_ns);
            message_end_time_ns_ = std::max(message_end_time_ns_, log_time_ns);
        }
        ++message_count_;
        channel_message_counts_[channel_id] += 1;

        const bool hit_count =
            (options_.chunk_max_messages > 0 && chunk_msg_count_ >= options_.chunk_max_messages);
        const bool hit_bytes =
            (options_.chunk_max_bytes > 0 && chunk_buf_.size() >= options_.chunk_max_bytes);
        if (hit_count || hit_bytes) {
            if (!FlushChunkLocked()) {
                return false;
            }
        }
        return true;
    }

    // Unchunked mode: write Message record (op 0x05) directly to Data section.
    std::vector<uint8_t> header_and_fields;
    header_and_fields.reserve(1 + 8 + 22);
    AppendU8(header_and_fields, kOpMessage);
    AppendU64(header_and_fields, 22ULL + static_cast<uint64_t>(size));
    AppendU16(header_and_fields, channel_id);
    AppendU32(header_and_fields, sequence);
    AppendU64(header_and_fields, log_time_ns);
    AppendU64(header_and_fields, publish_time_ns);

    if (!WriteRawBytesLocked(header_and_fields.data(), header_and_fields.size(), true)) {
        return false;
    }
    if (size > 0) {
        if (!WriteRawBytesLocked(data, size, true)) {
            return false;
        }
    }

    if (message_count_ == 0) {
        message_start_time_ns_ = log_time_ns;
        message_end_time_ns_ = log_time_ns;
    } else {
        message_start_time_ns_ = std::min(message_start_time_ns_, log_time_ns);
        message_end_time_ns_ = std::max(message_end_time_ns_, log_time_ns);
    }
    ++message_count_;
    channel_message_counts_[channel_id] += 1;

    if (options_.flush_every_n_messages > 0 &&
        (message_count_ % options_.flush_every_n_messages) == 0) {
        out_.flush();
        if (!out_.good()) {
            return false;
        }
    }
    return true;
}

bool McapWriter::WriteJsonMessage(uint16_t channel_id,
                                  uint32_t sequence,
                                  uint64_t log_time_ns,
                                  const std::string& json_payload) {
    return WriteMessage(channel_id, sequence, log_time_ns, log_time_ns,
                        json_payload.data(), json_payload.size());
}

bool McapWriter::WriteRawImage(uint16_t channel_id, uint32_t sequence, const RawImageFrame& frame) {
    const std::string payload = BuildRawImageJson(frame).dump();
    return WriteJsonMessage(channel_id, sequence, frame.timestamp_ns, payload);
}

bool McapWriter::WriteCompressedImage(uint16_t channel_id,
                                      uint32_t sequence,
                                      const CompressedImageFrame& frame) {
    const std::string payload = BuildCompressedImageJson(frame).dump();
    return WriteJsonMessage(channel_id, sequence, frame.timestamp_ns, payload);
}

bool McapWriter::WriteCameraCalibration(uint16_t channel_id,
                                        uint32_t sequence,
                                        const CameraCalibrationFrame& cal) {
    const std::string payload = BuildCameraCalibrationJson(cal).dump();
    return WriteJsonMessage(channel_id, sequence, cal.timestamp_ns, payload);
}

bool McapWriter::WritePointCloud(uint16_t channel_id, uint32_t sequence, const PointCloudFrame& cloud) {
    const std::string payload = BuildPointCloudJson(cloud).dump();
    return WriteJsonMessage(channel_id, sequence, cloud.timestamp_ns, payload);
}

bool McapWriter::WriteSceneUpdate(uint16_t channel_id, uint32_t sequence, const SceneUpdateFrame& scene) {
    const std::string payload = BuildSceneUpdateJson(scene).dump();
    return WriteJsonMessage(channel_id, sequence, scene.timestamp_ns, payload);
}

bool McapWriter::WriteFrameTransforms(uint16_t channel_id, uint32_t sequence, const FrameTransformsFrame& tf) {
    const std::string payload = BuildFrameTransformsJson(tf).dump();
    return WriteJsonMessage(channel_id, sequence, tf.timestamp_ns, payload);
}

bool McapWriter::WriteImu(uint16_t channel_id, uint32_t sequence, const ImuFrame& imu) {
    const std::string payload = BuildImuJson(imu).dump();
    return WriteJsonMessage(channel_id, sequence, imu.timestamp_ns, payload);
}

bool McapWriter::WriteLocationFix(uint16_t channel_id,
                                  uint32_t sequence,
                                  const LocationFixFrame& fix) {
    const std::string payload = BuildLocationFixJson(fix).dump();
    return WriteJsonMessage(channel_id, sequence, fix.timestamp_ns, payload);
}

bool McapWriter::WriteTelemetry(uint16_t channel_id, uint32_t sequence, const TelemetryFrame& telem) {
    const std::string payload = BuildTelemetryJson(telem).dump();
    return WriteJsonMessage(channel_id, sequence, telem.timestamp_ns, payload);
}

bool McapWriter::WriteRawBytesLocked(const void* data,
                                     size_t len,
                                     bool update_data_crc,
                                     Crc32* extra_crc) {
    if (len == 0) return true;
    out_.write(static_cast<const char*>(data), static_cast<std::streamsize>(len));
    if (!out_.good()) {
        return false;
    }
    bytes_written_ += static_cast<uint64_t>(len);
    if (update_data_crc) {
        data_crc_.Update(data, len);
    }
    if (extra_crc != nullptr) {
        extra_crc->Update(data, len);
    }
    return true;
}

bool McapWriter::WriteRecordLocked(uint8_t opcode,
                                   const std::vector<uint8_t>& body,
                                   bool update_data_crc,
                                   Crc32* extra_crc) {
    std::vector<uint8_t> prefix;
    prefix.reserve(9);
    AppendU8(prefix, opcode);
    AppendU64(prefix, static_cast<uint64_t>(body.size()));
    if (!WriteRawBytesLocked(prefix.data(), prefix.size(), update_data_crc, extra_crc)) {
        return false;
    }
    if (!body.empty()) {
        if (!WriteRawBytesLocked(body.data(), body.size(), update_data_crc, extra_crc)) {
            return false;
        }
    }
    return true;
}

bool McapWriter::SerializeSchemaBody(const McapSchemaRecord& s, std::vector<uint8_t>* out) {
    out->clear();
    AppendU16(*out, s.id);
    if (!AppendString(*out, s.name) || !AppendString(*out, s.encoding) ||
        !AppendBytes(*out, s.data.data(), s.data.size())) {
        return false;
    }
    return true;
}

bool McapWriter::SerializeChannelBody(const McapChannelRecord& c, std::vector<uint8_t>* out) {
    out->clear();
    AppendU16(*out, c.id);
    AppendU16(*out, c.schema_id);
    if (!AppendString(*out, c.topic) || !AppendString(*out, c.message_encoding)) {
        return false;
    }

    // Map<string, string>: uint32 byte_length followed by (string key, string value) pairs
    std::vector<uint8_t> map_bytes;
    for (const auto& kv : c.metadata) {
        if (!AppendString(map_bytes, kv.first) || !AppendString(map_bytes, kv.second)) {
            return false;
        }
        if (map_bytes.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
            return false;
        }
    }
    AppendU32(*out, static_cast<uint32_t>(map_bytes.size()));
    out->insert(out->end(), map_bytes.begin(), map_bytes.end());
    return true;
}

bool McapWriter::SerializeChunkIndexBody(const McapChunkIndexRecord& ci,
                                         std::vector<uint8_t>* out) {
    out->clear();
    if (ci.message_index_offsets.size() >
        static_cast<size_t>(std::numeric_limits<uint32_t>::max()) / 10u) {
        return false;
    }
    AppendU64(*out, ci.message_start_time_ns);
    AppendU64(*out, ci.message_end_time_ns);
    AppendU64(*out, ci.chunk_start_offset);
    AppendU64(*out, ci.chunk_length);
    AppendU32(*out, static_cast<uint32_t>(ci.message_index_offsets.size() * 10u));
    for (const auto& kv : ci.message_index_offsets) {
        AppendU16(*out, kv.first);
        AppendU64(*out, kv.second);
    }
    AppendU64(*out, ci.message_index_length);
    if (!AppendString(*out, ci.compression)) {
        return false;
    }
    AppendU64(*out, ci.compressed_size);
    AppendU64(*out, ci.uncompressed_size);
    return true;
}

std::vector<uint8_t> McapWriter::SerializeStatisticsBody(
    uint64_t message_count,
    uint16_t schema_count,
    uint32_t channel_count,
    uint32_t chunk_count,
    uint64_t start_time_ns,
    uint64_t end_time_ns,
    const std::map<uint16_t, uint64_t>& channel_message_counts) {
    std::vector<uint8_t> body;
    AppendU64(body, message_count);
    AppendU16(body, schema_count);
    AppendU32(body, channel_count);
    AppendU32(body, 0u);  // attachment_count
    AppendU32(body, 0u);  // metadata_count
    AppendU32(body, chunk_count);
    AppendU64(body, start_time_ns);
    AppendU64(body, end_time_ns);

    // Map<uint16, uint64>: uint32 byte_length (entries * 10), then (uint16 id, uint64 count)
    AppendU32(body, static_cast<uint32_t>(channel_message_counts.size() * 10u));
    for (const auto& kv : channel_message_counts) {
        AppendU16(body, kv.first);
        AppendU64(body, kv.second);
    }
    return body;
}

// ============================================================================
// MCAP v1.0 Streaming Binary Verifier
// ============================================================================

namespace {

constexpr size_t kVerifyIoBufferBytes = 64u * 1024u;
constexpr uint64_t kMaxMetadataRecordBytes = 64ULL * 1024ULL * 1024ULL;

bool StreamSeekAbs(std::ifstream& in, uint64_t offset) {
    if (offset > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max())) {
        return false;
    }
    in.clear();
    in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    return in.good();
}

bool StreamReadExact(std::ifstream& in,
                     void* dst,
                     size_t len,
                     Crc32* crc1 = nullptr,
                     Crc32* crc2 = nullptr) {
    if (len == 0) return true;
    in.read(static_cast<char*>(dst), static_cast<std::streamsize>(len));
    if (!in.good() || static_cast<size_t>(in.gcount()) != len) {
        return false;
    }
    if (crc1 != nullptr) crc1->Update(dst, len);
    if (crc2 != nullptr) crc2->Update(dst, len);
    return true;
}

bool StreamSkipBytes(std::ifstream& in,
                     uint64_t len,
                     Crc32* crc1 = nullptr,
                     Crc32* crc2 = nullptr) {
    if (len == 0) return true;
    if (crc1 == nullptr && crc2 == nullptr) {
        uint64_t remaining = len;
        const uint64_t max_step =
            static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max());
        while (remaining > 0) {
            const uint64_t step = std::min(remaining, max_step);
            in.seekg(static_cast<std::streamoff>(step), std::ios::cur);
            if (!in.good()) return false;
            remaining -= step;
        }
        return true;
    }

    std::vector<uint8_t> scratch(
        static_cast<size_t>(std::min<uint64_t>(len, kVerifyIoBufferBytes)));
    uint64_t remaining = len;
    while (remaining > 0) {
        const size_t want = static_cast<size_t>(std::min<uint64_t>(remaining, scratch.size()));
        if (!StreamReadExact(in, scratch.data(), want, crc1, crc2)) {
            return false;
        }
        remaining -= want;
    }
    return true;
}

bool StreamCrcRange(std::ifstream& in, uint64_t start, uint64_t length, uint32_t* out_crc) {
    if (!StreamSeekAbs(in, start)) return false;
    Crc32 crc;
    if (!StreamSkipBytes(in, length, &crc, nullptr)) return false;
    *out_crc = crc.Finalize();
    return true;
}

}  // namespace

bool McapReaderVerify(const std::string& path, McapVerifySummary& out) {
    out = McapVerifySummary{};

    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        out.error = "failed to open file: " + path;
        return false;
    }
    const std::streamoff sz = in.tellg();
    if (sz < 0) {
        out.error = "failed to determine file size";
        return false;
    }
    out.file_size_bytes = static_cast<uint64_t>(sz);
    if (out.file_size_bytes < 8ULL + 29ULL + 8ULL) {
        out.error = "file too small to be a valid MCAP v1 file";
        return false;
    }

    // 1. Check leading and trailing 8-byte Magic (streaming, zero full-file allocation)
    uint8_t magic_buf[8] = {};
    if (!StreamSeekAbs(in, 0) || !StreamReadExact(in, magic_buf, sizeof(magic_buf))) {
        out.error = "failed to read leading MCAP magic";
        return false;
    }
    out.leading_magic_ok = (std::memcmp(magic_buf, kMcapMagic, sizeof(kMcapMagic)) == 0);
    if (!out.leading_magic_ok) {
        out.error = "invalid leading MCAP magic";
        return false;
    }

    if (!StreamSeekAbs(in, out.file_size_bytes - sizeof(kMcapMagic)) ||
        !StreamReadExact(in, magic_buf, sizeof(magic_buf))) {
        out.error = "failed to read trailing MCAP magic";
        return false;
    }
    out.trailing_magic_ok = (std::memcmp(magic_buf, kMcapMagic, sizeof(kMcapMagic)) == 0);
    if (!out.trailing_magic_ok) {
        out.error = "invalid trailing MCAP magic";
        return false;
    }

    // 2. Parse Footer record (exact 37 bytes from end: 1 op + 8 len + 20 body + 8 magic)
    const uint64_t footer_offset = out.file_size_bytes - 37ULL;
    {
        uint8_t footer_raw[29] = {};
        if (!StreamSeekAbs(in, footer_offset) ||
            !StreamReadExact(in, footer_raw, sizeof(footer_raw))) {
            out.error = "failed to read Footer record";
            return false;
        }
        SliceReader fr(footer_raw, sizeof(footer_raw));
        uint8_t op = 0;
        uint64_t len = 0;
        uint32_t summary_crc = 0;
        if (!fr.ReadU8(&op) || op != kOpFooter || !fr.ReadU64(&len) || len != 20ULL ||
            !fr.ReadU64(&out.summary_start) || !fr.ReadU64(&out.summary_offset_start) ||
            !fr.ReadU32(&summary_crc)) {
            out.error = "invalid Footer record";
            return false;
        }
        out.footer_ok = true;

        if (out.summary_start > footer_offset ||
            (out.summary_offset_start != 0 &&
             (out.summary_offset_start < out.summary_start ||
              out.summary_offset_start > footer_offset))) {
            out.error = "Footer summary offsets out of bounds";
            return false;
        }

        if (out.summary_start > 0 && summary_crc != 0) {
            // CRC covers [summary_start .. end of summary_offset_start in Footer]
            const uint64_t crc_end = footer_offset + 1ULL + 8ULL + 8ULL + 8ULL;
            uint32_t actual_summary_crc = 0;
            if (!StreamCrcRange(in, out.summary_start, crc_end - out.summary_start,
                                &actual_summary_crc)) {
                out.error = "failed to stream Summary section for CRC32";
                return false;
            }
            out.summary_crc_valid = (actual_summary_crc == summary_crc);
            if (!out.summary_crc_valid) {
                out.error = "Footer summary_crc mismatch";
                return false;
            }
        } else {
            out.summary_crc_valid = true;
        }
    }

    // State tracked while streaming Data section
    std::set<uint16_t> seen_schemas;
    std::set<uint16_t> seen_channels;
    uint64_t observed_messages = 0;
    uint64_t observed_start_ns = 0;
    uint64_t observed_end_ns = 0;
    std::map<uint16_t, uint64_t> observed_ch_counts;

    struct ObservedChunkInfo {
        uint64_t chunk_length = 0;
        uint64_t compressed_size = 0;
        uint64_t uncompressed_size = 0;
        uint64_t msg_start = 0;
        uint64_t msg_end = 0;
        std::string compression;
    };
    std::map<uint64_t, ObservedChunkInfo> observed_chunks;

    struct ObservedMessageIndexInfo {
        uint16_t channel_id = 0;
        uint64_t entry_count = 0;
    };
    std::map<uint64_t, ObservedMessageIndexInfo> observed_msg_indexes;

    auto parse_schema_body = [&](const std::vector<uint8_t>& body) -> bool {
        SliceReader r(body.data(), body.size());
        uint16_t id = 0;
        std::string name, enc;
        uint32_t data_len = 0;
        if (!r.ReadU16(&id) || !r.ReadString(&name) || !r.ReadString(&enc) ||
            !r.ReadU32(&data_len) || r.Remaining() < data_len) {
            out.error = "malformed Schema record";
            return false;
        }
        if (id != 0) {
            seen_schemas.insert(id);
            out.schema_names[id] = name;
        }
        return true;
    };

    auto parse_channel_body = [&](const std::vector<uint8_t>& body) -> bool {
        SliceReader r(body.data(), body.size());
        uint16_t id = 0, schema_id = 0;
        std::string topic, msg_enc;
        uint32_t meta_len = 0;
        if (!r.ReadU16(&id) || !r.ReadU16(&schema_id) || !r.ReadString(&topic) ||
            !r.ReadString(&msg_enc) || !r.ReadU32(&meta_len) || r.Remaining() < meta_len) {
            out.error = "malformed Channel record";
            return false;
        }
        seen_channels.insert(id);
        out.channel_topics[id] = topic;
        return true;
    };

    auto stream_message_body = [&](uint64_t body_len,
                                   Crc32* crc1,
                                   Crc32* crc2,
                                   uint64_t* out_log_time) -> bool {
        if (body_len < 22ULL) {
            out.error = "malformed Message record (body < 22 bytes)";
            return false;
        }
        uint8_t msg_hdr[22] = {};
        if (!StreamReadExact(in, msg_hdr, sizeof(msg_hdr), crc1, crc2)) {
            out.error = "failed to read Message header";
            return false;
        }
        SliceReader r(msg_hdr, sizeof(msg_hdr));
        uint16_t ch_id = 0;
        uint32_t seq = 0;
        uint64_t log_time = 0, pub_time = 0;
        r.ReadU16(&ch_id);
        r.ReadU32(&seq);
        r.ReadU64(&log_time);
        r.ReadU64(&pub_time);
        if (seen_channels.find(ch_id) == seen_channels.end()) {
            out.error = "Message references undeclared channel_id";
            return false;
        }
        if (!StreamSkipBytes(in, body_len - 22ULL, crc1, crc2)) {
            out.error = "failed to stream Message payload";
            return false;
        }
        if (observed_messages == 0) {
            observed_start_ns = log_time;
            observed_end_ns = log_time;
        } else {
            observed_start_ns = std::min(observed_start_ns, log_time);
            observed_end_ns = std::max(observed_end_ns, log_time);
        }
        ++observed_messages;
        observed_ch_counts[ch_id] += 1;
        if (out_log_time != nullptr) {
            *out_log_time = log_time;
        }
        return true;
    };

    // 3. Stream Header + Data section until DataEnd
    if (!StreamSeekAbs(in, sizeof(kMcapMagic))) {
        out.error = "failed to seek to Data section";
        return false;
    }

    Crc32 running_data_crc;
    running_data_crc.Update(kMcapMagic, sizeof(kMcapMagic));

    uint64_t pos = sizeof(kMcapMagic);
    const uint64_t data_limit = (out.summary_start > 0) ? out.summary_start : footer_offset;
    bool first_record = true;

    while (pos < data_limit) {
        if (data_limit - pos < 9ULL) {
            out.error = "truncated record header in Data section";
            return false;
        }
        const uint64_t rec_start = pos;
        uint8_t rec_hdr[9] = {};
        if (!StreamReadExact(in, rec_hdr, sizeof(rec_hdr))) {
            out.error = "failed to read record header in Data section";
            return false;
        }
        SliceReader rh(rec_hdr, sizeof(rec_hdr));
        uint8_t op = 0;
        uint64_t body_len = 0;
        rh.ReadU8(&op);
        rh.ReadU64(&body_len);
        pos += 9ULL;
        if (body_len > data_limit - pos) {
            out.error = "record body exceeds Data section bounds";
            return false;
        }

        if (op == kOpDataEnd) {
            if (body_len != 4ULL) {
                out.error = "DataEnd record length must be 4";
                return false;
            }
            uint8_t crc_raw[4] = {};
            if (!StreamReadExact(in, crc_raw, sizeof(crc_raw))) {
                out.error = "failed to read DataEnd body";
                return false;
            }
            SliceReader dr(crc_raw, sizeof(crc_raw));
            uint32_t expected_crc = 0;
            dr.ReadU32(&expected_crc);
            out.data_end_ok = true;
            if (expected_crc != 0) {
                const uint32_t actual_crc = running_data_crc.Finalize();
                out.data_crc_valid = (actual_crc == expected_crc);
                if (!out.data_crc_valid) {
                    out.error = "DataEnd data_section_crc mismatch";
                    return false;
                }
            } else {
                out.data_crc_valid = true;
            }
            break;
        }

        // Non-DataEnd record header contributes to data_section_crc
        running_data_crc.Update(rec_hdr, sizeof(rec_hdr));

        if (first_record) {
            first_record = false;
            if (op != kOpHeader) {
                out.error = "first record after magic must be Header (0x01)";
                return false;
            }
            if (body_len > kMaxMetadataRecordBytes) {
                out.error = "Header record exceeds maximum size";
                return false;
            }
            std::vector<uint8_t> body(static_cast<size_t>(body_len));
            if (!StreamReadExact(in, body.data(), body.size(), &running_data_crc)) {
                out.error = "failed to read Header record";
                return false;
            }
            SliceReader hr(body.data(), body.size());
            if (!hr.ReadString(&out.profile) || !hr.ReadString(&out.library)) {
                out.error = "malformed Header record";
                return false;
            }
            out.header_ok = true;
            pos += body_len;
            continue;
        }

        if (op == kOpSchema) {
            if (body_len > kMaxMetadataRecordBytes) {
                out.error = "Schema record exceeds maximum size";
                return false;
            }
            std::vector<uint8_t> body(static_cast<size_t>(body_len));
            if (!StreamReadExact(in, body.data(), body.size(), &running_data_crc) ||
                !parse_schema_body(body)) {
                if (out.error.empty()) out.error = "failed to read Schema record";
                return false;
            }
        } else if (op == kOpChannel) {
            if (body_len > kMaxMetadataRecordBytes) {
                out.error = "Channel record exceeds maximum size";
                return false;
            }
            std::vector<uint8_t> body(static_cast<size_t>(body_len));
            if (!StreamReadExact(in, body.data(), body.size(), &running_data_crc) ||
                !parse_channel_body(body)) {
                if (out.error.empty()) out.error = "failed to read Channel record";
                return false;
            }
        } else if (op == kOpMessage) {
            if (!stream_message_body(body_len, &running_data_crc, nullptr, nullptr)) {
                return false;
            }
        } else if (op == kOpChunk) {
            ++out.chunk_count;
            // Fixed fields before compression string: 8+8+8+4+4 = 32 bytes
            if (body_len < 32ULL + 8ULL) {
                out.error = "malformed Chunk record (header truncated)";
                return false;
            }
            uint8_t ch_fixed[32] = {};
            if (!StreamReadExact(in, ch_fixed, sizeof(ch_fixed), &running_data_crc)) {
                out.error = "failed to read Chunk header";
                return false;
            }
            SliceReader cr(ch_fixed, sizeof(ch_fixed));
            uint64_t msg_start = 0, msg_end = 0, uncomp_size = 0;
            uint32_t uncomp_crc = 0, comp_len = 0;
            cr.ReadU64(&msg_start);
            cr.ReadU64(&msg_end);
            cr.ReadU64(&uncomp_size);
            cr.ReadU32(&uncomp_crc);
            cr.ReadU32(&comp_len);

            if (comp_len > 256u || 32ULL + static_cast<uint64_t>(comp_len) + 8ULL > body_len) {
                out.error = "malformed Chunk compression header";
                return false;
            }
            std::string compression(comp_len, '\0');
            if (comp_len > 0 &&
                !StreamReadExact(in, &compression[0], comp_len, &running_data_crc)) {
                out.error = "failed to read Chunk compression string";
                return false;
            }
            uint8_t rec_len_raw[8] = {};
            if (!StreamReadExact(in, rec_len_raw, sizeof(rec_len_raw), &running_data_crc)) {
                out.error = "failed to read Chunk records length";
                return false;
            }
            uint64_t records_len = 0;
            SliceReader rlr(rec_len_raw, sizeof(rec_len_raw));
            rlr.ReadU64(&records_len);

            const uint64_t chunk_hdr_bytes = 32ULL + static_cast<uint64_t>(comp_len) + 8ULL;
            if (records_len > body_len - chunk_hdr_bytes) {
                out.error = "Chunk records length exceeds Chunk record bounds";
                return false;
            }

            observed_chunks[rec_start] = ObservedChunkInfo{
                9ULL + body_len, records_len, uncomp_size, msg_start, msg_end, compression};
            if (out.chunk_compression.empty() && !compression.empty()) {
                out.chunk_compression = compression;
            }
            out.total_chunk_compressed_bytes += records_len;
            out.total_chunk_uncompressed_bytes += uncomp_size;

            if (compression.empty() || compression == "none") {
                if (uncomp_size != records_len) {
                    out.error = "uncompressed Chunk size mismatch";
                    return false;
                }
                Crc32 chunk_crc;
                uint64_t ipos = 0;
                uint64_t chunk_msgs = 0;
                uint64_t chunk_min_ts = 0;
                uint64_t chunk_max_ts = 0;
                while (ipos < records_len) {
                    if (records_len - ipos < 9ULL) {
                        out.error = "truncated record inside Chunk";
                        return false;
                    }
                    uint8_t irec_hdr[9] = {};
                    if (!StreamReadExact(in, irec_hdr, sizeof(irec_hdr), &running_data_crc,
                                         &chunk_crc)) {
                        out.error = "failed to read record header inside Chunk";
                        return false;
                    }
                    SliceReader irh(irec_hdr, sizeof(irec_hdr));
                    uint8_t iop = 0;
                    uint64_t ilen = 0;
                    irh.ReadU8(&iop);
                    irh.ReadU64(&ilen);
                    ipos += 9ULL;
                    if (ilen > records_len - ipos) {
                        out.error = "record body exceeds Chunk bounds";
                        return false;
                    }
                    if (iop == kOpMessage) {
                        uint64_t msg_ts = 0;
                        if (!stream_message_body(ilen, &running_data_crc, &chunk_crc, &msg_ts)) {
                            return false;
                        }
                        if (chunk_msgs == 0) {
                            chunk_min_ts = msg_ts;
                            chunk_max_ts = msg_ts;
                        } else {
                            chunk_min_ts = std::min(chunk_min_ts, msg_ts);
                            chunk_max_ts = std::max(chunk_max_ts, msg_ts);
                        }
                        ++chunk_msgs;
                    } else if (iop == kOpSchema) {
                        if (ilen > kMaxMetadataRecordBytes) {
                            out.error = "Chunk Schema record exceeds maximum size";
                            return false;
                        }
                        std::vector<uint8_t> ibody(static_cast<size_t>(ilen));
                        if (!StreamReadExact(in, ibody.data(), ibody.size(), &running_data_crc,
                                             &chunk_crc) ||
                            !parse_schema_body(ibody)) {
                            if (out.error.empty()) out.error = "failed to read Chunk Schema";
                            return false;
                        }
                    } else if (iop == kOpChannel) {
                        if (ilen > kMaxMetadataRecordBytes) {
                            out.error = "Chunk Channel record exceeds maximum size";
                            return false;
                        }
                        std::vector<uint8_t> ibody(static_cast<size_t>(ilen));
                        if (!StreamReadExact(in, ibody.data(), ibody.size(), &running_data_crc,
                                             &chunk_crc) ||
                            !parse_channel_body(ibody)) {
                            if (out.error.empty()) out.error = "failed to read Chunk Channel";
                            return false;
                        }
                    } else {
                        if (!StreamSkipBytes(in, ilen, &running_data_crc, &chunk_crc)) {
                            out.error = "failed to skip inner Chunk record";
                            return false;
                        }
                    }
                    ipos += ilen;
                }
                if (uncomp_crc != 0 && chunk_crc.Finalize() != uncomp_crc) {
                    out.error = "Chunk uncompressed_crc mismatch";
                    return false;
                }
                if (chunk_msgs > 0 && (msg_start != chunk_min_ts || msg_end != chunk_max_ts)) {
                    out.error = "Chunk message_start_time/message_end_time mismatch";
                    return false;
                }
            } else if (compression == "lz4") {
                constexpr uint64_t kMaxLz4ChunkBytes = 256ULL * 1024ULL * 1024ULL;
                if (records_len > kMaxLz4ChunkBytes || uncomp_size > kMaxLz4ChunkBytes) {
                    out.error = "LZ4 Chunk exceeds maximum verifiable size";
                    return false;
                }
                std::vector<uint8_t> comp_bytes(static_cast<size_t>(records_len));
                if (records_len > 0 &&
                    !StreamReadExact(in, comp_bytes.data(), comp_bytes.size(), &running_data_crc)) {
                    out.error = "failed to read LZ4 Chunk payload";
                    return false;
                }
                std::vector<uint8_t> uncomp_bytes;
                if (!Lz4FrameDecompress(comp_bytes.data(), comp_bytes.size(), &uncomp_bytes,
                                        static_cast<size_t>(kMaxLz4ChunkBytes))) {
                    out.error = "LZ4 Chunk decompression failed";
                    return false;
                }
                if (static_cast<uint64_t>(uncomp_bytes.size()) != uncomp_size) {
                    out.error = "LZ4 Chunk decompressed size mismatch";
                    return false;
                }
                if (uncomp_crc != 0 &&
                    Crc32::Compute(uncomp_bytes.data(), uncomp_bytes.size()) != uncomp_crc) {
                    out.error = "LZ4 Chunk uncompressed_crc mismatch";
                    return false;
                }

                // Parse every inner record inside the decompressed chunk buffer.
                SliceReader ur(uncomp_bytes.data(), uncomp_bytes.size());
                uint64_t chunk_msgs = 0;
                uint64_t chunk_min_ts = 0;
                uint64_t chunk_max_ts = 0;
                while (ur.Remaining() > 0) {
                    uint8_t iop = 0;
                    uint64_t ilen = 0;
                    if (!ur.ReadU8(&iop) || !ur.ReadU64(&ilen) || ilen > ur.Remaining()) {
                        out.error = "truncated record inside LZ4 Chunk";
                        return false;
                    }
                    const uint8_t* ibody_ptr = ur.data + ur.pos;
                    if (iop == kOpMessage) {
                        if (ilen < 22ULL) {
                            out.error = "malformed Message record inside LZ4 Chunk";
                            return false;
                        }
                        SliceReader mr(ibody_ptr, static_cast<size_t>(ilen));
                        uint16_t ch_id = 0;
                        uint32_t seq = 0;
                        uint64_t log_time = 0, pub_time = 0;
                        mr.ReadU16(&ch_id);
                        mr.ReadU32(&seq);
                        mr.ReadU64(&log_time);
                        mr.ReadU64(&pub_time);
                        if (seen_channels.find(ch_id) == seen_channels.end()) {
                            out.error = "LZ4 Chunk Message references undeclared channel_id";
                            return false;
                        }
                        if (observed_messages == 0) {
                            observed_start_ns = log_time;
                            observed_end_ns = log_time;
                        } else {
                            observed_start_ns = std::min(observed_start_ns, log_time);
                            observed_end_ns = std::max(observed_end_ns, log_time);
                        }
                        ++observed_messages;
                        observed_ch_counts[ch_id] += 1;
                        if (chunk_msgs == 0) {
                            chunk_min_ts = log_time;
                            chunk_max_ts = log_time;
                        } else {
                            chunk_min_ts = std::min(chunk_min_ts, log_time);
                            chunk_max_ts = std::max(chunk_max_ts, log_time);
                        }
                        ++chunk_msgs;
                    } else if (iop == kOpSchema) {
                        std::vector<uint8_t> ibody(ibody_ptr, ibody_ptr + static_cast<size_t>(ilen));
                        if (!parse_schema_body(ibody)) return false;
                    } else if (iop == kOpChannel) {
                        std::vector<uint8_t> ibody(ibody_ptr, ibody_ptr + static_cast<size_t>(ilen));
                        if (!parse_channel_body(ibody)) return false;
                    }
                    ur.Skip(static_cast<size_t>(ilen));
                }
                if (chunk_msgs > 0 && (msg_start != chunk_min_ts || msg_end != chunk_max_ts)) {
                    out.error = "LZ4 Chunk message_start_time/message_end_time mismatch";
                    return false;
                }
            } else {
                if (!StreamSkipBytes(in, records_len, &running_data_crc)) {
                    out.error = "failed to skip compressed Chunk bytes";
                    return false;
                }
            }

            const uint64_t consumed = chunk_hdr_bytes + records_len;
            if (consumed < body_len) {
                if (!StreamSkipBytes(in, body_len - consumed, &running_data_crc)) {
                    out.error = "failed to skip trailing Chunk bytes";
                    return false;
                }
            }
        } else if (op == kOpMessageIndex) {
            if (body_len < 6ULL) {
                out.error = "malformed MessageIndex record";
                return false;
            }
            uint8_t mi_hdr[6] = {};
            if (!StreamReadExact(in, mi_hdr, sizeof(mi_hdr), &running_data_crc)) {
                out.error = "failed to read MessageIndex header";
                return false;
            }
            SliceReader mir(mi_hdr, sizeof(mi_hdr));
            uint16_t ch_id = 0;
            uint32_t entries_bytes = 0;
            mir.ReadU16(&ch_id);
            mir.ReadU32(&entries_bytes);
            if (entries_bytes != body_len - 6ULL || (entries_bytes % 16u) != 0) {
                out.error = "malformed MessageIndex records length";
                return false;
            }
            if (!StreamSkipBytes(in, entries_bytes, &running_data_crc)) {
                out.error = "failed to stream MessageIndex records";
                return false;
            }
            observed_msg_indexes[rec_start] =
                ObservedMessageIndexInfo{ch_id, static_cast<uint64_t>(entries_bytes / 16u)};
            ++out.message_index_count;
        } else {
            if (!StreamSkipBytes(in, body_len, &running_data_crc)) {
                out.error = "failed to stream Data section record";
                return false;
            }
        }

        pos += body_len;
    }

    if (!out.header_ok) {
        out.error = "missing Header record";
        return false;
    }
    if (!out.data_end_ok) {
        out.error = "missing DataEnd record";
        return false;
    }

    out.schema_count = static_cast<uint16_t>(seen_schemas.size());
    out.channel_count = static_cast<uint32_t>(seen_channels.size());
    out.message_count = observed_messages;
    out.message_start_time_ns = observed_start_ns;
    out.message_end_time_ns = observed_end_ns;
    out.channel_message_counts = observed_ch_counts;

    // 4. Stream Summary section (if present) and verify ChunkIndex + Statistics records
    if (out.summary_start > 0) {
        const uint64_t sum_end =
            (out.summary_offset_start > 0) ? out.summary_offset_start : footer_offset;
        uint64_t spos = out.summary_start;
        if (!StreamSeekAbs(in, spos)) {
            out.error = "failed to seek to Summary section";
            return false;
        }
        while (spos < sum_end) {
            if (sum_end - spos < 9ULL) {
                out.error = "truncated record header in Summary section";
                return false;
            }
            uint8_t rh_raw[9] = {};
            if (!StreamReadExact(in, rh_raw, sizeof(rh_raw))) {
                out.error = "failed to read Summary record header";
                return false;
            }
            SliceReader rh(rh_raw, sizeof(rh_raw));
            uint8_t op = 0;
            uint64_t body_len = 0;
            rh.ReadU8(&op);
            rh.ReadU64(&body_len);
            spos += 9ULL;
            if (body_len > sum_end - spos) {
                out.error = "record exceeds Summary section bounds";
                return false;
            }

            if (op == kOpChunkIndex) {
                if (body_len > kMaxMetadataRecordBytes) {
                    out.error = "ChunkIndex record exceeds maximum size";
                    return false;
                }
                std::vector<uint8_t> body(static_cast<size_t>(body_len));
                if (!StreamReadExact(in, body.data(), body.size())) {
                    out.error = "failed to read ChunkIndex record";
                    return false;
                }
                SliceReader cir(body.data(), body.size());
                uint64_t ci_start = 0, ci_end = 0, ci_offset = 0, ci_len = 0;
                uint32_t mi_map_bytes = 0;
                if (!cir.ReadU64(&ci_start) || !cir.ReadU64(&ci_end) ||
                    !cir.ReadU64(&ci_offset) || !cir.ReadU64(&ci_len) ||
                    !cir.ReadU32(&mi_map_bytes) || cir.Remaining() < mi_map_bytes ||
                    (mi_map_bytes % 10u) != 0) {
                    out.error = "malformed ChunkIndex record";
                    return false;
                }
                std::map<uint16_t, uint64_t> ci_mi_offsets;
                const uint32_t mi_entries = mi_map_bytes / 10u;
                for (uint32_t i = 0; i < mi_entries; ++i) {
                    uint16_t cid = 0;
                    uint64_t moff = 0;
                    cir.ReadU16(&cid);
                    cir.ReadU64(&moff);
                    ci_mi_offsets[cid] = moff;
                }
                uint64_t ci_mi_len = 0, ci_comp_size = 0, ci_uncomp_size = 0;
                std::string ci_comp;
                if (!cir.ReadU64(&ci_mi_len) || !cir.ReadString(&ci_comp) ||
                    !cir.ReadU64(&ci_comp_size) || !cir.ReadU64(&ci_uncomp_size)) {
                    out.error = "malformed ChunkIndex trailing fields";
                    return false;
                }

                const auto cit = observed_chunks.find(ci_offset);
                if (cit == observed_chunks.end() ||
                    cit->second.chunk_length != ci_len ||
                    cit->second.compressed_size != ci_comp_size ||
                    cit->second.uncompressed_size != ci_uncomp_size ||
                    cit->second.msg_start != ci_start ||
                    cit->second.msg_end != ci_end ||
                    cit->second.compression != ci_comp) {
                    out.error = "ChunkIndex does not match Chunk in Data section";
                    return false;
                }
                for (const auto& kv : ci_mi_offsets) {
                    const auto mit = observed_msg_indexes.find(kv.second);
                    if (mit == observed_msg_indexes.end() || mit->second.channel_id != kv.first) {
                        out.error = "ChunkIndex references invalid MessageIndex offset";
                        return false;
                    }
                }
                ++out.chunk_index_count;
            } else if (op == kOpStatistics) {
                out.statistics_present = true;
                if (body_len > kMaxMetadataRecordBytes) {
                    out.error = "Statistics record exceeds maximum size";
                    return false;
                }
                std::vector<uint8_t> body(static_cast<size_t>(body_len));
                if (!StreamReadExact(in, body.data(), body.size())) {
                    out.error = "failed to read Statistics record";
                    return false;
                }
                SliceReader sr(body.data(), body.size());
                uint64_t st_msgs = 0, st_start = 0, st_end = 0;
                uint16_t st_schemas = 0;
                uint32_t st_channels = 0, st_attach = 0, st_meta = 0, st_chunks = 0, map_bytes = 0;
                if (!sr.ReadU64(&st_msgs) || !sr.ReadU16(&st_schemas) ||
                    !sr.ReadU32(&st_channels) || !sr.ReadU32(&st_attach) ||
                    !sr.ReadU32(&st_meta) || !sr.ReadU32(&st_chunks) ||
                    !sr.ReadU64(&st_start) || !sr.ReadU64(&st_end) ||
                    !sr.ReadU32(&map_bytes) || sr.Remaining() < map_bytes ||
                    (map_bytes % 10u) != 0) {
                    out.error = "malformed Statistics record";
                    return false;
                }
                std::map<uint16_t, uint64_t> st_ch_counts;
                const uint32_t entries = map_bytes / 10u;
                for (uint32_t i = 0; i < entries; ++i) {
                    uint16_t cid = 0;
                    uint64_t cnt = 0;
                    sr.ReadU16(&cid);
                    sr.ReadU64(&cnt);
                    st_ch_counts[cid] = cnt;
                }

                out.statistics_match =
                    (st_msgs == out.message_count &&
                     st_schemas == out.schema_count &&
                     st_channels == out.channel_count &&
                     st_chunks == out.chunk_count &&
                     st_start == out.message_start_time_ns &&
                     st_end == out.message_end_time_ns &&
                     st_ch_counts == out.channel_message_counts);
                if (!out.statistics_match) {
                    out.error = "Statistics record values do not match Data section";
                    return false;
                }
            } else {
                if (!StreamSkipBytes(in, body_len)) {
                    out.error = "failed to skip Summary record";
                    return false;
                }
            }

            spos += body_len;
        }
        if (out.chunk_index_count > 0 && out.chunk_index_count != out.chunk_count) {
            out.error = "ChunkIndex count does not match Chunk count";
            return false;
        }
    }

    // 5. Stream Summary Offset section (if present)
    if (out.summary_offset_start > 0) {
        uint64_t opos = out.summary_offset_start;
        if (!StreamSeekAbs(in, opos)) {
            out.error = "failed to seek to Summary Offset section";
            return false;
        }
        while (opos < footer_offset) {
            if (footer_offset - opos < 9ULL) {
                out.error = "truncated record in Summary Offset section";
                return false;
            }
            uint8_t rh_raw[9] = {};
            if (!StreamReadExact(in, rh_raw, sizeof(rh_raw))) {
                out.error = "failed to read SummaryOffset header";
                return false;
            }
            SliceReader rh(rh_raw, sizeof(rh_raw));
            uint8_t op = 0;
            uint64_t body_len = 0;
            rh.ReadU8(&op);
            rh.ReadU64(&body_len);
            opos += 9ULL;
            if (op != kOpSummaryOffset || body_len != 17ULL || body_len > footer_offset - opos) {
                out.error = "malformed SummaryOffset record";
                return false;
            }
            uint8_t off_raw[17] = {};
            if (!StreamReadExact(in, off_raw, sizeof(off_raw))) {
                out.error = "failed to read SummaryOffset body";
                return false;
            }
            SliceReader orr(off_raw, sizeof(off_raw));
            uint8_t gop = 0;
            uint64_t gstart = 0, glen = 0;
            orr.ReadU8(&gop);
            orr.ReadU64(&gstart);
            orr.ReadU64(&glen);
            opos += 17ULL;
            if (gstart < out.summary_start || gstart > out.summary_offset_start ||
                glen > out.summary_offset_start - gstart) {
                out.error = "SummaryOffset group range out of Summary bounds";
                return false;
            }
        }
    }

    out.valid = true;
    return true;
}

}  // namespace viz
}  // namespace gs

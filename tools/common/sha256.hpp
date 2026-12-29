#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace gs::tools {

class Sha256 {
public:
    void Update(const uint8_t* data, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            buffer_[buf_len_++] = data[i];
            if (buf_len_ == 64) {
                Transform();
                bit_len_ += 512;
                buf_len_ = 0;
            }
        }
    }

    void Update(const std::string& s) {
        Update(reinterpret_cast<const uint8_t*>(s.data()), s.size());
    }

    std::string FinalHex() {
        uint64_t total_bits = bit_len_ + static_cast<uint64_t>(buf_len_) * 8ULL;
        buffer_[buf_len_++] = 0x80;
        if (buf_len_ > 56) {
            while (buf_len_ < 64) buffer_[buf_len_++] = 0;
            Transform();
            buf_len_ = 0;
        }
        while (buf_len_ < 56) buffer_[buf_len_++] = 0;
        for (int i = 7; i >= 0; --i) {
            buffer_[buf_len_++] = static_cast<uint8_t>((total_bits >> (i * 8)) & 0xFFU);
        }
        Transform();

        std::ostringstream oss;
        oss << std::hex << std::setfill('0');
        for (uint32_t h : state_) {
            oss << std::setw(8) << h;
        }
        return oss.str();
    }

private:
    static uint32_t RotR(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    void Transform() {
        static constexpr std::array<uint32_t, 64> kK = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
        };

        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(buffer_[i * 4]) << 24) |
                   (static_cast<uint32_t>(buffer_[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(buffer_[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(buffer_[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = RotR(w[i - 15], 7) ^ RotR(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = RotR(w[i - 2], 17) ^ RotR(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t s1 = RotR(e, 6) ^ RotR(e, 11) ^ RotR(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + s1 + ch + kK[i] + w[i];
            uint32_t s0 = RotR(a, 2) ^ RotR(a, 13) ^ RotR(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = s0 + maj;

            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
        state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
    }

    uint32_t state_[8] = {
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    };
    uint8_t buffer_[64]{};
    size_t buf_len_ = 0;
    uint64_t bit_len_ = 0;
};

inline std::string ComputeBytesSha256Hex(const uint8_t* data, size_t len) {
    Sha256 ctx;
    ctx.Update(data, len);
    return ctx.FinalHex();
}

inline std::string ComputeStringSha256Hex(const std::string& data) {
    Sha256 ctx;
    ctx.Update(data);
    return ctx.FinalHex();
}

inline std::optional<std::string> ComputeFileSha256Hex(const std::string& file_path,
                                                       std::string* error_out = nullptr) {
    std::ifstream ifs(file_path, std::ios::binary);
    if (!ifs.is_open()) {
        if (error_out) *error_out = "Unable to open file for SHA-256: " + file_path;
        return std::nullopt;
    }
    Sha256 ctx;
    std::vector<uint8_t> buf(65536);
    while (ifs.good()) {
        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        std::streamsize n = ifs.gcount();
        if (n > 0) {
            ctx.Update(buf.data(), static_cast<size_t>(n));
        }
    }
    if (ifs.bad()) {
        if (error_out) *error_out = "I/O error reading file for SHA-256: " + file_path;
        return std::nullopt;
    }
    return ctx.FinalHex();
}

}  // namespace gs::tools

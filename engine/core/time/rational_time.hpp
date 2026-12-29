#pragma once

#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>

namespace gs {

// Exact rational time in seconds: num / den, always normalized with den > 0.
struct RationalTime {
    int64_t num = 0;
    int64_t den = 1;

    constexpr RationalTime() = default;
    constexpr RationalTime(int64_t n, int64_t d) : num(n), den(d) {
        Normalize();
    }

    static RationalTime FromSeconds(int64_t s) { return RationalTime(s, 1); }
    static RationalTime FromMilliseconds(int64_t ms) { return RationalTime(ms, 1000); }
    static RationalTime FromMicroseconds(int64_t us) { return RationalTime(us, 1000000); }
    static RationalTime FromNanoseconds(int64_t ns) { return RationalTime(ns, 1000000000LL); }
    static RationalTime FromRateHz(int64_t rate_num, int64_t rate_den = 1) {
        if (rate_num <= 0 || rate_den <= 0) {
            throw std::invalid_argument("Rate must be strictly positive");
        }
        return RationalTime(rate_den, rate_num);
    }

    constexpr void Normalize() {
        if (den == 0) {
            den = 1;
            return;
        }
        if (den < 0) {
            num = -num;
            den = -den;
        }
        if (num == 0) {
            den = 1;
            return;
        }
        int64_t a = num < 0 ? -num : num;
        int64_t b = den;
        while (b != 0) {
            int64_t t = a % b;
            a = b;
            b = t;
        }
        if (a > 1) {
            num /= a;
            den /= a;
        }
    }

    double ToSecondsDouble() const {
        return static_cast<double>(num) / static_cast<double>(den);
    }

    float ToSecondsFloat() const {
        return static_cast<float>(ToSecondsDouble());
    }

    // Exact floor to integer nanoseconds using 128-bit intermediate to avoid overflow.
    int64_t ToNanosecondsFloor() const {
        __int128 scaled = static_cast<__int128>(num) * static_cast<__int128>(1000000000LL);
        __int128 q = scaled / den;
        __int128 r = scaled % den;
        if (r < 0) {
            q -= 1;
        }
        return static_cast<int64_t>(q);
    }

    // Exact release time in ns: T0 + floor(seq * q * 1e9 / p) + phase_offset_ns
    // for frequency p/q Hz (period = q/p seconds). Zero cumulative drift.
    static int64_t ReleaseAtNs(int64_t t0_ns, int64_t rate_p, int64_t rate_q,
                               int64_t phase_offset_ns, uint64_t seq) {
        if (rate_p <= 0 || rate_q <= 0) {
            throw std::invalid_argument("Invalid rate for ReleaseAtNs");
        }
        __int128 numer = static_cast<__int128>(seq) * static_cast<__int128>(rate_q) *
                         static_cast<__int128>(1000000000LL);
        __int128 offset = numer / static_cast<__int128>(rate_p);
        return t0_ns + static_cast<int64_t>(offset) + phase_offset_ns;
    }

    // Exact rational release time: phase + seq * (rate_q / rate_p)
    static RationalTime ReleaseAt(RationalTime phase, int64_t rate_p, int64_t rate_q, uint64_t seq) {
        if (rate_p <= 0 || rate_q <= 0) {
            throw std::invalid_argument("Invalid rate for ReleaseAt");
        }
        __int128 step_num = static_cast<__int128>(seq) * static_cast<__int128>(rate_q);
        // Reduce before creating RationalTime
        __int128 a = step_num < 0 ? -step_num : step_num;
        __int128 b = rate_p;
        while (b != 0) {
            __int128 t = a % b;
            a = b;
            b = t;
        }
        RationalTime delta(static_cast<int64_t>(step_num / a),
                           static_cast<int64_t>(rate_p / a));
        return phase + delta;
    }

    RationalTime operator+(const RationalTime& rhs) const {
        __int128 g = Gcd128(den, rhs.den);
        __int128 lcm_den = (static_cast<__int128>(den) / g) * static_cast<__int128>(rhs.den);
        __int128 n = static_cast<__int128>(num) * (rhs.den / g) +
                     static_cast<__int128>(rhs.num) * (den / g);
        return From128(n, lcm_den);
    }

    RationalTime operator-(const RationalTime& rhs) const {
        return *this + RationalTime(-rhs.num, rhs.den);
    }

    RationalTime operator*(int64_t k) const {
        return From128(static_cast<__int128>(num) * k, den);
    }

    bool operator==(const RationalTime& rhs) const {
        return num == rhs.num && den == rhs.den;
    }
    bool operator!=(const RationalTime& rhs) const { return !(*this == rhs); }
    bool operator<(const RationalTime& rhs) const {
        return static_cast<__int128>(num) * rhs.den < static_cast<__int128>(rhs.num) * den;
    }
    bool operator<=(const RationalTime& rhs) const { return !(rhs < *this); }
    bool operator>(const RationalTime& rhs) const { return rhs < *this; }
    bool operator>=(const RationalTime& rhs) const { return !(*this < rhs); }

    std::string ToString() const {
        return std::to_string(num) + "/" + std::to_string(den) + "s";
    }

private:
    static __int128 Gcd128(__int128 a, __int128 b) {
        if (a < 0) a = -a;
        if (b < 0) b = -b;
        while (b != 0) {
            __int128 t = a % b;
            a = b;
            b = t;
        }
        return a == 0 ? 1 : a;
    }

    static RationalTime From128(__int128 n, __int128 d) {
        if (d < 0) {
            n = -n;
            d = -d;
        }
        if (n == 0) return RationalTime(0, 1);
        __int128 g = Gcd128(n, d);
        n /= g;
        d /= g;
        return RationalTime(static_cast<int64_t>(n), static_cast<int64_t>(d));
    }
};

// Wall-clock abstraction allowing deterministic virtual-clock tests alongside real CLOCK_MONOTONIC.
class IWallClock {
public:
    virtual ~IWallClock() = default;
    virtual int64_t NowNs() const = 0;
    virtual void SleepUntilNs(int64_t target_ns) = 0;
};

class VirtualWallClock final : public IWallClock {
public:
    explicit VirtualWallClock(int64_t start_ns = 0) : now_ns_(start_ns) {}
    int64_t NowNs() const override { return now_ns_; }
    void SleepUntilNs(int64_t target_ns) override {
        if (target_ns > now_ns_) {
            total_sleep_ns_ += (target_ns - now_ns_);
            now_ns_ = target_ns;
        }
        ++sleep_calls_;
    }
    void AdvanceByNs(int64_t delta_ns) {
        if (delta_ns > 0) now_ns_ += delta_ns;
    }
    void SetNowNs(int64_t ns) { now_ns_ = ns; }
    int64_t TotalSleepNs() const { return total_sleep_ns_; }
    uint64_t SleepCalls() const { return sleep_calls_; }

private:
    int64_t now_ns_ = 0;
    int64_t total_sleep_ns_ = 0;
    uint64_t sleep_calls_ = 0;
};

}  // namespace gs

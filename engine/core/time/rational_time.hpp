#pragma once

#include <atomic>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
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
            throw std::invalid_argument("RationalTime denominator must not be zero");
        }
        if (num == 0) {
            den = 1;
            return;
        }
        __int128 n = static_cast<__int128>(num);
        __int128 d = static_cast<__int128>(den);
        if (d < 0) {
            n = -n;
            d = -d;
        }
        __int128 a = n < 0 ? -n : n;
        __int128 b = d;
        while (b != 0) {
            __int128 t = a % b;
            a = b;
            b = t;
        }
        if (a > 1) {
            n /= a;
            d /= a;
        }
        constexpr __int128 kMaxI64 = static_cast<__int128>(std::numeric_limits<int64_t>::max());
        constexpr __int128 kMinSafeI64 = -kMaxI64;  // INT64_MIN + 1 (safely negatable)
        if (n < kMinSafeI64 || n > kMaxI64 || d <= 0 || d > kMaxI64) {
            throw std::overflow_error("RationalTime normalization overflowed int64_t");
        }
        num = static_cast<int64_t>(n);
        den = static_cast<int64_t>(d);
    }

    // Checked exact 128-bit reduction to RationalTime; returns nullopt if d == 0 or
    // reduced num/den does not fit in [INT64_MIN+1, INT64_MAX] / [1, INT64_MAX].
    static std::optional<RationalTime> TryFrom128(__int128 n, __int128 d) {
        if (d == 0) {
            return std::nullopt;
        }
        if (d < 0) {
            n = -n;
            d = -d;
        }
        if (n == 0) {
            return RationalTime(0, 1);
        }
        __int128 g = Gcd128(n, d);
        n /= g;
        d /= g;
        constexpr __int128 kMaxI64 = static_cast<__int128>(std::numeric_limits<int64_t>::max());
        constexpr __int128 kMinSafeI64 = -kMaxI64;
        if (n >= kMinSafeI64 && n <= kMaxI64 && d >= 1 && d <= kMaxI64) {
            return RationalTime(static_cast<int64_t>(n), static_cast<int64_t>(d));
        }
        return std::nullopt;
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
        RationalTime delta = From128(step_num, static_cast<__int128>(rate_p));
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
        __int128 g = Gcd128(den, rhs.den);
        __int128 lcm_den = (static_cast<__int128>(den) / g) * static_cast<__int128>(rhs.den);
        __int128 n = static_cast<__int128>(num) * (rhs.den / g) -
                     static_cast<__int128>(rhs.num) * (den / g);
        return From128(n, lcm_den);
    }

    RationalTime operator*(int64_t k) const {
        return From128(static_cast<__int128>(num) * static_cast<__int128>(k),
                       static_cast<__int128>(den));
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
        if (d == 0) {
            throw std::invalid_argument("RationalTime::From128 denominator must not be zero");
        }
        if (auto exact = TryFrom128(n, d); exact.has_value()) {
            return *exact;
        }
        // Reduced fraction did not fit in int64_t: safely rescale to nanosecond resolution
        // rather than silently wrapping to negative int64_t timestamps.
        if (d < 0) {
            n = -n;
            d = -d;
        }
        constexpr __int128 kNsPerSec = 1000000000LL;
        constexpr __int128 kMaxI64 = static_cast<__int128>(std::numeric_limits<int64_t>::max());
        constexpr __int128 kMinSafeI64 = -kMaxI64;
        constexpr __int128 kMaxSecForNs = (kMaxI64 / kNsPerSec) - 1;

        __int128 q_sec = n / d;
        __int128 r_sec = n % d;
        if (q_sec > kMaxSecForNs || q_sec < -kMaxSecForNs) {
            throw std::overflow_error("RationalTime 128-bit value exceeds int64_t range");
        }
        __int128 frac_ns = 0;
        constexpr __int128 kMaxSafeMul = (static_cast<__int128>(1) << 96);
        if (r_sec > kMaxSafeMul || r_sec < -kMaxSafeMul) {
            __int128 shift_div = d / kNsPerSec;
            if (shift_div <= 0) {
                throw std::overflow_error("RationalTime 128-bit nanosecond rescale overflow");
            }
            frac_ns = r_sec / shift_div;
        } else {
            __int128 scaled_r = r_sec * kNsPerSec;
            if (scaled_r >= 0) {
                frac_ns = (scaled_r + d / 2) / d;
            } else {
                frac_ns = (scaled_r - d / 2) / d;
            }
        }
        __int128 total_ns = q_sec * kNsPerSec + frac_ns;
        if (total_ns < kMinSafeI64 || total_ns > kMaxI64) {
            throw std::overflow_error("RationalTime nanosecond rescale overflowed int64_t");
        }
        return FromNanoseconds(static_cast<int64_t>(total_ns));
    }
};

// Wall-clock abstraction allowing deterministic virtual-clock tests alongside real CLOCK_MONOTONIC.
class IWallClock {
public:
    virtual ~IWallClock() = default;
    virtual int64_t NowNs() const = 0;
    virtual void SleepUntilNs(int64_t target_ns) = 0;

    // Interruptible sleep until absolute target_ns.
    // Returns true if woken early via WakeUp(), false if slept until target_ns.
    virtual bool SleepUntilInterruptibleNs(int64_t target_ns) {
        SleepUntilNs(target_ns);
        return false;
    }
    virtual void WakeUp() {}
    virtual void ClearWakeUp() {}
};

class VirtualWallClock final : public IWallClock {
public:
    explicit VirtualWallClock(int64_t start_ns = 0) : now_ns_(start_ns) {}
    int64_t NowNs() const override { return now_ns_.load(std::memory_order_acquire); }
    void SleepUntilNs(int64_t target_ns) override {
        int64_t cur = now_ns_.load(std::memory_order_acquire);
        while (target_ns > cur) {
            if (now_ns_.compare_exchange_weak(cur, target_ns,
                                              std::memory_order_acq_rel,
                                              std::memory_order_acquire)) {
                total_sleep_ns_.fetch_add(target_ns - cur, std::memory_order_relaxed);
                break;
            }
        }
        sleep_calls_.fetch_add(1, std::memory_order_relaxed);
    }
    bool SleepUntilInterruptibleNs(int64_t target_ns) override {
        if (wake_pending_.exchange(false, std::memory_order_acq_rel)) {
            return true;
        }
        SleepUntilNs(target_ns);
        return false;
    }
    void WakeUp() override {
        wake_pending_.store(true, std::memory_order_release);
    }
    void ClearWakeUp() override {
        wake_pending_.store(false, std::memory_order_release);
    }
    void AdvanceByNs(int64_t delta_ns) {
        if (delta_ns > 0) now_ns_.fetch_add(delta_ns, std::memory_order_acq_rel);
    }
    void SetNowNs(int64_t ns) { now_ns_.store(ns, std::memory_order_release); }
    int64_t TotalSleepNs() const { return total_sleep_ns_.load(std::memory_order_relaxed); }
    uint64_t SleepCalls() const { return sleep_calls_.load(std::memory_order_relaxed); }

private:
    std::atomic<int64_t> now_ns_{0};
    std::atomic<int64_t> total_sleep_ns_{0};
    std::atomic<uint64_t> sleep_calls_{0};
    std::atomic<bool> wake_pending_{false};
};

}  // namespace gs

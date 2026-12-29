#pragma once

#include <cstdint>
#include "engine/core/time/rational_time.hpp"

namespace gs {

int64_t MonotonicNowNs();
void SleepUntilMonotonicNs(int64_t target_ns);

class LinuxMonotonicWallClock final : public IWallClock {
public:
    int64_t NowNs() const override { return MonotonicNowNs(); }
    void SleepUntilNs(int64_t target_ns) override { SleepUntilMonotonicNs(target_ns); }
};

}  // namespace gs

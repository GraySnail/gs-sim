#pragma once

#include <cstdint>
#include "engine/core/time/rational_time.hpp"

namespace gs {

int64_t MonotonicNowNs();
void SleepUntilMonotonicNs(int64_t target_ns);

class LinuxMonotonicWallClock final : public IWallClock {
public:
    LinuxMonotonicWallClock();
    ~LinuxMonotonicWallClock() override;

    LinuxMonotonicWallClock(const LinuxMonotonicWallClock&) = delete;
    LinuxMonotonicWallClock& operator=(const LinuxMonotonicWallClock&) = delete;

    int64_t NowNs() const override { return MonotonicNowNs(); }
    void SleepUntilNs(int64_t target_ns) override { SleepUntilMonotonicNs(target_ns); }
    bool SleepUntilInterruptibleNs(int64_t target_ns) override;
    void WakeUp() override;
    void ClearWakeUp() override;

private:
    int wake_fd_ = -1;
    int timer_fd_ = -1;
};

}  // namespace gs

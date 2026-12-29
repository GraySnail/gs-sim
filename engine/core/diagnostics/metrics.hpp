#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace gs {

struct MetricCorrelation {
    uint64_t run_id = 0;
    int64_t logic_time_ns = 0;
    uint64_t event_seq = 0;
    uint64_t frame_group = 0;
    std::string sensor_id;
    uint64_t task_id = 0;
};

struct WindowStats {
    uint64_t count = 0;
    double mean = 0.0;
    double p95 = 0.0;
    double p99 = 0.0;
    double max = 0.0;
    double min = 0.0;
};

// Low-overhead bounded metrics registry (drops diagnostic samples on overflow, never blocks sim/render).
class MetricsRegistry {
public:
    explicit MetricsRegistry(size_t max_window_samples = 4096)
        : max_window_samples_(max_window_samples) {}

    void RecordSample(const std::string& name, double value);
    void IncrementCounter(const std::string& name, uint64_t delta = 1);
    void SetGauge(const std::string& name, double value);

    WindowStats GetWindowStats(const std::string& name) const;
    uint64_t GetCounter(const std::string& name) const;
    double GetGauge(const std::string& name) const;
    uint64_t DroppedSamples() const { return dropped_samples_.load(std::memory_order_relaxed); }

    std::string ExportJsonSummary() const;
    void Reset();

private:
    size_t max_window_samples_;
    mutable std::mutex mu_;
    std::unordered_map<std::string, std::vector<double>> windows_;
    std::unordered_map<std::string, uint64_t> counters_;
    std::unordered_map<std::string, double> gauges_;
    std::atomic<uint64_t> dropped_samples_{0};
};

}  // namespace gs

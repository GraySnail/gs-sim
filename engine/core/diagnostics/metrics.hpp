#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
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

struct CorrelatedMetricSample {
    std::string name;
    double value = 0.0;
    MetricCorrelation correlation{};
};

struct WindowStats {
    uint64_t count = 0;
    double mean = 0.0;
    double p95 = 0.0;
    double p99 = 0.0;
    double max = 0.0;
    double min = 0.0;
};

// Low-overhead bounded metrics registry (O(1) circular ring buffers, atomic counters/gauges,
// drops diagnostic samples on contention, ExportJsonSummary never blocks hot-path updates).
class MetricsRegistry {
public:
    explicit MetricsRegistry(size_t max_window_samples = 4096)
        : max_window_samples_(std::max<size_t>(1, max_window_samples)),
          correlated_ring_(std::min<size_t>(std::max<size_t>(1, max_window_samples), 4096)) {}

    void RecordSample(const std::string& name, double value);
    void RecordCorrelatedSample(const std::string& name,
                                double value,
                                const MetricCorrelation& correlation);
    void IncrementCounter(const std::string& name, uint64_t delta = 1);
    void SetGauge(const std::string& name, double value);

    WindowStats GetWindowStats(const std::string& name) const;
    uint64_t GetCounter(const std::string& name) const;
    double GetGauge(const std::string& name) const;
    uint64_t DroppedSamples() const { return dropped_samples_.load(std::memory_order_relaxed); }
    std::vector<CorrelatedMetricSample> RecentCorrelatedSamples(size_t max_count = 0) const;

    std::string ExportJsonSummary() const;
    void Reset();

private:
    struct SampleRing {
        std::vector<double> buffer;
        size_t write_index = 0;
        size_t count = 0;
        uint64_t total_recorded = 0;
        mutable std::mutex slot_mu;

        explicit SampleRing(size_t capacity) : buffer(std::max<size_t>(1, capacity), 0.0) {}
    };

    size_t max_window_samples_;
    mutable std::shared_mutex map_mu_;
    std::unordered_map<std::string, std::shared_ptr<SampleRing>> windows_;
    std::unordered_map<std::string, std::shared_ptr<std::atomic<uint64_t>>> counters_;
    std::unordered_map<std::string, std::shared_ptr<std::atomic<double>>> gauges_;

    mutable std::mutex correlated_mu_;
    std::vector<CorrelatedMetricSample> correlated_ring_;
    size_t correlated_write_index_ = 0;
    size_t correlated_count_ = 0;

    std::atomic<uint64_t> dropped_samples_{0};
};

}  // namespace gs

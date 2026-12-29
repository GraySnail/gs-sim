#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace gs {

enum class RenderQueueType : uint8_t {
    kGraphics = 0,
    kCompute = 1,
    kAsyncCompute = 2,
    kTransfer = 3,
};

enum class RenderViewScope : uint8_t {
    kGlobal = 0,
    kPerspectiveBatch = 1,
    kFisheyeBatch = 2,
    kPerView = 3,
};

struct RenderResourceDesc {
    std::string name;
    bool is_external_input = false;
    bool is_external_history = false;
    bool is_subscribed_output = false;
};

struct RenderPassDesc {
    std::string name;
    RenderQueueType queue = RenderQueueType::kGraphics;
    RenderViewScope view_scope = RenderViewScope::kGlobal;
    std::vector<std::string> reads;
    std::vector<std::string> writes;
    // Explicit prior-frame history imports (do not form same-frame DAG cycles).
    std::vector<std::string> history_reads;
};

struct RenderGraphCompileError {
    enum class Kind : uint8_t {
        kNone = 0,
        kCycleDetected = 1,
        kMissingProducer = 2,
        kDuplicateProducer = 3,
        kDuplicatePass = 4,
    };

    Kind kind = Kind::kNone;
    std::string resource_name;
    std::vector<std::string> conflicting_passes;
    std::string message;
};

struct CompiledRenderGraph {
    bool ok = false;
    RenderGraphCompileError error{};
    std::vector<std::string> execution_order;
    std::vector<std::string> pruned_passes;

    bool HasPass(const std::string& pass_name) const;
    bool WasPruned(const std::string& pass_name) const;
};

struct SubscribedChannels {
    bool perspective_color = false;
    bool perspective_depth = false;
    bool perspective_normal = false;
    bool perspective_instance = false;
    bool perspective_semantic = false;
    bool perspective_motion = false;

    bool fisheye_color = false;
    bool fisheye_depth = false;
    bool fisheye_instance = false;

    bool enable_rt_reflections = false;
    bool enable_ddgi = false;
    bool enable_shadows = false;
    bool enable_denoise = false;
    bool enable_isp = true;

    bool HasAnyPerspectiveGeometryGt() const {
        return perspective_depth || perspective_normal || perspective_instance ||
               perspective_semantic || perspective_motion;
    }
    bool HasAnyPerspective() const {
        return perspective_color || HasAnyPerspectiveGeometryGt();
    }
    bool HasAnyFisheye() const {
        return fisheye_color || fisheye_depth || fisheye_instance;
    }
    bool HasAnyRenderOutput() const {
        return HasAnyPerspective() || HasAnyFisheye();
    }
};

class RenderGraphBuilder {
public:
    void AddResource(RenderResourceDesc desc);
    void ImportInputResource(const std::string& name);
    void ImportHistoryResource(const std::string& name);
    void MarkSubscribedOutput(const std::string& name);
    void AddPass(RenderPassDesc pass);

    CompiledRenderGraph Compile() const;

    // Builds the canonical gs-sim rendering DAG (rendering-architecture.md) for the subscribed channels.
    static RenderGraphBuilder BuildStandardPipelineGraph(const SubscribedChannels& channels);

private:
    std::unordered_map<std::string, RenderResourceDesc> resources_;
    std::vector<RenderPassDesc> passes_;
};

}  // namespace gs

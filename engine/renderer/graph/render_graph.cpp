#include "engine/renderer/graph/render_graph.hpp"

#include <algorithm>
#include <queue>
#include <sstream>

namespace gs {

bool CompiledRenderGraph::HasPass(const std::string& pass_name) const {
    return std::find(execution_order.begin(), execution_order.end(), pass_name) !=
           execution_order.end();
}

bool CompiledRenderGraph::WasPruned(const std::string& pass_name) const {
    return std::find(pruned_passes.begin(), pruned_passes.end(), pass_name) !=
           pruned_passes.end();
}

void RenderGraphBuilder::AddResource(RenderResourceDesc desc) {
    resources_[desc.name] = std::move(desc);
}

void RenderGraphBuilder::ImportInputResource(const std::string& name) {
    auto& r = resources_[name];
    r.name = name;
    r.is_external_input = true;
}

void RenderGraphBuilder::ImportHistoryResource(const std::string& name) {
    auto& r = resources_[name];
    r.name = name;
    r.is_external_history = true;
}

void RenderGraphBuilder::MarkSubscribedOutput(const std::string& name) {
    auto& r = resources_[name];
    r.name = name;
    r.is_subscribed_output = true;
}

void RenderGraphBuilder::AddPass(RenderPassDesc pass) {
    for (const auto& w : pass.writes) {
        if (resources_.find(w) == resources_.end()) {
            resources_[w] = {w, false, false, false};
        }
    }
    passes_.push_back(std::move(pass));
}

CompiledRenderGraph RenderGraphBuilder::Compile() const {
    CompiledRenderGraph result{};
    const size_t n = passes_.size();

    // 1. Validate unique pass names and build resource -> producer map.
    std::unordered_map<std::string, size_t> pass_name_to_idx;
    std::unordered_map<std::string, size_t> resource_producer;

    for (size_t i = 0; i < n; ++i) {
        const auto& p = passes_[i];
        if (!pass_name_to_idx.emplace(p.name, i).second) {
            result.ok = false;
            result.error.kind = RenderGraphCompileError::Kind::kDuplicatePass;
            result.error.conflicting_passes = {p.name};
            result.error.message = "Duplicate pass name in RenderGraph: " + p.name;
            return result;
        }
        for (const auto& w : p.writes) {
            auto [it, inserted] = resource_producer.emplace(w, i);
            if (!inserted) {
                result.ok = false;
                result.error.kind = RenderGraphCompileError::Kind::kDuplicateProducer;
                result.error.resource_name = w;
                result.error.conflicting_passes = {passes_[it->second].name, p.name};
                result.error.message = "Resource '" + w + "' has multiple producers: " +
                                       passes_[it->second].name + " and " + p.name;
                return result;
            }
        }
    }

    // 2. Validate every read & history_read has a valid producer or external import.
    // Also record edges producer -> consumer with the connecting resource name.
    struct Edge {
        size_t to = 0;
        std::string resource;
    };
    std::vector<std::vector<Edge>> adj(n);
    std::vector<std::vector<size_t>> parents(n);
    std::vector<uint32_t> in_degree(n, 0);

    for (size_t i = 0; i < n; ++i) {
        const auto& p = passes_[i];

        for (const auto& hr : p.history_reads) {
            auto rit = resources_.find(hr);
            if (rit == resources_.end() || !rit->second.is_external_history) {
                result.ok = false;
                result.error.kind = RenderGraphCompileError::Kind::kMissingProducer;
                result.error.resource_name = hr;
                result.error.conflicting_passes = {p.name};
                result.error.message = "Pass '" + p.name + "' reads undeclared history resource '" +
                                       hr + "'";
                return result;
            }
        }

        for (const auto& r : p.reads) {
            auto prod_it = resource_producer.find(r);
            if (prod_it != resource_producer.end()) {
                size_t prod = prod_it->second;
                if (prod == i) {
                    result.ok = false;
                    result.error.kind = RenderGraphCompileError::Kind::kCycleDetected;
                    result.error.resource_name = r;
                    result.error.conflicting_passes = {p.name};
                    result.error.message = "Self-cycle in pass '" + p.name +
                                           "' on resource '" + r + "'";
                    return result;
                }
                adj[prod].push_back({i, r});
                parents[i].push_back(prod);
                in_degree[i]++;
            } else {
                auto rit = resources_.find(r);
                bool is_external = (rit != resources_.end()) &&
                                   (rit->second.is_external_input || rit->second.is_external_history);
                if (!is_external) {
                    result.ok = false;
                    result.error.kind = RenderGraphCompileError::Kind::kMissingProducer;
                    result.error.resource_name = r;
                    result.error.conflicting_passes = {p.name};
                    result.error.message = "Missing producer for resource '" + r +
                                           "' read by pass '" + p.name + "'";
                    return result;
                }
            }
        }
    }

    // 3. Deterministic topological sort over the full graph (Kahn's algorithm with min-heap by declaration index).
    std::priority_queue<size_t, std::vector<size_t>, std::greater<size_t>> ready;
    for (size_t i = 0; i < n; ++i) {
        if (in_degree[i] == 0) {
            ready.push(i);
        }
    }

    std::vector<size_t> full_topo;
    full_topo.reserve(n);
    std::vector<uint32_t> rem_in = in_degree;
    while (!ready.empty()) {
        size_t u = ready.top();
        ready.pop();
        full_topo.push_back(u);
        for (const auto& e : adj[u]) {
            if (--rem_in[e.to] == 0) {
                ready.push(e.to);
            }
        }
    }

    if (full_topo.size() != n) {
        // Cycle detected! Identify passes remaining with rem_in > 0 and a conflicting resource.
        std::vector<std::string> cycle_passes;
        std::string cycle_resource;
        for (size_t i = 0; i < n; ++i) {
            if (rem_in[i] > 0) {
                cycle_passes.push_back(passes_[i].name);
                if (cycle_resource.empty()) {
                    for (const auto& e : adj[i]) {
                        if (rem_in[e.to] > 0) {
                            cycle_resource = e.resource;
                            break;
                        }
                    }
                }
            }
        }
        std::ostringstream oss;
        oss << "RenderGraph cycle detected on resource '" << cycle_resource << "' involving passes: ";
        for (size_t k = 0; k < cycle_passes.size(); ++k) {
            if (k > 0) oss << ", ";
            oss << cycle_passes[k];
        }
        result.ok = false;
        result.error.kind = RenderGraphCompileError::Kind::kCycleDetected;
        result.error.resource_name = cycle_resource;
        result.error.conflicting_passes = std::move(cycle_passes);
        result.error.message = oss.str();
        return result;
    }

    // 4. Dead-branch pruning: walk backwards from subscribed outputs.
    std::vector<bool> needed(n, false);
    std::queue<size_t> q;

    for (const auto& kv : resources_) {
        if (!kv.second.is_subscribed_output) continue;
        auto pit = resource_producer.find(kv.first);
        if (pit != resource_producer.end() && !needed[pit->second]) {
            needed[pit->second] = true;
            q.push(pit->second);
        }
    }

    while (!q.empty()) {
        size_t cur = q.front();
        q.pop();
        for (size_t par : parents[cur]) {
            if (!needed[par]) {
                needed[par] = true;
                q.push(par);
            }
        }
    }

    // 5. Partition topological order into active passes and pruned passes.
    for (size_t idx : full_topo) {
        if (needed[idx]) {
            result.execution_order.push_back(passes_[idx].name);
        } else {
            result.pruned_passes.push_back(passes_[idx].name);
        }
    }

    result.ok = true;
    return result;
}

RenderGraphBuilder RenderGraphBuilder::BuildStandardPipelineGraph(const SubscribedChannels& channels) {
    RenderGraphBuilder gb;
    gb.ImportInputResource("world_snapshot");
    gb.ImportInputResource("fisheye_ray_lut");
    gb.ImportHistoryResource("ddgi_probe_history");
    gb.ImportHistoryResource("taa_denoise_history");

    gb.AddPass({"SnapshotUpload", RenderQueueType::kTransfer, RenderViewScope::kGlobal,
                {"world_snapshot"}, {"gpu_scene"}, {}});

    gb.AddPass({"MultiViewCull", RenderQueueType::kCompute, RenderViewScope::kGlobal,
                {"gpu_scene"}, {"indirect_draws"}, {}});

    gb.AddPass({"BuildAccelerationStructures", RenderQueueType::kCompute, RenderViewScope::kGlobal,
                {"gpu_scene"}, {"tlas"}, {}});

    gb.AddPass({"ShadowMap", RenderQueueType::kGraphics, RenderViewScope::kGlobal,
                {"gpu_scene"}, {"shadow_map"}, {}});

    gb.AddPass({"PerspectivePrimary", RenderQueueType::kGraphics, RenderViewScope::kPerspectiveBatch,
                {"gpu_scene", "indirect_draws"}, {"persp_gbuffer"}, {}});

    gb.AddPass({"FisheyePrimaryRaycast", RenderQueueType::kCompute, RenderViewScope::kFisheyeBatch,
                {"gpu_scene", "tlas", "fisheye_ray_lut"}, {"fisheye_gbuffer"}, {}});

    gb.AddPass({"DdgiProbeUpdate", RenderQueueType::kCompute, RenderViewScope::kGlobal,
                {"gpu_scene", "tlas"}, {"ddgi_probes"}, {"ddgi_probe_history"}});

    gb.AddPass({"PerspectiveGeometryGtAlign", RenderQueueType::kCompute, RenderViewScope::kPerspectiveBatch,
                {"persp_gbuffer"}, {"persp_geometry_gt"}, {}});

    gb.AddPass({"FisheyeGeometryGtAlign", RenderQueueType::kCompute, RenderViewScope::kFisheyeBatch,
                {"fisheye_gbuffer"}, {"fisheye_geometry_gt"}, {}});

    std::vector<std::string> pbr_reads = {"persp_gbuffer"};
    if (channels.enable_shadows) pbr_reads.push_back("shadow_map");
    if (channels.enable_ddgi) pbr_reads.push_back("ddgi_probes");
    if (channels.enable_rt_reflections) pbr_reads.push_back("tlas");
    gb.AddPass({"PbrAndReflection", RenderQueueType::kGraphics, RenderViewScope::kPerspectiveBatch,
                std::move(pbr_reads), {"persp_lit_hdr"}, {}});

    gb.AddPass({"DenoiseAndIsp", RenderQueueType::kCompute, RenderViewScope::kPerspectiveBatch,
                {"persp_lit_hdr"}, {"persp_color_out"}, {"taa_denoise_history"}});

    gb.AddPass({"FisheyeIsp", RenderQueueType::kCompute, RenderViewScope::kFisheyeBatch,
                {"fisheye_gbuffer"}, {"fisheye_color_out"}, {}});

    // Mark ONLY subscribed outputs so unsubscribed branches are dead-branch pruned.
    if (channels.HasAnyPerspectiveGeometryGt()) {
        gb.MarkSubscribedOutput("persp_geometry_gt");
    }
    if (channels.perspective_color) {
        gb.MarkSubscribedOutput(channels.enable_isp ? "persp_color_out" : "persp_lit_hdr");
    }
    if (channels.fisheye_depth || channels.fisheye_instance) {
        gb.MarkSubscribedOutput("fisheye_geometry_gt");
    }
    if (channels.fisheye_color) {
        gb.MarkSubscribedOutput("fisheye_color_out");
    }

    return gb;
}

}  // namespace gs

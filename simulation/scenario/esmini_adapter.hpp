#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "engine/core/math/math_types.hpp"
#include "engine/core/time/rational_time.hpp"
#include "engine/core/types/common_types.hpp"
#include "simulation/road/road_network.hpp"
#include "simulation/sampling/state_sampling_service.hpp"
#include "simulation/scenario/scenario_executor.hpp"
#include "simulation/scenario/xosc_parser.hpp"
#include "simulation/world/ecs_world.hpp"

namespace gs {

// Single authoritative pose writer ownership per entity (docs/scenario-system.md):
// When kExternalHost owns an entity, EsminiCompatibleAdapter MUST NOT integrate that entity
// internally (preventing double integration).
enum class PoseWriterOwner : uint8_t {
    kScenarioAdapter = 0,
    kExternalHost = 1,
};

struct EsminiFeatureEntry {
    std::string name;
    std::string category;
    std::string notes;
    bool supported = true;
};

struct EsminiObjectState {
    int32_t index = -1;
    std::string name;
    EntityId entity_id{};
    bool is_ego = false;
    double timestamp_s = 0.0;

    // World ENU pose (meters, radians)
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double h = 0.0;  // heading (yaw)
    double p = 0.0;  // pitch
    double r = 0.0;  // roll

    // Linear velocity (m/s)
    double speed = 0.0;
    double vx = 0.0;
    double vy = 0.0;
    double vz = 0.0;

    // Road/lane coordinates resolved from RoadNetwork
    int64_t road_id = 0;
    int32_t lane_id = 0;
    double s = 0.0;
    double t = 0.0;

    // Single pose writer ownership metadata
    PoseWriterOwner pose_owner = PoseWriterOwner::kScenarioAdapter;
    std::string pose_owner_name;
};

struct EsminiEventLogEntry {
    double sim_time_s = 0.0;
    RationalTime rational_time{};
    std::string event_name;
    std::string action_id;
    EntityId target_entity{};
    std::string target_entity_name;
    bool accepted = false;
    double quantization_lag_ms = 0.0;
    std::string detail;
};

// Version-locked esmini-compatible Scenario Adapter backed by xosc_parser + ScenarioExecutor +
// RoadNetwork + EcsWorld. Strictly rejects unsupported .xosc features at load time with exact
// (entity, action_or_condition, reason) diagnostics and enforces single pose writer ownership.
class EsminiCompatibleAdapter {
public:
    static constexpr const char* kAdapterContractVersion = "esmini-compat-2.37-gs1";
    static constexpr const char* kSupportedOpenScenarioVersion = "1.2";

    EsminiCompatibleAdapter() = default;
    ~EsminiCompatibleAdapter() = default;

    EsminiCompatibleAdapter(const EsminiCompatibleAdapter&) = delete;
    EsminiCompatibleAdapter& operator=(const EsminiCompatibleAdapter&) = delete;

    // Load & initialize an OpenSCENARIO 1.x (.xosc) file.
    // Strictly rejects unsupported actions/conditions at load time with diagnostics.
    SimErrorCode Init(const std::string& xosc_path,
                      const std::map<std::string, std::string>& parameter_overrides = {},
                      const RoadNetwork* custom_road = nullptr);

    // Load & initialize from an inline OpenSCENARIO 1.x XML string.
    SimErrorCode InitFromString(const std::string& xosc_xml,
                                const std::map<std::string, std::string>& parameter_overrides = {},
                                const RoadNetwork* custom_road = nullptr);

    // Advance scenario by dt_s seconds (quantized cleanly to exact microsecond RationalTime).
    SimErrorCode Step(double dt_s);
    SimErrorCode StepRational(RationalTime dt);

    void Close();

    // esmini-style query API
    bool IsInitialized() const { return initialized_; }
    bool IsQuitRequested() const { return quit_requested_; }
    double GetSimulationTime() const { return current_time_.ToSecondsDouble(); }
    RationalTime GetSimulationRationalTime() const { return current_time_; }
    size_t GetNumberOfObjects() const { return object_order_.size(); }
    std::optional<EsminiObjectState> GetObjectState(size_t idx) const;
    std::optional<EsminiObjectState> GetObjectStateByName(const std::string& name) const;
    int32_t FindObjectIndex(const std::string& name) const;

    // Single pose writer ownership controls (prevents double integration!).
    SimErrorCode SetPoseWriterOwner(const std::string& entity_name, PoseWriterOwner owner);
    PoseWriterOwner GetPoseWriterOwner(const std::string& entity_name) const;
    SimErrorCode ReportExternalObjectPose(size_t idx,
                                          const Transform3f& pose,
                                          const Vec3f& velocity);
    uint64_t GetInternalIntegrationCount(size_t idx) const;

    // External physics/collision reporting for OpenSCENARIO CollisionCondition evaluation.
    void SetActiveCollisions(std::vector<CollisionEvent> active_collisions);
    void AddIntervalCollision(const CollisionEvent& event);
    void ClearCollisions();

    // Version-locked feature manifests & diagnostics/event log.
    static std::string GetContractVersion() { return kAdapterContractVersion; }
    static std::vector<EsminiFeatureEntry> GetSupportedActionManifest();
    static std::vector<EsminiFeatureEntry> GetSupportedConditionManifest();

    const std::vector<XoscDiagnostic>& GetDiagnostics() const { return diagnostics_; }
    const std::vector<EsminiEventLogEntry>& GetEventLog() const { return event_log_; }
    const XoscScenario& ParsedScenario() const { return scenario_; }
    const RoadNetwork& ActiveRoadNetwork() const { return road_; }
    const EcsWorld& World() const { return world_; }

private:
    struct ObjectRecord {
        int32_t index = -1;
        std::string name;
        EntityId entity_id{};
        bool is_ego = false;
        PoseWriterOwner pose_owner = PoseWriterOwner::kScenarioAdapter;
        uint64_t internal_integration_count = 0;
        Transform3f last_pose = Transform3f::Identity();
        Vec3f last_velocity{};
        Vec3f last_accel{};
        bool external_pose_pending = false;
        Transform3f external_pose = Transform3f::Identity();
        Vec3f external_velocity{};
    };

    SimErrorCode FinishInitFromParsed(const XoscParseResult& parsed,
                                      const std::string& base_dir,
                                      const RoadNetwork* custom_road);
    EsminiObjectState BuildObjectState(const ObjectRecord& rec) const;
    std::string FindEntityName(EntityId id) const;

    bool initialized_ = false;
    bool quit_requested_ = false;
    RationalTime current_time_{0, 1};
    uint64_t step_count_ = 0;

    XoscScenario scenario_{};
    RoadNetwork road_{};
    EcsWorld world_{};
    std::unique_ptr<ScenarioExecutor> executor_;
    std::unique_ptr<StateSamplingService> sampling_;
    XoscExecutorLoadResult load_result_{};
    std::map<EntityId, IMotionModel*> model_ptrs_;

    std::vector<ObjectRecord> object_order_;
    std::map<std::string, size_t> name_to_index_;
    std::map<EntityId, size_t> entity_to_index_;

    std::vector<CollisionEvent> active_collisions_;
    std::vector<CollisionEvent> interval_collisions_;

    std::vector<XoscDiagnostic> diagnostics_;
    std::vector<EsminiEventLogEntry> event_log_;
};

}  // namespace gs

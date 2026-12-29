#include "simulation/scenario/esmini_adapter.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>

namespace gs {

namespace fs = std::filesystem;

namespace {

void QuatToEulerZYX(const Quatf& q_in, double& roll, double& pitch, double& yaw) {
    Quatf q = q_in.Normalized();
    double sinr_cosp = 2.0 * (static_cast<double>(q.w) * q.x + static_cast<double>(q.y) * q.z);
    double cosr_cosp = 1.0 - 2.0 * (static_cast<double>(q.x) * q.x + static_cast<double>(q.y) * q.y);
    roll = std::atan2(sinr_cosp, cosr_cosp);

    double sinp = 2.0 * (static_cast<double>(q.w) * q.y - static_cast<double>(q.z) * q.x);
    sinp = std::clamp(sinp, -1.0, 1.0);
    pitch = std::asin(sinp);

    double siny_cosp = 2.0 * (static_cast<double>(q.w) * q.z + static_cast<double>(q.x) * q.y);
    double cosy_cosp = 1.0 - 2.0 * (static_cast<double>(q.y) * q.y + static_cast<double>(q.z) * q.z);
    yaw = std::atan2(siny_cosp, cosy_cosp);
}

const char* MotionModelKindToOwnerName(MotionModelKind kind) {
    switch (kind) {
        case MotionModelKind::kStatic: return "ScenarioAdapter::StaticMotionModel";
        case MotionModelKind::kTrajectory: return "ScenarioAdapter::TrajectoryMotionModel";
        case MotionModelKind::kParametric: return "ScenarioAdapter::ParametricMotionModel";
        case MotionModelKind::kKinematic: return "ScenarioAdapter::KinematicMotionModel";
        case MotionModelKind::kDynamic: return "ScenarioAdapter::DynamicMotionModel";
        case MotionModelKind::kExternal: return "ScenarioAdapter::ExternalMotionModel";
    }
    return "ScenarioAdapter";
}

}  // namespace

std::vector<EsminiFeatureEntry> EsminiCompatibleAdapter::GetSupportedActionManifest() {
    return {
        {"TeleportAction", "PrivateAction", "WorldPosition, LanePosition, RoadPosition", true},
        {"SpeedAction", "LongitudinalAction", "AbsoluteTargetSpeed & RelativeTargetSpeed (step/linear/cubic/sinusoidal)", true},
        {"LaneChangeAction", "LateralAction", "AbsoluteTargetLane & RelativeTargetLane with analytic/split-step activation", true},
        {"LaneOffsetAction", "LateralAction", "AbsoluteTargetLaneOffset & RelativeTargetLaneOffset", true},
        {"FollowTrajectoryAction", "RoutingAction", "Time-referenced Polyline vertices with exact timing", true},
    };
}

std::vector<EsminiFeatureEntry> EsminiCompatibleAdapter::GetSupportedConditionManifest() {
    return {
        {"SimulationTimeCondition", "ByValueCondition", "Exact rational time comparison with edge & delay", true},
        {"StoryboardElementStateCondition", "ByValueCondition", "Standby/Running/Complete/EndTransition tracking", true},
        {"SpeedCondition", "ByEntityCondition", "Entity speed threshold evaluation from StateSamplingService", true},
        {"RelativeDistanceCondition", "ByEntityCondition", "Euclidean, longitudinal, and lateral distance", true},
        {"TimeToCollisionCondition", "ByEntityCondition", "Entity-to-entity closing TTC", true},
        {"CollisionCondition", "ByEntityCondition", "Active and interval collision checks", true},
    };
}

void EsminiCompatibleAdapter::Close() {
    initialized_ = false;
    quit_requested_ = false;
    current_time_ = RationalTime(0, 1);
    step_count_ = 0;
    scenario_ = XoscScenario{};
    road_ = RoadNetwork{};
    world_ = EcsWorld{};
    executor_.reset();
    sampling_.reset();
    load_result_ = XoscExecutorLoadResult{};
    model_ptrs_.clear();
    object_order_.clear();
    name_to_index_.clear();
    entity_to_index_.clear();
    active_collisions_.clear();
    interval_collisions_.clear();
    event_log_.clear();
}

void EsminiCompatibleAdapter::SetActiveCollisions(std::vector<CollisionEvent> active_collisions) {
    active_collisions_ = std::move(active_collisions);
}

void EsminiCompatibleAdapter::AddIntervalCollision(const CollisionEvent& event) {
    interval_collisions_.push_back(event);
}

void EsminiCompatibleAdapter::ClearCollisions() {
    active_collisions_.clear();
    interval_collisions_.clear();
}

SimErrorCode EsminiCompatibleAdapter::Init(
    const std::string& xosc_path,
    const std::map<std::string, std::string>& parameter_overrides,
    const RoadNetwork* custom_road) {
    Close();
    diagnostics_.clear();

    XoscParseResult parsed = ParseXoscFile(xosc_path, parameter_overrides);
    std::string base_dir = fs::path(xosc_path).parent_path().string();
    return FinishInitFromParsed(parsed, base_dir, custom_road);
}

SimErrorCode EsminiCompatibleAdapter::InitFromString(
    const std::string& xosc_xml,
    const std::map<std::string, std::string>& parameter_overrides,
    const RoadNetwork* custom_road) {
    Close();
    diagnostics_.clear();

    XoscParseResult parsed = ParseXoscString(xosc_xml, parameter_overrides);
    return FinishInitFromParsed(parsed, "", custom_road);
}

SimErrorCode EsminiCompatibleAdapter::FinishInitFromParsed(const XoscParseResult& parsed,
                                                           const std::string& base_dir,
                                                           const RoadNetwork* custom_road) {
    if (!parsed.ok) {
        diagnostics_ = parsed.diagnostics;
        if (diagnostics_.empty()) {
            diagnostics_.push_back({SimErrorCode::kInvalidArgument, "Scenario", "OpenSCENARIO",
                                    "Failed parsing OpenSCENARIO document", ""});
        }
        return diagnostics_.front().code;
    }

    // Resolve RoadNetwork cleanly before loading scenario entities.
    RoadNetwork resolved_road;
    if (custom_road != nullptr) {
        resolved_road = *custom_road;
    } else {
        const std::string& logic_file = parsed.scenario.road_network.logic_file;
        if (logic_file.empty() || logic_file == "builtin/straight_road_v1") {
            resolved_road = RoadNetwork::BuildBuiltinStraightRoadV1();
        } else {
            fs::path p(logic_file);
            if (p.is_relative() && !base_dir.empty()) {
                p = fs::path(base_dir) / p;
            }
            if (!fs::exists(p)) {
                diagnostics_.push_back({SimErrorCode::kMapAssetMissing, "RoadNetwork", "LogicFile",
                                        "OpenDRIVE LogicFile not found: '" + p.string() + "'",
                                        "/OpenSCENARIO/RoadNetwork/LogicFile"});
                return SimErrorCode::kMapAssetMissing;
            }
            auto lr = resolved_road.LoadFromOpenDriveFile(p.string());
            if (!lr.ok) {
                diagnostics_.push_back({lr.error_code, "RoadNetwork", "LogicFile",
                                        "Failed loading OpenDRIVE file '" + p.string() + "': " + lr.error,
                                        "/OpenSCENARIO/RoadNetwork/LogicFile"});
                return lr.error_code;
            }
        }
    }

    auto exec = std::make_unique<ScenarioExecutor>();
    EcsWorld world;
    XoscExecutorLoadResult loaded =
        LoadIntoScenarioExecutor(parsed.scenario, *exec, &world, &resolved_road);
    if (!loaded.ok) {
        diagnostics_ = loaded.diagnostics;
        if (diagnostics_.empty()) {
            diagnostics_.push_back({SimErrorCode::kInvalidArgument, "Storyboard", "LoadIntoScenarioExecutor",
                                    "Failed loading parsed OpenSCENARIO into ScenarioExecutor", ""});
        }
        return diagnostics_.front().code;
    }

    auto sampling = std::make_unique<StateSamplingService>(/*run_batch=*/1, /*max_ring_capacity=*/1024);
    StateSamplePolicy init_policy;
    init_policy.mode = StateSamplingMode::kInterpolate;

    scenario_ = parsed.scenario;
    road_ = std::move(resolved_road);
    world_ = std::move(world);
    executor_ = std::move(exec);
    sampling_ = std::move(sampling);
    load_result_ = std::move(loaded);
    model_ptrs_ = load_result_.MotionModelMap();

    object_order_.clear();
    name_to_index_.clear();
    entity_to_index_.clear();

    for (const auto& ent : scenario_.entities) {
        EntityId eid = load_result_.FindEntityId(ent.name);
        if (!eid.IsValid()) continue;

        ObjectRecord rec;
        rec.index = static_cast<int32_t>(object_order_.size());
        rec.name = ent.name;
        rec.entity_id = eid;
        rec.is_ego = ent.is_ego;
        rec.pose_owner = PoseWriterOwner::kScenarioAdapter;

        auto mit = model_ptrs_.find(eid);
        if (mit != model_ptrs_.end() && mit->second != nullptr) {
            auto s0 = mit->second->SampleAt(RationalTime(0, 1), init_policy);
            rec.last_pose = s0.pose;
            rec.last_velocity = s0.velocity;
            rec.last_accel = s0.acceleration;
            sampling_->RecordPointState(eid, RationalTime(0, 1), s0.pose, s0.velocity,
                                        s0.acceleration, Vec3f{}, 0.0f, 0.0f, DiscreteActorState{});
        } else if (auto* tf = world_.Transforms().Get(eid)) {
            rec.last_pose = tf->pose;
            sampling_->RecordPointState(eid, RationalTime(0, 1), tf->pose, Vec3f{},
                                        Vec3f{}, Vec3f{}, 0.0f, 0.0f, DiscreteActorState{});
        }

        size_t idx = object_order_.size();
        name_to_index_[rec.name] = idx;
        entity_to_index_[eid] = idx;
        object_order_.push_back(std::move(rec));
    }

    current_time_ = RationalTime(0, 1);
    step_count_ = 0;
    quit_requested_ = false;
    initialized_ = true;
    return SimErrorCode::kOk;
}

SimErrorCode EsminiCompatibleAdapter::Step(double dt_s) {
    if (!initialized_) return SimErrorCode::kInvalidState;
    if (!std::isfinite(dt_s) || dt_s <= 0.0) return SimErrorCode::kInvalidArgument;

    // Quantize dt_s to exact microsecond RationalTime to eliminate cumulative float drift.
    int64_t dt_us = static_cast<int64_t>(std::llround(dt_s * 1000000.0));
    if (dt_us <= 0) dt_us = 1;
    return StepRational(RationalTime::FromMicroseconds(dt_us));
}

SimErrorCode EsminiCompatibleAdapter::StepRational(RationalTime dt) {
    if (!initialized_) return SimErrorCode::kInvalidState;
    if (dt.num <= 0) return SimErrorCode::kInvalidArgument;

    RationalTime prev_time = current_time_;
    RationalTime next_time = current_time_ + dt;

    // 1. Advance each entity strictly via its SINGLE authoritative pose writer (no double integration!).
    std::map<EntityId, IMotionModel*> adapter_owned_models;
    for (auto& rec : object_order_) {
        if (rec.pose_owner == PoseWriterOwner::kScenarioAdapter) {
            auto mit = model_ptrs_.find(rec.entity_id);
            if (mit != model_ptrs_.end() && mit->second != nullptr) {
                MotionSegment seg = mit->second->AdvanceTo(next_time);
                rec.internal_integration_count++;
                rec.last_pose = seg.pose_end;
                rec.last_velocity = seg.vel_end;
                rec.last_accel = seg.accel;

                ActorHistoryRecord hrec;
                hrec.run_batch = 1;
                hrec.entity = rec.entity_id;
                hrec.segment = seg;
                sampling_->RecordSegment(hrec);

                adapter_owned_models[rec.entity_id] = mit->second;
            }
        } else {
            // Externally owned entity: NEVER integrate internally! Record externally supplied pose.
            Transform3f prev_pose = rec.last_pose;
            Vec3f prev_vel = rec.last_velocity;
            if (rec.external_pose_pending) {
                rec.last_pose = rec.external_pose;
                rec.last_velocity = rec.external_velocity;
                rec.external_pose_pending = false;
            }
            MotionSegment ext_seg;
            ext_seg.entity = rec.entity_id;
            ext_seg.t_start = prev_time;
            ext_seg.t_end = next_time;
            ext_seg.pose_start = prev_pose;
            ext_seg.pose_end = rec.last_pose;
            ext_seg.vel_start = prev_vel;
            ext_seg.vel_end = rec.last_velocity;
            ActorHistoryRecord hrec;
            hrec.run_batch = 1;
            hrec.entity = rec.entity_id;
            hrec.segment = ext_seg;
            sampling_->RecordSegment(hrec);
        }

        // Synchronize EcsWorld snapshot with single-owner authoritative pose.
        if (auto* tf = world_.Transforms().Get(rec.entity_id)) {
            tf->pose = rec.last_pose;
        }
        if (auto* dyn = world_.Dynamics().Get(rec.entity_id)) {
            dyn->velocity = rec.last_velocity;
            dyn->acceleration = rec.last_accel;
        }
    }

    // 2. Stage 06: Evaluate OpenSCENARIO triggers & dispatch actions to adapter-owned motion models.
    StateSamplePolicy eval_policy;
    eval_policy.mode = StateSamplingMode::kInterpolate;

    ScenarioEvalContext ctx;
    ctx.current_time = next_time;
    ctx.sampling = sampling_.get();
    ctx.sample_policy = eval_policy;
    ctx.active_collisions = active_collisions_;
    ctx.interval_collisions = interval_collisions_;
    ctx.road = &road_;
    interval_collisions_.clear();

    ScenarioStepReport rep = executor_->EvaluateStage06(ctx, adapter_owned_models);
    if (rep.status != SimErrorCode::kOk) {
        diagnostics_.push_back({rep.status, "Storyboard", "EvaluateStage06", rep.error, ""});
        return rep.status;
    }

    // 3. Log fired storyboard events & actions with exact timestamp precision.
    for (const auto& trig : rep.fired_triggers) {
        if (trig.trigger_name == "Storyboard::StopTrigger") {
            quit_requested_ = true;
        }
        if (trig.action_results.empty()) {
            EsminiEventLogEntry entry;
            entry.sim_time_s = trig.eval_time.ToSecondsDouble();
            entry.rational_time = trig.eval_time;
            entry.event_name = trig.trigger_name;
            entry.accepted = true;
            entry.detail = (trig.trigger_name == "Storyboard::StopTrigger")
                               ? "Storyboard stop trigger fired"
                               : "Trigger fired";
            event_log_.push_back(std::move(entry));
        } else {
            for (const auto& ar : trig.action_results) {
                EsminiEventLogEntry entry;
                entry.sim_time_s = trig.eval_time.ToSecondsDouble();
                entry.rational_time = trig.eval_time;
                entry.event_name = trig.trigger_name;
                entry.action_id = ar.action_id;
                entry.target_entity = ar.target_entity;
                entry.target_entity_name = FindEntityName(ar.target_entity);
                entry.accepted = ar.accepted;
                entry.quantization_lag_ms = ar.quantization_lag_ms;
                entry.detail = ar.error.empty() ? "Action applied" : ar.error;
                event_log_.push_back(std::move(entry));
            }
        }
    }

    // Refresh sampled state after any immediate Stage 06 teleport/analytic action on adapter-owned entities.
    for (auto& rec : object_order_) {
        if (rec.pose_owner != PoseWriterOwner::kScenarioAdapter) continue;
        auto mit = adapter_owned_models.find(rec.entity_id);
        if (mit != adapter_owned_models.end() && mit->second != nullptr) {
            auto st = mit->second->SampleAt(next_time, eval_policy);
            rec.last_pose = st.pose;
            rec.last_velocity = st.velocity;
            rec.last_accel = st.acceleration;
            if (auto* tf = world_.Transforms().Get(rec.entity_id)) {
                tf->pose = rec.last_pose;
            }
            if (auto* dyn = world_.Dynamics().Get(rec.entity_id)) {
                dyn->velocity = rec.last_velocity;
            }
        }
    }

    current_time_ = next_time;
    step_count_++;
    return SimErrorCode::kOk;
}

std::string EsminiCompatibleAdapter::FindEntityName(EntityId id) const {
    auto it = entity_to_index_.find(id);
    if (it == entity_to_index_.end()) return "";
    return object_order_[it->second].name;
}

EsminiObjectState EsminiCompatibleAdapter::BuildObjectState(const ObjectRecord& rec) const {
    EsminiObjectState st;
    st.index = rec.index;
    st.name = rec.name;
    st.entity_id = rec.entity_id;
    st.is_ego = rec.is_ego;
    st.timestamp_s = current_time_.ToSecondsDouble();
    st.x = rec.last_pose.translation.x;
    st.y = rec.last_pose.translation.y;
    st.z = rec.last_pose.translation.z;
    QuatToEulerZYX(rec.last_pose.rotation, st.r, st.p, st.h);

    st.vx = rec.last_velocity.x;
    st.vy = rec.last_velocity.y;
    st.vz = rec.last_velocity.z;
    st.speed = std::sqrt(st.vx * st.vx + st.vy * st.vy + st.vz * st.vz);

    // Resolve road/lane coordinates via RoadNetwork::QueryPosition.
    RoadQueryResult rq = road_.QueryPosition(rec.last_pose.translation, static_cast<float>(st.h));
    if (rq.ok && rq.Best() != nullptr) {
        st.road_id = rq.Best()->road_id;
        st.lane_id = rq.Best()->lane_id;
        st.s = rq.Best()->s;
        st.t = rq.Best()->t;
    }

    st.pose_owner = rec.pose_owner;
    if (rec.pose_owner == PoseWriterOwner::kExternalHost) {
        st.pose_owner_name = "ExternalHost";
    } else {
        auto mit = model_ptrs_.find(rec.entity_id);
        if (mit != model_ptrs_.end() && mit->second != nullptr) {
            st.pose_owner_name = MotionModelKindToOwnerName(mit->second->Kind());
        } else {
            st.pose_owner_name = "ScenarioAdapter";
        }
    }
    return st;
}

std::optional<EsminiObjectState> EsminiCompatibleAdapter::GetObjectState(size_t idx) const {
    if (!initialized_ || idx >= object_order_.size()) return std::nullopt;
    return BuildObjectState(object_order_[idx]);
}

std::optional<EsminiObjectState> EsminiCompatibleAdapter::GetObjectStateByName(
    const std::string& name) const {
    int32_t idx = FindObjectIndex(name);
    if (idx < 0) return std::nullopt;
    return GetObjectState(static_cast<size_t>(idx));
}

int32_t EsminiCompatibleAdapter::FindObjectIndex(const std::string& name) const {
    auto it = name_to_index_.find(name);
    if (it == name_to_index_.end()) return -1;
    return static_cast<int32_t>(it->second);
}

SimErrorCode EsminiCompatibleAdapter::SetPoseWriterOwner(const std::string& entity_name,
                                                         PoseWriterOwner owner) {
    if (!initialized_) return SimErrorCode::kInvalidState;
    auto it = name_to_index_.find(entity_name);
    if (it == name_to_index_.end()) return SimErrorCode::kNotFound;
    object_order_[it->second].pose_owner = owner;
    return SimErrorCode::kOk;
}

PoseWriterOwner EsminiCompatibleAdapter::GetPoseWriterOwner(const std::string& entity_name) const {
    auto it = name_to_index_.find(entity_name);
    if (it == name_to_index_.end()) return PoseWriterOwner::kScenarioAdapter;
    return object_order_[it->second].pose_owner;
}

SimErrorCode EsminiCompatibleAdapter::ReportExternalObjectPose(size_t idx,
                                                               const Transform3f& pose,
                                                               const Vec3f& velocity) {
    if (!initialized_) return SimErrorCode::kInvalidState;
    if (idx >= object_order_.size()) return SimErrorCode::kNotFound;
    auto& rec = object_order_[idx];
    if (rec.pose_owner != PoseWriterOwner::kExternalHost) {
        return SimErrorCode::kRoleConflict;
    }
    rec.external_pose = pose;
    rec.external_velocity = velocity;
    rec.external_pose_pending = true;
    return SimErrorCode::kOk;
}

uint64_t EsminiCompatibleAdapter::GetInternalIntegrationCount(size_t idx) const {
    if (!initialized_ || idx >= object_order_.size()) return 0;
    return object_order_[idx].internal_integration_count;
}

}  // namespace gs

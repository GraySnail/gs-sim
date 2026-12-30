#include "simulation/scenario/traffic_manager.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>

namespace gs {

namespace {

double WrapAnglePi(double a) {
    while (a > kPiD) a -= 2.0 * kPiD;
    while (a < -kPiD) a += 2.0 * kPiD;
    return a;
}

double SmoothStep5(double u) {
    u = std::clamp(u, 0.0, 1.0);
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u));
}

double SmoothStep5Deriv(double u) {
    if (u <= 0.0 || u >= 1.0) return 0.0;
    return 30.0 * u * u * (1.0 - u) * (1.0 - u);
}

uint64_t SplitMix64Step(uint64_t& state) {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

RationalTime PeriodFromHz(double hz) {
    int64_t scaled = static_cast<int64_t>(std::llround(hz * 1000.0));
    if (scaled <= 0) scaled = 1000;
    return RationalTime(1000, scaled);
}

RationalTime ClampHandoffNextUpdate(RationalTime handoff_time,
                                    RationalTime last_commit_time,
                                    RationalTime new_period,
                                    double f_min_hz) {
    RationalTime candidate = handoff_time + new_period;
    RationalTime latest_allowed = last_commit_time + PeriodFromHz(f_min_hz);
    if (candidate > latest_allowed) {
        candidate = latest_allowed;
    }
    if (candidate < handoff_time) {
        candidate = handoff_time;
    }
    return candidate;
}

double TravelDirectionSign(int32_t lane_id) {
    // OpenDRIVE right-hand traffic: lane_id < 0 travels +s, lane_id > 0 travels -s.
    return (lane_id > 0) ? -1.0 : 1.0;
}

double ExtractYawFromPose(const Transform3f& pose) {
    Vec3f fwd = pose.TransformDirection({1.0f, 0.0f, 0.0f});
    return std::atan2(static_cast<double>(fwd.y), static_cast<double>(fwd.x));
}

}  // namespace

// ---------------------------------------------------------------------------
// TrafficManager
// ---------------------------------------------------------------------------

TrafficManager::TrafficManager(const RoadNetwork* road_network, uint64_t seed)
    : road_(road_network) {
    SetSeed(seed);
}

void TrafficManager::SetRoadNetwork(const RoadNetwork* road_network) {
    road_ = road_network;
    for (auto& kv : actors_) {
        RefreshActorPoseFromFrenet(kv.second, 0.0);
    }
}

void TrafficManager::SetSeed(uint64_t seed) {
    rng_seed_ = seed;
    rng_state_ = seed ^ 0xA5A5A5A55A5A5A5AULL;
    rng_calls_ = 0;
    (void)SplitMix64Step(rng_state_);
}

uint64_t TrafficManager::NextRngU64() {
    ++rng_calls_;
    return SplitMix64Step(rng_state_);
}

bool TrafficManager::RegisterActor(const TrafficActorConfig& config, RationalTime initial_time) {
    if (!config.entity.IsValid() || config.lane_id == 0) {
        return false;
    }

    ManagedActor ma;
    ma.config = config;
    ma.config.vehicle_length_m = std::max(1.5, config.vehicle_length_m);
    ma.config.vehicle_width_m = std::max(0.8, config.vehicle_width_m);
    ma.config.idm.desired_speed_mps = std::max(0.5, config.idm.desired_speed_mps);
    ma.config.idm.max_accel_mps2 = std::max(0.1, config.idm.max_accel_mps2);
    ma.config.idm.comfortable_decel_mps2 = std::max(0.2, config.idm.comfortable_decel_mps2);
    ma.config.idm.max_decel_mps2 = std::max(ma.config.idm.comfortable_decel_mps2,
                                            config.idm.max_decel_mps2);
    ma.config.idm.min_gap_m = std::max(0.5, config.idm.min_gap_m);
    ma.config.idm.time_headway_s = std::max(0.2, config.idm.time_headway_s);

    TrafficActorState& st = ma.state;
    st.entity = config.entity;
    st.road_id = config.road_id;
    st.lane_id = config.lane_id;
    st.s_m = config.s_m;
    st.lateral_offset_m = config.lateral_offset_m;
    st.speed_mps = std::max(0.0, config.initial_speed_mps);
    st.accel_mps2 = 0.0;
    st.source_lane_id = config.lane_id;
    st.target_lane_id = config.lane_id;
    st.lane_change_duration_s = std::max(0.5, config.mobil.lane_change_duration_s);
    st.last_update_time = initial_time;

    if (road_ != nullptr) {
        const auto* rdef = road_->Geometry().FindRoad(st.road_id);
        if (!rdef) {
            return false;
        }
        st.s_m = std::clamp(st.s_m, 0.0, rdef->length);
        st.lane_section_index = std::max(0, road_->Geometry().FindLaneSectionIndex(*rdef, st.s_m));
    }

    if (!ma.config.route_road_ids.empty() && ma.config.route_road_ids.front() == st.road_id) {
        st.route_cursor = 0;
    }

    RefreshActorPoseFromFrenet(ma, 0.0);
    actors_[config.entity] = std::move(ma);
    return true;
}

bool TrafficManager::RemoveActor(EntityId entity) {
    return actors_.erase(entity) > 0;
}

bool TrafficManager::HasActor(EntityId entity) const {
    return actors_.find(entity) != actors_.end();
}

void TrafficManager::ClearActors() {
    actors_.clear();
}

std::unique_ptr<OpenDriveTrafficMotionModel> TrafficManager::CreateMotionModel(
    EntityId entity,
    RationalTime update_period) {
    if (!HasActor(entity)) {
        return nullptr;
    }
    return std::make_unique<OpenDriveTrafficMotionModel>(entity, this, update_period);
}

void TrafficManager::UpsertExternalObstacle(const TrafficObstacle& obstacle) {
    if (!obstacle.entity.IsValid()) return;
    TrafficObstacle obs = obstacle;
    obs.length_m = std::max(1.0, obs.length_m);
    obs.width_m = std::max(0.5, obs.width_m);
    if (obs.speed_mps <= 0.0) {
        obs.speed_mps = static_cast<double>(obs.velocity.Length());
    }
    if (obs.road_id == 0 && road_ != nullptr) {
        const float hdg = static_cast<float>(ExtractYawFromPose(obs.pose));
        auto qr = road_->QueryPosition(obs.pose.translation, hdg, 15.0f, 10.0f);
        if (qr.ok && qr.Best() && qr.Best()->lane_id != 0) {
            obs.road_id = qr.Best()->road_id;
            obs.lane_id = qr.Best()->lane_id;
            obs.s_m = qr.Best()->s;
        }
    }
    external_obstacles_[obs.entity] = std::move(obs);
}

void TrafficManager::RemoveExternalObstacle(EntityId entity) {
    external_obstacles_.erase(entity);
}

void TrafficManager::ClearExternalObstacles() {
    external_obstacles_.clear();
}

const TrafficActorState* TrafficManager::FindActorState(EntityId entity) const {
    auto it = actors_.find(entity);
    return it == actors_.end() ? nullptr : &it->second.state;
}

const TrafficActorConfig* TrafficManager::FindActorConfig(EntityId entity) const {
    auto it = actors_.find(entity);
    return it == actors_.end() ? nullptr : &it->second.config;
}

std::vector<EntityId> TrafficManager::AllActorIds() const {
    std::vector<EntityId> ids;
    ids.reserve(actors_.size());
    for (const auto& kv : actors_) {
        ids.push_back(kv.first);
    }
    return ids;
}

double TrafficManager::ComputeIdmAcceleration(double speed_mps,
                                              double desired_speed_mps,
                                              bool has_leader,
                                              double net_gap_m,
                                              double leader_speed_mps,
                                              const IdmParams& params) {
    const double v = std::max(0.0, speed_mps);
    const double v0 = std::max(0.5, desired_speed_mps);
    const double a = std::max(0.1, params.max_accel_mps2);
    const double b = std::max(0.2, params.comfortable_decel_mps2);
    const double max_decel = std::max(b, params.max_decel_mps2);
    const double s0 = std::max(0.5, params.min_gap_m);
    const double T = std::max(0.1, params.time_headway_s);
    const double delta = std::max(1.0, params.delta_exp);

    const double ratio = std::min(v / v0, 3.0);
    const double a_free = a * (1.0 - std::pow(ratio, delta));

    if (!has_leader) {
        return std::clamp(a_free, -max_decel, a);
    }

    if (net_gap_m <= 0.1) {
        return -max_decel;
    }

    const double dv = v - std::max(0.0, leader_speed_mps);
    const double s_star = s0 + std::max(0.0, v * T + (v * dv) / (2.0 * std::sqrt(a * b)));
    const double interaction = s_star / std::max(net_gap_m, 0.1);
    const double a_total = a_free - a * interaction * interaction;
    return std::clamp(a_total, -max_decel, a);
}

double TrafficManager::EffectiveDesiredSpeed(const ManagedActor& actor) const {
    double v0 = std::max(0.5, actor.config.idm.desired_speed_mps);
    if (!actor.config.use_road_speed_limit || road_ == nullptr) {
        return v0;
    }
    const auto* rdef = road_->Geometry().FindRoad(actor.state.road_id);
    if (!rdef) return v0;
    int32_t sec_idx = std::clamp(
        actor.state.lane_section_index, 0,
        std::max<int32_t>(0, static_cast<int32_t>(rdef->lane_sections.size()) - 1));
    if (sec_idx < static_cast<int32_t>(rdef->lane_sections.size())) {
        const auto& sec = rdef->lane_sections[static_cast<size_t>(sec_idx)];
        const auto& list = (actor.state.lane_id > 0) ? sec.left_lanes : sec.right_lanes;
        for (const auto& ld : list) {
            if (ld.lane_id == actor.state.lane_id && ld.speed_limit_mps.has_value()) {
                double lim = std::max(1.0, *ld.speed_limit_mps * actor.config.speed_limit_scale);
                return std::min(v0, lim);
            }
        }
    }
    if (rdef->default_speed_limit_mps.has_value()) {
        double lim = std::max(1.0, *rdef->default_speed_limit_mps * actor.config.speed_limit_scale);
        return std::min(v0, lim);
    }
    return v0;
}

bool TrafficManager::ComputeLanePose(const TrafficActorState& st,
                                     Transform3f& pose_out,
                                     Vec3f& vel_out,
                                     Vec3f& ang_vel_out,
                                     double lateral_vel_t_mps,
                                     double* curvature_out,
                                     double* total_t_out) const {
    if (road_ == nullptr) return false;
    const auto* rdef = road_->Geometry().FindRoad(st.road_id);
    if (!rdef) return false;

    const double s_clamped = std::clamp(st.s_m, 0.0, rdef->length);
    const int32_t sec_idx = road_->Geometry().FindLaneSectionIndex(*rdef, s_clamped);
    if (sec_idx < 0) return false;

    double t_total = 0.0;
    if (st.lane_changing && st.source_lane_id != 0 && st.target_lane_id != 0) {
        auto src_bounds = road_->Geometry().LaneLateralBounds(*rdef, sec_idx, st.source_lane_id, s_clamped);
        auto dst_bounds = road_->Geometry().LaneLateralBounds(*rdef, sec_idx, st.target_lane_id, s_clamped);
        if (src_bounds && dst_bounds) {
            const double t_src = 0.5 * (src_bounds->first + src_bounds->second) +
                                 st.lane_change_start_lat_offset_m;
            const double t_dst = 0.5 * (dst_bounds->first + dst_bounds->second);
            const double u = SmoothStep5(st.lane_change_progress);
            t_total = t_src + u * (t_dst - t_src);
        } else if (auto cur_bounds = road_->Geometry().LaneLateralBounds(*rdef, sec_idx, st.lane_id, s_clamped)) {
            t_total = 0.5 * (cur_bounds->first + cur_bounds->second) + st.lateral_offset_m;
        }
    } else {
        auto bounds = road_->Geometry().LaneLateralBounds(*rdef, sec_idx, st.lane_id, s_clamped);
        if (!bounds) return false;
        t_total = 0.5 * (bounds->first + bounds->second) + st.lateral_offset_m;
    }

    RoadPose rp = road_->Geometry().EvaluatePose(st.road_id, s_clamped, t_total);
    if (!rp.valid) return false;

    const double dir = TravelDirectionSign(st.lane_id);
    const double base_yaw = (dir > 0.0) ? rp.yaw_rad : WrapAnglePi(rp.yaw_rad + kPiD);
    const double base_pitch = (dir > 0.0) ? rp.pitch_rad : -rp.pitch_rad;
    const double base_roll = (dir > 0.0) ? rp.roll_rad : -rp.roll_rad;

    // Vehicle-left lateral velocity: for +s travel (+t is left), for -s travel (-t is left).
    const double v_veh_left = dir * lateral_vel_t_mps;
    double heading_slip = 0.0;
    if (st.speed_mps > 0.25 && std::abs(v_veh_left) > 1e-4) {
        heading_slip = std::clamp(std::atan2(v_veh_left, std::max(st.speed_mps, 1.0)), -0.35, 0.35);
    }
    const double final_yaw = WrapAnglePi(base_yaw + heading_slip);

    pose_out.translation = {
        static_cast<float>(rp.position_enu.x),
        static_cast<float>(rp.position_enu.y),
        static_cast<float>(rp.position_enu.z),
    };
    pose_out.rotation = Quatf::FromEulerZYX(
        static_cast<float>(base_roll),
        static_cast<float>(base_pitch),
        static_cast<float>(final_yaw));

    // Compute world velocity along road tangent + lateral velocity.
    const double cp = std::cos(base_pitch);
    const double sp = std::sin(base_pitch);
    const double cy = std::cos(base_yaw);
    const double sy = std::sin(base_yaw);
    const Vec3d tangent_enu{cy * cp, sy * cp, -sp};
    const Vec3d left_t_enu{-std::sin(rp.yaw_rad), std::cos(rp.yaw_rad), 0.0};

    vel_out = {
        static_cast<float>(tangent_enu.x * st.speed_mps + left_t_enu.x * lateral_vel_t_mps),
        static_cast<float>(tangent_enu.y * st.speed_mps + left_t_enu.y * lateral_vel_t_mps),
        static_cast<float>(tangent_enu.z * st.speed_mps),
    };

    const double eff_curv = rp.curvature / std::max(0.25, 1.0 - rp.curvature * t_total);
    ang_vel_out = {0.0f, 0.0f, static_cast<float>(dir * eff_curv * st.speed_mps)};

    if (curvature_out) *curvature_out = rp.curvature;
    if (total_t_out) *total_t_out = t_total;
    return true;
}

void TrafficManager::RefreshActorPoseFromFrenet(ManagedActor& actor, double lateral_vel_t_mps) {
    Transform3f pose = actor.state.pose;
    Vec3f vel = actor.state.velocity;
    Vec3f ang_vel = actor.state.angular_velocity;
    if (ComputeLanePose(actor.state, pose, vel, ang_vel, lateral_vel_t_mps)) {
        actor.state.pose = pose;
        actor.state.velocity = vel;
        actor.state.angular_velocity = ang_vel;
    }
}

std::vector<TrafficManager::FrenetVehicleView> TrafficManager::BuildVehicleSnapshot() const {
    std::vector<FrenetVehicleView> views;
    views.reserve(actors_.size() + external_obstacles_.size());

    for (const auto& kv : actors_) {
        const auto& ma = kv.second;
        FrenetVehicleView v;
        v.entity = ma.state.entity;
        v.road_id = ma.state.road_id;
        v.lane_id = ma.state.lane_id;
        v.secondary_lane_id = ma.state.lane_changing
                                  ? ((ma.state.lane_id == ma.state.target_lane_id)
                                         ? ma.state.source_lane_id
                                         : ma.state.target_lane_id)
                                  : 0;
        v.s_m = ma.state.s_m;
        v.speed_mps = ma.state.speed_mps;
        v.length_m = ma.config.vehicle_length_m;
        v.position_enu = ma.state.pose.translation;
        v.velocity_enu = ma.state.velocity;
        v.idm = ma.config.idm;
        v.desired_speed_mps = EffectiveDesiredSpeed(ma);
        views.push_back(std::move(v));
    }

    for (const auto& kv : external_obstacles_) {
        const auto& obs = kv.second;
        FrenetVehicleView v;
        v.entity = obs.entity;
        v.road_id = obs.road_id;
        v.lane_id = obs.lane_id;
        v.s_m = obs.s_m;
        v.speed_mps = obs.speed_mps;
        v.length_m = obs.length_m;
        v.position_enu = obs.pose.translation;
        v.velocity_enu = obs.velocity;
        v.desired_speed_mps = std::max(obs.speed_mps, 13.89);
        views.push_back(std::move(v));
    }

    return views;
}

TrafficManager::NeighborMatch TrafficManager::FindLeaderInLane(
    EntityId self_id,
    int64_t road_id,
    int32_t lane_id,
    double self_s,
    double self_length,
    const std::vector<FrenetVehicleView>& views,
    double lookahead_m) const {
    NeighborMatch best;
    const double dir = TravelDirectionSign(lane_id);

    auto consider_view = [&](const FrenetVehicleView& v, double center_dist) {
        if (v.entity == self_id) return;
        if (center_dist <= 0.0 || center_dist > lookahead_m) return;
        const double net_gap = center_dist - 0.5 * (self_length + v.length_m);
        if (!best.found || net_gap < best.net_gap_m) {
            best.found = true;
            best.net_gap_m = net_gap;
            best.speed_mps = v.speed_mps;
            best.entity = v.entity;
            best.idm = v.idm;
            best.desired_speed_mps = v.desired_speed_mps;
        }
    };

    // 1. Check same road & lane (including vehicles actively merging into lane_id).
    for (const auto& v : views) {
        if (v.entity == self_id || v.road_id != road_id) continue;
        if (v.lane_id != lane_id && v.secondary_lane_id != lane_id) continue;
        const double ds = dir * (v.s_m - self_s);
        if (ds > 1e-4) {
            consider_view(v, ds);
        }
    }

    // 2. Follow successor roads up to 2 hops within lookahead_m.
    if (road_ != nullptr) {
        const auto* rdef = road_->Geometry().FindRoad(road_id);
        if (rdef != nullptr) {
            const double dist_to_end = (dir > 0.0) ? (rdef->length - self_s) : self_s;
            if (dist_to_end < lookahead_m) {
                int32_t exit_sec = (dir > 0.0)
                                       ? std::max<int32_t>(0, static_cast<int32_t>(rdef->lane_sections.size()) - 1)
                                       : 0;
                LaneKey cur_key{road_id, exit_sec, lane_id};
                struct Hop {
                    LaneKey key;
                    double base_dist;
                    int depth;
                };
                std::vector<Hop> frontier;
                for (const auto& succ : road_->Topology().Successors(cur_key)) {
                    if (succ.road_id != road_id) {
                        frontier.push_back({succ, dist_to_end, 1});
                    }
                }
                std::set<LaneKey> visited;
                visited.insert(cur_key);
                for (size_t fi = 0; fi < frontier.size(); ++fi) {
                    const Hop hop = frontier[fi];
                    if (!visited.insert(hop.key).second) continue;
                    if (hop.base_dist >= lookahead_m) continue;
                    const auto* nr = road_->Geometry().FindRoad(hop.key.road_id);
                    if (!nr) continue;
                    const double ndir = TravelDirectionSign(hop.key.lane_id);
                    for (const auto& v : views) {
                        if (v.entity == self_id || v.road_id != hop.key.road_id) continue;
                        if (v.lane_id != hop.key.lane_id && v.secondary_lane_id != hop.key.lane_id) continue;
                        const double d_in_road = (ndir > 0.0) ? v.s_m : (nr->length - v.s_m);
                        consider_view(v, hop.base_dist + std::max(0.0, d_in_road));
                    }
                    if (hop.depth < 2 && hop.base_dist + nr->length < lookahead_m) {
                        int32_t n_exit_sec = (ndir > 0.0)
                                                 ? std::max<int32_t>(0, static_cast<int32_t>(nr->lane_sections.size()) - 1)
                                                 : 0;
                        LaneKey next_exit{hop.key.road_id, n_exit_sec, hop.key.lane_id};
                        for (const auto& succ2 : road_->Topology().Successors(next_exit)) {
                            if (succ2.road_id != hop.key.road_id) {
                                frontier.push_back({succ2, hop.base_dist + nr->length, hop.depth + 1});
                            }
                        }
                    }
                }
            }
        }
    }

    return best;
}

TrafficManager::NeighborMatch TrafficManager::FindFollowerInLane(
    EntityId self_id,
    int64_t road_id,
    int32_t lane_id,
    double self_s,
    double self_length,
    const std::vector<FrenetVehicleView>& views,
    double lookbehind_m) const {
    NeighborMatch best;
    const double dir = TravelDirectionSign(lane_id);

    auto consider_view = [&](const FrenetVehicleView& v, double center_dist) {
        if (v.entity == self_id) return;
        if (center_dist < 0.0 || center_dist > lookbehind_m) return;
        const double net_gap = center_dist - 0.5 * (self_length + v.length_m);
        if (!best.found || net_gap < best.net_gap_m) {
            best.found = true;
            best.net_gap_m = net_gap;
            best.speed_mps = v.speed_mps;
            best.entity = v.entity;
            best.idm = v.idm;
            best.desired_speed_mps = v.desired_speed_mps;
        }
    };

    for (const auto& v : views) {
        if (v.entity == self_id || v.road_id != road_id) continue;
        if (v.lane_id != lane_id && v.secondary_lane_id != lane_id) continue;
        const double ds = dir * (self_s - v.s_m);
        if (ds >= 0.0) {
            consider_view(v, ds);
        }
    }

    // Check 1 predecessor hop if close to start of road.
    if (road_ != nullptr) {
        const auto* rdef = road_->Geometry().FindRoad(road_id);
        if (rdef != nullptr) {
            const double dist_from_start = (dir > 0.0) ? self_s : (rdef->length - self_s);
            if (dist_from_start < lookbehind_m) {
                int32_t entry_sec = (dir > 0.0)
                                        ? 0
                                        : std::max<int32_t>(0, static_cast<int32_t>(rdef->lane_sections.size()) - 1);
                LaneKey cur_key{road_id, entry_sec, lane_id};
                for (const auto& pred : road_->Topology().Predecessors(cur_key)) {
                    if (pred.road_id == road_id) continue;
                    const auto* pr = road_->Geometry().FindRoad(pred.road_id);
                    if (!pr) continue;
                    const double pdir = TravelDirectionSign(pred.lane_id);
                    for (const auto& v : views) {
                        if (v.entity == self_id || v.road_id != pred.road_id) continue;
                        if (v.lane_id != pred.lane_id && v.secondary_lane_id != pred.lane_id) continue;
                        const double d_to_pred_end = (pdir > 0.0) ? (pr->length - v.s_m) : v.s_m;
                        consider_view(v, dist_from_start + std::max(0.0, d_to_pred_end));
                    }
                }
            }
        }
    }

    return best;
}

std::optional<double> TrafficManager::EvaluateSignalAndJunctionStopGap(
    const ManagedActor& actor,
    RationalTime eval_time,
    const std::vector<FrenetVehicleView>& views,
    bool* signal_waiting_out,
    bool* junction_yielding_out) const {
    if (signal_waiting_out) *signal_waiting_out = false;
    if (junction_yielding_out) *junction_yielding_out = false;
    if (road_ == nullptr) return std::nullopt;

    const auto& st = actor.state;
    const auto& cfg = actor.config;
    constexpr double kLookaheadM = 120.0;
    const double half_len = 0.5 * cfg.vehicle_length_m;
    const double stop_margin_m = 0.5;

    std::optional<double> best_stop_gap;
    auto push_stop_gap = [&](double net_gap) {
        net_gap = std::max(0.0, net_gap);
        if (!best_stop_gap.has_value() || net_gap < *best_stop_gap) {
            best_stop_gap = net_gap;
        }
    };

    // 1. TrafficSignalController ahead stop-line check.
    if (cfg.respect_signals) {
        auto sig_opt = road_->Signals().QueryAheadSignal(
            st.road_id, st.lane_id, st.s_m, eval_time, kLookaheadM, road_->RoadVersion());
        if (sig_opt.has_value() && sig_opt->valid) {
            const auto& sig = *sig_opt;
            const double bumper_dist = sig.distance_to_stop_line_m - half_len - stop_margin_m;
            if (sig.phase == SignalPhase::kRed) {
                // Stop strictly before stop line if front bumper has not crossed into intersection.
                if (sig.distance_to_stop_line_m >= half_len - 0.5) {
                    push_stop_gap(bumper_dist);
                    if (signal_waiting_out) *signal_waiting_out = true;
                }
            } else if (sig.phase == SignalPhase::kYellow) {
                const double b_comf = std::max(0.5, cfg.idm.comfortable_decel_mps2);
                const double comfortable_stop_dist = (st.speed_mps * st.speed_mps) / (2.0 * b_comf);
                if (bumper_dist >= comfortable_stop_dist || st.speed_mps < 1.5) {
                    if (sig.distance_to_stop_line_m >= half_len - 0.25) {
                        push_stop_gap(bumper_dist);
                        if (signal_waiting_out) *signal_waiting_out = true;
                    }
                }
            }
        }
    }

    // 2. JunctionRegistry conflict-zone yielding.
    if (cfg.respect_junction_conflicts) {
        const auto* rdef = road_->Geometry().FindRoad(st.road_id);
        if (rdef != nullptr) {
            const double dir = TravelDirectionSign(st.lane_id);
            const double dist_to_end = (dir > 0.0) ? (rdef->length - st.s_m) : st.s_m;
            std::vector<LaneKey> lanes_to_check;
            LaneKey cur_key{st.road_id, st.lane_section_index, st.lane_id};
            lanes_to_check.push_back(cur_key);
            if (dist_to_end < 45.0) {
                int32_t exit_sec = (dir > 0.0)
                                       ? std::max<int32_t>(0, static_cast<int32_t>(rdef->lane_sections.size()) - 1)
                                       : 0;
                for (const auto& succ : road_->Topology().Successors({st.road_id, exit_sec, st.lane_id})) {
                    lanes_to_check.push_back(succ);
                }
            }

            for (const auto& lk : lanes_to_check) {
                auto zones = road_->Junctions().ConflictZonesForLane(lk);
                for (const auto& cz : zones) {
                    if (!cz.priority_lane.IsValid() || cz.priority_lane == lk) {
                        continue;  // We have right of way (or symmetric no-priority zone).
                    }
                    // Check if any other vehicle occupies or approaches the priority lane conflict zone.
                    bool priority_occupied = false;
                    for (const auto& v : views) {
                        if (v.entity == st.entity) continue;
                        const Vec3f to_cz = cz.center_enu - v.position_enu;
                        const double dist_v = static_cast<double>(to_cz.Length());
                        const bool on_priority = (v.road_id == cz.priority_lane.road_id &&
                                                  v.lane_id == cz.priority_lane.lane_id);
                        if (on_priority && dist_v <= static_cast<double>(cz.radius_m) + 25.0) {
                            priority_occupied = true;
                            break;
                        }
                        if (dist_v <= static_cast<double>(cz.radius_m) + 4.0) {
                            priority_occupied = true;
                            break;
                        }
                    }
                    if (priority_occupied) {
                        const double dist_self_cz = static_cast<double>((cz.center_enu - st.pose.translation).Length());
                        const double stop_gap =
                            dist_self_cz - static_cast<double>(cz.radius_m) - half_len - 1.5;
                        if (dist_self_cz > static_cast<double>(cz.radius_m)) {
                            push_stop_gap(stop_gap);
                            if (junction_yielding_out) *junction_yielding_out = true;
                        }
                    }
                }
            }
        }
    }

    return best_stop_gap;
}

void TrafficManager::TryInitiateMobilLaneChange(ManagedActor& actor,
                                                double current_idm_accel,
                                                const NeighborMatch& cur_leader,
                                                const std::vector<FrenetVehicleView>& views) {
    if (road_ == nullptr) return;
    const auto& cfg = actor.config;
    auto& st = actor.state;

    if (!cfg.mobil.enabled || st.lane_changing || st.lane_change_cooldown_s > 0.0) {
        return;
    }
    if (st.speed_mps < cfg.mobil.min_speed_for_lc_mps || st.waiting_at_signal) {
        return;
    }

    const auto* rdef = road_->Geometry().FindRoad(st.road_id);
    if (!rdef || rdef->junction_id >= 0) {
        return;  // Suppress discretionary lane changes inside junctions.
    }
    const double dir = TravelDirectionSign(st.lane_id);
    const double dist_to_end = (dir > 0.0) ? (rdef->length - st.s_m) : st.s_m;
    if (dist_to_end < 12.0) {
        return;  // Avoid initiating a lane change right at a road boundary.
    }

    LaneKey cur_key{st.road_id, st.lane_section_index, st.lane_id};
    const auto* cur_node = road_->Topology().FindNode(cur_key);
    if (!cur_node) return;

    std::vector<std::pair<LaneKey, bool>> candidates;  // (lane_key, is_rightward_in_travel_dir)
    if (cur_node->left_neighbor.has_value() &&
        road_->Topology().CanLegallyChangeLane(cur_key, *cur_node->left_neighbor)) {
        // For +s travel (dir > 0), left_neighbor (+t) is vehicle-left (not rightward).
        // For -s travel (dir < 0), left_neighbor (+t) is vehicle-right (rightward).
        candidates.push_back({*cur_node->left_neighbor, dir < 0.0});
    }
    if (cur_node->right_neighbor.has_value() &&
        road_->Topology().CanLegallyChangeLane(cur_key, *cur_node->right_neighbor)) {
        candidates.push_back({*cur_node->right_neighbor, dir > 0.0});
    }
    if (candidates.empty()) return;

    const double v0 = EffectiveDesiredSpeed(actor);
    const NeighborMatch cur_follower =
        FindFollowerInLane(st.entity, st.road_id, st.lane_id, st.s_m, cfg.vehicle_length_m, views);

    // Old follower acceleration before and after we leave our current lane.
    double a_o = 0.0;
    double a_o_tilde = 0.0;
    if (cur_follower.found) {
        a_o = ComputeIdmAcceleration(cur_follower.speed_mps, cur_follower.desired_speed_mps,
                                     true, cur_follower.net_gap_m, st.speed_mps, cur_follower.idm);
        if (cur_leader.found) {
            const double combined_gap =
                cur_follower.net_gap_m + cfg.vehicle_length_m + cur_leader.net_gap_m;
            a_o_tilde = ComputeIdmAcceleration(cur_follower.speed_mps, cur_follower.desired_speed_mps,
                                               true, combined_gap, cur_leader.speed_mps, cur_follower.idm);
        } else {
            a_o_tilde = ComputeIdmAcceleration(cur_follower.speed_mps, cur_follower.desired_speed_mps,
                                               false, 1e9, 0.0, cur_follower.idm);
        }
    }

    double best_incentive = cfg.mobil.accel_threshold_mps2;
    std::optional<int32_t> best_target_lane;

    for (const auto& [cand_key, is_rightward] : candidates) {
        if (cand_key.road_id != st.road_id || cand_key.lane_id == st.lane_id) continue;

        const NeighborMatch new_leader = FindLeaderInLane(
            st.entity, st.road_id, cand_key.lane_id, st.s_m, cfg.vehicle_length_m, views);
        const NeighborMatch new_follower = FindFollowerInLane(
            st.entity, st.road_id, cand_key.lane_id, st.s_m, cfg.vehicle_length_m, views);

        // Hard geometric gap safety checks against target-lane leader and follower.
        if (new_leader.found && new_leader.net_gap_m < cfg.idm.min_gap_m) {
            continue;
        }
        if (new_follower.found && new_follower.net_gap_m < std::max(cfg.idm.min_gap_m, 2.0)) {
            continue;
        }

        // Prospective acceleration for us in candidate lane.
        const double a_c_tilde = ComputeIdmAcceleration(
            st.speed_mps, v0, new_leader.found, new_leader.net_gap_m, new_leader.speed_mps, cfg.idm);
        if (a_c_tilde < -cfg.mobil.safe_decel_mps2) {
            continue;  // Unsafe to dive behind a very slow/close new leader.
        }

        // New follower acceleration before and after we cut in front of them.
        double a_n = 0.0;
        double a_n_tilde = 0.0;
        if (new_follower.found) {
            if (new_leader.found) {
                const double gap_fn_ln =
                    new_follower.net_gap_m + cfg.vehicle_length_m + new_leader.net_gap_m;
                a_n = ComputeIdmAcceleration(new_follower.speed_mps, new_follower.desired_speed_mps,
                                             true, gap_fn_ln, new_leader.speed_mps, new_follower.idm);
            } else {
                a_n = ComputeIdmAcceleration(new_follower.speed_mps, new_follower.desired_speed_mps,
                                             false, 1e9, 0.0, new_follower.idm);
            }
            a_n_tilde = ComputeIdmAcceleration(new_follower.speed_mps, new_follower.desired_speed_mps,
                                               true, new_follower.net_gap_m, st.speed_mps, new_follower.idm);

            // MOBIL safety criterion: never force the new rear follower to brake harder than b_safe.
            if (a_n_tilde < -cfg.mobil.safe_decel_mps2) {
                continue;
            }
            // Additional closing-speed safety cushion against fast-approaching rear traffic.
            const double rear_closing = new_follower.speed_mps - st.speed_mps;
            if (rear_closing > 0.5) {
                const double safe_rear_gap =
                    cfg.idm.min_gap_m + rear_closing * 1.5 +
                    (rear_closing * rear_closing) / (2.0 * std::max(1.0, cfg.mobil.safe_decel_mps2));
                if (new_follower.net_gap_m < safe_rear_gap) {
                    continue;
                }
            }
        }

        // MOBIL incentive criterion.
        const double bias = is_rightward ? cfg.mobil.bias_right_mps2 : -cfg.mobil.bias_right_mps2;
        const double incentive =
            (a_c_tilde - current_idm_accel) +
            cfg.mobil.politeness * ((a_n_tilde - a_n) + (a_o_tilde - a_o)) +
            bias;

        if (incentive > best_incentive) {
            best_incentive = incentive;
            best_target_lane = cand_key.lane_id;
        }
    }

    if (best_target_lane.has_value()) {
        st.lane_changing = true;
        st.source_lane_id = st.lane_id;
        st.target_lane_id = *best_target_lane;
        st.lane_change_progress = 0.0;
        st.lane_change_start_lat_offset_m = st.lateral_offset_m;
        st.lane_change_duration_s = std::max(0.5, cfg.mobil.lane_change_duration_s);
    }
}

LaneKey TrafficManager::SelectNextSuccessorLane(ManagedActor& actor,
                                                const std::vector<LaneKey>& successors) {
    std::vector<LaneKey> driving;
    driving.reserve(successors.size());
    for (const auto& s : successors) {
        const auto* node = road_->Topology().FindNode(s);
        if (node && node->type == LaneType::kDriving) {
            driving.push_back(s);
        }
    }
    if (driving.empty()) return {};

    // Deterministic canonical order before RNG or route selection.
    std::sort(driving.begin(), driving.end());

    // Follow explicit route if configured.
    if (!actor.config.route_road_ids.empty() &&
        actor.state.route_cursor + 1 < actor.config.route_road_ids.size()) {
        const int64_t next_road = actor.config.route_road_ids[actor.state.route_cursor + 1];
        for (const auto& d : driving) {
            if (d.road_id == next_road) {
                actor.state.route_cursor += 1;
                return d;
            }
        }
    }

    if (driving.size() == 1) {
        return driving.front();
    }
    const size_t idx = static_cast<size_t>(NextRngU64() % driving.size());
    return driving[idx];
}

MotionSegment TrafficManager::StepSingleActor(ManagedActor& actor,
                                              RationalTime t,
                                              const std::vector<FrenetVehicleView>& views) {
    auto& st = actor.state;
    const auto& cfg = actor.config;

    const Transform3f pose_start = st.pose;
    const Vec3f vel_start = st.velocity;
    const RationalTime t_start = st.last_update_time;
    const double dt = std::max(0.0, (t - t_start).ToSecondsDouble());

    if (dt <= 0.0 || road_ == nullptr) {
        st.last_update_time = t;
        MotionSegment seg;
        seg.entity = st.entity;
        seg.t_start = t_start;
        seg.t_end = t;
        seg.pose_start = pose_start;
        seg.pose_end = st.pose;
        seg.vel_start = vel_start;
        seg.vel_end = st.velocity;
        seg.accel = st.acceleration;
        seg.angular_vel = st.angular_velocity;
        return seg;
    }

    // 1. Evaluate physical leader (same lane + successor lookahead).
    const NeighborMatch leader =
        FindLeaderInLane(st.entity, st.road_id, st.lane_id, st.s_m, cfg.vehicle_length_m, views);

    // 2. Evaluate signal stop-line and junction conflict-zone virtual stop obstacle.
    bool sig_wait = false;
    bool junc_yield = false;
    std::optional<double> stop_line_gap =
        EvaluateSignalAndJunctionStopGap(actor, t, views, &sig_wait, &junc_yield);
    st.waiting_at_signal = sig_wait;
    st.yielding_at_junction = junc_yield;

    // 3. Compute IDM longitudinal acceleration (most restrictive of physical leader & stop line).
    const double v0 = EffectiveDesiredSpeed(actor);
    double accel = ComputeIdmAcceleration(
        st.speed_mps, v0, leader.found, leader.net_gap_m, leader.speed_mps, cfg.idm);

    if (stop_line_gap.has_value()) {
        // Virtual stationary obstacle at stop line: drivers brake smoothly up to the painted line
        // without maintaining a multi-second highway car-following headway behind it.
        IdmParams stop_idm = cfg.idm;
        stop_idm.min_gap_m = std::min(cfg.idm.min_gap_m, 0.6);
        stop_idm.time_headway_s = std::min(cfg.idm.time_headway_s, 0.6);
        double a_stop = ComputeIdmAcceleration(
            st.speed_mps, v0, true, *stop_line_gap, 0.0, stop_idm);
        if (*stop_line_gap <= 1.8 && st.speed_mps > 0.0) {
            const double a_kin = -(st.speed_mps * st.speed_mps) /
                                 (2.0 * std::max(*stop_line_gap - 0.15, 0.08));
            a_stop = std::min(a_stop, std::max(-cfg.idm.max_decel_mps2,
                                               std::min(-cfg.idm.comfortable_decel_mps2 * 0.5, a_kin)));
        }
        if (a_stop < accel) {
            accel = a_stop;
        }
    }

    // 4. Evaluate MOBIL tactical lane change before integrating step.
    if (st.lane_change_cooldown_s > 0.0) {
        st.lane_change_cooldown_s = std::max(0.0, st.lane_change_cooldown_s - dt);
    }
    TryInitiateMobilLaneChange(actor, accel, leader, views);

    // 5. Integrate longitudinal speed & travel distance cleanly without creep/overshoot.
    double v_old = st.speed_mps;
    double v_new = v_old + accel * dt;
    double dist_travel = 0.0;

    if (v_new <= 0.0) {
        if (accel < -1e-6 && v_old > 0.0) {
            const double dt_stop = std::min(dt, -v_old / accel);
            dist_travel = 0.5 * v_old * dt_stop;
        }
        v_new = 0.0;
    } else {
        dist_travel = 0.5 * (v_old + v_new) * dt;
    }

    // Clean full-stop latch at stop line or behind stopped leader (zero residual creep).
    if (stop_line_gap.has_value() && *stop_line_gap <= 1.6 && v_new < 0.3 && accel <= 0.0) {
        v_new = 0.0;
        dist_travel = std::min(dist_travel, std::max(0.0, *stop_line_gap));
    }
    if (leader.found && leader.speed_mps < 0.1 && leader.net_gap_m <= cfg.idm.min_gap_m + 0.15 &&
        v_new < 0.2 && accel <= 0.0) {
        v_new = 0.0;
        dist_travel = 0.0;
    }

    // Hard safety distance clamp against leader / stop line on coarse dt steps.
    if (stop_line_gap.has_value()) {
        dist_travel = std::min(dist_travel, std::max(0.0, *stop_line_gap));
    }
    if (leader.found) {
        const double max_safe_step = std::max(0.0, leader.net_gap_m - 0.25 + leader.speed_mps * dt);
        dist_travel = std::min(dist_travel, max_safe_step);
    }

    st.speed_mps = std::max(0.0, v_new);
    st.accel_mps2 = (dt > 1e-9) ? ((st.speed_mps - v_old) / dt) : 0.0;

    // 6. Advance lane-change lateral progress & compute lateral velocity dt_total/dt.
    double lateral_vel_t_mps = 0.0;
    if (st.lane_changing) {
        const double dur = std::max(0.5, st.lane_change_duration_s);
        const double prev_prog = st.lane_change_progress;
        st.lane_change_progress = std::min(1.0, st.lane_change_progress + dt / dur);
        const double mid_prog = 0.5 * (prev_prog + st.lane_change_progress);

        if (const auto* rdef = road_->Geometry().FindRoad(st.road_id)) {
            int32_t sec_idx = road_->Geometry().FindLaneSectionIndex(*rdef, st.s_m);
            auto src_b = road_->Geometry().LaneLateralBounds(*rdef, sec_idx, st.source_lane_id, st.s_m);
            auto dst_b = road_->Geometry().LaneLateralBounds(*rdef, sec_idx, st.target_lane_id, st.s_m);
            if (src_b && dst_b) {
                const double t_src = 0.5 * (src_b->first + src_b->second) + st.lane_change_start_lat_offset_m;
                const double t_dst = 0.5 * (dst_b->first + dst_b->second);
                lateral_vel_t_mps = (SmoothStep5Deriv(mid_prog) / dur) * (t_dst - t_src);
                const double t_now = t_src + SmoothStep5(st.lane_change_progress) * (t_dst - t_src);
                if (st.lane_change_progress >= 0.5 && st.lane_id != st.target_lane_id) {
                    st.lane_id = st.target_lane_id;
                }
                if (auto cur_b = road_->Geometry().LaneLateralBounds(*rdef, sec_idx, st.lane_id, st.s_m)) {
                    st.lateral_offset_m = t_now - 0.5 * (cur_b->first + cur_b->second);
                }
            }
        }

        if (st.lane_change_progress >= 1.0 - 1e-9) {
            st.lane_id = st.target_lane_id;
            st.source_lane_id = st.lane_id;
            st.lane_changing = false;
            st.lane_change_progress = 0.0;
            st.lane_change_start_lat_offset_m = 0.0;
            st.lateral_offset_m = 0.0;
            st.lane_change_cooldown_s = cfg.mobil.cooldown_s;
            lateral_vel_t_mps = 0.0;
        }
    }

    // 7. Advance Frenet s_m along curved road geometry with exact (1 - kappa*t) arc scaling,
    //    handling intra-road lane section changes and inter-road / junction transitions.
    double remaining_arc = dist_travel;
    for (int hop = 0; hop < 4 && remaining_arc > 1e-9; ++hop) {
        const auto* rdef = road_->Geometry().FindRoad(st.road_id);
        if (!rdef) {
            st.reached_road_end = true;
            st.speed_mps = 0.0;
            break;
        }

        double curv = 0.0;
        double total_t = 0.0;
        {
            Transform3f tmp_p;
            Vec3f tmp_v, tmp_w;
            ComputeLanePose(st, tmp_p, tmp_v, tmp_w, 0.0, &curv, &total_t);
        }
        const double arc_scale = std::max(0.25, 1.0 - curv * total_t);
        const double ds_mag = remaining_arc / arc_scale;
        const double dir = TravelDirectionSign(st.lane_id);
        const double prev_s = st.s_m;
        const double next_s = prev_s + dir * ds_mag;

        if (next_s >= 0.0 && next_s <= rdef->length) {
            st.s_m = next_s;
            remaining_arc = 0.0;
            // Handle intra-road lane section transition if crossed.
            const int32_t new_sec = road_->Geometry().FindLaneSectionIndex(*rdef, st.s_m);
            if (new_sec >= 0 && new_sec != st.lane_section_index) {
                LaneKey old_key{st.road_id, st.lane_section_index, st.lane_id};
                auto succs = road_->Topology().Successors(old_key);
                for (const auto& sk : succs) {
                    if (sk.road_id == st.road_id && sk.lane_section_index == new_sec) {
                        st.lane_id = sk.lane_id;
                        break;
                    }
                }
                st.lane_section_index = new_sec;
            }
            break;
        }

        // Crossed road boundary -> transition to successor road.
        const double ds_to_boundary = (dir > 0.0) ? (rdef->length - prev_s) : prev_s;
        const double arc_consumed = std::max(0.0, ds_to_boundary * arc_scale);
        remaining_arc = std::max(0.0, remaining_arc - arc_consumed);

        const int32_t exit_sec = (dir > 0.0)
                                     ? std::max<int32_t>(0, static_cast<int32_t>(rdef->lane_sections.size()) - 1)
                                     : 0;
        LaneKey exit_key{st.road_id, exit_sec, st.lane_id};
        auto succs = road_->Topology().Successors(exit_key);
        // Filter out intra-road self successors.
        std::vector<LaneKey> inter_road_succs;
        for (const auto& sk : succs) {
            if (sk.road_id != st.road_id) {
                inter_road_succs.push_back(sk);
            }
        }
        LaneKey next_lane = SelectNextSuccessorLane(actor, inter_road_succs);
        if (!next_lane.IsValid()) {
            st.s_m = (dir > 0.0) ? rdef->length : 0.0;
            st.speed_mps = 0.0;
            st.accel_mps2 = 0.0;
            st.reached_road_end = true;
            remaining_arc = 0.0;
            break;
        }

        const auto* next_rdef = road_->Geometry().FindRoad(next_lane.road_id);
        if (!next_rdef) {
            st.reached_road_end = true;
            st.speed_mps = 0.0;
            break;
        }

        st.road_id = next_lane.road_id;
        st.lane_id = next_lane.lane_id;
        st.lane_section_index = next_lane.lane_section_index;
        st.s_m = (TravelDirectionSign(st.lane_id) > 0.0) ? 0.0 : next_rdef->length;
        st.reached_road_end = false;
        if (st.lane_changing) {
            // Finalize lane change cleanly at road boundary.
            st.lane_changing = false;
            st.source_lane_id = st.lane_id;
            st.target_lane_id = st.lane_id;
            st.lane_change_progress = 0.0;
            st.lateral_offset_m = 0.0;
        }
    }

    // 8. Recompute 3D ENU pose, velocity, acceleration, angular velocity.
    RefreshActorPoseFromFrenet(actor, lateral_vel_t_mps);
    st.acceleration = (dt > 1e-9) ? ((st.velocity - vel_start) / static_cast<float>(dt)) : Vec3f{};
    st.last_update_time = t;

    MotionSegment seg;
    seg.entity = st.entity;
    seg.t_start = t_start;
    seg.t_end = t;
    seg.pose_start = pose_start;
    seg.pose_end = st.pose;
    seg.vel_start = vel_start;
    seg.vel_end = st.velocity;
    seg.accel = st.acceleration;
    seg.angular_vel = st.angular_velocity;
    seg.has_analytic_eval = false;
    return seg;
}

MotionSegment TrafficManager::AdvanceActorTo(EntityId entity, RationalTime t) {
    auto it = actors_.find(entity);
    if (it == actors_.end()) {
        MotionSegment empty;
        empty.entity = entity;
        empty.t_start = t;
        empty.t_end = t;
        return empty;
    }
    std::vector<FrenetVehicleView> views = BuildVehicleSnapshot();
    MotionSegment seg = StepSingleActor(it->second, t, views);
    if (t > last_step_time_) {
        last_step_time_ = t;
    }
    return seg;
}

std::vector<MotionSegment> TrafficManager::StepAll(RationalTime t) {
    std::vector<FrenetVehicleView> views = BuildVehicleSnapshot();
    std::vector<MotionSegment> segments;
    segments.reserve(actors_.size());
    for (auto& kv : actors_) {
        segments.push_back(StepSingleActor(kv.second, t, views));
    }
    if (t > last_step_time_) {
        last_step_time_ = t;
    }
    return segments;
}

ActionApplyResult TrafficManager::ApplyAction(EntityId entity,
                                              const ScenarioAction& action,
                                              RationalTime t) {
    ActionApplyResult res;
    res.action_id = action.action_id;
    res.target_entity = entity;
    res.requested_time = t;
    res.effective_time = t;
    res.strategy_used = ActionActivationStrategy::kSplitStep;

    auto it = actors_.find(entity);
    if (it == actors_.end()) {
        res.accepted = false;
        res.error = "Entity not registered in TrafficManager";
        return res;
    }

    auto& ma = it->second;
    if (action.type == ScenarioActionType::kSpeedAction) {
        ma.config.idm.desired_speed_mps = std::max(0.5, action.target_speed_mps);
        ma.config.use_road_speed_limit = false;
        if (action.duration_s <= 1e-6) {
            ma.state.speed_mps = std::max(0.0, action.target_speed_mps);
            RefreshActorPoseFromFrenet(ma, 0.0);
        }
        res.accepted = true;
        return res;
    }
    if (action.type == ScenarioActionType::kLaneChangeAction) {
        int32_t target_lane = action.target_lane_id;
        if (target_lane == 0 && road_ != nullptr) {
            LaneKey cur{ma.state.road_id, ma.state.lane_section_index, ma.state.lane_id};
            const auto* node = road_->Topology().FindNode(cur);
            if (node) {
                const bool go_left_in_t =
                    (TravelDirectionSign(ma.state.lane_id) > 0.0)
                        ? (action.target_lateral_offset_m > 0.0)
                        : (action.target_lateral_offset_m < 0.0);
                if (go_left_in_t && node->left_neighbor) {
                    target_lane = node->left_neighbor->lane_id;
                } else if (!go_left_in_t && node->right_neighbor) {
                    target_lane = node->right_neighbor->lane_id;
                }
            }
        }
        if (target_lane != 0 && target_lane != ma.state.lane_id) {
            ma.state.lane_changing = true;
            ma.state.source_lane_id = ma.state.lane_id;
            ma.state.target_lane_id = target_lane;
            ma.state.lane_change_progress = 0.0;
            ma.state.lane_change_start_lat_offset_m = ma.state.lateral_offset_m;
            ma.state.lane_change_duration_s = std::max(0.5, action.duration_s);
            res.accepted = true;
            return res;
        }
        res.accepted = false;
        res.error = "Invalid or unchanged target lane for TrafficManager LaneChangeAction";
        return res;
    }
    if (action.type == ScenarioActionType::kTeleportAction) {
        CommitSolvedState(entity, action.teleport_pose, ma.state.velocity, Vec3f{});
        ma.state.last_update_time = t;
        res.accepted = true;
        return res;
    }

    res.accepted = false;
    res.error = "Unsupported ScenarioActionType for TrafficManager";
    return res;
}

void TrafficManager::CommitSolvedState(EntityId entity,
                                       const Transform3f& pose,
                                       const Vec3f& vel,
                                       const Vec3f& ang_vel) {
    auto it = actors_.find(entity);
    if (it == actors_.end()) return;
    auto& ma = it->second;
    ma.state.pose = pose;
    ma.state.velocity = vel;
    ma.state.angular_velocity = ang_vel;
    ma.state.speed_mps = static_cast<double>(vel.Length());

    if (road_ != nullptr) {
        const float hdg = static_cast<float>(ExtractYawFromPose(pose));
        auto qr = road_->QueryPosition(pose.translation, hdg, 15.0f, 10.0f);
        if (qr.ok && qr.Best() && qr.Best()->lane_id != 0) {
            const auto* best = qr.Best();
            ma.state.road_id = best->road_id;
            ma.state.lane_section_index = best->lane_section_index;
            ma.state.lane_id = best->lane_id;
            ma.state.s_m = best->s;
            ma.state.lane_changing = false;
            ma.state.source_lane_id = best->lane_id;
            ma.state.target_lane_id = best->lane_id;
            ma.state.lane_change_progress = 0.0;
            if (const auto* rdef = road_->Geometry().FindRoad(best->road_id)) {
                if (auto bounds = road_->Geometry().LaneLateralBounds(
                        *rdef, best->lane_section_index, best->lane_id, best->s)) {
                    ma.state.lateral_offset_m = best->t - 0.5 * (bounds->first + bounds->second);
                }
            }
        }
    }
}

TrafficManagerCheckpointState TrafficManager::ExportCheckpointState(
    const std::map<EntityId, const OpenDriveTrafficMotionModel*>* models) const {
    TrafficManagerCheckpointState cp;
    cp.rng_seed = rng_seed_;
    cp.rng_state = rng_state_;
    cp.rng_calls = rng_calls_;
    cp.last_step_time = last_step_time_;
    cp.actors.reserve(actors_.size());

    for (const auto& kv : actors_) {
        TrafficActorCheckpoint ac;
        ac.config = kv.second.config;
        ac.state = kv.second.state;
        if (models != nullptr) {
            auto mit = models->find(kv.first);
            if (mit != models->end() && mit->second != nullptr) {
                ac.has_model_schedule = true;
                ac.model_period = mit->second->UpdatePeriod();
                ac.model_last_commit_time = mit->second->LastCommitTime();
                ac.model_next_update_time = mit->second->NextUpdateTime().value_or(
                    ac.model_last_commit_time + ac.model_period);
                ac.model_periodic_updates = mit->second->PeriodicUpdateCount();
                ac.model_split_steps = mit->second->SplitStepCount();
            }
        }
        cp.actors.push_back(std::move(ac));
    }
    return cp;
}

bool TrafficManager::ImportCheckpointState(
    const TrafficManagerCheckpointState& cp,
    std::map<EntityId, OpenDriveTrafficMotionModel*>* models) {
    rng_seed_ = cp.rng_seed;
    rng_state_ = cp.rng_state;
    rng_calls_ = cp.rng_calls;
    last_step_time_ = cp.last_step_time;

    actors_.clear();
    for (const auto& ac : cp.actors) {
        if (!ac.config.entity.IsValid()) continue;
        ManagedActor ma;
        ma.config = ac.config;
        ma.state = ac.state;
        actors_[ac.config.entity] = std::move(ma);

        if (models != nullptr && ac.has_model_schedule) {
            auto mit = models->find(ac.config.entity);
            if (mit != models->end() && mit->second != nullptr) {
                mit->second->RestoreScheduleState(
                    ac.model_period,
                    ac.model_last_commit_time,
                    ac.model_next_update_time,
                    ac.model_periodic_updates,
                    ac.model_split_steps);
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// OpenDriveTrafficMotionModel
// ---------------------------------------------------------------------------

OpenDriveTrafficMotionModel::OpenDriveTrafficMotionModel(EntityId entity,
                                                         TrafficManager* manager,
                                                         RationalTime step_period)
    : entity_(entity),
      manager_(manager),
      period_(step_period),
      last_commit_time_(0, 1),
      next_update_time_(step_period) {
    if (manager_ != nullptr) {
        if (const auto* st = manager_->FindActorState(entity_)) {
            last_commit_time_ = st->last_update_time;
            next_update_time_ = last_commit_time_ + period_;
        }
    }
}

MotionSegment OpenDriveTrafficMotionModel::AdvanceTo(RationalTime t) {
    MotionSegment seg;
    if (manager_ != nullptr) {
        seg = manager_->AdvanceActorTo(entity_, t);
    } else {
        seg.entity = entity_;
        seg.t_start = last_commit_time_;
        seg.t_end = t;
    }

    const bool is_regular = (t == next_update_time_);
    last_commit_time_ = t;
    if (is_regular) {
        ++periodic_updates_;
        next_update_time_ = next_update_time_ + period_;
    } else {
        ++split_steps_;
        if (t >= next_update_time_) {
            next_update_time_ = t + period_;
        }
    }
    return seg;
}

ActionApplyResult OpenDriveTrafficMotionModel::ApplyAction(const ScenarioAction& action,
                                                           RationalTime t) {
    if (manager_ == nullptr) {
        ActionApplyResult res;
        res.accepted = false;
        res.action_id = action.action_id;
        res.target_entity = entity_;
        res.requested_time = t;
        res.error = "OpenDriveTrafficMotionModel has null TrafficManager";
        return res;
    }
    if (t > last_commit_time_ && t < next_update_time_) {
        AdvanceTo(t);
    }
    return manager_->ApplyAction(entity_, action, t);
}

void OpenDriveTrafficMotionModel::CommitSolvedState(const Transform3f& pose,
                                                    const Vec3f& vel,
                                                    const Vec3f& ang_vel) {
    if (manager_ != nullptr) {
        manager_->CommitSolvedState(entity_, pose, vel, ang_vel);
    }
}

SampledActorState OpenDriveTrafficMotionModel::SampleAt(RationalTime t,
                                                        const StateSamplePolicy& policy) const {
    SampledActorState out;
    out.entity = entity_;
    out.target_time = t;
    out.source_time_start = last_commit_time_;
    out.source_time_end = last_commit_time_;

    const TrafficActorState* st = manager_ ? manager_->FindActorState(entity_) : nullptr;
    if (st == nullptr) {
        out.status = SampleStatus::kUnavailable;
        out.failure_reason = "traffic_actor_not_found";
        return out;
    }

    if (t == last_commit_time_) {
        out.status = SampleStatus::kAvailable;
        out.eval_method = SampleEvalMethod::kExactCommit;
        out.pose = st->pose;
        out.velocity = st->velocity;
        out.acceleration = st->acceleration;
        out.angular_velocity = st->angular_velocity;
        return out;
    }
    if (t > last_commit_time_) {
        if (policy.mode == StateSamplingMode::kExtrapolate) {
            const double dt = (t - last_commit_time_).ToSecondsDouble();
            const double dt_ms = dt * 1000.0;
            out.extrapolation_horizon_ms = dt_ms;
            if (dt_ms > policy.max_horizon_ms + 1e-9) {
                out.status = SampleStatus::kUnavailable;
                out.failure_reason = "extrapolation_exceeds_max_horizon";
                return out;
            }
            out.status = SampleStatus::kAvailable;
            out.eval_method = SampleEvalMethod::kConstVelExtrap;
            out.pose = st->pose;
            out.pose.translation = st->pose.translation + st->velocity * static_cast<float>(dt);
            out.velocity = st->velocity;
            out.acceleration = st->acceleration;
            out.angular_velocity = st->angular_velocity;
            return out;
        }
        out.status = SampleStatus::kWaitingForFutureState;
        out.failure_reason = "waiting_for_future_traffic_step";
        return out;
    }
    out.status = SampleStatus::kUnavailable;
    out.failure_reason = "past_time_not_stored_in_model";
    return out;
}

bool OpenDriveTrafficMotionModel::SetUpdatePeriod(RationalTime new_period,
                                                  RationalTime handoff_time,
                                                  double f_min_hz) {
    if (new_period <= RationalTime(0, 1)) return false;
    if (new_period.ToSecondsDouble() > (1.0 / f_min_hz) + 1e-9) return false;
    period_ = new_period;
    next_update_time_ = ClampHandoffNextUpdate(handoff_time, last_commit_time_, period_, f_min_hz);
    return true;
}

void OpenDriveTrafficMotionModel::RestoreScheduleState(RationalTime period,
                                                       RationalTime last_commit_time,
                                                       RationalTime next_update_time,
                                                       uint64_t periodic_updates,
                                                       uint64_t split_steps) {
    period_ = period;
    last_commit_time_ = last_commit_time;
    next_update_time_ = next_update_time;
    periodic_updates_ = periodic_updates;
    split_steps_ = split_steps;
}

}  // namespace gs

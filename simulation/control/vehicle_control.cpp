#include "simulation/control/vehicle_control.hpp"

#include <algorithm>
#include <cmath>

namespace gs {

namespace {

int PopCount32(uint32_t x) {
    int c = 0;
    while (x) {
        c += static_cast<int>(x & 1u);
        x >>= 1u;
    }
    return c;
}

bool IsFiniteFloat(float v) {
    return std::isfinite(v);
}

bool IsMotionDomain(ControlDomain d) {
    return d == ControlDomain::kLateral || d == ControlDomain::kLongitudinal;
}

uint32_t EffectiveAuthorityGeneration(const VehicleCommand& cmd, ControlDomain d) {
    const uint8_t idx = static_cast<uint8_t>(d);
    if (idx < cmd.domain_authority_generations.size() &&
        cmd.domain_authority_generations[idx] != 0) {
        return cmd.domain_authority_generations[idx];
    }
    return cmd.authority_generation;
}

}  // namespace

const char* CommandRejectReasonToString(CommandRejectReason r) {
    switch (r) {
        case CommandRejectReason::kNone: return "NONE";
        case CommandRejectReason::kRunBatchMismatch: return "RUN_BATCH_MISMATCH";
        case CommandRejectReason::kVehicleMismatch: return "VEHICLE_MISMATCH";
        case CommandRejectReason::kEmptyOrInvalidFieldMask: return "EMPTY_OR_INVALID_FIELD_MASK";
        case CommandRejectReason::kDuplicateSeq: return "DUPLICATE_SEQ";
        case CommandRejectReason::kMixedMutuallyExclusiveMode: return "MIXED_MUTUALLY_EXCLUSIVE_MODE";
        case CommandRejectReason::kInvalidValue: return "INVALID_VALUE";
        case CommandRejectReason::kSimultaneousPedalsRejected: return "SIMULTANEOUS_PEDALS_REJECTED";
        case CommandRejectReason::kUnsupportedMode: return "UNSUPPORTED_MODE";
        case CommandRejectReason::kOutOfRange: return "OUT_OF_RANGE";
        case CommandRejectReason::kUnauthorizedSource: return "UNAUTHORIZED_SOURCE";
        case CommandRejectReason::kStaleAuthorityGeneration: return "STALE_AUTHORITY_GENERATION";
        case CommandRejectReason::kExpiredBeforeLatch: return "EXPIRED_BEFORE_LATCH";
        case CommandRejectReason::kLinkLossReauthRequired: return "LINK_LOSS_REAUTH_REQUIRED";
        case CommandRejectReason::kReadOnlyVehicle: return "READ_ONLY_VEHICLE";
        case CommandRejectReason::kGearInterlockRejected: return "GEAR_INTERLOCK_REJECTED";
        case CommandRejectReason::kVehicleDestroyed: return "VEHICLE_DESTROYED";
        case CommandRejectReason::kIntraStepDeadlineMissed: return "INTRA_STEP_DEADLINE_MISSED";
    }
    return "UNKNOWN";
}

VehicleControlManager::VehicleControlManager(RunBatchId run_batch,
                                             EntityId vehicle_id,
                                             const VehicleControlCapabilities& caps,
                                             const IWallClock* wall_clock)
    : run_batch_(run_batch),
      vehicle_id_(vehicle_id),
      caps_(caps),
      wall_clock_(wall_clock) {
    for (uint8_t i = 0; i < 5; ++i) {
        authorities_[i].domain = static_cast<ControlDomain>(i);
        authorities_[i].authority_generation = 0;
        authorities_[i].active = false;
    }
}

uint32_t VehicleControlManager::GrantAuthority(ControlDomain domain,
                                               const std::string& source,
                                               RationalTime handover_time) {
    auto& a = authorities_[static_cast<uint8_t>(domain)];
    a.owner_source = source;
    a.authority_generation += 1;
    a.granted_at = handover_time;
    a.active = !source.empty();
    a.link_lost = false;
    a.requires_reauthorization = false;
    a.link_loss_stop_triggered = false;
    a.last_valid_command_time = handover_time;

    // Only granting a motion domain can clear motion link-loss safe-stop,
    // and only when no motion domain remains in a triggered safe-stop state.
    if (IsMotionDomain(domain)) {
        bool any_motion_stop =
            authorities_[static_cast<uint8_t>(ControlDomain::kLateral)].link_loss_stop_triggered ||
            authorities_[static_cast<uint8_t>(ControlDomain::kLongitudinal)].link_loss_stop_triggered;
        if (!any_motion_stop) {
            latched_.link_loss_stop_active = false;
        }
    }
    return a.authority_generation;
}

uint32_t VehicleControlManager::GrantAllDomains(const std::string& source,
                                                RationalTime handover_time) {
    uint32_t gen = 0;
    for (uint8_t i = 0; i < 5; ++i) {
        gen = GrantAuthority(static_cast<ControlDomain>(i), source, handover_time);
    }
    return gen;
}

void VehicleControlManager::RevokeAuthority(ControlDomain domain, RationalTime revoke_time) {
    auto& a = authorities_[static_cast<uint8_t>(domain)];
    a.active = false;
    a.owner_source.clear();
    a.authority_generation += 1;
    a.granted_at = revoke_time;
}

DomainAuthorityState VehicleControlManager::GetAuthority(ControlDomain domain) const {
    return authorities_[static_cast<uint8_t>(domain)];
}

void VehicleControlManager::NotifyLinkDisconnected(const std::string& source,
                                                   RationalTime disconnect_time) {
    for (uint8_t i = 0; i < 5; ++i) {
        auto& a = authorities_[i];
        if (a.active && a.owner_source == source) {
            a.link_lost = true;
            a.link_lost_at = disconnect_time;
            a.requires_reauthorization = true;
            if (caps_.link_loss_policy == LinkLossPolicy::kReleaseAuthority) {
                a.active = false;
                a.authority_generation += 1;
            } else if (caps_.link_loss_policy == LinkLossPolicy::kImmediateStop) {
                a.active = false;
                a.authority_generation += 1;
                a.link_loss_stop_triggered = true;
                if (IsMotionDomain(static_cast<ControlDomain>(i))) {
                    latched_.link_loss_stop_active = true;
                }
            }
        }
    }
}

void VehicleControlManager::EvaluateLinkLoss(RationalTime current_time) {
    for (uint8_t i = 0; i < 5; ++i) {
        auto& a = authorities_[i];
        if (!a.active && !a.link_lost) continue;

        const ControlDomain dom = static_cast<ControlDomain>(i);
        if (!a.link_lost && caps_.link_loss_timeout > RationalTime(0, 1)) {
            if ((current_time - a.last_valid_command_time) > caps_.link_loss_timeout) {
                a.link_lost = true;
                a.link_lost_at = a.last_valid_command_time + caps_.link_loss_timeout;
                a.requires_reauthorization = true;
                if (caps_.link_loss_policy == LinkLossPolicy::kReleaseAuthority) {
                    a.active = false;
                    a.authority_generation += 1;
                } else if (caps_.link_loss_policy == LinkLossPolicy::kImmediateStop) {
                    a.active = false;
                    a.authority_generation += 1;
                    a.link_loss_stop_triggered = true;
                    if (IsMotionDomain(dom)) {
                        latched_.link_loss_stop_active = true;
                    }
                }
            }
        }

        if (a.link_lost && !a.link_loss_stop_triggered &&
            caps_.link_loss_policy == LinkLossPolicy::kFiniteHoldThenStop) {
            if ((current_time - a.link_lost_at) >= caps_.finite_hold_duration) {
                a.link_loss_stop_triggered = true;
                a.active = false;
                a.authority_generation += 1;
                if (IsMotionDomain(dom)) {
                    latched_.link_loss_stop_active = true;
                }
            }
        }
    }
}

uint32_t VehicleControlManager::ReauthorizeSource(const std::string& source,
                                                  uint32_t domain_mask,
                                                  RationalTime reconnect_time) {
    uint32_t latest_gen = 0;
    for (uint8_t i = 0; i < 5; ++i) {
        ControlDomain d = static_cast<ControlDomain>(i);
        if (domain_mask & ControlDomainBit(d)) {
            latest_gen = GrantAuthority(d, source, reconnect_time);
        }
    }
    return latest_gen;
}

void VehicleControlManager::BeginSynchronousStep(RationalTime /*step_start*/,
                                                 RationalTime /*step_end*/) {
    sync_frozen_ingress_seq_ = next_ingress_seq_ - 1;
    sync_step_active_ = true;
}

void VehicleControlManager::RegisterIntraStepFeedback(const IntraStepFeedbackSpec& spec) {
    intra_step_registrations_.push_back(spec);
}

void VehicleControlManager::ClearIntraStepFeedback() {
    intra_step_registrations_.clear();
}

CommandRejectReason VehicleControlManager::ValidateCommandStructure(
    const VehicleCommand& cmd,
    const CommandSubmitOptions& opts,
    std::string* detail_out) const {
    auto fail = [&](CommandRejectReason r, const std::string& msg) {
        if (detail_out) *detail_out = msg;
        return r;
    };

    if (vehicle_destroyed_) {
        return fail(CommandRejectReason::kVehicleDestroyed, "Target vehicle has been destroyed");
    }
    if (caps_.read_only_external_pose) {
        return fail(CommandRejectReason::kReadOnlyVehicle,
                    "Vehicle is read-only external pose source; control commands rejected");
    }
    if (cmd.run_batch != run_batch_) {
        return fail(CommandRejectReason::kRunBatchMismatch, "Command run_batch mismatch");
    }
    if (cmd.vehicle_id != vehicle_id_) {
        return fail(CommandRejectReason::kVehicleMismatch, "Command vehicle_id/generation mismatch");
    }
    if (cmd.field_mask == 0 || (cmd.field_mask & ~kAllControlDomainsMask) != 0) {
        return fail(CommandRejectReason::kEmptyOrInvalidFieldMask, "Empty or invalid domain mask");
    }
    if (cmd.source.empty()) {
        return fail(CommandRejectReason::kUnauthorizedSource, "Empty command source");
    }

    // Lateral domain validation (1-of-3 mutually exclusive).
    if (cmd.field_mask & ControlDomainBit(ControlDomain::kLateral)) {
        if (opts.extra_lateral_modes_mask != 0 && PopCount32(opts.extra_lateral_modes_mask) > 1) {
            return fail(CommandRejectReason::kMixedMutuallyExclusiveMode,
                        "Multiple lateral control modes specified in single command");
        }
        if (cmd.lateral_mode == LateralMode::kNone) {
            return fail(CommandRejectReason::kInvalidValue,
                        "Lateral domain masked in without lateral_mode");
        }
        uint32_t mode_bit = 1u << static_cast<uint8_t>(cmd.lateral_mode);
        if ((caps_.supported_lateral_modes & mode_bit) == 0) {
            return fail(CommandRejectReason::kUnsupportedMode, "Lateral mode unsupported");
        }
        if (!IsFiniteFloat(cmd.lateral_value) || !IsFiniteFloat(cmd.lateral_rate_limit) ||
            cmd.lateral_rate_limit < 0.0f) {
            return fail(CommandRejectReason::kInvalidValue, "Non-finite or negative lateral value");
        }
        switch (cmd.lateral_mode) {
            case LateralMode::kSteeringWheelAngleRad:
                if (std::abs(cmd.lateral_value) > caps_.max_steering_wheel_angle_rad) {
                    return fail(CommandRejectReason::kOutOfRange, "Steering wheel angle out of range");
                }
                break;
            case LateralMode::kFrontWheelAngleRad:
                if (std::abs(cmd.lateral_value) > caps_.max_front_wheel_angle_rad) {
                    return fail(CommandRejectReason::kOutOfRange, "Front wheel angle out of range");
                }
                break;
            case LateralMode::kCurvatureInvM:
                if (std::abs(cmd.lateral_value) > caps_.max_curvature_inv_m) {
                    return fail(CommandRejectReason::kOutOfRange, "Curvature out of range");
                }
                break;
            case LateralMode::kNone:
                break;
        }
    }

    // Longitudinal domain validation (1-of-2 mutually exclusive).
    if (cmd.field_mask & ControlDomainBit(ControlDomain::kLongitudinal)) {
        if (opts.extra_longitudinal_modes_mask != 0 &&
            PopCount32(opts.extra_longitudinal_modes_mask) > 1) {
            return fail(CommandRejectReason::kMixedMutuallyExclusiveMode,
                        "Multiple longitudinal control modes specified in single command");
        }
        if (cmd.longitudinal_mode == LongitudinalMode::kNone) {
            return fail(CommandRejectReason::kInvalidValue,
                        "Longitudinal domain masked in without longitudinal_mode");
        }
        uint32_t mode_bit = 1u << static_cast<uint8_t>(cmd.longitudinal_mode);
        if ((caps_.supported_longitudinal_modes & mode_bit) == 0) {
            return fail(CommandRejectReason::kUnsupportedMode, "Longitudinal mode unsupported");
        }
        if (!IsFiniteFloat(cmd.target_accel_mps2) || !IsFiniteFloat(cmd.throttle) ||
            !IsFiniteFloat(cmd.brake)) {
            return fail(CommandRejectReason::kInvalidValue, "Non-finite longitudinal value");
        }
        if (cmd.longitudinal_mode == LongitudinalMode::kTargetAccelMps2) {
            if (cmd.throttle != 0.0f || cmd.brake != 0.0f) {
                return fail(CommandRejectReason::kMixedMutuallyExclusiveMode,
                            "Mixed target_accel_mps2 with non-zero throttle/brake pedals");
            }
            if (cmd.target_accel_mps2 < caps_.min_accel_mps2 ||
                cmd.target_accel_mps2 > caps_.max_accel_mps2) {
                return fail(CommandRejectReason::kOutOfRange, "Target acceleration out of range");
            }
        } else if (cmd.longitudinal_mode == LongitudinalMode::kThrottleBrakePedal) {
            if (cmd.target_accel_mps2 != 0.0f) {
                return fail(CommandRejectReason::kMixedMutuallyExclusiveMode,
                            "Mixed throttle/brake pedal mode with non-zero target_accel_mps2");
            }
            if (cmd.throttle < 0.0f || cmd.throttle > 1.0f ||
                cmd.brake < 0.0f || cmd.brake > 1.0f) {
                return fail(CommandRejectReason::kOutOfRange, "Pedal opening outside [0, 1]");
            }
            if (cmd.throttle > 0.0f && cmd.brake > 0.0f && !caps_.allow_simultaneous_pedals) {
                return fail(CommandRejectReason::kSimultaneousPedalsRejected,
                            "Simultaneous non-zero throttle and brake rejected by vehicle policy");
            }
        }
    }

    // Gear domain validation.
    if (cmd.field_mask & ControlDomainBit(ControlDomain::kGear)) {
        if (cmd.gear == GearRequest::kNone) {
            return fail(CommandRejectReason::kInvalidValue, "Gear domain masked in with kNone");
        }
    }

    return CommandRejectReason::kNone;
}

bool VehicleControlManager::IsDomainAuthorizedForCommand(ControlDomain domain,
                                                         const VehicleCommand& cmd,
                                                         CommandRejectReason* reason_out,
                                                         std::string* detail_out) const {
    const auto& auth = authorities_[static_cast<uint8_t>(domain)];
    const uint32_t cmd_gen = EffectiveAuthorityGeneration(cmd, domain);
    if (auth.requires_reauthorization) {
        if (reason_out) *reason_out = CommandRejectReason::kLinkLossReauthRequired;
        if (detail_out) *detail_out = "Domain requires explicit re-authorization after link loss";
        return false;
    }
    if (cmd_gen < auth.authority_generation) {
        if (reason_out) *reason_out = CommandRejectReason::kStaleAuthorityGeneration;
        if (detail_out) *detail_out = "Command authority_generation is stale";
        return false;
    }
    if (!auth.active || auth.owner_source != cmd.source) {
        if (reason_out) *reason_out = CommandRejectReason::kUnauthorizedSource;
        if (detail_out) *detail_out = "Source does not hold authority for domain";
        return false;
    }
    if (cmd_gen != auth.authority_generation) {
        if (reason_out) *reason_out = CommandRejectReason::kStaleAuthorityGeneration;
        if (detail_out) *detail_out = "Command authority_generation does not match current generation";
        return false;
    }
    return true;
}

CommandSubmitResult VehicleControlManager::SubmitCommand(
    const VehicleCommand& cmd,
    RationalTime last_committed_sim_time,
    std::optional<int64_t> receive_monotonic_ns,
    const CommandSubmitOptions& opts) {
    CommandSubmitResult res;
    int64_t recv_ns = receive_monotonic_ns.has_value()
                          ? *receive_monotonic_ns
                          : (wall_clock_ ? wall_clock_->NowNs() : 0);

    CommandAuditRecord audit;
    audit.audit_id = next_audit_id_++;
    audit.run_batch = cmd.run_batch;
    audit.vehicle_id = cmd.vehicle_id;
    audit.source = cmd.source;
    audit.source_seq = cmd.seq;
    audit.authority_generation = cmd.authority_generation;
    audit.associated_observation = cmd.associated_observation;
    audit.field_mask = cmd.field_mask;
    audit.receive_monotonic_ns = recv_ns;
    audit.receive_last_committed_sim_time = last_committed_sim_time;
    audit.requested_effective_time = cmd.requested_effective_time;
    audit.valid_until = cmd.valid_until;
    audit.immediate = cmd.immediate;

    // 1. Structural & atomic mode validation.
    std::string detail;
    CommandRejectReason reason = ValidateCommandStructure(cmd, opts, &detail);
    if (reason != CommandRejectReason::kNone) {
        audit.status = CommandStatus::kRejected;
        audit.reject_reason = reason;
        audit.reject_detail = detail;
        AppendAuditRecord(audit);

        res.accepted_to_queue = false;
        res.audit_id = audit.audit_id;
        res.status = CommandStatus::kRejected;
        res.reject_reason = reason;
        res.reject_detail = detail;
        return res;
    }

    // 2. Check for duplicate (source, seq) WITHOUT burning seq before authority/link-loss checks.
    auto dedup_key = std::make_pair(cmd.source, cmd.seq);
    if (seen_source_seq_.find(dedup_key) != seen_source_seq_.end()) {
        audit.status = CommandStatus::kRejected;
        audit.reject_reason = CommandRejectReason::kDuplicateSeq;
        audit.reject_detail = "Duplicate (source, seq) packet rejected";
        AppendAuditRecord(audit);

        res.accepted_to_queue = false;
        res.audit_id = audit.audit_id;
        res.status = CommandStatus::kRejected;
        res.reject_reason = CommandRejectReason::kDuplicateSeq;
        res.reject_detail = audit.reject_detail;
        return res;
    }

    // 3. Immediate rejection for already-stale authority generation or unauthorized source
    //    (allow future handover commands stamped with gen > current_gen to queue for Stage 06).
    for (uint8_t i = 0; i < 5; ++i) {
        ControlDomain d = static_cast<ControlDomain>(i);
        if ((cmd.field_mask & ControlDomainBit(d)) == 0) continue;
        const auto& auth = authorities_[i];
        const uint32_t cmd_gen = EffectiveAuthorityGeneration(cmd, d);
        if (auth.requires_reauthorization && cmd_gen <= auth.authority_generation) {
            reason = CommandRejectReason::kLinkLossReauthRequired;
            detail = "Re-authorization required after link loss";
            break;
        }
        if (cmd_gen < auth.authority_generation) {
            reason = CommandRejectReason::kStaleAuthorityGeneration;
            detail = "Stale authority_generation at ingress";
            break;
        }
        if (cmd_gen == auth.authority_generation &&
            (!auth.active || auth.owner_source != cmd.source)) {
            reason = CommandRejectReason::kUnauthorizedSource;
            detail = "Unauthorized source for requested domain";
            break;
        }
    }
    if (reason != CommandRejectReason::kNone) {
        audit.status = CommandStatus::kRejected;
        audit.reject_reason = reason;
        audit.reject_detail = detail;
        AppendAuditRecord(audit);

        res.accepted_to_queue = false;
        res.audit_id = audit.audit_id;
        res.status = CommandStatus::kRejected;
        res.reject_reason = reason;
        res.reject_detail = detail;
        return res;
    }

    // Only commit (source, seq) to dedup set after passing structural & authority checks.
    seen_source_seq_.insert(dedup_key);

    // Enqueue valid command.
    uint64_t ingress = next_ingress_seq_++;
    audit.ingress_seq = ingress;
    audit.status = CommandStatus::kReceived;
    AppendAuditRecord(audit);

    QueuedCommand q;
    q.audit_id = audit.audit_id;
    q.ingress_seq = ingress;
    q.receive_monotonic_ns = recv_ns;
    q.has_valid_until = opts.has_valid_until;
    q.cmd = cmd;
    pending_queue_.push_back(std::move(q));

    res.accepted_to_queue = true;
    res.audit_id = audit.audit_id;
    res.ingress_seq = ingress;
    res.status = CommandStatus::kReceived;
    return res;
}

bool VehicleControlManager::MatchesIntraStepFeedback(const QueuedCommand& q,
                                                     RationalTime boundary_time,
                                                     bool* missed_deadline_out) const {
    if (missed_deadline_out) *missed_deadline_out = false;
    for (const auto& spec : intra_step_registrations_) {
        if (spec.target_boundary_time != boundary_time) continue;
        if (spec.source != q.cmd.source) continue;
        if (spec.associated_observation != 0 &&
            spec.associated_observation != q.cmd.associated_observation) {
            continue;
        }
        if ((q.cmd.field_mask & ~spec.domain_mask) != 0) continue;
        if (spec.deadline_monotonic_ns > 0 && q.receive_monotonic_ns > spec.deadline_monotonic_ns) {
            if (missed_deadline_out) *missed_deadline_out = true;
            return false;
        }
        return true;
    }
    return false;
}

void VehicleControlManager::Stage01_FilterCandidates(
    RationalTime boundary_time,
    SteppingMode mode,
    std::optional<int64_t> realtime_cutoff_monotonic_ns) {
    stage01_candidates_.clear();
    stage01_boundary_time_ = boundary_time;
    stage01_prepared_ = true;

    const uint64_t current_queue_head_seq = next_ingress_seq_ - 1;
    uint64_t cutoff_seq = current_queue_head_seq;
    if (mode == SteppingMode::kSynchronous && sync_step_active_) {
        cutoff_seq = sync_frozen_ingress_seq_;
    }

    int64_t rt_cutoff_ns = 0;
    if (mode == SteppingMode::kRealTime) {
        rt_cutoff_ns = realtime_cutoff_monotonic_ns.has_value()
                           ? *realtime_cutoff_monotonic_ns
                           : (wall_clock_ ? wall_clock_->NowNs() : boundary_time.ToNanosecondsFloor());
    }

    std::vector<QueuedCommand> remaining;
    remaining.reserve(pending_queue_.size());

    for (auto& q : pending_queue_) {
        bool admitted = false;
        bool intra_missed_deadline = false;

        switch (mode) {
            case SteppingMode::kSynchronous:
                if (!sync_step_active_ || q.ingress_seq <= sync_frozen_ingress_seq_) {
                    admitted = true;
                } else if (MatchesIntraStepFeedback(q, boundary_time, &intra_missed_deadline)) {
                    admitted = true;
                }
                break;
            case SteppingMode::kRealTime:
                if (q.receive_monotonic_ns <= rt_cutoff_ns) {
                    admitted = true;
                }
                break;
            case SteppingMode::kFast:
                if (q.ingress_seq <= current_queue_head_seq) {
                    admitted = true;
                }
                break;
        }

        if (admitted) {
            if (auto* audit = FindAuditRecordMutable(q.audit_id)) {
                audit->input_cutoff_seq = cutoff_seq;
            }
            stage01_candidates_.push_back(std::move(q));
        } else {
            // Keep in pending queue for a future boundary (e.g. next sync step).
            // Note: if already expired past valid_until even before becoming eligible, keep it
            // or reject once eligible; rejecting if boundary_time > valid_until ensures expired
            // commands don't linger indefinitely.
            if (intra_missed_deadline) {
                if (auto* audit = FindAuditRecordMutable(q.audit_id)) {
                    audit->status = CommandStatus::kRejected;
                    audit->reject_reason = CommandRejectReason::kIntraStepDeadlineMissed;
                    audit->reject_detail = "Intra-step feedback arrived past deadline";
                }
            } else {
                remaining.push_back(std::move(q));
            }
        }
    }

    pending_queue_ = std::move(remaining);
}

uint32_t VehicleControlManager::Stage06_HandoverAuthority(ControlDomain domain,
                                                          const std::string& new_source,
                                                          RationalTime boundary_time) {
    return GrantAuthority(domain, new_source, boundary_time);
}

LatchStageResult VehicleControlManager::Stage07_Latch(RationalTime boundary_time) {
    LatchStageResult result;
    result.latch_time = boundary_time;

    EvaluateLinkLoss(boundary_time);

    if (!stage01_prepared_ || stage01_boundary_time_ != boundary_time) {
        return result;
    }

    std::vector<QueuedCommand> candidates = std::move(stage01_candidates_);
    stage01_candidates_.clear();
    stage01_prepared_ = false;

    // Sort ascending by (requested_effective_time, source_seq) so later command overrides earlier.
    std::stable_sort(candidates.begin(), candidates.end(),
                     [](const QueuedCommand& a, const QueuedCommand& b) {
                         if (a.cmd.requested_effective_time != b.cmd.requested_effective_time) {
                             return a.cmd.requested_effective_time < b.cmd.requested_effective_time;
                         }
                         return a.cmd.seq < b.cmd.seq;
                     });

    // Separate valid-now, future-effective (re-queue), and rejected commands.
    std::vector<QueuedCommand> eligible;
    for (auto& q : candidates) {
        auto* audit = FindAuditRecordMutable(q.audit_id);

        if (vehicle_destroyed_) {
            if (audit) {
                audit->status = CommandStatus::kRejected;
                audit->reject_reason = CommandRejectReason::kVehicleDestroyed;
                audit->reject_detail = "Vehicle destroyed before latch";
            }
            result.rejected_audit_ids.push_back(q.audit_id);
            continue;
        }

        // Check inclusive expiry: t <= valid_until.
        if (q.has_valid_until && boundary_time > q.cmd.valid_until) {
            if (audit) {
                audit->status = CommandStatus::kRejected;
                audit->reject_reason = CommandRejectReason::kExpiredBeforeLatch;
                audit->reject_detail = "Command expired before latch boundary";
            }
            result.rejected_audit_ids.push_back(q.audit_id);
            continue;
        }

        // Check authority across all masked domains atomically (re-verified after Stage 06).
        CommandRejectReason auth_reason = CommandRejectReason::kNone;
        std::string auth_detail;
        bool auth_ok = true;
        for (uint8_t i = 0; i < 5; ++i) {
            ControlDomain d = static_cast<ControlDomain>(i);
            if ((q.cmd.field_mask & ControlDomainBit(d)) == 0) continue;
            if (!IsDomainAuthorizedForCommand(d, q.cmd, &auth_reason, &auth_detail)) {
                auth_ok = false;
                break;
            }
        }
        if (!auth_ok) {
            if (audit) {
                audit->status = CommandStatus::kRejected;
                audit->reject_reason = auth_reason;
                audit->reject_detail = auth_detail;
            }
            result.rejected_audit_ids.push_back(q.audit_id);
            continue;
        }

        // Check requested_effective_time <= t unless immediate.
        if (!q.cmd.immediate && boundary_time < q.cmd.requested_effective_time) {
            // Not yet effective: return to pending queue for a future boundary.
            pending_queue_.push_back(std::move(q));
            continue;
        }

        eligible.push_back(std::move(q));
    }

    // Track winning command per domain (last in sorted order wins; earlier ones become superseded).
    std::optional<size_t> domain_winner[5];
    std::vector<uint32_t> cmd_won_domains(eligible.size(), 0);

    for (size_t idx = 0; idx < eligible.size(); ++idx) {
        uint32_t mask = eligible[idx].cmd.field_mask;
        for (uint8_t d = 0; d < 5; ++d) {
            if ((mask & (1u << d)) == 0) continue;
            domain_winner[d] = idx;
        }
    }

    for (uint8_t d = 0; d < 5; ++d) {
        if (!domain_winner[d].has_value()) continue;
        size_t idx = *domain_winner[d];
        const auto& q = eligible[idx];
        cmd_won_domains[idx] |= (1u << d);
        result.latched_domain_mask |= (1u << d);

        authorities_[d].last_valid_command_time = boundary_time;

        switch (static_cast<ControlDomain>(d)) {
            case ControlDomain::kLateral:
                latched_.has_lateral = true;
                latched_.lateral_mode = q.cmd.lateral_mode;
                latched_.lateral_value = q.cmd.lateral_value;
                latched_.lateral_rate_limit = q.cmd.lateral_rate_limit;
                latched_.lateral_seq = q.cmd.seq;
                latched_.lateral_audit_id = q.audit_id;
                latched_.lateral_latch_time = boundary_time;
                break;
            case ControlDomain::kLongitudinal:
                latched_.has_longitudinal = true;
                latched_.longitudinal_mode = q.cmd.longitudinal_mode;
                latched_.target_accel_mps2 = q.cmd.target_accel_mps2;
                latched_.throttle = q.cmd.throttle;
                latched_.brake = q.cmd.brake;
                latched_.longitudinal_seq = q.cmd.seq;
                latched_.longitudinal_audit_id = q.audit_id;
                latched_.longitudinal_latch_time = boundary_time;
                break;
            case ControlDomain::kGear:
                latched_.has_gear = true;
                latched_.gear = q.cmd.gear;
                latched_.gear_seq = q.cmd.seq;
                latched_.gear_audit_id = q.audit_id;
                latched_.gear_latch_time = boundary_time;
                break;
            case ControlDomain::kParkingBrake:
                latched_.has_parking_brake = true;
                latched_.parking_brake_engage = q.cmd.parking_brake_engage;
                latched_.parking_brake_seq = q.cmd.seq;
                latched_.parking_brake_audit_id = q.audit_id;
                latched_.parking_brake_latch_time = boundary_time;
                break;
            case ControlDomain::kLighting:
                latched_.has_lighting = true;
                latched_.lighting_mask = q.cmd.lighting_mask;
                latched_.lighting_seq = q.cmd.seq;
                latched_.lighting_audit_id = q.audit_id;
                latched_.lighting_latch_time = boundary_time;
                break;
        }
    }

    for (size_t idx = 0; idx < eligible.size(); ++idx) {
        auto* audit = FindAuditRecordMutable(eligible[idx].audit_id);
        if (cmd_won_domains[idx] != 0) {
            if (audit) {
                audit->status = CommandStatus::kLatched;
                audit->actual_latch_time = boundary_time;
            }
            result.latched_audit_ids.push_back(eligible[idx].audit_id);
        } else {
            if (audit) {
                audit->status = CommandStatus::kSuperseded;
            }
            result.superseded_audit_ids.push_back(eligible[idx].audit_id);
        }
    }

    return result;
}

void VehicleControlManager::MarkActuatorFirstResponse(uint64_t audit_id, RationalTime t) {
    if (auto* a = FindAuditRecordMutable(audit_id)) {
        if (!a->actuator_first_response_time.has_value()) {
            a->actuator_first_response_time = t;
            if (a->status == CommandStatus::kLatched) {
                a->status = CommandStatus::kExecuted;
            }
        }
    }
}

void VehicleControlManager::MarkActuatorSettled(uint64_t audit_id, RationalTime t) {
    if (auto* a = FindAuditRecordMutable(audit_id)) {
        if (!a->actual_settled_time.has_value()) {
            a->actual_settled_time = t;
            a->status = CommandStatus::kExecuted;
        }
    }
}

void VehicleControlManager::MarkGearInterlockRejected(uint64_t audit_id,
                                                      const std::string& detail) {
    if (auto* a = FindAuditRecordMutable(audit_id)) {
        a->status = CommandStatus::kRejected;
        a->reject_reason = CommandRejectReason::kGearInterlockRejected;
        a->reject_detail = detail;
    }
}

void VehicleControlManager::NotifyVehicleDestroyed(RationalTime /*destroy_time*/) {
    vehicle_destroyed_ = true;
    for (const auto& q : pending_queue_) {
        if (auto* a = FindAuditRecordMutable(q.audit_id)) {
            a->status = CommandStatus::kRejected;
            a->reject_reason = CommandRejectReason::kVehicleDestroyed;
            a->reject_detail = "Vehicle destroyed";
        }
    }
    pending_queue_.clear();
    stage01_candidates_.clear();
}

void VehicleControlManager::Reset(RunBatchId new_run_batch, EntityId new_vehicle_id) {
    run_batch_ = new_run_batch;
    if (new_vehicle_id.IsValid()) {
        vehicle_id_ = new_vehicle_id;
    }
    vehicle_destroyed_ = false;
    latched_ = LatchedDomainValues{};
    pending_queue_.clear();
    stage01_candidates_.clear();
    stage01_prepared_ = false;
    intra_step_registrations_.clear();
    seen_source_seq_.clear();
    audit_log_.clear();
    audit_index_.clear();
    sync_frozen_ingress_seq_ = 0;
    sync_step_active_ = false;
    next_audit_id_ = 1;
    next_ingress_seq_ = 1;
    for (uint8_t i = 0; i < 5; ++i) {
        authorities_[i] = DomainAuthorityState{};
        authorities_[i].domain = static_cast<ControlDomain>(i);
    }
}

void VehicleControlManager::AppendAuditRecord(CommandAuditRecord record) {
    if (audit_log_.size() >= kMaxAuditLogEntries) {
        // Evict the oldest half in amortized O(1) per insert while preserving chronological order.
        const size_t drop_count = kMaxAuditLogEntries / 2;
        audit_log_.erase(audit_log_.begin(), audit_log_.begin() + static_cast<ptrdiff_t>(drop_count));
        audit_index_.clear();
        audit_index_.reserve(audit_log_.size() + 64);
        for (size_t i = 0; i < audit_log_.size(); ++i) {
            audit_index_[audit_log_[i].audit_id] = i;
        }
    }
    const size_t idx = audit_log_.size();
    const uint64_t id = record.audit_id;
    audit_log_.push_back(std::move(record));
    audit_index_[id] = idx;
}

const CommandAuditRecord* VehicleControlManager::FindAuditRecord(uint64_t audit_id) const {
    auto it = audit_index_.find(audit_id);
    if (it == audit_index_.end() || it->second >= audit_log_.size()) return nullptr;
    return &audit_log_[it->second];
}

CommandAuditRecord* VehicleControlManager::FindAuditRecordMutable(uint64_t audit_id) {
    auto it = audit_index_.find(audit_id);
    if (it == audit_index_.end() || it->second >= audit_log_.size()) return nullptr;
    return &audit_log_[it->second];
}

VehicleControlCheckpointState VehicleControlManager::ExportCheckpointState() const {
    VehicleControlCheckpointState cp;
    cp.run_batch = run_batch_;
    cp.vehicle_id = vehicle_id_;
    cp.vehicle_destroyed = vehicle_destroyed_;
    for (size_t i = 0; i < 5; ++i) {
        cp.authorities[i] = authorities_[i];
    }
    cp.latched = latched_;
    cp.next_audit_id = next_audit_id_;
    cp.next_ingress_seq = next_ingress_seq_;
    cp.sync_frozen_ingress_seq = sync_frozen_ingress_seq_;
    cp.sync_step_active = sync_step_active_;
    cp.seen_source_seq.assign(seen_source_seq_.begin(), seen_source_seq_.end());

    cp.pending_queue.reserve(pending_queue_.size());
    for (const auto& q : pending_queue_) {
        cp.pending_queue.push_back(QueuedCommandCheckpoint{
            q.audit_id, q.ingress_seq, q.receive_monotonic_ns, q.has_valid_until, q.cmd});
    }
    cp.stage01_candidates.reserve(stage01_candidates_.size());
    for (const auto& q : stage01_candidates_) {
        cp.stage01_candidates.push_back(QueuedCommandCheckpoint{
            q.audit_id, q.ingress_seq, q.receive_monotonic_ns, q.has_valid_until, q.cmd});
    }
    cp.stage01_boundary_time = stage01_boundary_time_;
    cp.stage01_prepared = stage01_prepared_;
    cp.intra_step_registrations = intra_step_registrations_;
    cp.audit_log = audit_log_;
    return cp;
}

bool VehicleControlManager::ImportCheckpointState(const VehicleControlCheckpointState& cp,
                                                  std::optional<RunBatchId> override_run_batch) {
    run_batch_ = override_run_batch.value_or(cp.run_batch);
    if (cp.vehicle_id.IsValid()) {
        vehicle_id_ = cp.vehicle_id;
    }
    vehicle_destroyed_ = cp.vehicle_destroyed;
    for (size_t i = 0; i < 5; ++i) {
        authorities_[i] = cp.authorities[i];
        authorities_[i].domain = static_cast<ControlDomain>(i);
    }
    latched_ = cp.latched;
    next_audit_id_ = std::max<uint64_t>(1, cp.next_audit_id);
    next_ingress_seq_ = std::max<uint64_t>(1, cp.next_ingress_seq);
    sync_frozen_ingress_seq_ = cp.sync_frozen_ingress_seq;
    sync_step_active_ = cp.sync_step_active;

    seen_source_seq_.clear();
    seen_source_seq_.insert(cp.seen_source_seq.begin(), cp.seen_source_seq.end());

    pending_queue_.clear();
    pending_queue_.reserve(cp.pending_queue.size());
    for (const auto& q : cp.pending_queue) {
        QueuedCommand qc{q.audit_id, q.ingress_seq, q.receive_monotonic_ns, q.has_valid_until, q.cmd};
        if (override_run_batch.has_value()) {
            qc.cmd.run_batch = *override_run_batch;
        }
        pending_queue_.push_back(std::move(qc));
    }

    stage01_candidates_.clear();
    stage01_candidates_.reserve(cp.stage01_candidates.size());
    for (const auto& q : cp.stage01_candidates) {
        QueuedCommand qc{q.audit_id, q.ingress_seq, q.receive_monotonic_ns, q.has_valid_until, q.cmd};
        if (override_run_batch.has_value()) {
            qc.cmd.run_batch = *override_run_batch;
        }
        stage01_candidates_.push_back(std::move(qc));
    }
    stage01_boundary_time_ = cp.stage01_boundary_time;
    stage01_prepared_ = cp.stage01_prepared;
    intra_step_registrations_ = cp.intra_step_registrations;

    audit_log_ = cp.audit_log;
    audit_index_.clear();
    audit_index_.reserve(audit_log_.size() + 64);
    for (size_t i = 0; i < audit_log_.size(); ++i) {
        audit_index_[audit_log_[i].audit_id] = i;
    }
    return true;
}

}  // namespace gs

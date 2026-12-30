#include "engine/renderer/raytracing/map_streaming_bridge.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <set>

#include <nlohmann/json.hpp>

namespace gs {

namespace fs = std::filesystem;

namespace {

bool EndsWith(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string ToLowerAscii(const std::string& s) {
    std::string out = s;
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

}  // namespace

MapStreamingSceneBridge::MapStreamingSceneBridge(PhotorealVulkanRenderer* renderer,
                                                 StreamingBridgeConfig config)
    : renderer_(renderer), config_(config), streamer_(config.streaming) {}

void MapStreamingSceneBridge::AttachRenderer(PhotorealVulkanRenderer* renderer) {
    renderer_ = renderer;
    for (auto& kv : active_chunks_) {
        kv.second.uploaded_to_renderer = false;
    }
    if (renderer_ != nullptr && renderer_->IsInitialized() && map_loaded_) {
        if (!manifest_.is_builtin) {
            renderer_->SetProceduralRoadMarkings(false);
        }
        UploadLoadedTexturesToRenderer();
    }
    RefreshStats();
}

void MapStreamingSceneBridge::Reset() {
    staged_chunks_.clear();
    active_chunks_.clear();
    last_evicted_mesh_ids_.clear();
    if (map_loaded_) {
        streamer_.LoadManifest(manifest_);
    }
    stats_.loaded_chunks = 0;
    stats_.active_blas_meshes = 0;
    stats_.evicted_chunks = 0;
    stats_.total_chunk_loads = 0;
    stats_.cancelled_prefetches = 0;
    stats_.failed_chunk_loads = 0;
    RefreshStats();
}

bool MapStreamingSceneBridge::LoadMapPackage(const std::string& map_package_ref,
                                             const std::string& base_dir,
                                             const std::string& expected_map_version,
                                             std::string* error_out) {
    staged_chunks_.clear();
    active_chunks_.clear();
    chunk_specs_.clear();
    loaded_textures_.clear();
    last_evicted_mesh_ids_.clear();
    stats_ = StreamingBridgeStats{};
    map_loaded_ = false;

    MapLoadResult load_res = gs::LoadMapPackage(
        map_package_ref, base_dir, expected_map_version, config_.allow_candidate_maps);
    if (!load_res.ok) {
        if (error_out) *error_out = load_res.message;
        return false;
    }

    manifest_ = std::move(load_res.manifest);

    // Optionally inspect map.json for LOD1/LOD2 visual paths per chunk.
    std::map<ChunkId, std::pair<std::string, std::string>> extra_lods;
    if (!manifest_.is_builtin && !manifest_.root_directory.empty()) {
        fs::path mj_path = fs::path(manifest_.root_directory) / "map.json";
        if (fs::exists(mj_path)) {
            try {
                std::ifstream ifs(mj_path);
                nlohmann::json mj;
                ifs >> mj;
                if (mj.contains("chunks") && mj["chunks"].is_array()) {
                    for (const auto& c : mj["chunks"]) {
                        ChunkId cid{c.value("tile_x", 0), c.value("tile_y", 0)};
                        extra_lods[cid] = {
                            c.value("visual_lod1_path", std::string("")),
                            c.value("visual_lod2_path", std::string("")),
                        };
                    }
                }
            } catch (const std::exception&) {
                // Non-fatal: manifest chunks already validated by gs::LoadMapPackage.
            }
        }
    }

    // Build deterministic per-chunk specs (stable mesh_id & instance_id allocation).
    std::vector<MapChunkManifestEntry> sorted_chunks = manifest_.chunks;
    std::sort(sorted_chunks.begin(), sorted_chunks.end(),
              [](const MapChunkManifestEntry& a, const MapChunkManifestEntry& b) {
                  return a.tile_x != b.tile_x ? a.tile_x < b.tile_x : a.tile_y < b.tile_y;
              });

    for (size_t i = 0; i < sorted_chunks.size(); ++i) {
        const auto& ce = sorted_chunks[i];
        ChunkAssetSpec spec;
        spec.id = ChunkId{ce.tile_x, ce.tile_y};
        spec.chunk_name = ce.chunk_id.empty() ? spec.id.ToString() : ce.chunk_id;
        spec.mesh_id = config_.chunk_mesh_id_base + static_cast<uint32_t>(i);
        spec.instance_id = config_.chunk_instance_id_base + static_cast<uint32_t>(i);
        spec.visual_lod0_path = ce.visual_path;
        spec.sha256 = ce.sha256;
        spec.bounds = ce.bounds;
        auto lit = extra_lods.find(spec.id);
        if (lit != extra_lods.end()) {
            spec.visual_lod1_path = lit->second.first;
            spec.visual_lod2_path = lit->second.second;
        }
        chunk_specs_[spec.id] = std::move(spec);
    }

    streamer_.LoadManifest(manifest_);

    if (renderer_ != nullptr && renderer_->IsInitialized() && !manifest_.is_builtin) {
        // Real offline OpenDRIVE/Blender map packages author their own lane markings;
        // disable hardcoded straight-road procedural markings so curved maps aren't corrupted.
        renderer_->SetProceduralRoadMarkings(false);
    }

    if (config_.load_gstex_textures && !manifest_.is_builtin) {
        if (!LoadBundledGsTexTextures(error_out)) {
            return false;
        }
    }

    map_loaded_ = true;
    RefreshStats();
    return true;
}

bool MapStreamingSceneBridge::LoadBundledGsTexTextures(std::string* error_out) {
    loaded_textures_.clear();
    stats_.loaded_gstex_count = 0;
    stats_.uploaded_gstex_count = 0;
    stats_.compressed_texture_bytes = 0;
    stats_.uncompressed_equivalent_bytes = 0;

    if (manifest_.root_directory.empty()) return true;

    std::set<std::string> gstex_rel_paths;
    for (const auto& f : manifest_.files) {
        if (EndsWith(f.relative_path, ".gstex")) {
            gstex_rel_paths.insert(f.relative_path);
        }
    }

    // Also inspect runtime/textures/texture_descriptors.json if present for any declared gstex_path.
    fs::path desc_path = fs::path(manifest_.root_directory) / "runtime" / "textures" / "texture_descriptors.json";
    if (fs::exists(desc_path)) {
        try {
            std::ifstream ifs(desc_path);
            nlohmann::json tj;
            ifs >> tj;
            if (tj.contains("textures") && tj["textures"].is_array()) {
                for (const auto& td : tj["textures"]) {
                    std::string gp = td.value("gstex_path", std::string(""));
                    if (!gp.empty() && EndsWith(gp, ".gstex")) {
                        gstex_rel_paths.insert(gp);
                    }
                }
            }
        } catch (const std::exception&) {
            // Non-fatal: rely on manifest.files.
        }
    }

    for (const auto& rel : gstex_rel_paths) {
        std::string resolved;
        if (!IsRelativePathSafeWithinRoot(manifest_.root_directory, rel, &resolved, error_out)) {
            return false;
        }
        GsTexImage img;
        if (!LoadGsTex(resolved, img, error_out)) {
            return false;
        }
        stats_.compressed_texture_bytes += img.header.payload_bytes;
        stats_.uncompressed_equivalent_bytes += img.UncompressedRgba8Bytes();
        loaded_textures_.emplace(rel, std::move(img));
    }

    stats_.loaded_gstex_count = loaded_textures_.size();
    UploadLoadedTexturesToRenderer();
    return true;
}

void MapStreamingSceneBridge::UploadLoadedTexturesToRenderer() {
    stats_.uploaded_gstex_count = 0;
    if (renderer_ == nullptr || !renderer_->IsInitialized() || loaded_textures_.empty()) {
        return;
    }

    // Deterministic order across platforms/hash tables.
    std::vector<std::string> keys;
    keys.reserve(loaded_textures_.size());
    for (const auto& kv : loaded_textures_) {
        keys.push_back(kv.first);
    }
    std::sort(keys.begin(), keys.end());

    // Track which (channel_kind, slot) pairs have been assigned in this batch so distinct
    // bundled textures don't unnecessarily overwrite one another when slots are free.
    std::array<uint32_t, 3> used_mask{0u, 0u, 0u};

    std::vector<CompressedPbrUploadDesc> batch;
    batch.reserve(keys.size());

    for (const std::string& rel : keys) {
        const GsTexImage& img = loaded_textures_.at(rel);
        if (!img.IsValid()) continue;

        const std::string lower = ToLowerAscii(rel);
        int channel_kind = 0;
        bool is_orm = false;
        if (img.header.format == BcFormat::kBC5_UNORM ||
            lower.find("normal") != std::string::npos ||
            lower.find("_nrm") != std::string::npos) {
            channel_kind = 1;
        } else if (lower.find("orm") != std::string::npos) {
            channel_kind = 2;
            is_orm = true;
        } else if (lower.find("rough") != std::string::npos ||
                   img.header.format == BcFormat::kBC7_UNORM) {
            channel_kind = 2;
            is_orm = false;
        } else {
            channel_kind = 0;
        }

        // Map semantic texture names to PhotorealVulkanRenderer PBR slots (0..7).
        uint32_t slot = PhotorealVulkanRenderer::kPbrTextureSlots;
        if (lower.find("asphalt") != std::string::npos || lower.find("road") != std::string::npos) {
            slot = 0u;
        } else if (lower.find("concrete") != std::string::npos ||
                   lower.find("sidewalk") != std::string::npos ||
                   lower.find("curb") != std::string::npos ||
                   lower.find("pavement") != std::string::npos) {
            slot = 2u;
        } else if (lower.find("brick") != std::string::npos) {
            slot = 4u;
        } else if (lower.find("plaster") != std::string::npos ||
                   lower.find("wall") != std::string::npos ||
                   lower.find("building") != std::string::npos ||
                   lower.find("facade") != std::string::npos) {
            slot = 5u;
        }

        if (slot >= PhotorealVulkanRenderer::kPbrTextureSlots ||
            (used_mask[static_cast<size_t>(channel_kind)] & (1u << slot)) != 0u) {
            // Pick first unused slot for this channel kind if preferred slot is unset or taken.
            slot = PhotorealVulkanRenderer::kPbrTextureSlots;
            for (uint32_t s = 0; s < PhotorealVulkanRenderer::kPbrTextureSlots; ++s) {
                if ((used_mask[static_cast<size_t>(channel_kind)] & (1u << s)) == 0u) {
                    slot = s;
                    break;
                }
            }
        }
        if (slot >= PhotorealVulkanRenderer::kPbrTextureSlots) {
            continue;  // All 8 slots occupied for this channel.
        }

        VkFormat vk_fmt = VK_FORMAT_BC7_UNORM_BLOCK;
        if (img.header.format == BcFormat::kBC7_SRGB) {
            vk_fmt = VK_FORMAT_BC7_SRGB_BLOCK;
        } else if (img.header.format == BcFormat::kBC5_UNORM) {
            vk_fmt = VK_FORMAT_BC5_UNORM_BLOCK;
        }

        CompressedPbrUploadDesc desc{};
        desc.slot = slot;
        desc.format = vk_fmt;
        desc.width = img.header.width;
        desc.height = img.header.height;
        desc.mip_levels = img.header.mip_levels;
        desc.compressed_data = &img.payload;
        desc.mip_offsets.reserve(img.mips.size());
        for (const auto& m : img.mips) {
            desc.mip_offsets.push_back(static_cast<size_t>(m.offset));
        }
        desc.channel_kind = channel_kind;
        desc.is_orm_packed = is_orm;

        batch.push_back(std::move(desc));
        used_mask[static_cast<size_t>(channel_kind)] |= (1u << slot);
    }

    if (!batch.empty()) {
        size_t uploaded = 0;
        if (renderer_->UploadCompressedPbrSlotsBatch(batch, &uploaded, nullptr)) {
            stats_.uploaded_gstex_count = uploaded;
        }
    }
}

std::optional<MeshGeometry> MapStreamingSceneBridge::LoadChunkGeometry(const ChunkAssetSpec& spec,
                                                                       ResidencyTier tier,
                                                                       uint32_t& out_lod_level,
                                                                       std::vector<MeshMaterialPbr>* out_materials,
                                                                       std::string* error_out) const {
    out_lod_level = 0;
    if (out_materials) {
        out_materials->clear();
    }

    if (manifest_.is_builtin && spec.visual_lod0_path.empty()) {
        // Built-in synthetic map package (no external .glb files).
        const float tile_len = std::max(1.0f, spec.bounds.max.x - spec.bounds.min.x);
        const float road_w = std::clamp(spec.bounds.max.y - spec.bounds.min.y, 8.0f, 32.0f);
        MeshAsset built = MeshAssetLibrary::BuildRoadSegmentMesh(tile_len, road_w);
        if (built.visual_lods.empty()) {
            if (error_out) *error_out = "Builtin road mesh has no visual LOD";
            return std::nullopt;
        }
        MeshGeometry geom = built.visual_lods.front().geometry;
        const float cx = 0.5f * (spec.bounds.min.x + spec.bounds.max.x);
        const float cy = 0.5f * (spec.bounds.min.y + spec.bounds.max.y);
        for (auto& v : geom.vertices) {
            v.position.x += cx;
            v.position.y += cy;
        }
        geom.RecomputeBounds();
        return geom;
    }

    std::string rel_path = spec.visual_lod0_path;
    if (config_.use_lod_for_far_hlod && tier == ResidencyTier::kFarHlod && !spec.visual_lod2_path.empty()) {
        rel_path = spec.visual_lod2_path;
        out_lod_level = 2;
    } else if (config_.use_lod_for_far_hlod && tier == ResidencyTier::kPreload && !spec.visual_lod1_path.empty()) {
        rel_path = spec.visual_lod1_path;
        out_lod_level = 1;
    }

    if (rel_path.empty()) {
        if (error_out) *error_out = "Chunk '" + spec.chunk_name + "' has empty visual_path";
        return std::nullopt;
    }

    std::string resolved;
    if (!IsRelativePathSafeWithinRoot(manifest_.root_directory, rel_path, &resolved, error_out)) {
        return std::nullopt;
    }

    // Compiled offline map chunks are authored in ENU Z-up (convert_yup_to_enu_zup = false).
    auto asset = LoadGltfOrGlbMesh(resolved, AssetCategory::kGeneric,
                                   /*convert_yup_to_enu_zup=*/false, error_out);
    if (!asset || asset->visual_lods.empty()) {
        return std::nullopt;
    }
    if (out_materials) {
        *out_materials = std::move(asset->materials);
    }
    return asset->visual_lods.front().geometry;
}

StreamingBridgeStepReport MapStreamingSceneBridge::Update(
    const std::vector<StreamingViewpoint>& viewpoints,
    uint64_t snapshot_version,
    const std::vector<PhotorealInstanceInput>& dynamic_instances) {
    StreamingBridgeStepReport step;
    last_evicted_mesh_ids_.clear();

    if (!map_loaded_) {
        step.ok = false;
        step.error = "No map package loaded into MapStreamingSceneBridge";
        return step;
    }

    // 1. Run 5-tier distance + velocity/route lookahead classification.
    step.streamer_report = streamer_.Update(viewpoints, snapshot_version);

    // 2. Drop staged data for any cancelled prefetches.
    for (const auto& cid : step.streamer_report.cancelled_prefetches) {
        staged_chunks_.erase(cid);
    }

    // 3. Evict chunks unloaded during Update().
    bool any_evicted = false;
    for (const auto& cid : step.streamer_report.unloaded_chunks) {
        staged_chunks_.erase(cid);
        auto ait = active_chunks_.find(cid);
        if (ait != active_chunks_.end()) {
            const uint32_t evicted_mesh_id = ait->second.mesh_id;
            active_chunks_.erase(ait);
            step.newly_evicted.push_back(cid);
            step.newly_evicted_mesh_ids.push_back(evicted_mesh_id);
            last_evicted_mesh_ids_.push_back(evicted_mesh_id);
            ++stats_.evicted_chunks;
            any_evicted = true;
        }
    }

    // 4. Load newly requested chunks: Requested -> CpuReady -> GpuReady.
    std::vector<PhotorealMeshInput> meshes_to_upload;

    for (const auto& cid : step.streamer_report.newly_requested) {
        auto spec_it = chunk_specs_.find(cid);
        auto rec = streamer_.GetChunk(cid);
        if (spec_it == chunk_specs_.end() || !rec) continue;

        uint32_t loaded_lod = 0;
        std::vector<MeshMaterialPbr> loaded_mats;
        std::string load_err;
        auto geom = LoadChunkGeometry(spec_it->second, rec->target_tier, loaded_lod, &loaded_mats, &load_err);
        if (!geom) {
            // Never silently fabricate procedural fallback for missing offline map chunk.
            streamer_.ReportChunkLoadFailure(cid, load_err);
            ++stats_.failed_chunk_loads;
            continue;
        }

        if (!streamer_.MarkCpuReady(cid, rec->request_generation)) {
            continue;
        }
        step.newly_cpu_loaded.push_back(cid);

        LoadedChunkData data;
        data.id = cid;
        data.mesh_id = spec_it->second.mesh_id;
        data.instance_id = spec_it->second.instance_id;
        data.loaded_lod = loaded_lod;
        data.request_generation = rec->request_generation;
        data.geometry = std::move(*geom);
        data.materials = std::move(loaded_mats);
        data.uploaded_to_renderer = false;

        if (!streamer_.MarkGpuReady(cid, rec->request_generation)) {
            continue;
        }

        meshes_to_upload.push_back({data.mesh_id, data.geometry, data.materials});
        staged_chunks_[cid] = std::move(data);
        ++stats_.total_chunk_loads;
    }

    // 5. Upgrade LOD2/LOD1 published chunks to LOD0 when they enter Core/Active range.
    for (auto& kv : active_chunks_) {
        const ChunkId& cid = kv.first;
        LoadedChunkData& active = kv.second;
        auto rec = streamer_.GetChunk(cid);
        auto spec_it = chunk_specs_.find(cid);
        if (!rec || spec_it == chunk_specs_.end()) continue;

        if (active.loaded_lod > 0u &&
            (rec->current_tier == ResidencyTier::kCore || rec->current_tier == ResidencyTier::kActive)) {
            uint32_t new_lod = 0;
            std::vector<MeshMaterialPbr> new_mats;
            std::string load_err;
            auto geom = LoadChunkGeometry(spec_it->second, ResidencyTier::kCore, new_lod, &new_mats, &load_err);
            if (geom) {
                active.geometry = std::move(*geom);
                active.materials = std::move(new_mats);
                active.loaded_lod = new_lod;
                active.uploaded_to_renderer = false;
                meshes_to_upload.push_back({active.mesh_id, active.geometry, active.materials});
            }
        }
    }

    // 6. Commit snapshot boundary: GpuReady -> Published (and finalize any zero-ref Retired chunks).
    step.newly_published = streamer_.CommitSnapshotBoundary(snapshot_version);
    for (const auto& cid : step.newly_published) {
        auto sit = staged_chunks_.find(cid);
        if (sit != staged_chunks_.end()) {
            active_chunks_[cid] = std::move(sit->second);
            staged_chunks_.erase(sit);
        }
    }

    // Sweep any active chunks whose state transitioned Retired -> Unloaded at CommitSnapshotBoundary.
    for (auto it = active_chunks_.begin(); it != active_chunks_.end();) {
        auto rec = streamer_.GetChunk(it->first);
        if (!rec || rec->state == ChunkResidencyState::kUnloaded) {
            const uint32_t evicted_mesh_id = it->second.mesh_id;
            step.newly_evicted.push_back(it->first);
            step.newly_evicted_mesh_ids.push_back(evicted_mesh_id);
            last_evicted_mesh_ids_.push_back(evicted_mesh_id);
            ++stats_.evicted_chunks;
            any_evicted = true;
            it = active_chunks_.erase(it);
        } else {
            ++it;
        }
    }

    // Also upload any active chunk that wasn't uploaded yet (e.g. renderer attached after load).
    if (renderer_ != nullptr && renderer_->IsInitialized()) {
        std::set<uint32_t> queued_ids;
        for (const auto& m : meshes_to_upload) queued_ids.insert(m.mesh_id);
        for (const auto& kv : active_chunks_) {
            if (!kv.second.uploaded_to_renderer && queued_ids.insert(kv.second.mesh_id).second) {
                meshes_to_upload.push_back({kv.second.mesh_id, kv.second.geometry, kv.second.materials});
            }
        }
    }

    // 7. Incrementally sync BLASes & TLAS instances to PhotorealVulkanRenderer (using stable public API).
    if (renderer_ != nullptr && renderer_->IsInitialized()) {
        std::vector<PhotorealInstanceInput> all_instances = ActiveChunkInstances();
        all_instances.insert(all_instances.end(), dynamic_instances.begin(), dynamic_instances.end());

        // Preserve BOTH active map chunk mesh IDs AND all active dynamic actor (vehicle/pedestrian)
        // mesh IDs so UnloadUnusedMeshes() NEVER destroys a BLAS referenced by tlas_!
        std::set<uint32_t> keep_id_set;
        for (uint32_t id : ActiveMeshIds()) {
            keep_id_set.insert(id);
        }
        for (const auto& dyn : dynamic_instances) {
            keep_id_set.insert(dyn.mesh_id);
        }
        std::vector<uint32_t> keep_mesh_ids(keep_id_set.begin(), keep_id_set.end());

        if (!all_instances.empty()) {
            std::string vk_err;
            bool ok = true;
            if (!meshes_to_upload.empty()) {
                ok = renderer_->UploadSceneMeshesAndInstances(meshes_to_upload, all_instances, &vk_err);
                if (ok) {
                    for (auto& kv : active_chunks_) {
                        kv.second.uploaded_to_renderer = true;
                    }
                    step.renderer_synced = true;
                }
            } else if (any_evicted || !step.newly_published.empty() || !dynamic_instances.empty()) {
                ok = renderer_->UpdateInstances(all_instances, &vk_err);
                if (ok) {
                    step.renderer_synced = true;
                }
            }
            if (!ok) {
                step.ok = false;
                step.error = "PhotorealVulkanRenderer sync failed: " + vk_err;
                RefreshStats();
                return step;
            }
            if (any_evicted) {
                renderer_->UnloadUnusedMeshes(keep_mesh_ids);
            }
        } else {
            // Last map tile evicted and no dynamic instances remain: explicitly clear TLAS FIRST
            // so tlas_ never holds dangling BLAS device addresses before unloading BLASes!
            if (any_evicted || renderer_->ActiveInstanceCount() > 0 ||
                renderer_->TlasHandle() != VK_NULL_HANDLE) {
                renderer_->ClearInstances();
                renderer_->UnloadUnusedMeshes(keep_mesh_ids);
                step.renderer_synced = true;
            }
        }
    }

    RefreshStats();
    step.ok = true;
    return step;
}

StreamingBridgeStepReport MapStreamingSceneBridge::UpdateForEgo(
    const Vec3d& ego_pos_enu,
    const Vec3f& ego_vel_mps,
    uint64_t snapshot_version,
    float lookahead_s,
    const std::vector<PhotorealInstanceInput>& dynamic_instances) {
    StreamingViewpoint vp;
    vp.position = ego_pos_enu;
    vp.velocity_mps = ego_vel_mps;
    vp.lookahead_s = lookahead_s;
    return Update({vp}, snapshot_version, dynamic_instances);
}

bool MapStreamingSceneBridge::HasActiveChunk(const ChunkId& id) const {
    return active_chunks_.find(id) != active_chunks_.end();
}

std::optional<uint32_t> MapStreamingSceneBridge::MeshIdForChunk(const ChunkId& id) const {
    auto it = chunk_specs_.find(id);
    if (it == chunk_specs_.end()) return std::nullopt;
    return it->second.mesh_id;
}

std::vector<uint32_t> MapStreamingSceneBridge::ActiveMeshIds() const {
    std::vector<uint32_t> ids;
    ids.reserve(active_chunks_.size());
    for (const auto& kv : active_chunks_) {
        ids.push_back(kv.second.mesh_id);
    }
    return ids;
}

std::vector<PhotorealInstanceInput> MapStreamingSceneBridge::ActiveChunkInstances() const {
    std::vector<PhotorealInstanceInput> out;
    out.reserve(active_chunks_.size());
    for (const auto& kv : active_chunks_) {
        PhotorealInstanceInput inst;
        inst.mesh_id = kv.second.mesh_id;
        inst.instance_id = kv.second.instance_id;
        inst.transform = Transform3f::Identity();
        inst.scale = {1.0f, 1.0f, 1.0f};
        inst.material_override = 0u;
        inst.semantic_override = 0u;
        inst.mask = 0xFFu;
        out.push_back(inst);
    }
    return out;
}

void MapStreamingSceneBridge::RefreshStats() {
    const StreamingStats st = streamer_.GetStats();
    stats_.manifest_chunks = st.total_manifest_chunks;
    stats_.loaded_chunks = active_chunks_.size();
    stats_.active_blas_meshes = active_chunks_.size();
    stats_.cancelled_prefetches = static_cast<size_t>(st.total_cancelled_prefetches);

    stats_.core_chunks = 0;
    stats_.active_tier_chunks = 0;
    stats_.preload_chunks = 0;
    stats_.far_hlod_chunks = 0;
    stats_.release_chunks = 0;

    for (const auto& kv : chunk_specs_) {
        auto rec = streamer_.GetChunk(kv.first);
        if (!rec) continue;
        switch (rec->current_tier) {
            case ResidencyTier::kCore: ++stats_.core_chunks; break;
            case ResidencyTier::kActive: ++stats_.active_tier_chunks; break;
            case ResidencyTier::kPreload: ++stats_.preload_chunks; break;
            case ResidencyTier::kFarHlod: ++stats_.far_hlod_chunks; break;
            case ResidencyTier::kRelease: ++stats_.release_chunks; break;
        }
    }

    if (renderer_ != nullptr && renderer_->IsInitialized()) {
        stats_.renderer_blas_builds = renderer_->BlasBuildCount();
        stats_.renderer_tlas_builds = renderer_->TlasBuildCount();
    }
}

}  // namespace gs

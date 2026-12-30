#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace gs::tools {

enum class TextureSemanticRole : uint8_t {
    kBaseColor = 0,
    kEmissive = 1,
    kNormal = 2,
    kRoughnessMetallicAo = 3,
};

enum class TextureCompressionFormat : uint8_t {
    kBC7_SRGB = 0,
    kBC7_UNORM = 1,
    kBC5_UNORM = 2,
};

struct MipLevelDescriptor {
    uint32_t level = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t block_width = 0;
    uint32_t block_height = 0;
    uint64_t byte_offset = 0;
    uint64_t byte_size = 0;
};

struct PackedTextureDescriptor {
    std::string texture_id;
    std::string source_path;
    std::string source_sha256;
    std::string gstex_path;             // Relative path to encoded BC5/BC7 .gstex binary
    std::string gstex_sha256;           // SHA-256 of the saved .gstex file
    std::string texture_source = "procedural_fallback";  // "asset_library", "bundled_asset", or "procedural_fallback"
    TextureSemanticRole semantic_role = TextureSemanticRole::kBaseColor;
    TextureCompressionFormat format = TextureCompressionFormat::kBC7_SRGB;
    std::string color_space = "sRGB";  // "sRGB" for color/emissive, "linear" for normal/ORM
    std::string channel_layout = "R=red,G=green,B=blue,A=alpha";
    uint32_t base_width = 2048;
    uint32_t base_height = 2048;
    uint32_t mip_count = 0;
    uint64_t total_compressed_bytes = 0;
    uint64_t uncompressed_rgba8_bytes = 0;
    double compression_ratio = 1.0;
    uint32_t gstex_width = 0;
    uint32_t gstex_height = 0;
    uint32_t gstex_mip_levels = 0;
    uint64_t compressed_bytes = 0;
    uint64_t uncompressed_bytes = 0;
    double gstex_compression_ratio = 1.0;
    std::vector<MipLevelDescriptor> mips;
};

struct MapPackageOptions {
    std::string map_id;
    std::string revision = "r1";
    std::string map_version = "1.0.0";
    std::string acceptance_status = "offline_candidate";
    std::string asset_library_dir;     // Optional path to asset_library/ (auto-discovered if empty)
    uint32_t max_texture_dim = 1024;   // Max dimension for real PBR textures (1024=1K default; 2048=2K; 0=native)
};

struct MapPackageResult {
    bool ok = false;
    std::string error;
    std::string map_json_path;
    size_t chunk_count = 0;
    size_t bundled_file_count = 0;
    size_t deduplicated_asset_count = 0;
    size_t total_triangles = 0;
    size_t packed_texture_count = 0;
    size_t gstex_file_count = 0;
    size_t asset_library_texture_count = 0;
    uint64_t total_gstex_compressed_bytes = 0;
};

// Pure-CPU (zero Vulkan) mipmap chain & BC7 (color/ORM) / BC5 (normal) texture compression
// descriptor generator following docs/asset-specification.md.
PackedTextureDescriptor BuildTextureCompressionDescriptor(const std::string& texture_id,
                                                          const std::string& source_path,
                                                          const std::string& source_sha256,
                                                          TextureSemanticRole role,
                                                          uint32_t base_width,
                                                          uint32_t base_height);

// Compiles tiles (visual LOD0/LOD1/LOD2 + meshlets + collision & ranging proxies),
// packs BC7/BC5 mipmap texture compression descriptors, deduplicates intra-map assets,
// enforces strict primitive mappings & path safety, and atomically publishes a standalone
// maps/<MapName>/ directory with map.json.
MapPackageResult PackageStandaloneMap(const std::string& input_dir,
                                      const std::string& output_dir,
                                      const MapPackageOptions& options = {});

// Exports a runtime-slim directory from a complete standalone map directory, stripping editor/
// and preview/ entries and recomputing map.json + SHA-256 digests atomically.
MapPackageResult ExportSlimMapPackage(const std::string& complete_map_dir,
                                      const std::string& slim_output_dir);

// Verifies a standalone map package directory (map.json schema, relative path safety,
// symlink root confinement, file existence, SHA-256 digests, and primitive mappings).
MapPackageResult VerifyStandaloneMapPackage(const std::string& map_dir,
                                            bool require_slim = false);

}  // namespace gs::tools

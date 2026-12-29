#pragma once

#include <algorithm>
#include <filesystem>
#include <string>

namespace gs::tools {

inline std::string NormalizeRelativePath(const std::string& raw) {
    std::string out = raw;
    std::replace(out.begin(), out.end(), '\\', '/');
    while (out.size() >= 2 && out[0] == '.' && out[1] == '/') {
        out.erase(0, 2);
    }
    return out;
}

inline bool IsPathWithinCanonicalRoot(const std::filesystem::path& canon_root,
                                      const std::filesystem::path& canon_candidate) {
    auto root_it = canon_root.begin();
    auto cand_it = canon_candidate.begin();
    for (; root_it != canon_root.end(); ++root_it, ++cand_it) {
        if (cand_it == canon_candidate.end() || *root_it != *cand_it) {
            return false;
        }
    }
    return true;
}

// Rejects empty paths, absolute paths, '..' segments, Windows drive prefixes,
// and symlinks resolving outside root_dir.
inline bool IsRelativePathSafeWithinRoot(const std::string& root_dir,
                                         const std::string& rel_path,
                                         std::string* resolved_path_out = nullptr,
                                         std::string* error_out = nullptr) {
    namespace fs = std::filesystem;
    if (rel_path.empty()) {
        if (error_out) *error_out = "Relative path is empty";
        return false;
    }
    std::string norm = rel_path;
    std::replace(norm.begin(), norm.end(), '\\', '/');
    if (norm[0] == '/' || (norm.size() >= 2 && norm[1] == ':')) {
        if (error_out) *error_out = "Absolute path is forbidden: " + rel_path;
        return false;
    }

    fs::path p(norm);
    for (const auto& part : p) {
        if (part == "..") {
            if (error_out) *error_out = "Parent-directory traversal '..' is forbidden: " + rel_path;
            return false;
        }
    }

    std::error_code ec;
    fs::path canon_root = fs::weakly_canonical(fs::path(root_dir), ec);
    if (ec) {
        if (error_out) *error_out = "Failed to canonicalize root directory: " + root_dir;
        return false;
    }

    fs::path candidate = canon_root / p;
    // Walk each prefix component to catch symlinks escaping the root even if target doesn't exist yet.
    fs::path walk = canon_root;
    for (const auto& part : p) {
        if (part.empty() || part == ".") continue;
        walk /= part;
        if (fs::is_symlink(walk, ec)) {
            fs::path target = fs::weakly_canonical(walk, ec);
            if (ec || !IsPathWithinCanonicalRoot(canon_root, target)) {
                if (error_out) {
                    *error_out = "Symlink escapes map root directory: " + rel_path;
                }
                return false;
            }
        }
    }

    fs::path canon_cand = fs::weakly_canonical(candidate, ec);
    if (ec) {
        if (error_out) *error_out = "Failed to canonicalize path: " + rel_path;
        return false;
    }
    if (!IsPathWithinCanonicalRoot(canon_root, canon_cand)) {
        if (error_out) *error_out = "Resolved path escapes root directory: " + rel_path;
        return false;
    }

    if (resolved_path_out) {
        *resolved_path_out = canon_cand.string();
    }
    return true;
}

}  // namespace gs::tools

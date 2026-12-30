#include "simulation/vehicle/fmi2_vehicle_model.hpp"

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdarg>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace gs {

namespace {

void Fmi2NoOpLogger(fmi2ComponentEnvironment /*env*/,
                    fmi2String /*instanceName*/,
                    fmi2Status /*status*/,
                    fmi2String /*category*/,
                    fmi2String /*message*/,
                    ...) {}

void* Fmi2Calloc(size_t nobj, size_t size) {
    return std::calloc(nobj, size);
}

void Fmi2Free(void* ptr) {
    std::free(ptr);
}

bool IsFmi2Success(fmi2Status status) {
    return status == fmi2OK || status == fmi2Warning;
}

const char* Fmi2StatusToString(fmi2Status status) {
    switch (status) {
        case fmi2OK: return "fmi2OK";
        case fmi2Warning: return "fmi2Warning";
        case fmi2Discard: return "fmi2Discard";
        case fmi2Error: return "fmi2Error";
        case fmi2Fatal: return "fmi2Fatal";
        case fmi2Pending: return "fmi2Pending";
    }
    return "fmi2Unknown";
}

const char* Fmi2StatusToFaultCode(fmi2Status status) {
    switch (status) {
        case fmi2Discard: return "FMI2_DISCARD";
        case fmi2Error: return "FMI2_ERROR";
        case fmi2Fatal: return "FMI2_FATAL";
        case fmi2Pending: return "FMI2_PENDING";
        case fmi2OK:
        case fmi2Warning:
            return "";
    }
    return "FMI2_UNKNOWN_STATUS";
}

std::string TrimWhitespace(const std::string& s) {
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) {
        ++start;
    }
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
        --end;
    }
    return s.substr(start, end - start);
}

bool IsValidModelIdentifier(const std::string& id) {
    if (id.empty() || id == "." || id == "..") {
        return false;
    }
    if (id.find("..") != std::string::npos) {
        return false;
    }
    for (unsigned char ch : id) {
        const bool ok = (ch >= 'A' && ch <= 'Z') ||
                        (ch >= 'a' && ch <= 'z') ||
                        (ch >= '0' && ch <= '9') ||
                        ch == '_' || ch == '-' || ch == '.';
        if (!ok) {
            return false;
        }
    }
    return true;
}

bool IsPathStrictlyInside(const fs::path& candidate, const fs::path& root) {
    std::error_code ec;
    const fs::path canon_root = fs::canonical(root, ec);
    if (ec) {
        return false;
    }
    const fs::path canon_cand = fs::weakly_canonical(candidate, ec);
    if (ec) {
        return false;
    }
    auto root_it = canon_root.begin();
    auto cand_it = canon_cand.begin();
    for (; root_it != canon_root.end(); ++root_it, ++cand_it) {
        if (cand_it == canon_cand.end() || *root_it != *cand_it) {
            return false;
        }
    }
    return cand_it != canon_cand.end();
}

bool StripXmlComments(const std::string& xml, std::string* stripped, std::string* err_out) {
    stripped->clear();
    stripped->reserve(xml.size());
    size_t pos = 0;
    while (pos < xml.size()) {
        size_t start = xml.find("<!--", pos);
        if (start == std::string::npos) {
            stripped->append(xml, pos, std::string::npos);
            break;
        }
        stripped->append(xml, pos, start - pos);
        size_t end = xml.find("-->", start + 4);
        if (end == std::string::npos) {
            if (err_out) *err_out = "Malformed XML: unclosed comment";
            return false;
        }
        pos = end + 3;
    }
    return true;
}

size_t FindXmlTagEnd(const std::string& xml, size_t lt_pos) {
    char in_quote = '\0';
    for (size_t i = lt_pos + 1; i < xml.size(); ++i) {
        char c = xml[i];
        if (in_quote != '\0') {
            if (c == in_quote) {
                in_quote = '\0';
            }
        } else {
            if (c == '"' || c == '\'') {
                in_quote = c;
            } else if (c == '>') {
                return i;
            }
        }
    }
    return std::string::npos;
}

bool ParseXmlAttributes(const std::string& tag_body,
                        size_t start_pos,
                        std::map<std::string, std::string>* attrs_out) {
    attrs_out->clear();
    size_t i = start_pos;
    const size_t n = tag_body.size();
    while (i < n) {
        while (i < n && std::isspace(static_cast<unsigned char>(tag_body[i]))) {
            ++i;
        }
        if (i >= n) {
            break;
        }
        size_t key_start = i;
        while (i < n && !std::isspace(static_cast<unsigned char>(tag_body[i])) &&
               tag_body[i] != '=') {
            ++i;
        }
        std::string key = tag_body.substr(key_start, i - key_start);
        while (i < n && std::isspace(static_cast<unsigned char>(tag_body[i]))) {
            ++i;
        }
        if (i >= n || tag_body[i] != '=') {
            return false;
        }
        ++i;  // skip '='
        while (i < n && std::isspace(static_cast<unsigned char>(tag_body[i]))) {
            ++i;
        }
        if (i >= n || (tag_body[i] != '"' && tag_body[i] != '\'')) {
            return false;
        }
        const char quote = tag_body[i++];
        size_t val_start = i;
        while (i < n && tag_body[i] != quote) {
            ++i;
        }
        if (i >= n) {
            return false;
        }
        std::string val = tag_body.substr(val_start, i - val_start);
        ++i;  // skip closing quote
        if (!key.empty()) {
            (*attrs_out)[key] = std::move(val);
        }
    }
    return true;
}

bool ParseValueReference(const std::string& s, fmi2ValueReference* out) {
    if (s.empty()) {
        return false;
    }
    for (unsigned char c : s) {
        if (c < '0' || c > '9') {
            return false;
        }
    }
    errno = 0;
    char* end_ptr = nullptr;
    unsigned long long val = std::strtoull(s.c_str(), &end_ptr, 10);
    if (errno == ERANGE || end_ptr != s.c_str() + s.size() ||
        val > std::numeric_limits<fmi2ValueReference>::max()) {
        return false;
    }
    *out = static_cast<fmi2ValueReference>(val);
    return true;
}

bool ExtractZipArchive(const fs::path& zip_path, const fs::path& dst_dir, std::string* err_out) {
    // Safe ZIP extraction via POSIX fork() + execvp("python3", ...) with zero shell
    // interpretation, strict Zip Slip path-containment enforcement, and symlink rejection.
    static constexpr const char* kSafeExtractScript = R"PY(
import os, stat, sys, zipfile

def main():
    zip_path = sys.argv[1]
    dst_dir = os.path.realpath(sys.argv[2])
    if not os.path.isdir(dst_dir):
        sys.stderr.write("Destination directory does not exist\n")
        return 2

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            name = info.filename
            if (not name or "\x00" in name or name.startswith("/") or
                    name.startswith("\\") or "\\" in name or os.path.isabs(name)):
                sys.stderr.write(f"Unsafe zip member path rejected: {name}\n")
                return 2

            parts = name.split("/")
            if parts and ":" in parts[0]:
                sys.stderr.write(f"Unsafe drive path rejected: {name}\n")
                return 2
            if any(p == ".." for p in parts):
                sys.stderr.write(f"Zip Slip path traversal rejected: {name}\n")
                return 2

            unix_mode = (info.external_attr >> 16) & 0o170000
            if unix_mode == stat.S_IFLNK:
                sys.stderr.write(f"Symlink entry rejected in FMU archive: {name}\n")
                return 2
            if unix_mode not in (0, stat.S_IFREG, stat.S_IFDIR):
                sys.stderr.write(f"Special file entry rejected in FMU archive: {name}\n")
                return 2

            rel_parts = [p for p in parts if p and p != "."]
            if info.is_dir():
                if not rel_parts:
                    continue
                target = os.path.realpath(os.path.join(dst_dir, *rel_parts))
                if not target.startswith(dst_dir + os.sep):
                    sys.stderr.write(f"Zip Slip directory escapes destination: {name}\n")
                    return 2
                os.makedirs(target, exist_ok=True)
            else:
                if not rel_parts:
                    sys.stderr.write(f"Empty zip member target rejected: {name}\n")
                    return 2
                target = os.path.realpath(os.path.join(dst_dir, *rel_parts))
                if not target.startswith(dst_dir + os.sep):
                    sys.stderr.write(f"Zip Slip file escapes destination: {name}\n")
                    return 2
                parent = os.path.dirname(target)
                if parent != dst_dir and not parent.startswith(dst_dir + os.sep):
                    sys.stderr.write(f"Zip Slip parent escapes destination: {name}\n")
                    return 2
                os.makedirs(parent, exist_ok=True)
                real_parent = os.path.realpath(parent)
                if real_parent != dst_dir and not real_parent.startswith(dst_dir + os.sep):
                    sys.stderr.write(f"Symlink parent escape rejected: {name}\n")
                    return 2
                if os.path.islink(target) or os.path.isdir(target):
                    sys.stderr.write(f"Refusing to overwrite symlink/directory: {name}\n")
                    return 2
                with zf.open(info, "r") as src:
                    fd = os.open(
                        target,
                        os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW,
                        0o600,
                    )
                    with os.fdopen(fd, "wb") as dst:
                        while True:
                            chunk = src.read(65536)
                            if not chunk:
                                break
                            dst.write(chunk)
    return 0

if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        sys.stderr.write(f"{exc}\n")
        sys.exit(1)
)PY";

    int err_pipe[2] = {-1, -1};
    if (::pipe2(err_pipe, O_CLOEXEC) != 0) {
        if (err_out) *err_out = "pipe2() failed for .fmu extraction";
        return false;
    }

    // Prepare mutable argv buffers prior to fork() so the child stays async-signal-safe.
    std::string arg0 = "python3";
    std::string arg1 = "-I";
    std::string arg2 = "-c";
    std::string arg3 = kSafeExtractScript;
    std::string arg4 = zip_path.string();
    std::string arg5 = dst_dir.string();
    char* const argv[] = {
        arg0.data(),
        arg1.data(),
        arg2.data(),
        arg3.data(),
        arg4.data(),
        arg5.data(),
        nullptr,
    };

    const pid_t pid = ::fork();
    if (pid < 0) {
        ::close(err_pipe[0]);
        ::close(err_pipe[1]);
        if (err_out) *err_out = "fork() failed for .fmu extraction";
        return false;
    }

    if (pid == 0) {
        // Close read end unless it aliases STDERR_FILENO (atomically replaced by dup2 below).
        if (err_pipe[0] != STDERR_FILENO) {
            ::close(err_pipe[0]);
        }
        // Redirect err_pipe[1] to STDERR_FILENO FIRST so /dev/null redirection cannot clobber it.
        if (err_pipe[1] == STDERR_FILENO) {
            (void)::fcntl(STDERR_FILENO, F_SETFD, 0);
        } else {
            (void)::dup2(err_pipe[1], STDERR_FILENO);
            ::close(err_pipe[1]);
        }
        const int devnull = ::open("/dev/null", O_RDWR | O_CLOEXEC);
        if (devnull >= 0) {
            if (devnull == STDIN_FILENO) {
                (void)::fcntl(STDIN_FILENO, F_SETFD, 0);
            } else {
                (void)::dup2(devnull, STDIN_FILENO);
            }
            if (devnull == STDOUT_FILENO) {
                (void)::fcntl(STDOUT_FILENO, F_SETFD, 0);
            } else {
                (void)::dup2(devnull, STDOUT_FILENO);
            }
            if (devnull > STDERR_FILENO) {
                ::close(devnull);
            }
        }
        ::execvp("python3", argv);
        ::_exit(127);
    }

    ::close(err_pipe[1]);
    std::string py_stderr;
    char buf[512];
    for (;;) {
        const ssize_t n = ::read(err_pipe[0], buf, sizeof(buf));
        if (n > 0) {
            if (py_stderr.size() < 4096) {
                py_stderr.append(buf, static_cast<size_t>(n));
            }
        } else if (n == 0) {
            break;
        } else if (errno != EINTR) {
            break;
        }
    }
    ::close(err_pipe[0]);

    int status = 0;
    pid_t waited = -1;
    do {
        waited = ::waitpid(pid, &status, 0);
    } while (waited == -1 && errno == EINTR);

    if (waited != pid || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        if (err_out) {
            const std::string detail = TrimWhitespace(py_stderr);
            *err_out = "Failed to extract .fmu archive '" + zip_path.string() + "'" +
                       (detail.empty() ? "" : (": " + detail));
        }
        return false;
    }
    return true;
}

template <typename FnPtr>
bool ResolveSymbol(void* handle,
                   const std::string& sym_name,
                   const std::string& prefix,
                   FnPtr* out,
                   std::string* err_out) {
    void* sym = nullptr;
    if (!prefix.empty()) {
        sym = ::dlsym(handle, (prefix + "_" + sym_name).c_str());
    }
    if (!sym) {
        sym = ::dlsym(handle, sym_name.c_str());
    }
    if (!sym) {
        if (err_out) {
            *err_out = "Missing required FMI 2.0 symbol: " + sym_name +
                       (prefix.empty() ? "" : (" (or " + prefix + "_" + sym_name + ")"));
        }
        return false;
    }
    *out = reinterpret_cast<FnPtr>(sym);
    return true;
}

template <typename FnPtr>
FnPtr ResolveOptionalSymbol(void* handle,
                            const std::string& sym_name,
                            const std::string& prefix) {
    void* sym = nullptr;
    if (!prefix.empty()) {
        sym = ::dlsym(handle, (prefix + "_" + sym_name).c_str());
    }
    if (!sym) {
        sym = ::dlsym(handle, sym_name.c_str());
    }
    return reinterpret_cast<FnPtr>(sym);
}

}  // namespace

bool Fmi2VehicleDynamicsModel::ParseModelDescriptionXml(const std::string& xml_content,
                                                        Fmi2ModelDescription* out,
                                                        std::string* err_out) {
    if (!out) {
        if (err_out) *err_out = "Null Fmi2ModelDescription pointer";
        return false;
    }

    std::string cleaned_xml;
    if (!StripXmlComments(xml_content, &cleaned_xml, err_out)) {
        return false;
    }

    Fmi2ModelDescription desc;
    bool saw_model_description = false;
    bool in_scalar_var = false;
    Fmi2ScalarVariable current_var;
    bool current_var_valid = false;

    size_t pos = 0;
    while (pos < cleaned_xml.size()) {
        size_t lt = cleaned_xml.find('<', pos);
        if (lt == std::string::npos) {
            break;
        }
        size_t gt = FindXmlTagEnd(cleaned_xml, lt);
        if (gt == std::string::npos) {
            if (err_out) *err_out = "Malformed XML: unterminated tag";
            return false;
        }

        std::string raw_tag = TrimWhitespace(cleaned_xml.substr(lt + 1, gt - lt - 1));
        pos = gt + 1;
        if (raw_tag.empty()) {
            continue;
        }
        // Skip XML processing instructions (<?...?>) and declarations (<!...>)
        if (raw_tag[0] == '?' || raw_tag[0] == '!') {
            continue;
        }

        const bool is_closing = (raw_tag[0] == '/');
        if (is_closing) {
            std::string close_name = TrimWhitespace(raw_tag.substr(1));
            if (close_name == "ScalarVariable" && in_scalar_var) {
                if (current_var_valid) {
                    desc.variables[current_var.name] = current_var;
                    if (current_var.is_real) {
                        desc.name_to_vr[current_var.name] = current_var.vr;
                    }
                }
                in_scalar_var = false;
                current_var_valid = false;
            }
            continue;
        }

        bool self_closing = false;
        if (!raw_tag.empty() && raw_tag.back() == '/') {
            self_closing = true;
            raw_tag.pop_back();
            raw_tag = TrimWhitespace(raw_tag);
        }

        size_t name_end = 0;
        while (name_end < raw_tag.size() &&
               !std::isspace(static_cast<unsigned char>(raw_tag[name_end]))) {
            ++name_end;
        }
        const std::string tag_name = raw_tag.substr(0, name_end);

        std::map<std::string, std::string> attrs;
        if (!ParseXmlAttributes(raw_tag, name_end, &attrs)) {
            if (err_out) *err_out = "Malformed XML attributes in <" + tag_name + ">";
            return false;
        }

        if (tag_name == "fmiModelDescription") {
            saw_model_description = true;
            if (auto it = attrs.find("fmiVersion"); it != attrs.end()) {
                desc.fmi_version = it->second;
            }
            if (auto it = attrs.find("modelName"); it != attrs.end()) {
                desc.model_name = it->second;
            }
            if (auto it = attrs.find("guid"); it != attrs.end()) {
                desc.guid = it->second;
            }
        } else if (tag_name == "CoSimulation") {
            if (auto it = attrs.find("modelIdentifier"); it != attrs.end() && !it->second.empty()) {
                desc.model_identifier = it->second;
            }
        } else if (tag_name == "ScalarVariable") {
            Fmi2ScalarVariable var;
            if (auto it = attrs.find("name"); it != attrs.end()) {
                var.name = it->second;
            }
            if (auto it = attrs.find("causality"); it != attrs.end() && !it->second.empty()) {
                var.causality = it->second;
            } else {
                var.causality = "local";  // FMI 2.0 default causality
            }
            if (auto it = attrs.find("variability"); it != attrs.end()) {
                var.variability = it->second;
            }
            if (auto it = attrs.find("initial"); it != attrs.end()) {
                var.initial = it->second;
            }
            bool vr_ok = false;
            if (auto it = attrs.find("valueReference"); it != attrs.end()) {
                vr_ok = ParseValueReference(it->second, &var.vr);
            }
            const bool valid = !var.name.empty() && vr_ok;
            if (self_closing) {
                // Self-closing <ScalarVariable .../> has no <Real> child element.
                if (valid) {
                    var.is_real = false;
                    desc.variables[var.name] = std::move(var);
                }
            } else {
                in_scalar_var = true;
                current_var = std::move(var);
                current_var_valid = valid;
            }
        } else if (in_scalar_var && tag_name == "Real") {
            current_var.is_real = true;
        }
    }

    if (in_scalar_var) {
        if (err_out) *err_out = "Malformed XML: unclosed <ScalarVariable>";
        return false;
    }
    if (!saw_model_description) {
        if (err_out) *err_out = "Invalid FMI 2.0 modelDescription.xml: missing <fmiModelDescription>";
        return false;
    }
    if (desc.fmi_version != "2.0") {
        if (err_out) {
            *err_out = "Unsupported or missing fmiVersion in modelDescription.xml (expected '2.0', got '" +
                       desc.fmi_version + "')";
        }
        return false;
    }
    if (desc.model_name.empty() && desc.model_identifier.empty() && desc.name_to_vr.empty()) {
        if (err_out) *err_out = "Invalid or empty FMI 2.0 modelDescription.xml";
        return false;
    }

    *out = std::move(desc);
    return true;
}

void Fmi2VehicleDynamicsModel::InitializeChassisState() {
    state_ = VehicleChassisState{};
    state_.vehicle_id = vehicle_id_;
    state_.pose_enu = initial_pose_;
    Vec3f fwd = initial_pose_.TransformDirection({1.0f, 0.0f, 0.0f}).Normalized();
    state_.velocity_enu = fwd * initial_speed_mps_;
    state_.body_velocity_mps = {initial_speed_mps_, 0.0f, 0.0f};
    state_.speed_mps = std::abs(initial_speed_mps_);
    state_.is_stationary = state_.speed_mps < 1e-3f;
    state_.actual_gear = GearRequest::kDrive;
    state_.powertrain_available = true;
    last_fmu_raw_z_ = static_cast<double>(initial_pose_.translation.z);
    has_last_ground_contact_ = false;
    last_ground_slope_x_ = 0.0f;
    last_ground_slope_y_ = 0.0f;

    state_.wheels.resize(4);
    float load = config_.mass_kg * 9.81f * 0.25f;
    float w0 = initial_speed_mps_ / std::max(0.1f, config_.wheel_radius_m);
    for (int i = 0; i < 4; ++i) {
        state_.wheels[i].axle_index = (i < 2) ? 0 : 1;
        state_.wheels[i].side = (i % 2 == 0) ? WheelSide::kLeft : WheelSide::kRight;
        state_.wheels[i].linear_speed_mps = initial_speed_mps_;
        state_.wheels[i].angular_vel_radps = w0;
        state_.wheels[i].tire_load_n = load;
        state_.wheels[i].grounded = true;
    }
}

Fmi2VehicleDynamicsModel::Fmi2VehicleDynamicsModel(EntityId vehicle_id,
                                                   const Fmi2VehicleConfig& config,
                                                   const Transform3f& initial_pose,
                                                   float initial_speed_mps)
    : vehicle_id_(vehicle_id),
      config_(config),
      initial_pose_(initial_pose),
      initial_speed_mps_(initial_speed_mps) {
    InitializeChassisState();
}

Fmi2VehicleDynamicsModel::~Fmi2VehicleDynamicsModel() {
    Shutdown();
}

bool Fmi2VehicleDynamicsModel::ResolveLibraryPath(std::string* so_path_out,
                                                  std::string* resource_uri_out,
                                                  std::string* err_out) {
    std::error_code ec;
    fs::path input_path(config_.fmu_or_so_path);
    if (!fs::exists(input_path, ec) || ec) {
        if (err_out) *err_out = "FMU or shared library path does not exist: " + config_.fmu_or_so_path;
        return false;
    }

    model_identifier_.clear();
    has_ground_z_ = false;
    has_ground_slope_x_ = false;
    has_ground_slope_y_ = false;
    has_ground_pitch_ = false;
    has_ground_roll_ = false;

    // Case 1: Direct Linux .so file (preserves default VR mapping for libfmi2_test_vehicle.so)
    if (fs::is_regular_file(input_path, ec) && !ec && input_path.extension() == ".so") {
        has_road_mu_ = true;
        road_mu_settable_in_step_ = true;
        has_z_ = true;
        has_pitch_ = true;
        has_roll_ = true;
        has_vy_ = true;
        has_yaw_rate_ = true;
        can_seed_x_ = true;
        can_seed_y_ = true;
        can_seed_z_ = true;
        can_seed_yaw_ = true;
        can_seed_vx_ = true;
        fs::path canon_so = fs::canonical(input_path, ec);
        if (ec) {
            if (err_out) *err_out = "Failed to canonicalize shared library path: " + input_path.string();
            return false;
        }
        *so_path_out = canon_so.string();
        *resource_uri_out = "file://" + canon_so.parent_path().string();
        if (model_name_.empty()) {
            model_name_ = input_path.stem().string();
        }
        return true;
    }

    // Case 2: Zipped .fmu file -> extract to scoped temporary directory
    fs::path fmu_root = input_path;
    if (fs::is_regular_file(input_path, ec) && !ec) {
        fs::path tmp_base = fs::temp_directory_path(ec);
        if (ec) {
            if (err_out) *err_out = "Failed to query system temp directory for .fmu extraction";
            return false;
        }
        std::string tmpl = (tmp_base / "gs_fmu_XXXXXX").string();
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        char* dir = ::mkdtemp(buf.data());
        if (!dir) {
            if (err_out) *err_out = "mkdtemp failed for .fmu extraction";
            return false;
        }
        temp_extract_dir_ = dir;
        fmu_root = fs::path(dir);
        if (!ExtractZipArchive(input_path, fmu_root, err_out)) {
            return false;
        }
    }

    // Case 3: Unpacked/extracted .fmu directory with modelDescription.xml + binaries/linux64/*.so
    fs::path xml_path = fmu_root / "modelDescription.xml";
    if (!fs::exists(xml_path, ec) || ec || fs::is_symlink(xml_path, ec) ||
        !IsPathStrictlyInside(xml_path, fmu_root)) {
        if (err_out) *err_out = "Missing or unsafe modelDescription.xml in FMU: " + fmu_root.string();
        return false;
    }

    std::string model_id;
    {
        std::ifstream ifs(xml_path);
        if (!ifs.is_open()) {
            if (err_out) *err_out = "Failed to open modelDescription.xml: " + xml_path.string();
            return false;
        }
        std::ostringstream ss;
        ss << ifs.rdbuf();
        Fmi2ModelDescription desc;
        if (!ParseModelDescriptionXml(ss.str(), &desc, err_out)) {
            return false;
        }
        if (!desc.guid.empty()) config_.guid = desc.guid;
        if (!desc.model_name.empty()) model_name_ = desc.model_name;
        model_id = desc.model_identifier;

        // Strictly validate modelIdentifier to block path traversal before any path construction.
        if (!model_id.empty() && !IsValidModelIdentifier(model_id)) {
            if (err_out) {
                *err_out = "Invalid FMI 2.0 modelIdentifier (path traversal or disallowed characters): '" +
                           model_id + "'";
            }
            return false;
        }

        // Map variables strictly checking <Real> type and causality; fail explicitly if required
        // variables are missing or mismatched instead of silently keeping wrong default VRs.
        std::vector<std::string> mapping_errors;

        auto map_required = [&](const std::string& name,
                                const std::string& expected_causality,
                                fmi2ValueReference* dst) {
            auto it = desc.variables.find(name);
            if (it == desc.variables.end()) {
                mapping_errors.push_back(name + " (missing)");
                return;
            }
            if (!it->second.is_real) {
                mapping_errors.push_back(name + " (missing <Real> child)");
                return;
            }
            if (it->second.causality != expected_causality) {
                mapping_errors.push_back(name + " (expected causality='" + expected_causality +
                                         "', got '" + it->second.causality + "')");
                return;
            }
            *dst = it->second.vr;
        };

        auto map_optional_output = [&](const std::string& name,
                                       fmi2ValueReference* dst,
                                       bool* present_flag) {
            auto it = desc.variables.find(name);
            if (it == desc.variables.end()) {
                *present_flag = false;
                return;
            }
            if (!it->second.is_real) {
                mapping_errors.push_back(name + " (missing <Real> child)");
                return;
            }
            if (it->second.causality != "output") {
                mapping_errors.push_back(name + " (expected causality='output', got '" +
                                         it->second.causality + "')");
                return;
            }
            *dst = it->second.vr;
            *present_flag = true;
        };

        auto map_optional_step_input = [&](const std::vector<std::string>& aliases,
                                           fmi2ValueReference* dst,
                                           bool* present_flag) {
            *present_flag = false;
            for (const auto& alias : aliases) {
                auto it = desc.variables.find(alias);
                if (it == desc.variables.end()) continue;
                if (!it->second.is_real) continue;
                const bool writable =
                    (it->second.causality == "input") ||
                    (it->second.causality == "parameter" && it->second.variability == "tunable");
                if (writable) {
                    *dst = it->second.vr;
                    *present_flag = true;
                    return;
                }
            }
        };

        map_required("throttle", "input", &config_.vr_map.vr_throttle);
        map_required("brake", "input", &config_.vr_map.vr_brake);
        map_required("steer_rad", "input", &config_.vr_map.vr_steer_rad);

        if (auto it = desc.variables.find("road_mu"); it != desc.variables.end()) {
            if (!it->second.is_real) {
                mapping_errors.push_back("road_mu (missing <Real> child)");
            } else if (it->second.causality != "input" && it->second.causality != "parameter") {
                mapping_errors.push_back("road_mu (expected causality='input' or 'parameter', got '" +
                                         it->second.causality + "')");
            } else {
                config_.vr_map.vr_road_mu = it->second.vr;
                has_road_mu_ = true;
                // Per FMI 2.0 spec, only inputs and tunable parameters may be set during Step().
                road_mu_settable_in_step_ =
                    (it->second.causality == "input") ||
                    (it->second.causality == "parameter" && it->second.variability == "tunable");
            }
        } else {
            has_road_mu_ = false;
            road_mu_settable_in_step_ = false;
        }

        // Optional terrain elevation / slope inputs when declared in modelDescription.xml.
        map_optional_step_input({"ground_z", "terrain_z", "road_z"},
                                &config_.vr_map.vr_ground_z, &has_ground_z_);
        map_optional_step_input({"ground_slope_x", "road_slope", "road_grade"},
                                &config_.vr_map.vr_ground_slope_x, &has_ground_slope_x_);
        map_optional_step_input({"ground_slope_y", "road_bank"},
                                &config_.vr_map.vr_ground_slope_y, &has_ground_slope_y_);
        map_optional_step_input({"ground_pitch", "road_pitch"},
                                &config_.vr_map.vr_ground_pitch, &has_ground_pitch_);
        map_optional_step_input({"ground_roll", "road_roll"},
                                &config_.vr_map.vr_ground_roll, &has_ground_roll_);

        map_required("x", "output", &config_.vr_map.vr_x);
        map_required("y", "output", &config_.vr_map.vr_y);
        map_required("yaw", "output", &config_.vr_map.vr_yaw);
        map_required("vx", "output", &config_.vr_map.vr_vx);

        map_optional_output("z", &config_.vr_map.vr_z, &has_z_);
        map_optional_output("pitch", &config_.vr_map.vr_pitch, &has_pitch_);
        map_optional_output("roll", &config_.vr_map.vr_roll, &has_roll_);
        map_optional_output("vy", &config_.vr_map.vr_vy, &has_vy_);
        map_optional_output("yaw_rate", &config_.vr_map.vr_yaw_rate, &has_yaw_rate_);

        if (!mapping_errors.empty()) {
            if (err_out) {
                std::ostringstream oss;
                oss << "FMU modelDescription.xml variable mapping failed: ";
                for (size_t i = 0; i < mapping_errors.size(); ++i) {
                    if (i > 0) oss << "; ";
                    oss << mapping_errors[i];
                }
                *err_out = oss.str();
            }
            return false;
        }

        // Per FMI 2.0 spec, outputs may only be set during initialization if initial="exact"/"approx".
        auto is_seedable_output = [&](const std::string& name) {
            auto it = desc.variables.find(name);
            return it != desc.variables.end() &&
                   (it->second.initial == "exact" || it->second.initial == "approx");
        };
        can_seed_x_ = is_seedable_output("x");
        can_seed_y_ = is_seedable_output("y");
        can_seed_z_ = has_z_ && is_seedable_output("z");
        can_seed_yaw_ = is_seedable_output("yaw");
        can_seed_vx_ = is_seedable_output("vx");
    }

    // Locate Linux x86_64 binary strictly inside fmu_root
    fs::path bin_dir = fmu_root / "binaries" / "linux64";
    if (!fs::exists(bin_dir, ec) || ec) {
        ec.clear();
        bin_dir = fmu_root / "binaries" / "x86_64-linux";
    }
    fs::path so_candidate;
    if (!model_id.empty()) {
        fs::path p1 = bin_dir / (model_id + ".so");
        fs::path p2 = bin_dir / ("lib" + model_id + ".so");
        if (fs::exists(p1, ec) && !ec) {
            so_candidate = p1;
        } else {
            ec.clear();
            if (fs::exists(p2, ec) && !ec) {
                so_candidate = p2;
            }
        }
    }
    if (so_candidate.empty() && fs::exists(bin_dir, ec) && !ec && fs::is_directory(bin_dir, ec) && !ec) {
        for (const auto& entry : fs::directory_iterator(bin_dir, ec)) {
            if (ec) break;
            if (!entry.is_symlink(ec) && !ec && entry.is_regular_file(ec) && !ec &&
                entry.path().extension() == ".so") {
                so_candidate = entry.path();
                break;
            }
        }
    }
    if (so_candidate.empty()) {
        if (err_out) *err_out = "Unable to locate Linux x86_64 .so binary in FMU: " + fmu_root.string();
        return false;
    }

    // Enforce canonical path containment inside fmu_root before dlopen()
    if (!IsPathStrictlyInside(so_candidate, fmu_root)) {
        if (err_out) {
            *err_out = "Refusing to load FMU binary outside FMU root directory: " + so_candidate.string();
        }
        return false;
    }

    const fs::path canon_so = fs::canonical(so_candidate, ec);
    if (ec || !IsPathStrictlyInside(canon_so, fmu_root)) {
        if (err_out) {
            *err_out = "Failed to canonicalize FMU binary inside FMU root: " + so_candidate.string();
        }
        return false;
    }
    const fs::path canon_root = fs::canonical(fmu_root, ec);
    if (ec) {
        if (err_out) *err_out = "Failed to canonicalize FMU root directory: " + fmu_root.string();
        return false;
    }

    model_identifier_ = model_id;
    *so_path_out = canon_so.string();
    *resource_uri_out = "file://" + canon_root.string() + "/resources";
    return true;
}

bool Fmi2VehicleDynamicsModel::RunInitializationSequence(std::string* err_out) {
    fmi2Status st = fn_setup_experiment_(
        component_, fmi2False, 0.0, config_.start_time_s, fmi2False, 0.0);
    last_status_ = st;
    if (!IsFmi2Success(st)) {
        if (st == fmi2Fatal) fmu_fatal_ = true;
        if (err_out) {
            *err_out = std::string("fmi2SetupExperiment failed with ") + Fmi2StatusToString(st);
        }
        return false;
    }

    st = fn_enter_init_(component_);
    last_status_ = st;
    if (!IsFmi2Success(st)) {
        if (st == fmi2Fatal) fmu_fatal_ = true;
        if (err_out) {
            *err_out = std::string("fmi2EnterInitializationMode failed with ") + Fmi2StatusToString(st);
        }
        return false;
    }

    // 1. Set input/parameter road_mu separately so strict FMI 2.0 FMUs that reject setting
    //    output variables still receive road_mu cleanly.
    if (has_road_mu_) {
        const fmi2ValueReference mu_vr = config_.vr_map.vr_road_mu;
        const fmi2Real mu_val = static_cast<fmi2Real>(road_mu_);
        st = fn_set_real_(component_, &mu_vr, 1, &mu_val);
        last_status_ = st;
        if (st == fmi2Fatal || st == fmi2Error) {
            if (st == fmi2Fatal) fmu_fatal_ = true;
            if (err_out) {
                *err_out = std::string("fmi2SetReal(road_mu) failed during initialization with ") +
                           Fmi2StatusToString(st);
            }
            return false;
        }
    }

    // 2. Best-effort initial pose/speed seeding:
    //    For XML-described FMUs, only seed outputs declared with initial="exact" or "approx";
    //    direct .so loading preserves full seeding. Only fmi2Fatal aborts initialization here.
    Vec3f fwd = initial_pose_.TransformDirection({1.0f, 0.0f, 0.0f});
    double init_yaw = std::atan2(static_cast<double>(fwd.y), static_cast<double>(fwd.x));
    fmi2ValueReference init_vrs[5];
    fmi2Real init_vals[5];
    size_t n_init = 0;
    auto push_init = [&](fmi2ValueReference vr, double val) {
        init_vrs[n_init] = vr;
        init_vals[n_init] = static_cast<fmi2Real>(val);
        ++n_init;
    };
    if (can_seed_x_) {
        push_init(config_.vr_map.vr_x, initial_pose_.translation.x);
    }
    if (can_seed_y_) {
        push_init(config_.vr_map.vr_y, initial_pose_.translation.y);
    }
    if (has_z_ && can_seed_z_) {
        push_init(config_.vr_map.vr_z, initial_pose_.translation.z);
    }
    if (can_seed_yaw_) {
        push_init(config_.vr_map.vr_yaw, init_yaw);
    }
    if (can_seed_vx_) {
        push_init(config_.vr_map.vr_vx, initial_speed_mps_);
    }

    if (n_init > 0) {
        const fmi2Status seed_st = fn_set_real_(component_, init_vrs, n_init, init_vals);
        if (seed_st == fmi2Fatal) {
            last_status_ = seed_st;
            fmu_fatal_ = true;
            if (err_out) *err_out = "fmi2SetReal(initial state) returned fmi2Fatal";
            return false;
        }
    }

    st = fn_exit_init_(component_);
    last_status_ = st;
    if (!IsFmi2Success(st)) {
        if (st == fmi2Fatal) fmu_fatal_ = true;
        if (err_out) {
            *err_out = std::string("fmi2ExitInitializationMode failed with ") + Fmi2StatusToString(st);
        }
        return false;
    }

    return true;
}

bool Fmi2VehicleDynamicsModel::Initialize(std::string* err_out) {
    if (initialized_) return true;

    // Ensure clean slate and RAII cleanup on any failure path (including temp_extract_dir_).
    Shutdown();
    struct InitCleanupGuard {
        Fmi2VehicleDynamicsModel* self;
        bool committed = false;
        ~InitCleanupGuard() {
            if (!committed && self) {
                self->Shutdown();
            }
        }
    } cleanup_guard{this, false};

    std::string so_path;
    std::string resource_uri;
    if (!ResolveLibraryPath(&so_path, &resource_uri, err_out)) {
        return false;
    }
    resource_uri_ = resource_uri;

    dl_handle_ = ::dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!dl_handle_) {
        const char* dl_err = ::dlerror();
        if (err_out) {
            *err_out = "dlopen failed for '" + so_path + "': " + (dl_err ? dl_err : "unknown");
        }
        return false;
    }

    // Resolve standard FMI 2.0 Co-Simulation entry points (supports both modelIdentifier-prefixed
    // static-style symbols and standard unprefixed dynamic symbols).
    const std::string& prefix = model_identifier_;
    if (!ResolveSymbol(dl_handle_, "fmi2Instantiate", prefix, &fn_instantiate_, err_out) ||
        !ResolveSymbol(dl_handle_, "fmi2SetupExperiment", prefix, &fn_setup_experiment_, err_out) ||
        !ResolveSymbol(dl_handle_, "fmi2EnterInitializationMode", prefix, &fn_enter_init_, err_out) ||
        !ResolveSymbol(dl_handle_, "fmi2ExitInitializationMode", prefix, &fn_exit_init_, err_out) ||
        !ResolveSymbol(dl_handle_, "fmi2SetReal", prefix, &fn_set_real_, err_out) ||
        !ResolveSymbol(dl_handle_, "fmi2GetReal", prefix, &fn_get_real_, err_out) ||
        !ResolveSymbol(dl_handle_, "fmi2DoStep", prefix, &fn_do_step_, err_out) ||
        !ResolveSymbol(dl_handle_, "fmi2Terminate", prefix, &fn_terminate_, err_out) ||
        !ResolveSymbol(dl_handle_, "fmi2FreeInstance", prefix, &fn_free_instance_, err_out)) {
        return false;
    }
    fn_reset_ = ResolveOptionalSymbol<fmi2ResetTYPE*>(dl_handle_, "fmi2Reset", prefix);
    fn_get_fmu_state_ =
        ResolveOptionalSymbol<fmi2GetFMUstateTYPE*>(dl_handle_, "fmi2GetFMUstate", prefix);
    fn_set_fmu_state_ =
        ResolveOptionalSymbol<fmi2SetFMUstateTYPE*>(dl_handle_, "fmi2SetFMUstate", prefix);
    fn_free_fmu_state_ =
        ResolveOptionalSymbol<fmi2FreeFMUstateTYPE*>(dl_handle_, "fmi2FreeFMUstate", prefix);
    fn_serialized_fmu_state_size_ = ResolveOptionalSymbol<fmi2SerializedFMUstateSizeTYPE*>(
        dl_handle_, "fmi2SerializedFMUstateSize", prefix);
    fn_serialize_fmu_state_ = ResolveOptionalSymbol<fmi2SerializeFMUstateTYPE*>(
        dl_handle_, "fmi2SerializeFMUstate", prefix);
    fn_deserialize_fmu_state_ = ResolveOptionalSymbol<fmi2DeSerializeFMUstateTYPE*>(
        dl_handle_, "fmi2DeSerializeFMUstate", prefix);

    callbacks_.logger = &Fmi2NoOpLogger;
    callbacks_.allocateMemory = &Fmi2Calloc;
    callbacks_.freeMemory = &Fmi2Free;
    callbacks_.stepFinished = nullptr;
    callbacks_.componentEnvironment = nullptr;

    component_ = fn_instantiate_(
        config_.instance_name.c_str(),
        fmi2CoSimulation,
        config_.guid.c_str(),
        resource_uri_.c_str(),
        &callbacks_,
        fmi2False,
        fmi2False);
    if (!component_) {
        if (err_out) *err_out = "fmi2Instantiate returned nullptr";
        return false;
    }

    if (!RunInitializationSequence(err_out)) {
        return false;
    }

    InitializeChassisState();
    initialized_ = true;
    terminated_ = false;
    fmu_faulted_ = false;
    fmu_fatal_ = false;
    last_status_ = fmi2OK;
    last_error_.clear();
    cleanup_guard.committed = true;
    return true;
}

bool Fmi2VehicleDynamicsModel::Reset(std::string* err_out) {
    if (!initialized_ || !component_) {
        if (err_out) *err_out = "Cannot reset uninitialized FMU";
        return false;
    }
    if (fmu_fatal_) {
        const std::string msg = "Cannot reset FMU instance after fmi2Fatal";
        last_error_ = msg;
        if (err_out) *err_out = msg;
        return false;
    }

    if (fn_reset_) {
        const fmi2Status st = fn_reset_(component_);
        last_status_ = st;
        if (!IsFmi2Success(st)) {
            RecordFmiFault("fmi2Reset", st);
            if (err_out) *err_out = last_error_;
            return false;
        }
    } else {
        // Fallback when FMU does not export fmi2Reset: free and re-instantiate.
        if (!terminated_ && !fmu_faulted_ && fn_terminate_) {
            const fmi2Status term_st = fn_terminate_(component_);
            terminated_ = true;
            if (term_st == fmi2Fatal) {
                RecordFmiFault("fmi2Terminate", term_st);
                component_ = nullptr;
                initialized_ = false;
                if (err_out) *err_out = last_error_;
                return false;
            }
        }
        if (fn_free_instance_) {
            fn_free_instance_(component_);
        }
        component_ = nullptr;
        component_ = fn_instantiate_(
            config_.instance_name.c_str(),
            fmi2CoSimulation,
            config_.guid.c_str(),
            resource_uri_.c_str(),
            &callbacks_,
            fmi2False,
            fmi2False);
        if (!component_) {
            initialized_ = false;
            fmu_faulted_ = true;
            last_status_ = fmi2Error;
            last_error_ = "fmi2Instantiate returned nullptr during Reset()";
            if (err_out) *err_out = last_error_;
            return false;
        }
    }

    std::string init_err;
    if (!RunInitializationSequence(&init_err)) {
        fmu_faulted_ = true;
        last_error_ = init_err;
        if (err_out) *err_out = init_err;
        return false;
    }

    InitializeChassisState();
    terminated_ = false;
    fmu_faulted_ = false;
    last_status_ = fmi2OK;
    last_error_.clear();
    return true;
}

void Fmi2VehicleDynamicsModel::RecordFmiFault(const char* op_name, fmi2Status status) {
    last_status_ = status;
    fmu_faulted_ = true;
    if (status == fmi2Fatal) {
        fmu_fatal_ = true;
    }
    state_.powertrain_available = false;
    last_error_ = std::string(op_name) + " failed with " + Fmi2StatusToString(status);

    const char* code = Fmi2StatusToFaultCode(status);
    if (code[0] != '\0') {
        if (std::find(state_.fault_codes.begin(), state_.fault_codes.end(), code) ==
            state_.fault_codes.end()) {
            state_.fault_codes.emplace_back(code);
        }
    }
}

void Fmi2VehicleDynamicsModel::Shutdown() {
    if (component_) {
        if (!fmu_fatal_) {
            // Per FMI 2.0 spec: do not call fmi2Terminate after fmi2Error/fmi2Pending/fmi2Fatal,
            // and never call fmi2FreeInstance if fmi2Terminate returns fmi2Fatal.
            if (initialized_ && !terminated_ && !fmu_faulted_ && fn_terminate_) {
                const fmi2Status term_st = fn_terminate_(component_);
                terminated_ = true;
                if (term_st == fmi2Fatal) {
                    fmu_fatal_ = true;
                }
            }
            if (!fmu_fatal_ && fn_free_instance_) {
                fn_free_instance_(component_);
            }
        }
        component_ = nullptr;
    }
    initialized_ = false;
    terminated_ = false;
    fmu_faulted_ = false;
    fmu_fatal_ = false;
    fn_instantiate_ = nullptr;
    fn_setup_experiment_ = nullptr;
    fn_enter_init_ = nullptr;
    fn_exit_init_ = nullptr;
    fn_set_real_ = nullptr;
    fn_get_real_ = nullptr;
    fn_do_step_ = nullptr;
    fn_terminate_ = nullptr;
    fn_free_instance_ = nullptr;
    fn_reset_ = nullptr;
    fn_get_fmu_state_ = nullptr;
    fn_set_fmu_state_ = nullptr;
    fn_free_fmu_state_ = nullptr;
    fn_serialized_fmu_state_size_ = nullptr;
    fn_serialize_fmu_state_ = nullptr;
    fn_deserialize_fmu_state_ = nullptr;
    model_identifier_.clear();
    resource_uri_.clear();
    if (dl_handle_) {
        ::dlclose(dl_handle_);
        dl_handle_ = nullptr;
    }
    if (!temp_extract_dir_.empty()) {
        std::error_code ec;
        fs::remove_all(temp_extract_dir_, ec);
        temp_extract_dir_.clear();
    }
}

void Fmi2VehicleDynamicsModel::SetGroundQueryCallback(GroundContactQueryFn cb) {
    ground_query_cb_ = std::move(cb);
}

void Fmi2VehicleDynamicsModel::CommitSolvedState(const Transform3f& pose,
                                                 const Vec3f& vel,
                                                 const Vec3f& ang_vel) {
    const Quatf q = pose.rotation.Normalized();
    const double sinr_cosp = 2.0 * (static_cast<double>(q.w) * q.x + static_cast<double>(q.y) * q.z);
    const double cosr_cosp = 1.0 - 2.0 * (static_cast<double>(q.x) * q.x + static_cast<double>(q.y) * q.y);
    const double roll = std::atan2(sinr_cosp, cosr_cosp);
    const double sinp = std::clamp(
        2.0 * (static_cast<double>(q.w) * q.y - static_cast<double>(q.z) * q.x), -1.0, 1.0);
    const double pitch = std::asin(sinp);
    const double siny_cosp = 2.0 * (static_cast<double>(q.w) * q.z + static_cast<double>(q.x) * q.y);
    const double cosy_cosp = 1.0 - 2.0 * (static_cast<double>(q.y) * q.y + static_cast<double>(q.z) * q.z);
    const double yaw = std::atan2(siny_cosp, cosy_cosp);

    const Quatf q_inv = q.Conjugate();
    const Vec3f body_vel = q_inv.Rotate(vel);
    const Vec3f body_ang_vel = q_inv.Rotate(ang_vel);

    state_.pose_enu = pose;
    state_.pose_enu.rotation = q;
    state_.velocity_enu = vel;
    state_.body_velocity_mps = body_vel;
    state_.angular_velocity_radps = ang_vel;
    state_.speed_mps = vel.Length();
    state_.is_stationary = state_.speed_mps < 1e-3f;
    last_fmu_raw_z_ = static_cast<double>(pose.translation.z);

    const float r_wheel = std::max(0.1f, config_.wheel_radius_m);
    for (auto& w : state_.wheels) {
        w.linear_speed_mps = body_vel.x;
        w.angular_vel_radps = body_vel.x / r_wheel;
    }

    // Feed Jolt post-collision pose & velocity corrections back into the FMU instance when
    // initialized and writable (best-effort for strict read-only-output FMUs; only fmi2Fatal faults).
    if (initialized_ && component_ && !fmu_faulted_ && fn_set_real_) {
        fmi2ValueReference vrs[9];
        fmi2Real vals[9];
        size_t n = 0;
        auto push = [&](fmi2ValueReference vr, double val) {
            vrs[n] = vr;
            vals[n] = static_cast<fmi2Real>(val);
            ++n;
        };
        if (can_seed_x_) push(config_.vr_map.vr_x, pose.translation.x);
        if (can_seed_y_) push(config_.vr_map.vr_y, pose.translation.y);
        if (has_z_ && can_seed_z_) push(config_.vr_map.vr_z, pose.translation.z);
        if (can_seed_yaw_) push(config_.vr_map.vr_yaw, yaw);
        if (has_pitch_ && can_seed_yaw_) push(config_.vr_map.vr_pitch, pitch);
        if (has_roll_ && can_seed_yaw_) push(config_.vr_map.vr_roll, roll);
        if (can_seed_vx_) push(config_.vr_map.vr_vx, body_vel.x);
        if (has_vy_ && can_seed_vx_) push(config_.vr_map.vr_vy, body_vel.y);
        if (has_yaw_rate_ && can_seed_yaw_) push(config_.vr_map.vr_yaw_rate, body_ang_vel.z);

        if (n > 0) {
            const fmi2Status st = fn_set_real_(component_, vrs, n, vals);
            if (st == fmi2Fatal) {
                RecordFmiFault("fmi2SetReal(CommitSolvedState)", st);
            }
        }
    }
}

MotionSegment Fmi2VehicleDynamicsModel::Step(RationalTime t_start,
                                             RationalTime t_end,
                                             const LatchedDomainValues& latched,
                                             VehicleControlManager* /*control_mgr*/) {
    const double t0 = t_start.ToSecondsDouble();
    const double dt = std::max(0.0, (t_end - t_start).ToSecondsDouble());
    const Transform3f pose_start = state_.pose_enu;
    const Vec3f vel_start = state_.velocity_enu;

    auto make_hold_segment = [&](bool is_breakpoint) {
        MotionSegment seg;
        seg.entity = state_.vehicle_id;
        seg.t_start = t_start;
        seg.t_end = t_end;
        seg.pose_start = pose_start;
        seg.pose_end = pose_start;
        seg.vel_start = vel_start;
        seg.vel_end = vel_start;
        seg.is_breakpoint = is_breakpoint;
        return seg;
    };

    if (!initialized_ || !component_ || fmu_faulted_) {
        return make_hold_segment(fmu_faulted_);
    }

    // 1. Translate LatchedDomainValues into standard FMI 2.0 real inputs.
    double throttle = 0.0;
    double brake = 0.0;
    double steer_rad = 0.0;

    if (latched.has_lateral) {
        switch (latched.lateral_mode) {
            case LateralMode::kFrontWheelAngleRad:
                steer_rad = latched.lateral_value;
                break;
            case LateralMode::kSteeringWheelAngleRad:
                steer_rad = latched.lateral_value / std::max(1.0f, config_.steering_ratio);
                break;
            case LateralMode::kCurvatureInvM:
                steer_rad = std::atan(2.8 * latched.lateral_value);
                break;
            case LateralMode::kNone:
                break;
        }
    }

    if (latched.link_loss_stop_active) {
        throttle = 0.0;
        brake = 0.75;
    } else if (latched.has_longitudinal) {
        if (latched.longitudinal_mode == LongitudinalMode::kThrottleBrakePedal) {
            throttle = std::clamp(static_cast<double>(latched.throttle), 0.0, 1.0);
            brake = std::clamp(static_cast<double>(latched.brake), 0.0, 1.0);
        } else if (latched.longitudinal_mode == LongitudinalMode::kTargetAccelMps2) {
            if (latched.target_accel_mps2 >= 0.0f) {
                throttle = std::clamp(static_cast<double>(latched.target_accel_mps2) / 5.0, 0.0, 1.0);
            } else {
                brake = std::clamp(-static_cast<double>(latched.target_accel_mps2) / 9.0, 0.0, 1.0);
            }
        }
    }

    // 1b. Optional terrain/road contact query (feeds elevation, slope, and friction into FMU).
    double effective_mu = static_cast<double>(road_mu_);
    double ground_z_m = static_cast<double>(state_.pose_enu.translation.z);
    double ground_slope_x = 0.0;
    double ground_slope_y = 0.0;
    double ground_pitch = 0.0;
    double ground_roll = 0.0;
    bool queried_ground_hit = false;

    if (ground_query_cb_) {
        WheelGroundContact gc = ground_query_cb_(state_.pose_enu.translation);
        last_ground_contact_ = gc;
        has_last_ground_contact_ = gc.hit;
        if (gc.hit) {
            queried_ground_hit = true;
            ground_z_m = static_cast<double>(gc.height_m);
            if (gc.friction_scale >= 0.0f) {
                effective_mu = std::clamp(static_cast<double>(gc.friction_scale), 0.05, 2.0);
            }
            Vec3f n = gc.normal_enu.Normalized();
            if (n.LengthSq() > 0.25f) {
                const Vec3f fwd = state_.pose_enu.TransformDirection({1.0f, 0.0f, 0.0f});
                const double yaw_cur = std::atan2(static_cast<double>(fwd.y), static_cast<double>(fwd.x));
                const double cy_cur = std::cos(yaw_cur);
                const double sy_cur = std::sin(yaw_cur);
                const double nz_safe = std::max(0.25, static_cast<double>(n.z));
                ground_slope_x = -(static_cast<double>(n.x) * cy_cur +
                                   static_cast<double>(n.y) * sy_cur) / nz_safe;
                ground_slope_y = -(-static_cast<double>(n.x) * sy_cur +
                                   static_cast<double>(n.y) * cy_cur) / nz_safe;
                ground_pitch = -std::atan(ground_slope_x);
                ground_roll = std::atan(ground_slope_y);
            }
            last_ground_slope_x_ = static_cast<float>(ground_slope_x);
            last_ground_slope_y_ = static_cast<float>(ground_slope_y);
        }
    }

    fmi2ValueReference in_vrs[9];
    fmi2Real in_vals[9];
    size_t n_in = 0;
    in_vrs[n_in] = config_.vr_map.vr_throttle;
    in_vals[n_in++] = throttle;
    in_vrs[n_in] = config_.vr_map.vr_brake;
    in_vals[n_in++] = brake;
    in_vrs[n_in] = config_.vr_map.vr_steer_rad;
    in_vals[n_in++] = steer_rad;
    if (has_road_mu_ && road_mu_settable_in_step_) {
        in_vrs[n_in] = config_.vr_map.vr_road_mu;
        in_vals[n_in++] = effective_mu;
    }
    if (queried_ground_hit) {
        if (has_ground_z_) {
            in_vrs[n_in] = config_.vr_map.vr_ground_z;
            in_vals[n_in++] = ground_z_m;
        }
        if (has_ground_slope_x_) {
            in_vrs[n_in] = config_.vr_map.vr_ground_slope_x;
            in_vals[n_in++] = ground_slope_x;
        }
        if (has_ground_slope_y_) {
            in_vrs[n_in] = config_.vr_map.vr_ground_slope_y;
            in_vals[n_in++] = ground_slope_y;
        }
        if (has_ground_pitch_) {
            in_vrs[n_in] = config_.vr_map.vr_ground_pitch;
            in_vals[n_in++] = ground_pitch;
        }
        if (has_ground_roll_) {
            in_vrs[n_in] = config_.vr_map.vr_ground_roll;
            in_vals[n_in++] = ground_roll;
        }
    }

    const fmi2Status set_st = fn_set_real_(component_, in_vrs, n_in, in_vals);
    last_status_ = set_st;
    if (!IsFmi2Success(set_st)) {
        RecordFmiFault("fmi2SetReal", set_st);
        return make_hold_segment(/*is_breakpoint=*/true);
    }

    // 2. Step the FMU deterministically over exact [t0, t0 + dt].
    if (dt > 0.0) {
        const fmi2Status step_st = fn_do_step_(component_, t0, dt, fmi2True);
        last_status_ = step_st;
        if (!IsFmi2Success(step_st)) {
            // Never call fmi2GetReal after fmi2Fatal/fmi2Error/fmi2Pending/unrecovered fmi2Discard.
            RecordFmiFault("fmi2DoStep", step_st);
            return make_hold_segment(/*is_breakpoint=*/true);
        }
    }

    // 3. Read outputs from FMU (only query optional variables declared by the FMU).
    fmi2ValueReference out_vrs[9];
    fmi2Real out_vals[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    size_t n_out = 0;
    auto add_out = [&](fmi2ValueReference vr) -> size_t {
        out_vrs[n_out] = vr;
        return n_out++;
    };
    const size_t idx_x = add_out(config_.vr_map.vr_x);
    const size_t idx_y = add_out(config_.vr_map.vr_y);
    const size_t idx_z = has_z_ ? add_out(config_.vr_map.vr_z) : 9u;
    const size_t idx_yaw = add_out(config_.vr_map.vr_yaw);
    const size_t idx_pitch = has_pitch_ ? add_out(config_.vr_map.vr_pitch) : 9u;
    const size_t idx_roll = has_roll_ ? add_out(config_.vr_map.vr_roll) : 9u;
    const size_t idx_vx = add_out(config_.vr_map.vr_vx);
    const size_t idx_vy = has_vy_ ? add_out(config_.vr_map.vr_vy) : 9u;
    const size_t idx_yaw_rate = has_yaw_rate_ ? add_out(config_.vr_map.vr_yaw_rate) : 9u;

    const fmi2Status get_st = fn_get_real_(component_, out_vrs, n_out, out_vals);
    last_status_ = get_st;
    if (!IsFmi2Success(get_st)) {
        RecordFmiFault("fmi2GetReal", get_st);
        return make_hold_segment(/*is_breakpoint=*/true);
    }

    for (size_t i = 0; i < n_out; ++i) {
        if (!std::isfinite(out_vals[i])) {
            RecordFmiFault("fmi2GetReal(non-finite output)", fmi2Error);
            return make_hold_segment(/*is_breakpoint=*/true);
        }
    }

    const double x = out_vals[idx_x];
    const double y = out_vals[idx_y];
    const double raw_fmu_z = (idx_z < 9u) ? out_vals[idx_z] : 0.0;
    double z = raw_fmu_z;
    const double yaw = out_vals[idx_yaw];
    double pitch = (idx_pitch < 9u) ? out_vals[idx_pitch] : 0.0;
    double roll = (idx_roll < 9u) ? out_vals[idx_roll] : 0.0;
    const double vx = out_vals[idx_vx];
    const double vy = (idx_vy < 9u) ? out_vals[idx_vy] : 0.0;
    const double yaw_rate = (idx_yaw_rate < 9u) ? out_vals[idx_yaw_rate] : 0.0;

    // For planar FMUs that do not consume/model terrain Z natively, project onto queried terrain.
    if (ground_query_cb_ && queried_ground_hit && !has_ground_z_) {
        const bool fmu_z_static = (!has_z_) || (std::abs(raw_fmu_z - last_fmu_raw_z_) < 1e-6);
        if (fmu_z_static) {
            WheelGroundContact gc_end = ground_query_cb_(
                {static_cast<float>(x), static_cast<float>(y), static_cast<float>(ground_z_m)});
            if (gc_end.hit) {
                z = static_cast<double>(gc_end.height_m);
                last_ground_contact_ = gc_end;
                Vec3f n = gc_end.normal_enu.Normalized();
                if (n.LengthSq() > 0.25f) {
                    const double cy_e = std::cos(yaw);
                    const double sy_e = std::sin(yaw);
                    const double nz_safe = std::max(0.25, static_cast<double>(n.z));
                    const double sx = -(static_cast<double>(n.x) * cy_e +
                                        static_cast<double>(n.y) * sy_e) / nz_safe;
                    const double sy_slope = -(-static_cast<double>(n.x) * sy_e +
                                              static_cast<double>(n.y) * cy_e) / nz_safe;
                    last_ground_slope_x_ = static_cast<float>(sx);
                    last_ground_slope_y_ = static_cast<float>(sy_slope);
                    if (!has_ground_pitch_) {
                        pitch += -std::atan(sx);
                    }
                    if (!has_ground_roll_) {
                        roll += std::atan(sy_slope);
                    }
                }
            }
        }
    }
    last_fmu_raw_z_ = raw_fmu_z;

    Transform3f pose_end;
    pose_end.translation = {static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)};
    pose_end.rotation = Quatf::FromEulerZYX(
        static_cast<float>(roll), static_cast<float>(pitch), static_cast<float>(yaw));

    const Vec3f body_vel{static_cast<float>(vx), static_cast<float>(vy), 0.0f};
    const Vec3f vel_end = pose_end.rotation.Rotate(body_vel);
    const Vec3f accel_enu = (dt > 1e-9) ? ((vel_end - vel_start) / static_cast<float>(dt)) : Vec3f{};
    const Vec3f body_accel = pose_end.rotation.Conjugate().Rotate(accel_enu);
    const Vec3f ang_vel_world = pose_end.rotation.Rotate({0.0f, 0.0f, static_cast<float>(yaw_rate)});

    state_.sim_time = t_end;
    state_.pose_enu = pose_end;
    state_.velocity_enu = vel_end;
    state_.acceleration_enu = accel_enu;
    state_.body_velocity_mps = body_vel;
    state_.body_accel_mps2 = body_accel;
    state_.angular_velocity_radps = ang_vel_world;
    state_.speed_mps = vel_end.Length();
    state_.is_stationary = state_.speed_mps < 1e-3f;
    state_.odometer_m += static_cast<double>(state_.speed_mps) * dt;

    state_.front_axle_angle_rad = static_cast<float>(steer_rad);
    state_.steering_wheel_angle_rad = static_cast<float>(steer_rad * config_.steering_ratio);
    state_.throttle_pedal = static_cast<float>(throttle);
    state_.brake_pedal = static_cast<float>(brake);

    float d_wheel = static_cast<float>((vx * dt) / std::max(0.1f, config_.wheel_radius_m));
    state_.cumulative_wheel_angle_rad += d_wheel;
    for (auto& w : state_.wheels) {
        w.linear_speed_mps = static_cast<float>(vx);
        w.angular_vel_radps = static_cast<float>(vx / std::max(0.1f, config_.wheel_radius_m));
        w.cumulative_angle_rad = state_.cumulative_wheel_angle_rad;
        w.steer_angle_rad = (w.axle_index == 0) ? static_cast<float>(steer_rad) : 0.0f;
    }

    if (latched.has_lighting) {
        state_.commanded_lighting_mask = latched.lighting_mask;
    }
    uint32_t actual_lights = state_.commanded_lighting_mask & LightingMask::kAllDriverControllable;
    if (brake > 0.05) actual_lights |= LightingMask::kBrakeLight;
    state_.actual_lighting_mask = actual_lights;

    MotionSegment seg;
    seg.entity = state_.vehicle_id;
    seg.t_start = t_start;
    seg.t_end = t_end;
    seg.pose_start = pose_start;
    seg.pose_end = pose_end;
    seg.vel_start = vel_start;
    seg.vel_end = vel_end;
    seg.accel = accel_enu;
    seg.angular_vel = state_.angular_velocity_radps;
    seg.has_analytic_eval = false;
    seg.is_breakpoint = false;
    return seg;
}

void Fmi2VehicleDynamicsModel::SetWheelFault(size_t wheel_index, bool fault) {
    if (wheel_index < state_.wheels.size()) {
        state_.wheels[wheel_index].fault = fault;
    }
}

bool Fmi2VehicleDynamicsModel::SupportsNativeFmuStateSerialization() const {
    return initialized_ && component_ != nullptr && !fmu_faulted_ &&
           fn_get_fmu_state_ != nullptr &&
           fn_set_fmu_state_ != nullptr &&
           fn_free_fmu_state_ != nullptr &&
           fn_serialized_fmu_state_size_ != nullptr &&
           fn_serialize_fmu_state_ != nullptr &&
           fn_deserialize_fmu_state_ != nullptr;
}

Fmi2CheckpointState Fmi2VehicleDynamicsModel::ExportCheckpointState() const {
    Fmi2CheckpointState cp;
    cp.initialized = initialized_;
    cp.road_mu = road_mu_;
    cp.has_last_ground_contact = has_last_ground_contact_;
    cp.last_ground_contact = last_ground_contact_;
    cp.last_ground_slope_x = last_ground_slope_x_;
    cp.last_ground_slope_y = last_ground_slope_y_;
    cp.last_fmu_raw_z = last_fmu_raw_z_;
    cp.fmu_faulted = fmu_faulted_;
    cp.fmu_fatal = fmu_fatal_;
    cp.last_status = last_status_;
    cp.last_error = last_error_;
    cp.chassis_state = state_;

    if (SupportsNativeFmuStateSerialization()) {
        fmi2FMUstate fmu_state = nullptr;
        if (IsFmi2Success(fn_get_fmu_state_(component_, &fmu_state)) && fmu_state != nullptr) {
            size_t state_size = 0;
            if (IsFmi2Success(fn_serialized_fmu_state_size_(component_, fmu_state, &state_size)) &&
                state_size > 0) {
                std::vector<uint8_t> blob(state_size);
                if (IsFmi2Success(fn_serialize_fmu_state_(
                        component_,
                        fmu_state,
                        reinterpret_cast<fmi2Byte*>(blob.data()),
                        state_size))) {
                    cp.has_fmu_state_blob = true;
                    cp.fmu_state_blob = std::move(blob);
                }
            }
            (void)fn_free_fmu_state_(component_, &fmu_state);
        }
    }
    return cp;
}

bool Fmi2VehicleDynamicsModel::ImportCheckpointState(const Fmi2CheckpointState& cp,
                                                     std::string* err_out) {
    road_mu_ = cp.road_mu;
    has_last_ground_contact_ = cp.has_last_ground_contact;
    last_ground_contact_ = cp.last_ground_contact;
    last_ground_slope_x_ = cp.last_ground_slope_x;
    last_ground_slope_y_ = cp.last_ground_slope_y;
    last_fmu_raw_z_ = cp.last_fmu_raw_z;
    fmu_faulted_ = cp.fmu_faulted;
    fmu_fatal_ = cp.fmu_fatal;
    last_status_ = cp.last_status;
    last_error_ = cp.last_error;
    state_ = cp.chassis_state;

    if (cp.has_fmu_state_blob && !cp.fmu_state_blob.empty()) {
        if (!SupportsNativeFmuStateSerialization()) {
            if (err_out) {
                *err_out = "FMU instance does not support fmi2DeSerializeFMUstate/fmi2SetFMUstate";
            }
            return false;
        }
        fmi2FMUstate fmu_state = nullptr;
        const fmi2Status deser_st = fn_deserialize_fmu_state_(
            component_,
            reinterpret_cast<const fmi2Byte*>(cp.fmu_state_blob.data()),
            cp.fmu_state_blob.size(),
            &fmu_state);
        if (!IsFmi2Success(deser_st) || fmu_state == nullptr) {
            RecordFmiFault("fmi2DeSerializeFMUstate", deser_st);
            if (err_out) *err_out = last_error_;
            return false;
        }
        const fmi2Status set_st = fn_set_fmu_state_(component_, fmu_state);
        (void)fn_free_fmu_state_(component_, &fmu_state);
        if (!IsFmi2Success(set_st)) {
            RecordFmiFault("fmi2SetFMUstate", set_st);
            if (err_out) *err_out = last_error_;
            return false;
        }
        last_status_ = set_st;
        return true;
    }

    // Best-effort state re-seeding when FMU does not export native FMU state serialization.
    if (initialized_ && component_ != nullptr && !fmu_faulted_) {
        CommitSolvedState(state_.pose_enu, state_.velocity_enu, state_.angular_velocity_radps);
        // Restore exact cached telemetry overwritten by CommitSolvedState (e.g. odometer, wheel angles).
        state_ = cp.chassis_state;
        last_fmu_raw_z_ = cp.last_fmu_raw_z;
    }
    return true;
}

}  // namespace gs
